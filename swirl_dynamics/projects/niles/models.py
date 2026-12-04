# Copyright 2026 The swirl_dynamics Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NiLES model conforming to `swirl_dynamics.templates.models.BaseModel`."""

from collections.abc import Callable
import dataclasses
from typing import Any

import flax
import jax
from jax import lax
import jax.numpy as jnp
import optax
from swirl_dynamics.projects.niles import metrics as niles_metrics
from swirl_dynamics.projects.niles import networks
from swirl_dynamics.projects.niles import solvers
from swirl_dynamics.templates import models as template_models

Array = jax.Array
PyTree = Any


@dataclasses.dataclass(kw_only=True)
class NiLESModel(template_models.BaseModel):
  """Neural Ideal Large Eddy Simulation (NiLES) model.

  Couples a `CoarseSolver` with a `NiLESClosure` neural subgrid closure in an
  unrolled differentiable rollout. Supports pushforward warm-up prefix
  detachment (`lax.stop_gradient` + masked data/KL loss), optional gradient
  checkpointing (`remat_rollout`), `float32`-cast `clu.metrics` scalars for
  `jax_enable_x64=True`, and `[1, ...]`-prefixed diagnostic plot payloads.

  Attributes:
    closure: Multiscale Transformer + Latent SDE/ODE/Deterministic closure.
    solver: Differentiable coarse PDE solver implementing `CoarseSolver`.
    num_train_steps: Total autoregressive rollout steps during training
      (including any pushforward warm-up prefix).
    num_eval_steps: Number of autoregressive rollout steps during evaluation.
    num_pushforward_steps: Leading training rollout steps detached from
      gradients and excluded from data and KL losses.
    kl_penalty_fn: `optax.Schedule` mapping optimization step to KL weight.
    eval_horizons: 1-indexed rollout steps at which horizon MSE is logged.
    collect_plot_data: Whether `eval_fn` emits TensorBoard figure payloads.
    normalize_loss_by_dofs: If `False`, scale data loss by `0.5 * num_nodes *
      ndim` to match the summed latent ELBO scale; if `True`, use mean MSE.
    remat_rollout: Whether to apply `jax.checkpoint` per training rollout step.
  """

  closure: networks.NiLESClosure
  solver: solvers.CoarseSolver
  num_train_steps: int
  num_eval_steps: int
  num_pushforward_steps: int = 0
  kl_penalty_fn: optax.Schedule = dataclasses.field(
      default_factory=lambda: optax.constant_schedule(0.0)
  )
  eval_horizons: tuple[int, ...] = (8, 16, 32, 64)
  collect_plot_data: bool = True
  normalize_loss_by_dofs: bool = False
  remat_rollout: bool = False

  def __post_init__(self) -> None:
    if self.num_train_steps <= 0:
      raise ValueError(
          f"num_train_steps must be positive, got {self.num_train_steps}."
      )
    if self.num_eval_steps <= 0:
      raise ValueError(
          f"num_eval_steps must be positive, got {self.num_eval_steps}."
      )
    if not (0 <= self.num_pushforward_steps < self.num_train_steps):
      raise ValueError(
          f"num_pushforward_steps ({self.num_pushforward_steps}) must lie in"
          f" [0, {self.num_train_steps - 1}]."
      )
    for h in self.eval_horizons:
      if h < 1 or h > self.num_eval_steps:
        raise ValueError(
            f"eval horizon {h} out of range [1, {self.num_eval_steps}]."
        )

  def initialize(self, rng: Array) -> template_models.VarDict:
    """Initializes `NiLESClosure` variables from static solver dimensions."""
    init_rng, z_rng = jax.random.split(rng)
    dummy_input = jnp.ones(
        (1, self.solver.num_elements, self.solver.num_channels),
        dtype=self.closure.dtype,
    )
    variables = jax.jit(
        lambda k, inp, zk: self.closure.init(k, inp, zk, train=False)
    )(init_rng, dummy_input, z_rng)
    return flax.core.freeze(variables)

  def _rollout(
      self,
      variables: PyTree,
      batch: template_models.BatchType,
      rng: Array,
      *,
      num_steps: int,
      num_pushforward_steps: int,
      train: bool,
  ) -> tuple[Array, Array, dict[str, Array]]:
    """Unrolls the coupled coarse solver + neural closure for `num_steps`."""
    k = self.solver.time_order
    u_batch = jnp.asarray(batch["u"])
    p_batch = jnp.asarray(batch["p"])
    if u_batch.ndim < 3 or u_batch.shape[1] < k + num_steps:
      raise ValueError(
          f"Expected batch['u'] shape (batch, >= {k + num_steps}, ...), got"
          f" {u_batch.shape}."
      )
    if p_batch.ndim < 2 or p_batch.shape[1] < k:
      raise ValueError(
          f"Expected batch['p'] shape (batch, >= {k}, ...), got"
          f" {p_batch.shape}."
      )
    u_hist = u_batch[:, :k]
    p_hist = p_batch[:, :k]
    targets = u_batch[:, k : k + num_steps]

    init_state = jax.vmap(self.solver.init_state)(u_hist, p_hist)
    dropout_rng, z_rng = jax.random.split(rng)
    batch_size = u_batch.shape[0]
    zeros_b = jnp.zeros((batch_size,), dtype=jnp.float32)

    def body_fn(carry, step_idx):
      state, kl_q0_acc, kl_path_acc, z0_acc, z1_acc, z1_std_acc = carry
      z_key = jax.random.fold_in(z_rng, step_idx)
      dropout_key = jax.random.fold_in(dropout_rng, step_idx)

      closure_in = jax.vmap(self.solver.extract_closure_input)(state)
      apply_kwargs: dict[str, Any] = {"train": train}
      if train and self.closure.dropout_rate > 0.0:
        apply_kwargs["rngs"] = {"dropout": dropout_key}
      forcing, aux = self.closure.apply(
          variables, closure_in, z_key, **apply_kwargs
      )
      next_state, u_next = jax.vmap(self.solver.step)(state, forcing)

      if train and num_pushforward_steps > 0:
        next_state = lax.cond(
            step_idx < num_pushforward_steps,
            lambda s: jax.tree.map(lax.stop_gradient, s),
            lambda s: s,
            next_state,
        )
        active_mask = (step_idx >= num_pushforward_steps).astype(jnp.float32)
      else:
        active_mask = jnp.asarray(1.0, dtype=jnp.float32)

      kl_q0_acc = kl_q0_acc + active_mask * aux["kl_q0"]
      kl_path_acc = kl_path_acc + active_mask * aux["kl_path"]
      z0_acc = z0_acc + active_mask * aux["z0_mean"]
      z1_acc = z1_acc + active_mask * aux["z1_mean"]
      z1_std_acc = z1_std_acc + active_mask * aux["z1_std"]

      new_carry = (
          next_state,
          kl_q0_acc,
          kl_path_acc,
          z0_acc,
          z1_acc,
          z1_std_acc,
      )
      return new_carry, u_next

    init_carry = (init_state, zeros_b, zeros_b, zeros_b, zeros_b, zeros_b)
    scan_body = (
        jax.checkpoint(body_fn) if (train and self.remat_rollout) else body_fn
    )
    final_carry, preds_time_major = lax.scan(
        scan_body, init_carry, jnp.arange(num_steps, dtype=jnp.int32)
    )
    _, kl_q0_acc, kl_path_acc, z0_acc, z1_acc, z1_std_acc = final_carry

    # Move time axis from 0 to 1 -> (batch, num_steps, num_nodes, ndim).
    preds = jnp.moveaxis(preds_time_major, 0, 1)
    active_steps = float(num_steps - (num_pushforward_steps if train else 0))
    aux_summary = {
        "kl_q0": jnp.mean(kl_q0_acc),
        "kl_path": jnp.mean(kl_path_acc),
        "z0_mean": jnp.mean(z0_acc) / active_steps,
        "z1_mean": jnp.mean(z1_acc) / active_steps,
        "z1_std": jnp.mean(z1_std_acc) / active_steps,
    }
    return preds, targets, aux_summary

  def loss_fn(
      self,
      params: PyTree,
      batch: Any,
      rng: Array,
      mutables: PyTree,
      **kwargs: Any,
  ) -> template_models.LossAndAux:
    """Computes unrolled MSE + annealed KL training loss and float32 metrics."""
    step: Array | int = kwargs.get("step", 0)
    variables = dict(params=params, **mutables)
    preds, targets, aux = self._rollout(
        variables,
        batch,
        rng,
        num_steps=self.num_train_steps,
        num_pushforward_steps=self.num_pushforward_steps,
        train=True,
    )

    # Mask pushforward prefix out of data loss as well as KL.
    weights = self.solver.quadrature_weights
    data_loss_per_step = jnp.mean(
        niles_metrics.weighted_l2_loss(
            preds,
            targets,
            weights=weights,
            normalize_by_dofs=self.normalize_loss_by_dofs,
        ),
        axis=0,
    )
    mse_per_step = niles_metrics.rollout_mse_per_step(
        preds, targets, weights=weights
    )
    step_mask = (
        jnp.arange(self.num_train_steps) >= self.num_pushforward_steps
    ).astype(data_loss_per_step.dtype)
    active_steps = jnp.maximum(jnp.sum(step_mask), 1.0)
    mse_mean = jnp.sum(mse_per_step * step_mask) / active_steps
    rmse_mean = jnp.sqrt(jnp.maximum(mse_mean, 0.0))
    data_loss_sum = jnp.sum(data_loss_per_step * step_mask)

    kl_penalty = jnp.asarray(
        self.kl_penalty_fn(step), dtype=data_loss_sum.dtype
    )
    kl_q0 = aux["kl_q0"].astype(data_loss_sum.dtype)
    kl_path = aux["kl_path"].astype(data_loss_sum.dtype)
    kl_total = kl_q0 + kl_path
    loss = data_loss_sum + kl_penalty * kl_total

    metric_vars = {
        "loss": loss.astype(jnp.float32),
        "data_loss": data_loss_sum.astype(jnp.float32),
        "mse": mse_mean.astype(jnp.float32),
        "rmse": rmse_mean.astype(jnp.float32),
        "kl_q0": kl_q0.astype(jnp.float32),
        "kl_path": kl_path.astype(jnp.float32),
        "kl": (kl_penalty * kl_total).astype(jnp.float32),
        "kl_penalty": kl_penalty.astype(jnp.float32),
        "z0_mean": aux["z0_mean"].astype(jnp.float32),
        "z1_mean": aux["z1_mean"].astype(jnp.float32),
        "z1_std": aux["z1_std"].astype(jnp.float32),
    }
    return loss, (metric_vars, mutables)

  def eval_fn(
      self,
      variables: PyTree,
      batch: Any,
      rng: Array,
      **kwargs: Any,
  ) -> template_models.ArrayDict:
    """Computes rollout MSE, radial TKE spectral error, and plot data."""
    step: Array | int = kwargs.get("step", 0)
    preds, targets, aux = self._rollout(
        variables,
        batch,
        rng,
        num_steps=self.num_eval_steps,
        num_pushforward_steps=0,
        train=False,
    )

    weights = self.solver.quadrature_weights
    data_loss_per_step = jnp.mean(
        niles_metrics.weighted_l2_loss(
            preds,
            targets,
            weights=weights,
            normalize_by_dofs=self.normalize_loss_by_dofs,
        ),
        axis=0,
    )
    mse_per_step = niles_metrics.rollout_mse_per_step(
        preds, targets, weights=weights
    )
    mse_mean = jnp.mean(mse_per_step)
    rmse_mean = jnp.sqrt(jnp.maximum(mse_mean, 0.0))
    data_loss_sum = jnp.sum(data_loss_per_step)

    kl_penalty = jnp.asarray(
        self.kl_penalty_fn(step), dtype=data_loss_sum.dtype
    )
    kl_q0 = aux["kl_q0"].astype(data_loss_sum.dtype)
    kl_path = aux["kl_path"].astype(data_loss_sum.dtype)
    kl_total = kl_q0 + kl_path
    loss = data_loss_sum + kl_penalty * kl_total

    out: dict[str, Array] = {
        "loss": loss.astype(jnp.float32),
        "data_loss": data_loss_sum.astype(jnp.float32),
        "mse": mse_mean.astype(jnp.float32),
        "rmse": rmse_mean.astype(jnp.float32),
        "kl_q0": kl_q0.astype(jnp.float32),
        "kl_path": kl_path.astype(jnp.float32),
        "kl": (kl_penalty * kl_total).astype(jnp.float32),
        "z0_mean": aux["z0_mean"].astype(jnp.float32),
        "z1_mean": aux["z1_mean"].astype(jnp.float32),
        "z1_std": aux["z1_std"].astype(jnp.float32),
    }
    out.update(
        niles_metrics.horizon_mse_metrics(mse_per_step, self.eval_horizons)
    )

    if self.solver.supports_uniform_grid:
      # Evaluate isotropic TKE spectrum averaged over rollout's second half.
      half = self.num_eval_steps // 2
      pred_tail = preds[:, half:]
      target_tail = targets[:, half:]
      to_grid = jax.vmap(jax.vmap(self.solver.velocity_to_uniform_grid))
      pred_grid = to_grid(pred_tail)
      target_grid = to_grid(target_tail)

      wavenumbers, pred_spec_all = niles_metrics.radial_tke_spectrum(pred_grid)
      _, target_spec_all = niles_metrics.radial_tke_spectrum(target_grid)
      # Average over tail timesteps -> (batch, k_max).
      pred_spec_time_avg = jnp.mean(pred_spec_all, axis=1)
      target_spec_time_avg = jnp.mean(target_spec_all, axis=1)
      tke_err = jnp.mean(
          niles_metrics.log_spectral_error(
              pred_spec_time_avg, target_spec_time_avg
          )
      )
      out["tke_log_spectral_err"] = tke_err.astype(jnp.float32)

      if self.collect_plot_data:
        # Prefix with leading axis of size 1 for `clu.metrics.CollectingMetric`
        # compatibility across single-device and multi-device pmap batches.
        pred_vort = self.solver.vorticity_to_uniform_grid(preds[0, -1])
        target_vort = self.solver.vorticity_to_uniform_grid(targets[0, -1])
        out["pred_vorticity_grid"] = pred_vort[None].astype(jnp.float32)
        out["target_vorticity_grid"] = target_vort[None].astype(jnp.float32)
        out["pred_spectrum"] = jnp.mean(
            pred_spec_time_avg, axis=0, keepdims=True
        ).astype(jnp.float32)
        out["target_spectrum"] = jnp.mean(
            target_spec_time_avg, axis=0, keepdims=True
        ).astype(jnp.float32)
        out["wavenumbers"] = wavenumbers[None].astype(jnp.float32)
        out["mse_curve"] = mse_per_step[None].astype(jnp.float32)
    else:
      out["tke_log_spectral_err"] = jnp.asarray(0.0, dtype=jnp.float32)
      if self.collect_plot_data:
        out["mse_curve"] = mse_per_step[None].astype(jnp.float32)

    return out

  @staticmethod
  def inference_fn(
      variables: PyTree,
      *args: Any,
      **kwargs: Any,
  ) -> Callable[..., Any]:
    """Returns a pure rollout inference function bound to `variables`."""
    if args:
      if len(args) > 2:
        raise TypeError(
            "Expected at most 2 positional arguments (closure, solver), got"
            f" {len(args)}."
        )
      kwargs = dict(kwargs)
      if "closure" in kwargs:
        raise TypeError("Got multiple values for argument 'closure'.")
      kwargs["closure"] = args[0]
      if len(args) == 2:
        if "solver" in kwargs:
          raise TypeError("Got multiple values for argument 'solver'.")
        kwargs["solver"] = args[1]
    closure: networks.NiLESClosure = kwargs["closure"]
    solver: solvers.CoarseSolver = kwargs["solver"]

    def _rollout_fn(
        u_history: Array,
        p_history: Array,
        rng: Array,
        num_steps: int,
    ) -> Array:
      if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
      init_state = solver.init_state(u_history, p_history)

      def body_fn(state, step_idx):
        z_key = jax.random.fold_in(rng, step_idx)
        closure_in = solver.extract_closure_input(state)[None]
        forcing, _ = closure.apply(variables, closure_in, z_key, train=False)
        next_state, u_next = solver.step(state, forcing[0])
        return next_state, u_next

      _, preds = lax.scan(
          body_fn, init_state, jnp.arange(num_steps, dtype=jnp.int32)
      )
      return preds

    return _rollout_fn
