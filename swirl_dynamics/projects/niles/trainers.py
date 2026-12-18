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

"""Single-device and distributed NiLES trainers for swirl_dynamics.templates."""

from collections.abc import Callable
from typing import Any, TypeAlias

from clu import metrics as clu_metrics
import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from swirl_dynamics.projects.niles import models
from swirl_dynamics.templates import train_states
from swirl_dynamics.templates import trainers

Array: TypeAlias = jax.Array
BatchType: TypeAlias = trainers.BatchType
Metrics: TypeAlias = clu_metrics.Collection
BasicTrainState: TypeAlias = train_states.BasicTrainState


@flax.struct.dataclass
class _Std(clu_metrics.Std):
  """`clu.metrics.Std` avoiding `jnp.clip(..., a_min=...)` on PyPI `clu`."""

  def compute(self) -> Array:
    mean = self.total / self.count
    variance = jnp.clip(self.sum_of_squares / self.count - mean**2, min=0.0)
    return jnp.sqrt(variance)


def create_kl_penalty_schedule(
    *,
    kl_penalty: float,
    kl_zero_steps: int = 0,
    kl_transition_steps: int = 0,
) -> optax.Schedule:
  """Creates a delayed linear KL annealing schedule.

  Keeps KL weight at `0.0` for `kl_zero_steps`, then ramps linearly to
  `kl_penalty` over `kl_transition_steps`. Handles zero durations cleanly.

  Args:
    kl_penalty: Target maximum KL regularization weight.
    kl_zero_steps: Number of initial steps with KL penalty fixed at zero.
    kl_transition_steps: Linear ramp duration from `0.0` to `kl_penalty`.

  Returns:
    An `optax.Schedule` returning the step-dependent KL penalty scalar.
  """
  if kl_penalty < 0.0:
    raise ValueError(f"kl_penalty must be non-negative, got {kl_penalty}.")
  if kl_zero_steps < 0:
    raise ValueError(
        f"kl_zero_steps must be non-negative, got {kl_zero_steps}."
    )
  if kl_transition_steps < 0:
    raise ValueError(
        f"kl_transition_steps must be non-negative, got {kl_transition_steps}."
    )
  if kl_penalty == 0.0:
    return optax.constant_schedule(0.0)
  if kl_transition_steps == 0:
    ramp = optax.constant_schedule(kl_penalty)
  else:
    ramp = optax.linear_schedule(
        init_value=0.0,
        end_value=kl_penalty,
        transition_steps=kl_transition_steps,
    )
  if kl_zero_steps == 0:
    return ramp
  return optax.join_schedules(
      schedules=[optax.constant_schedule(0.0), ramp],
      boundaries=[kl_zero_steps],
  )


def create_optimizer(
    *,
    learning_rate: float,
    total_steps: int,
    warmup_steps: int = 0,
    weight_decay: float = 0.05,
    grad_clip_norm: float | None = 0.01,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-6,
) -> tuple[optax.GradientTransformation, optax.Schedule]:
  """Creates cosine-decay AdamW optimizer with warmup and grad clipping.

  Args:
    learning_rate: Peak (or initial, when `warmup_steps == 0`) learning rate.
    total_steps: Total optimization steps for cosine decay.
    warmup_steps: Number of linear warmup steps from `0.0` to `learning_rate`.
    weight_decay: Decoupled L2 weight decay coefficient for AdamW.
    grad_clip_norm: Optional global L2 gradient-norm clip threshold. If `None`
      or `0.0`, gradient clipping is disabled.
    b1: AdamW exponential decay rate for the first moment estimate.
    b2: AdamW exponential decay rate for the second moment estimate.
    eps: AdamW numerical stability constant.

  Returns:
    Tuple `(optimizer, lr_schedule)` containing the `optax` gradient
    transformation and the learning-rate schedule.

  Raises:
    ValueError: If `learning_rate`, `warmup_steps`, `weight_decay`, or
      `grad_clip_norm` is negative, or if `total_steps <= 0`.
  """
  if learning_rate < 0.0:
    raise ValueError(
        f"learning_rate must be non-negative, got {learning_rate}."
    )
  if total_steps <= 0:
    raise ValueError(f"total_steps must be positive, got {total_steps}.")
  if warmup_steps < 0:
    raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
  if weight_decay < 0.0:
    raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")

  if warmup_steps > 0:
    effective_decay_steps = max(total_steps, warmup_steps + 1)
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=effective_decay_steps,
        end_value=0.0,
    )
  else:
    lr_schedule = optax.cosine_decay_schedule(
        init_value=learning_rate,
        decay_steps=total_steps,
    )

  if grad_clip_norm is not None and grad_clip_norm < 0.0:
    raise ValueError(f"grad_clip_norm must be >= 0, got {grad_clip_norm}.")
  transforms: list[optax.GradientTransformation] = []
  if grad_clip_norm is not None and grad_clip_norm > 0.0:
    transforms.append(optax.clip_by_global_norm(grad_clip_norm))
  transforms.append(
      optax.adamw(
          learning_rate=lr_schedule,
          b1=b1,
          b2=b2,
          eps=eps,
          weight_decay=weight_decay,
      )
  )
  return optax.chain(*transforms), lr_schedule


def _make_eval_metrics_cls(model: models.NiLESModel) -> type[Metrics]:
  """Dynamically builds the `clu.metrics.Collection` class for `NiLESModel`."""
  metric_fields: dict[str, type[clu_metrics.Metric]] = {
      "eval_loss": clu_metrics.Average.from_output("loss"),
      "eval_data_loss": clu_metrics.Average.from_output("data_loss"),
      "eval_mse": clu_metrics.Average.from_output("mse"),
      "eval_rmse": clu_metrics.Average.from_output("rmse"),
      "eval_kl": clu_metrics.Average.from_output("kl"),
      "eval_kl_q0": clu_metrics.Average.from_output("kl_q0"),
      "eval_kl_path": clu_metrics.Average.from_output("kl_path"),
      "eval_z0_mean": clu_metrics.Average.from_output("z0_mean"),
      "eval_z1_mean": clu_metrics.Average.from_output("z1_mean"),
      "eval_z1_std": clu_metrics.Average.from_output("z1_std"),
  }
  if model.solver.supports_uniform_grid:
    metric_fields["eval_tke_log_spectral_err"] = (
        clu_metrics.Average.from_output("tke_log_spectral_err")
    )
  for h in model.eval_horizons:
    metric_fields[f"eval_mse_step_{h}"] = clu_metrics.Average.from_output(
        f"mse_step_{h}"
    )

  if model.collect_plot_data:
    if model.solver.supports_uniform_grid:
      plot_keys = (
          "pred_vorticity_grid",
          "target_vorticity_grid",
          "pred_spectrum",
          "target_spectrum",
          "wavenumbers",
          "mse_curve",
      )
    else:
      plot_keys = ("mse_curve",)
    metric_fields["eval_plot_data"] = clu_metrics.CollectingMetric.from_outputs(
        plot_keys
    )

  return clu_metrics.Collection.create(**metric_fields)


NiLESTrainMetrics: type[Metrics] = clu_metrics.Collection.create(
    train_loss=clu_metrics.Average.from_output("loss"),
    train_loss_std=_Std.from_output("loss"),
    train_data_loss=clu_metrics.Average.from_output("data_loss"),
    train_mse=clu_metrics.Average.from_output("mse"),
    train_rmse=clu_metrics.Average.from_output("rmse"),
    train_kl=clu_metrics.Average.from_output("kl"),
    train_kl_q0=clu_metrics.Average.from_output("kl_q0"),
    train_kl_path=clu_metrics.Average.from_output("kl_path"),
    train_kl_penalty=clu_metrics.Average.from_output("kl_penalty"),
    train_z0_mean=clu_metrics.Average.from_output("z0_mean"),
    train_z1_mean=clu_metrics.Average.from_output("z1_mean"),
    train_z1_std=clu_metrics.Average.from_output("z1_std"),
)


class NiLESTrainer(trainers.BasicTrainer[models.NiLESModel, BasicTrainState]):
  """Single-device trainer for `NiLESModel` forwarding `train_state.step`."""

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    """Initializes the instance and binds horizon-specific `EvalMetrics`.

    Args:
      *args: Positional arguments forwarded to `BasicTrainer.__init__`.
      **kwargs: Keyword arguments forwarded to `BasicTrainer.__init__`.
    """
    super().__init__(*args, **kwargs)
    # Dynamically bind EvalMetrics matching `model.eval_horizons` via setattr
    # because `Collection.create` builds a runtime class that cannot be
    # declared as a static nested subclass without type-checker overrides.
    setattr(self, "EvalMetrics", _make_eval_metrics_cls(self.model))

  @property
  def train_step(
      self,
  ) -> Callable[
      [BasicTrainState, BatchType, Array],
      tuple[BasicTrainState, Metrics],
  ]:
    def _train_step(
        train_state: BasicTrainState, batch: BatchType, rng: Array
    ) -> tuple[BasicTrainState, Metrics]:
      grad_fn = jax.grad(self.model.loss_fn, argnums=0, has_aux=True)
      grads, (metrics, mutables) = grad_fn(
          train_state.params,
          batch,
          rng,
          train_state.flax_mutables,
          step=train_state.step,
      )
      new_state = self.update_train_state(train_state, grads, mutables)
      metrics_update = self.TrainMetrics.single_from_model_output(**metrics)
      return new_state, metrics_update

    return _train_step

  @property
  def eval_step(
      self,
  ) -> Callable[[BasicTrainState, BatchType, Array], Metrics]:
    """Returns a single-step eval function tracking the current annealed KL.

    Forwards `step=train_state.step` so `eval_loss` and `eval_kl` mirror the
    instantaneous training objective. For cross-step comparisons or
    best-checkpoint selection, use `eval_data_loss` and the unweighted
    `eval_kl_q0` / `eval_kl_path` metrics instead.
    """
    def _eval_step(
        train_state: BasicTrainState, batch: BatchType, rng: Array
    ) -> Metrics:
      eval_metrics = self.model.eval_fn(
          variables=train_state.model_variables,
          batch=batch,
          rng=rng,
          step=train_state.step,
      )
      return self.EvalMetrics.single_from_model_output(**eval_metrics)

    return _eval_step

  @staticmethod
  def build_inference_fn(
      state: BasicTrainState, **kwargs: Any
  ) -> Callable[..., Array]:
    """Builds a pure rollout inference function from an unreplicated state."""
    return models.NiLESModel.inference_fn(state.model_variables, **kwargs)


class NiLESDistributedTrainer(
    trainers.BasicDistributedTrainer[models.NiLESModel, BasicTrainState]
):
  """Multi-device `pmap` data-parallel trainer for `NiLESModel`."""

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    """Initializes the instance and binds horizon-specific `EvalMetrics`.

    Args:
      *args: Positional arguments forwarded to
        `BasicDistributedTrainer.__init__`.
      **kwargs: Keyword arguments forwarded to
        `BasicDistributedTrainer.__init__`.
    """
    super().__init__(*args, **kwargs)
    # Dynamically bind EvalMetrics matching `model.eval_horizons` via setattr
    # because `Collection.create` builds a runtime class.
    setattr(self, "EvalMetrics", _make_eval_metrics_cls(self.model))

  @property
  def train_step(
      self,
  ) -> Callable[
      [BasicTrainState, BatchType, Array],
      tuple[BasicTrainState, Metrics],
  ]:
    def _train_step(
        train_state: BasicTrainState, batch: BatchType, rng: Array
    ) -> tuple[BasicTrainState, Metrics]:
      grad_fn = jax.grad(self.model.loss_fn, argnums=0, has_aux=True)
      grads, (metrics, mutables) = grad_fn(
          train_state.params,
          batch,
          rng,
          train_state.flax_mutables,
          step=train_state.step,
      )
      grads = jax.lax.pmean(grads, axis_name=trainers.PMAP_AXIS_NAME)
      new_state = self.update_train_state(train_state, grads, mutables)
      metrics_update = self.TrainMetrics.gather_from_model_output(
          axis_name=trainers.PMAP_AXIS_NAME, **metrics
      )
      return new_state, metrics_update

    return _train_step

  @property
  def eval_step(
      self,
  ) -> Callable[[BasicTrainState, BatchType, Array], Metrics]:
    """Returns a single-step eval function tracking the current annealed KL.

    Forwards `step=train_state.step` so `eval_loss` and `eval_kl` mirror the
    instantaneous training objective. For cross-step comparisons or
    best-checkpoint selection, use `eval_data_loss` and the unweighted
    `eval_kl_q0` / `eval_kl_path` metrics instead.
    """
    def _eval_step(
        train_state: BasicTrainState, batch: BatchType, rng: Array
    ) -> Metrics:
      eval_metrics = self.model.eval_fn(
          variables=train_state.model_variables,
          batch=batch,
          rng=rng,
          step=train_state.step,
      )
      return self.EvalMetrics.gather_from_model_output(
          axis_name=trainers.PMAP_AXIS_NAME, **eval_metrics
      )

    return _eval_step

  @staticmethod
  def build_inference_fn(
      state: BasicTrainState, **kwargs: Any
  ) -> Callable[..., Array]:
    """Builds a pure rollout inference function from a train state."""
    unrep = (
        flax.jax_utils.unreplicate(state) if np.ndim(state.step) > 0 else state
    )
    return models.NiLESModel.inference_fn(unrep.model_variables, **kwargs)


# Bind `Collection.create` result on the trainer classes via setattr to avoid
# nested-class override conflicts with `BasicTrainer.TrainMetrics`.
setattr(NiLESTrainer, "TrainMetrics", NiLESTrainMetrics)
setattr(NiLESDistributedTrainer, "TrainMetrics", NiLESTrainMetrics)
