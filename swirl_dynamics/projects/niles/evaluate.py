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

"""Benchmark evaluator (`templates.evaluate`) and SEM 5-property showcase."""

from collections.abc import Mapping
import dataclasses
import time
from typing import Any

from clu import metrics as clu_metrics
import jax
from jax import lax
import jax.numpy as jnp
from matplotlib import figure
import matplotlib.pyplot as plt
import numpy as np
from swirl_dynamics.projects.niles import configs
from swirl_dynamics.projects.niles import data_pipelines
from swirl_dynamics.projects.niles import experiment
from swirl_dynamics.projects.niles import metrics as niles_metrics
from swirl_dynamics.projects.niles import models
from swirl_dynamics.projects.niles import networks
from swirl_dynamics.projects.niles import solvers
from swirl_dynamics.projects.niles import trainers
from swirl_dynamics.templates import evaluate as template_eval

Array = jax.Array
BatchType = template_eval.BatchType
InferenceModel = template_eval.InferenceModel
_SHOWCASE_TIME_ORDER = 3


def _compute_tail_spectra(
    solver: solvers.CoarseSolver,
    preds: Array,
    targets: Array,
    *,
    num_eval_steps: int,
    dealias_fraction: float,
) -> tuple[Array, Array, Array]:
  """Computes ensemble/time-averaged tail radial TKE spectra.

  Args:
    solver: Structured periodic coarse solver with `velocity_to_uniform_grid`.
    preds: Ensemble predictions of shape `(B, M, T, N, d)`.
    targets: Reference trajectories of shape `(B, T, N, d)`.
    num_eval_steps: Total rollout length `T`.
    dealias_fraction: Fraction of Nyquist wavenumber retained.

  Returns:
    Tuple `(wavenumbers, pred_spec_avg, target_spec_avg)` with shapes
    `(k_max,)`, `(B, k_max)`, and `(B, k_max)`.
  """
  half = num_eval_steps // 2
  to_grid_2d = jax.vmap(jax.vmap(solver.velocity_to_uniform_grid))
  to_grid_3d = jax.vmap(to_grid_2d)
  # Evaluate radial TKE spectrum per ensemble member and average over
  # (member, time) to avoid phase-cancellation bias of the ensemble mean.
  pred_grid = to_grid_3d(preds[:, :, half:])
  target_grid = to_grid_2d(targets[:, half:])
  wavenumbers, pred_spec = niles_metrics.radial_tke_spectrum(
      pred_grid, dealias_fraction=dealias_fraction
  )
  _, target_spec = niles_metrics.radial_tke_spectrum(
      target_grid, dealias_fraction=dealias_fraction
  )
  return wavenumbers, jnp.mean(pred_spec, axis=(1, 2)), jnp.mean(
      target_spec, axis=1
  )


@dataclasses.dataclass(frozen=True)
class NiLESRolloutBenchmark:
  """Long-horizon rollout benchmark for `templates.evaluate.Benchmark`.

  Evaluates deterministic or stochastic ensemble rollouts on quadrature-weighted
  RMSE/MSE curves, ensemble CRPS & spread, and 2/3-dealiased radial TKE spectra
  (averaged across ensemble members and tail timesteps).

  Attributes:
    solver: Coarse PDE solver implementing `CoarseSolver`.
    num_eval_steps: Number of rollout steps to evaluate per example.
    num_ensemble_members: Number of independent stochastic rollout trajectories
      drawn per initial condition. When evaluating a stochastic `NiLESClosure`
      with `num_ensemble_members > 1`, pass `closure.clone(num_samples=1)` so
      internal sample averaging does not attenuate rollout ensemble spread or
      multiply compute by `M * K`.
    dealias_fraction: Fraction of Nyquist wavenumber retained for radial TKE
      spectral evaluation (default `2 / 3`).
    collect_predictions: Whether to include `pred_mean` `(B, T, N, d)` in the
      collected batch outputs (default `False` to avoid large host/device
      buffers when predictions are not dumped).
  """

  solver: solvers.CoarseSolver
  num_eval_steps: int
  num_ensemble_members: int = 1
  dealias_fraction: float = 2.0 / 3.0
  collect_predictions: bool = False

  def __post_init__(self) -> None:
    if self.num_eval_steps <= 0:
      raise ValueError(
          f"num_eval_steps must be positive, got {self.num_eval_steps}."
      )
    if self.num_ensemble_members <= 0:
      raise ValueError(
          "num_ensemble_members must be positive, got"
          f" {self.num_ensemble_members}."
      )
    if not (0.0 < self.dealias_fraction <= 1.0):
      raise ValueError(
          f"dealias_fraction must be in (0, 1], got {self.dealias_fraction}."
      )

  def run_batch_inference(
      self,
      inference_fn: InferenceModel,
      batch: BatchType,
      rng: Array,
  ) -> Array:
    """Runs ensemble rollout inference with `(B, M, T, N, d)` predictions."""
    k = self.solver.time_order
    u_hist = jnp.asarray(batch["u"][:, :k])
    p_hist = jnp.asarray(batch["p"][:, :k])
    batch_size = u_hist.shape[0]
    keys = jax.random.split(
        rng, batch_size * self.num_ensemble_members
    ).reshape((batch_size, self.num_ensemble_members) + rng.shape)
    member_keys = jnp.moveaxis(keys, 1, 0)  # (M, B, *rng.shape)

    def _run_member(u_h: Array, p_h: Array, key: Array) -> Array:
      return inference_fn(u_h, p_h, key, self.num_eval_steps)

    def _run_batch_for_member(b_keys: Array) -> Array:
      return jax.vmap(_run_member)(u_hist, p_hist, b_keys)

    # Iterate sequentially over ensemble members to bound peak device memory.
    preds_mb = lax.map(_run_batch_for_member, member_keys)
    return jnp.moveaxis(preds_mb, 0, 1)

  def compute_batch_metrics(
      self,
      pred: Array,
      batch: BatchType,
  ) -> tuple[dict[str, Array], dict[str, Array]]:
    """Computes `(collect, aggregate)` rollout, ensemble, & spectral metrics."""
    k = self.solver.time_order
    min_frames = k + self.num_eval_steps
    if batch["u"].shape[1] < min_frames:
      raise ValueError(
          f"batch['u'] must have at least {min_frames} frames "
          f"(time_order={k} + num_eval_steps={self.num_eval_steps}), "
          f"got {batch['u'].shape[1]}."
      )
    targets = jnp.asarray(batch["u"][:, k : k + self.num_eval_steps])
    mean_pred = jnp.mean(pred, axis=1)
    weights = self.solver.quadrature_weights

    mse_per_ex = niles_metrics.weighted_l2_loss(
        mean_pred, targets, weights=weights, normalize_by_dofs=True
    )
    rmse_per_ex = niles_metrics.domain_rmse(mean_pred, targets, weights=weights)
    crps_per_ex = niles_metrics.ensemble_crps(
        pred, targets, weights=weights, ensemble_axis=1
    )
    spread_per_ex = niles_metrics.ensemble_spread(
        pred, weights=weights, ensemble_axis=1
    )

    collect = {
        "rmse_curve": rmse_per_ex.astype(jnp.float32),
    }
    if self.collect_predictions:
      collect["pred_mean"] = mean_pred.astype(jnp.float32)
    aggregate = {
        "mse_curve": mse_per_ex.astype(jnp.float32),
        "rmse_curve": rmse_per_ex.astype(jnp.float32),
        "crps_curve": crps_per_ex.astype(jnp.float32),
        "spread_curve": spread_per_ex.astype(jnp.float32),
    }
    if self.solver.supports_uniform_grid:
      _, pred_spec_avg, target_spec_avg = _compute_tail_spectra(
          self.solver,
          pred,
          targets,
          num_eval_steps=self.num_eval_steps,
          dealias_fraction=self.dealias_fraction,
      )
      tke_err = niles_metrics.log_spectral_error(pred_spec_avg, target_spec_avg)
      aggregate["tke_log_spectral_err"] = tke_err.astype(jnp.float32)
    return collect, aggregate


def _make_aggregating_metrics_cls(
    *, include_spectral: bool
) -> type[clu_metrics.Collection]:
  """Builds the `clu.metrics.Collection` class for `NiLESEvaluator`."""
  fields: dict[str, type[clu_metrics.Metric]] = {
      "mse_curve": template_eval.TensorAverage(axis=0).from_output("mse_curve"),
      "rmse_curve": template_eval.TensorAverage(axis=0, rms=True).from_output(
          "rmse_curve"
      ),
      "crps_curve": template_eval.TensorAverage(axis=0).from_output(
          "crps_curve"
      ),
      "spread_curve": template_eval.TensorAverage(axis=0, rms=True).from_output(
          "spread_curve"
      ),
  }
  if include_spectral:
    fields["tke_log_spectral_err"] = clu_metrics.Average.from_output(
        "tke_log_spectral_err"
    )
  return clu_metrics.Collection.create(**fields)


_NiLESAggregatingMetrics = _make_aggregating_metrics_cls(include_spectral=True)


class NiLESEvaluator(template_eval.Evaluator):
  """Evaluator aggregating NiLES rollout RMSE, CRPS, spread, and TKE error.

  `rmse_curve` and `spread_curve` use pooled RMS aggregation
  (`TensorAverage(axis=0, rms=True)`) across examples, and `mean_rmse` /
  `mean_spread` take `sqrt(mean(curve**2))` over time so RMSE matches
  `sqrt(mse_curve)` and preserves standard spread-skill semantics.
  `tke_log_spectral_err` is omitted when `supports_uniform_grid` is `False`.
  """

  def __init__(
      self,
      models: Mapping[str, InferenceModel],  # pylint: disable=redefined-outer-name
      benchmark: Any,
      rng: Array,
  ) -> None:
    solver = getattr(benchmark, "solver", None)
    include_spectral = (
        True if solver is None else bool(solver.supports_uniform_grid)
    )
    setattr(
        self,
        "AggregatingMetrics",
        _make_aggregating_metrics_cls(include_spectral=include_spectral),
    )
    super().__init__(models=models, benchmark=benchmark, rng=rng)

  @property
  def scalar_metrics_to_log(self) -> dict[str, Array]:
    computed = self.state.compute_aggregated_metrics()
    scalars: dict[str, Array] = {}
    for model_key, metric_dict in computed.items():
      scalars[f"{model_key}/mean_rmse"] = jnp.sqrt(
          jnp.mean(jnp.square(metric_dict["rmse_curve"]))
      )
      scalars[f"{model_key}/mean_crps"] = jnp.mean(metric_dict["crps_curve"])
      scalars[f"{model_key}/mean_spread"] = jnp.sqrt(
          jnp.mean(jnp.square(metric_dict["spread_curve"]))
      )
      if "tke_log_spectral_err" in metric_dict:
        scalars[f"{model_key}/tke_log_spectral_err"] = metric_dict[
            "tke_log_spectral_err"
        ]
    return scalars


# Bind `Collection.create` result on `NiLESEvaluator` via setattr to avoid
# nested-class override conflicts with `Evaluator.AggregatingMetrics`.
setattr(NiLESEvaluator, "AggregatingMetrics", _NiLESAggregatingMetrics)


@dataclasses.dataclass(frozen=True)
class ShowcaseConfig:
  """Configuration for the self-contained SEM-native 5-property showcase.

  Attributes:
    fine_element_grid_size: Elements per axis for the fine DNS mesh.
    fine_order: SEM polynomial order for the fine DNS mesh.
    coarse_element_grid_size: Elements per axis for the coarse LES mesh.
    coarse_order: SEM polynomial order for the coarse LES mesh.
    reynolds_number: Kolmogorov flow Reynolds number.
    dns_dt: Fine DNS integration time step.
    subsample: DNS-to-LES temporal subsampling factor (`les_dt = dns_dt *
      subsample`).
    drag_coeff: Linear Ekman drag coefficient.
    forcing_wavenumber: Kolmogorov sinusoidal forcing wavenumber.
    iles_alpha: Modal filter stabilization strength for the ILES baseline.
    warmup_dns_steps: Initial DNS spin-up steps before recording trajectories.
    train_les_steps: Number of coarse LES steps in the training trajectory.
    test_les_steps: Number of coarse LES steps in the held-out test trajectory.
    test_gap_les_steps: Gap in coarse LES steps discarded between `train_traj`
      and `test_traj` so `test_traj["u"][0]` does not repeat the final training
      frame (default `1`).
    num_rollout_steps: Unrolled autoregressive steps per training window.
    eval_horizon_steps: Maximum test rollout horizon evaluated per method.
    eval_ensemble_members: Number of independent stochastic rollout members
      evaluated for `NiLES (Latent SDE)` (default `2`).
    batch_size: Training batch size.
    train_steps: Optimization steps per learned closure variant.
    learning_rate: Peak AdamW learning rate.
    kl_penalty: Target KL regularization weight for the Latent SDE variant.
    width: MViT embedding dimension.
    depth: Number of MViT encoder and decoder blocks.
    pooling_layers: 0-based encoder layer indices that perform stride-4 pooling.
    num_samples: Latent SDE sample count during training/inference.
    num_sde_steps: Number of Reversible Heun steps in the Latent SDE bottleneck.
    num_sde_layers: Number of Transformer layers in the Latent SDE drift.
    diffusion_hidden_size: Hidden width of `CoordinateDiffusionMLP`.
    rmse_divergence_threshold: Domain RMSE threshold for `divergence_horizon`.
    seed: Base PRNG seed for initialization and evaluation.
    include_warped_demo: Whether to run the geometry-agnostic warped-mesh demo.
    cost_sample_counts: Sample counts `K` swept in `benchmark_cost_scaling`.
    cost_sde_steps: Step counts `N_tau` swept in `benchmark_cost_scaling`.
  """

  fine_element_grid_size: int = 8
  fine_order: int = 4
  coarse_element_grid_size: int = 4
  coarse_order: int = 2
  reynolds_number: float = 1000.0
  dns_dt: float = 1e-3
  subsample: int = 5
  drag_coeff: float = 0.05
  forcing_wavenumber: float = 2.0
  iles_alpha: float = 0.08
  warmup_dns_steps: int = 30
  train_les_steps: int = 36
  test_les_steps: int = 24
  test_gap_les_steps: int = 1
  num_rollout_steps: int = 4
  eval_horizon_steps: int = 12
  eval_ensemble_members: int = 2
  batch_size: int = 4
  train_steps: int = 40
  learning_rate: float = 3e-3
  kl_penalty: float = 1e-5
  width: int = 12
  depth: int = 2
  pooling_layers: tuple[int, ...] = (1,)
  num_samples: int = 2
  num_sde_steps: int = 4
  num_sde_layers: int = 1
  diffusion_hidden_size: int = 8
  rmse_divergence_threshold: float = 0.25
  seed: int = 0
  include_warped_demo: bool = True
  cost_sample_counts: tuple[int, ...] = (1, 2)
  cost_sde_steps: tuple[int, ...] = (2, 4)


def rollout_baseline(
    solver: solvers.SemCoarseSolver,
    u_history: Array,
    p_history: Array,
    num_steps: int,
) -> Array:
  """Unrolls a zero-closure baseline SEM solver (Unclosed LES or ILES)."""
  if num_steps <= 0:
    raise ValueError(f"num_steps must be positive, got {num_steps}.")
  init_state = solver.init_state(u_history, p_history)

  def _body(state: solvers.SemState, _: None) -> tuple[solvers.SemState, Array]:
    return solver.step(state, element_forcing=None)

  _, preds = lax.scan(_body, init_state, None, length=num_steps)
  return preds


def _build_showcase_closure(
    cfg: ShowcaseConfig,
    *,
    mode: networks.ClosureMode,
    num_samples: int,
    num_sde_steps: int,
) -> networks.NiLESClosure:
  """Constructs a `NiLESClosure` from `ShowcaseConfig`."""
  return networks.NiLESClosure(
      width=cfg.width,
      depth=cfg.depth,
      pooling_layers=cfg.pooling_layers,
      pooling_kernel=3,
      pooling_stride_q=4,
      initial_kv_pooling_stride=2,
      mode=mode,
      num_samples=num_samples,
      num_sde_steps=num_sde_steps,
      num_sde_layers=cfg.num_sde_layers,
      diffusion_hidden_size=cfg.diffusion_hidden_size,
  )


def _train_closure_variant(
    mode: networks.ClosureMode,
    cfg: ShowcaseConfig,
    solver: solvers.SemCoarseSolver,
    train_traj: dict[str, np.ndarray],
) -> tuple[
    trainers.NiLESTrainer, networks.NiLESClosure, dict[str, list[float]]
]:
  """Trains one closure variant (`sde`, `ode`, or `deterministic`) on SEM."""
  closure = _build_showcase_closure(
      cfg,
      mode=mode,
      num_samples=cfg.num_samples if mode == "sde" else 1,
      num_sde_steps=cfg.num_sde_steps,
  )
  kl_sched = trainers.create_kl_penalty_schedule(
      kl_penalty=cfg.kl_penalty if mode == "sde" else 0.0,
      kl_zero_steps=max(cfg.train_steps // 5, 1),
      kl_transition_steps=max(cfg.train_steps // 2, 1),
  )
  model = models.NiLESModel(
      closure=closure,
      solver=solver,
      num_train_steps=cfg.num_rollout_steps,
      num_eval_steps=1,
      num_pushforward_steps=0,
      kl_penalty_fn=kl_sched,
      eval_horizons=(1,),
      collect_plot_data=False,
      normalize_loss_by_dofs=False,
  )
  opt, _ = trainers.create_optimizer(
      learning_rate=cfg.learning_rate,
      total_steps=cfg.train_steps,
      warmup_steps=max(cfg.train_steps // 10, 1),
      weight_decay=0.01,
      grad_clip_norm=0.5,
  )
  trainer = trainers.NiLESTrainer(
      model=model,
      rng=jax.random.key(cfg.seed),
      optimizer=opt,
  )
  src = data_pipelines.InMemoryTrajectoryWindowSource(
      [train_traj],
      num_window_frames=solver.time_order + cfg.num_rollout_steps,
      window_stride=1,
  )
  loader = data_pipelines.create_niles_dataloader(
      src,
      batch_size=min(cfg.batch_size, len(src)),
      seed=cfg.seed,
      shuffle=True,
      num_epochs=None,
  )
  history: dict[str, list[float]] = {
      "loss": [],
      "rmse": [],
      "data_loss": [],
      "kl_path": [],
  }
  chunk = max(cfg.train_steps // 4, 1)
  rem = cfg.train_steps
  data_iter = iter(loader)
  while rem > 0:
    n = min(chunk, rem)
    out = trainer.train(data_iter, num_steps=n).compute()
    history["loss"].append(float(out["train_loss"]))
    history["rmse"].append(float(out["train_rmse"]))
    history["data_loss"].append(float(out["train_data_loss"]))
    history["kl_path"].append(float(out["train_kl_path"]))
    rem -= n
  return trainer, closure, history


def benchmark_cost_scaling(
    solver: solvers.SemCoarseSolver,
    u_history: Array,
    p_history: Array,
    cfg: ShowcaseConfig,
    *,
    sample_counts: tuple[int, ...] = (1, 2, 4),
    sde_steps: tuple[int, ...] = (2, 4, 8),
    rollout_steps: int = 4,
) -> list[dict[str, float]]:
  """Measures compiled steady-state SEM rollout latency across `(K, N_tau)`."""
  rows: list[dict[str, float]] = []
  rng = jax.random.key(cfg.seed)
  for k_val in sample_counts:
    for n_tau in sde_steps:
      closure = _build_showcase_closure(
          cfg, mode="sde", num_samples=k_val, num_sde_steps=n_tau
      )
      mdl = models.NiLESModel(
          closure=closure,
          solver=solver,
          num_train_steps=1,
          num_eval_steps=1,
          eval_horizons=(1,),
          collect_plot_data=False,
      )
      variables = mdl.initialize(rng)
      infer_fn = jax.jit(
          models.NiLESModel.inference_fn(
              variables, closure=closure, solver=solver
          ),
          static_argnums=(3,),
      )
      infer_fn(u_history, p_history, rng, rollout_steps).block_until_ready()
      t0 = time.perf_counter()
      infer_fn(u_history, p_history, rng, rollout_steps).block_until_ready()
      elapsed_ms = 1e3 * (time.perf_counter() - t0) / rollout_steps
      rows.append({
          "num_samples": float(k_val),
          "num_sde_steps": float(n_tau),
          "ms_per_les_step": elapsed_ms,
      })
  return rows


def run_warped_sem_demo(
    *,
    element_grid_size: int = 4,
    order: int = 3,
    num_steps: int = 4,
    warp_amplitude: float = 0.05,
) -> dict[str, Any]:
  """Demonstrates geometry-agnostic NiLES rollout on a warped quad SEM mesh."""
  warped_pm = solvers.create_warped_periodic_premesh(
      element_grid_size, warp_amplitude=warp_amplitude
  )
  sem_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=element_grid_size,
      order=order,
      reynolds_number=1000.0,
      dt=2e-3,
      drag_coeff=0.05,
      forcing_wavenumber=2.0,
      permute_elements=True,
      num_pooling_levels=1,
      premesh=warped_pm,
  )
  coords = sem_solver.sem.velocity.mesh.node_coords
  u0 = 0.25 * jax.vmap(solvers.kolmogorov_initial_velocity)(coords)
  p0 = jnp.zeros((sem_solver.num_pressure_nodes,), dtype=u0.dtype)
  u_hist = jnp.stack([u0] * sem_solver.time_order, axis=0)
  p_hist = jnp.stack([p0] * sem_solver.time_order, axis=0)
  closure = networks.NiLESClosure(
      width=8,
      depth=2,
      pooling_layers=(1,),
      pooling_kernel=3,
      pooling_stride_q=4,
      initial_kv_pooling_stride=2,
      mode="sde",
      num_samples=2,
      num_sde_steps=2,
      num_sde_layers=1,
      diffusion_hidden_size=4,
  )
  mdl = models.NiLESModel(
      closure=closure,
      solver=sem_solver,
      num_train_steps=1,
      num_eval_steps=1,
      eval_horizons=(1,),
      collect_plot_data=False,
  )
  variables = mdl.initialize(jax.random.key(0))
  infer_fn = jax.jit(
      models.NiLESModel.inference_fn(
          variables, closure=closure, solver=sem_solver
      ),
      static_argnums=(3,),
  )
  rollout = infer_fn(u_hist, p_hist, jax.random.key(1), num_steps)
  return {
      "coords": np.asarray(coords),
      "u_final": np.asarray(rollout[-1]),
      "vorticity": np.asarray(sem_solver.vorticity(rollout[-1])),
      "domain_area": float(jnp.sum(sem_solver.quadrature_weights)),
      "stable": niles_metrics.is_rollout_stable(rollout),
  }


def verify_paper_appendix_g_params() -> int:
  """Initializes the Paper Appendix G Re=20k closure and returns param count."""
  cfg = configs.get_config("kolmogorov_re20k")
  closure = experiment.build_closure(cfg)
  num_elements = cfg.solver.element_grid_size**2
  num_channels = (cfg.solver.order + 1) ** 2 * 2
  dummy = jnp.ones((1, num_elements, num_channels), dtype=jnp.float32)
  variables = jax.eval_shape(
      lambda k: closure.init(k, dummy, k, train=False), jax.random.key(0)
  )
  return int(sum(leaf.size for leaf in jax.tree.leaves(variables["params"])))


def run_sem_showcase(cfg: ShowcaseConfig) -> dict[str, Any]:
  """Runs a self-contained SEM-native 5-method NiLES showcase & audit."""
  if cfg.eval_horizon_steps <= 0:
    raise ValueError(
        f"eval_horizon_steps must be positive, got {cfg.eval_horizon_steps}."
    )
  if cfg.subsample <= 0:
    raise ValueError(f"subsample must be positive, got {cfg.subsample}.")
  if cfg.train_steps <= 0:
    raise ValueError(f"train_steps must be positive, got {cfg.train_steps}.")
  if cfg.num_rollout_steps <= 0:
    raise ValueError(
        f"num_rollout_steps must be positive, got {cfg.num_rollout_steps}."
    )
  if cfg.eval_ensemble_members <= 0:
    raise ValueError(
        "eval_ensemble_members must be positive, got"
        f" {cfg.eval_ensemble_members}."
    )
  if cfg.test_gap_les_steps < 0:
    raise ValueError(
        f"test_gap_les_steps must be non-negative, got"
        f" {cfg.test_gap_les_steps}."
    )
  if cfg.test_les_steps < _SHOWCASE_TIME_ORDER:
    raise ValueError(
        f"test_les_steps ({cfg.test_les_steps}) must be >="
        f" time_order ({_SHOWCASE_TIME_ORDER})."
    )
  if cfg.train_les_steps + 1 < _SHOWCASE_TIME_ORDER + cfg.num_rollout_steps:
    raise ValueError(
        f"train_les_steps + 1 ({cfg.train_les_steps + 1}) must be >="
        f" time_order + num_rollout_steps"
        f" ({_SHOWCASE_TIME_ORDER + cfg.num_rollout_steps})."
    )
  les_dt = cfg.dns_dt * cfg.subsample
  dns_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=cfg.fine_element_grid_size,
      order=cfg.fine_order,
      reynolds_number=cfg.reynolds_number,
      dt=cfg.dns_dt,
      time_order=_SHOWCASE_TIME_ORDER,
      drag_coeff=cfg.drag_coeff,
      forcing_wavenumber=cfg.forcing_wavenumber,
      alpha=0.05,
      cg_tol=1e-5,
      cg_atol=1e-6,
      permute_elements=False,
  )
  les_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=cfg.coarse_element_grid_size,
      order=cfg.coarse_order,
      reynolds_number=cfg.reynolds_number,
      dt=les_dt,
      time_order=_SHOWCASE_TIME_ORDER,
      drag_coeff=cfg.drag_coeff,
      forcing_wavenumber=cfg.forcing_wavenumber,
      alpha=0.0,
      cg_atol=1e-7,
      permute_elements=True,
      num_pooling_levels=len(cfg.pooling_layers),
  )
  iles_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=cfg.coarse_element_grid_size,
      order=cfg.coarse_order,
      reynolds_number=cfg.reynolds_number,
      dt=les_dt,
      time_order=_SHOWCASE_TIME_ORDER,
      drag_coeff=cfg.drag_coeff,
      forcing_wavenumber=cfg.forcing_wavenumber,
      alpha=cfg.iles_alpha,
      cg_atol=1e-7,
      permute_elements=True,
      num_pooling_levels=len(cfg.pooling_layers),
  )

  def _multiscale_ic(x: Array) -> Array:
    return (
        0.6 * solvers.kolmogorov_initial_velocity(x, wavenumber=1.0)
        + 0.4 * solvers.kolmogorov_initial_velocity(x, wavenumber=2.0)
        + 0.25 * solvers.kolmogorov_initial_velocity(x, wavenumber=3.0)
    )

  u0_dns = jax.vmap(_multiscale_ic)(dns_solver.sem.velocity.mesh.node_coords)
  p0_dns = jnp.zeros((dns_solver.num_pressure_nodes,), dtype=u0_dns.dtype)
  init_dns_state = dns_solver.init_state(
      jnp.stack([u0_dns] * dns_solver.time_order, axis=0),
      jnp.stack([p0_dns] * dns_solver.time_order, axis=0),
  )
  train_traj, state = experiment.generate_kolmogorov_trajectory(
      dns_solver,
      num_steps=cfg.train_les_steps * cfg.subsample,
      save_every=cfg.subsample,
      warmup_steps=cfg.warmup_dns_steps,
      init_state=init_dns_state,
      les_solver=les_solver,
  )
  test_traj, _ = experiment.generate_kolmogorov_trajectory(
      dns_solver,
      num_steps=cfg.test_les_steps * cfg.subsample,
      save_every=cfg.subsample,
      warmup_steps=cfg.test_gap_les_steps * cfg.subsample,
      init_state=state,
      les_solver=les_solver,
  )

  k = les_solver.time_order
  horizon = min(cfg.eval_horizon_steps, len(test_traj["u"]) - k)
  u_hist = jnp.asarray(test_traj["u"][:k])
  p_hist = jnp.asarray(test_traj["p"][:k])
  u_true = jnp.asarray(test_traj["u"][k : k + horizon])
  eval_batch = {
      "u": np.asarray(test_traj["u"][: k + horizon])[None],
      "p": np.asarray(test_traj["p"][: k + horizon])[None],
  }
  eval_rng = jax.random.key(cfg.seed + 100)

  def _make_baseline_fn(
      base_solver: solvers.SemCoarseSolver,
  ) -> InferenceModel:
    def _fn(u_h: Array, p_h: Array, rng: Array, num_steps: int) -> Array:
      del rng
      return rollout_baseline(base_solver, u_h, p_h, num_steps)

    return _fn

  infer_specs: list[tuple[str, InferenceModel, int]] = [
      ("Unclosed LES", _make_baseline_fn(les_solver), 1),
      ("ILES", _make_baseline_fn(iles_solver), 1),
  ]
  histories: dict[str, dict[str, list[float]]] = {}
  for label, mode in (
      ("Deterministic MViT", "deterministic"),
      ("Neural ODE", "ode"),
      ("NiLES (Latent SDE)", "sde"),
  ):
    trainer, closure, hist = _train_closure_variant(
        mode, cfg, les_solver, train_traj
    )
    histories[label] = hist
    is_sde = mode == "sde"
    eval_closure = (
        closure.clone(num_samples=1)
        if (is_sde and closure.num_samples > 1)
        else closure
    )
    infer_fn = trainers.NiLESTrainer.build_inference_fn(
        trainer.train_state, closure=eval_closure, solver=les_solver
    )
    infer_specs.append(
        (label, infer_fn, cfg.eval_ensemble_members if is_sde else 1)
    )

  summary: dict[str, dict[str, Any]] = {}
  spectra: dict[str, np.ndarray] = {}
  rmse_curves: dict[str, np.ndarray] = {}
  wavenumbers_arr: np.ndarray | None = None
  for name, infer_fn, num_members in infer_specs:
    bench = NiLESRolloutBenchmark(
        solver=les_solver,
        num_eval_steps=horizon,
        num_ensemble_members=num_members,
    )
    pred_ens = jax.jit(
        lambda b, r, _bench=bench, _fn=infer_fn: _bench.run_batch_inference(
            _fn, b, r
        )
    )(eval_batch, eval_rng)
    _, agg = bench.compute_batch_metrics(pred_ens, eval_batch)
    rmse_curve = np.asarray(agg["rmse_curve"][0])
    crps_curve = np.asarray(agg["crps_curve"][0])
    spread_curve = np.asarray(agg["spread_curve"][0])
    rmse_curves[name] = rmse_curve
    wavenumbers, pred_spec_avg, target_spec_avg = _compute_tail_spectra(
        les_solver,
        pred_ens,
        u_true[None],
        num_eval_steps=horizon,
        dealias_fraction=bench.dealias_fraction,
    )
    if wavenumbers_arr is None:
      wavenumbers_arr = np.asarray(wavenumbers)
      spectra["Filtered DNS"] = np.asarray(target_spec_avg[0])
    spectra[name] = np.asarray(pred_spec_avg[0])
    summary[name] = {
        "mean_rmse": float(np.sqrt(np.mean(np.square(rmse_curve)))),
        "final_rmse": float(rmse_curve[-1]),
        "mean_crps": float(np.mean(crps_curve)),
        "mean_spread": float(np.sqrt(np.mean(np.square(spread_curve)))),
        "divergence_horizon": niles_metrics.divergence_horizon(
            rmse_curve, threshold=cfg.rmse_divergence_threshold
        ),
        "tke_log_spectral_err": float(agg["tke_log_spectral_err"][0]),
        "stable": niles_metrics.is_rollout_stable(pred_ens),
    }

  if cfg.include_warped_demo:
    warped_sem = run_warped_sem_demo(
        element_grid_size=cfg.coarse_element_grid_size,
        order=max(cfg.coarse_order, 2),
        num_steps=4,
    )
  else:
    warped_sem = None
  if cfg.cost_sample_counts and cfg.cost_sde_steps:
    cost_scaling = benchmark_cost_scaling(
        les_solver,
        u_hist,
        p_hist,
        cfg,
        sample_counts=cfg.cost_sample_counts,
        sde_steps=cfg.cost_sde_steps,
        rollout_steps=2,
    )
  else:
    cost_scaling = []
  return {
      "summary": summary,
      "rmse_curves": rmse_curves,
      "wavenumbers": wavenumbers_arr,
      "spectra": spectra,
      "histories": histories,
      "warped_sem": warped_sem,
      "cost_scaling": cost_scaling,
      "appendix_g_params": verify_paper_appendix_g_params(),
  }


def plot_showcase_summary(results: Mapping[str, Any]) -> figure.Figure:
  """Plots rollout RMSE trajectories and dealiased radial TKE spectra."""
  fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

  ax_rmse = axes[0]
  for name, curve in results["rmse_curves"].items():
    steps = np.arange(1, len(curve) + 1)
    ax_rmse.plot(steps, curve, label=name, linewidth=2.0)
  ax_rmse.set_xlabel("LES Rollout Step")
  ax_rmse.set_ylabel("Quadrature-Weighted Domain RMSE")
  ax_rmse.set_title("Short- & Long-Horizon SEM Rollout Accuracy")
  ax_rmse.legend()
  ax_rmse.grid(True, alpha=0.3)

  ax_spec = axes[1]
  k = results["wavenumbers"]
  for name, spec in results["spectra"].items():
    style = "-" if name == "Filtered DNS" else "--"
    ax_spec.loglog(k, np.maximum(spec, 1e-16), style, label=name, linewidth=2.0)
  ax_spec.set_xlabel("Wavenumber k")
  ax_spec.set_ylabel("Radial TKE E(k)")
  ax_spec.set_title("2/3-Dealiased Radial TKE Spectrum")
  ax_spec.legend()
  ax_spec.grid(True, which="both", alpha=0.3)
  return fig
