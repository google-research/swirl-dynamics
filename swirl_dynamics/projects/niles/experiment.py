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

"""Flag-free experiment builders, training runner, and trajectory generator."""

from collections.abc import Callable
import json
import time
from typing import Any

from absl import logging
from etils import epath
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import optax
import orbax.checkpoint as ocp
from swirl_dynamics.data import hdf5_utils
from swirl_dynamics.projects.niles import data_pipelines
from swirl_dynamics.projects.niles import models
from swirl_dynamics.projects.niles import networks
from swirl_dynamics.projects.niles import plot_figures
from swirl_dynamics.projects.niles import solvers
from swirl_dynamics.projects.niles import trainers
from swirl_dynamics.templates import callbacks
from swirl_dynamics.templates import train


def build_solver(config: ml_collections.ConfigDict) -> solvers.SemCoarseSolver:
  """Instantiates `SemCoarseSolver` from configuration."""
  return solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=config.solver.element_grid_size,
      order=config.solver.order,
      reynolds_number=config.solver.reynolds_number,
      dt=config.solver.dt * config.data.window_step,
      time_order=config.solver.time_order,
      drag_coeff=config.solver.drag_coeff,
      forcing_wavenumber=config.solver.forcing_wavenumber,
      alpha=config.solver.alpha,
      cg_tol=config.solver.cg_tol,
      cg_atol=config.solver.cg_atol,
      permute_elements=config.solver.permute_elements,
      num_pooling_levels=(
          len(config.model.pooling_layers) if config.model.depth > 0 else 0
      ),
      num_convection_overint_nodes=config.solver.num_convection_overint_nodes,
  )


def build_closure(config: ml_collections.ConfigDict) -> networks.NiLESClosure:
  """Instantiates `NiLESClosure` from configuration."""
  m = config.model
  return networks.NiLESClosure(
      width=m.width,
      depth=m.depth,
      pooling_layers=tuple(m.pooling_layers),
      pooling_kernel=m.pooling_kernel,
      pooling_stride_q=m.pooling_stride_q,
      initial_kv_pooling_stride=m.initial_kv_pooling_stride,
      num_initial_heads=m.num_initial_heads,
      use_residuals=m.use_residuals,
      use_bias=m.use_bias,
      pool_q_every_layer=m.pool_q_every_layer,
      dropout_rate=m.dropout_rate,
      mode=m.get("mode", "sde"),
      num_samples=m.num_samples,
      mean_after_decoder=m.mean_after_decoder,
      num_sde_steps=m.num_sde_steps,
      num_sde_layers=m.num_sde_layers,
      sde_num_heads=m.sde_num_heads,
      sde_mlp_dim=m.get("sde_mlp_dim", None),
      diffusion_hidden_size=m.diffusion_hidden_size,
      prior_scale=m.prior_scale,
      min_diffusion=m.min_diffusion,
      init_diffusion=m.init_diffusion,
      sde_solver=m.sde_solver,
      learn_q0_scale=m.get("learn_q0_scale", False),
      use_time_embed=m.get("use_time_embed", False),
  )


def build_model_and_trainer(
    config: ml_collections.ConfigDict,
) -> tuple[
    models.NiLESModel,
    trainers.NiLESTrainer | trainers.NiLESDistributedTrainer,
    optax.Schedule,
]:
  """Constructs `NiLESModel`, trainer, and learning rate schedule."""
  solver = build_solver(config)
  closure = build_closure(config)

  kl_schedule = trainers.create_kl_penalty_schedule(
      kl_penalty=config.train.kl_penalty,
      kl_zero_steps=config.train.kl_zero_steps,
      kl_transition_steps=config.train.kl_transition_steps,
  )
  model = models.NiLESModel(
      closure=closure,
      solver=solver,
      num_train_steps=config.train.num_rollout_steps,
      num_eval_steps=config.eval.num_rollout_steps,
      num_pushforward_steps=config.train.num_pushforward_steps,
      kl_penalty_fn=kl_schedule,
      eval_horizons=tuple(config.eval.horizons),
      collect_plot_data=config.eval.collect_plot_data,
      normalize_loss_by_dofs=config.train.get("normalize_loss_by_dofs", False),
      remat_rollout=config.train.get("remat_rollout", False),
  )

  optimizer, lr_schedule = trainers.create_optimizer(
      learning_rate=config.train.learning_rate,
      total_steps=config.train.total_train_steps,
      warmup_steps=config.train.warmup_steps,
      weight_decay=config.train.weight_decay,
      grad_clip_norm=config.train.grad_clip_norm,
  )

  rng = jax.random.key(config.seed)
  trainer_cls = (
      trainers.NiLESDistributedTrainer
      if config.train.use_distributed
      else trainers.NiLESTrainer
  )
  trainer = trainer_cls(
      model=model,
      rng=rng,
      optimizer=optimizer,
      num_steps_to_compile=config.train.num_steps_to_compile,
  )
  return model, trainer, lr_schedule


def train_and_evaluate(
    config: ml_collections.ConfigDict,
    workdir: str,
    *,
    dataset_dir_override: str = "",
) -> trainers.NiLESTrainer | trainers.NiLESDistributedTrainer:
  """Runs NiLES training and evaluation via `swirl_dynamics.templates.train`."""
  if jax.process_count() > 1 and not config.train.use_distributed:
    raise ValueError(
        f"Multi-host execution (jax.process_count()={jax.process_count()})"
        " requires config.train.use_distributed=True; otherwise each host"
        " processes distinct data shards without gradient synchronization."
    )

  dataset_dir = dataset_dir_override or config.data.dataset_dir
  if not dataset_dir:
    raise ValueError(
        "A dataset directory must be provided via --dataset_dir or"
        " config.data.dataset_dir."
    )

  if jax.process_index() == 0:
    workdir_path = epath.Path(workdir)
    workdir_path.mkdir(parents=True, exist_ok=True)
    conf_json = config.to_json_best_effort()
    if isinstance(conf_json, str):
      conf_json = json.loads(conf_json)
    (workdir_path / "config.json").write_text(json.dumps(conf_json, indent=2))

  _, trainer, lr_schedule = build_model_and_trainer(config)
  k = config.solver.time_order

  train_paths = data_pipelines.resolve_shard_paths(
      dataset_dir,
      config.data.train_shards,
      filename_template=config.data.filename_template,
  )
  eval_paths = data_pipelines.resolve_shard_paths(
      dataset_dir,
      config.data.eval_shards,
      filename_template=config.data.filename_template,
  )

  train_source = data_pipelines.Hdf5TrajectoryWindowSource(
      train_paths,
      num_window_frames=k + config.train.num_rollout_steps,
      window_stride=config.data.train_window_stride,
      window_step=config.data.window_step,
  )
  eval_source = data_pipelines.Hdf5TrajectoryWindowSource(
      eval_paths,
      num_window_frames=k + config.eval.num_rollout_steps,
      window_stride=config.data.eval_window_stride,
      window_step=config.data.window_step,
  )

  train_loader = data_pipelines.create_niles_dataloader(
      train_source,
      batch_size=config.train.batch_size,
      seed=config.seed,
      shuffle=True,
      num_epochs=None,
      worker_count=config.data.worker_count,
  )
  # `templates.train.run` reuses a single `eval_iter` across evals, so shuffle
  # to sample across all eval shards. Note `worker_count > 0` spawns a second
  # background worker pool alongside `train_loader`.
  eval_loader = data_pipelines.create_niles_dataloader(
      eval_source,
      batch_size=config.eval.batch_size,
      seed=config.seed + 1,
      shuffle=True,
      num_epochs=None,
      worker_count=config.data.worker_count,
  )

  ckpt_options = ocp.CheckpointManagerOptions(
      save_interval_steps=config.train.checkpoint_every_steps,
      max_to_keep=config.train.max_checkpoints_to_keep,
  )
  cb_list: list[callbacks.Callback] = [
      callbacks.TrainStateCheckpoint(
          base_dir=workdir,
          options=ckpt_options,
      ),
      callbacks.ParameterOverview(),
      callbacks.ProgressReport(
          num_train_steps=config.train.total_train_steps,
      ),
      callbacks.LogLearningRateToTensorBoard(lr_schedule=lr_schedule),
  ]
  if config.eval.collect_plot_data:
    cb_list.append(plot_figures.NiLESPlotFigures())

  train.run(
      train_dataloader=train_loader,
      eval_dataloader=eval_loader,
      trainer=trainer,
      workdir=workdir,
      total_train_steps=config.train.total_train_steps,
      metric_aggregation_steps=config.train.metric_aggregation_steps,
      eval_every_steps=config.eval.eval_every_steps,
      num_batches_per_eval=config.eval.num_batches_per_eval,
      run_sanity_eval_batch=config.eval.run_sanity_eval_batch,
      callbacks=cb_list,
  )
  return trainer


def get_default_datagen_config() -> ml_collections.ConfigDict:
  """Returns default Kolmogorov DNS + filtered-LES generation config."""
  cfg = ml_collections.ConfigDict()
  cfg.dns_element_grid_size = 32
  cfg.dns_order = 8
  cfg.dns_dt = 1e-4
  cfg.dns_alpha = 0.05
  cfg.dns_cg_tol = 1e-5
  cfg.dns_cg_atol = 1e-6

  cfg.filter_to_les = True
  cfg.les_element_grid_size = 12
  cfg.les_order = 4
  cfg.dealias_fraction = 2.0 / 3.0

  cfg.reynolds_number = 20000.0
  cfg.drag_coeff = 0.04
  cfg.forcing_wavenumber = 4.0
  cfg.time_order = 3

  # Brief initial spin-up (0.1 time units at dns_dt=1e-4). Increase or drop
  # leading transient shards if statistically stationary turbulence is required
  # starting from shard 0.
  cfg.warmup_steps = 1000
  cfg.num_shards = 28
  cfg.steps_per_shard = 64000
  cfg.save_every_steps = 10
  cfg.shard_filename_template = "filtered_dns_shard_{:02d}.hdf5"
  return cfg


def _make_kolmogorov_fns(
    solver: solvers.SemCoarseSolver,
    les_solver: solvers.SemCoarseSolver | None = None,
    dealias_fraction: float = 2.0 / 3.0,
) -> tuple[Callable[..., Any], Callable[..., Any] | None]:
  """Builds reusable JIT-compiled DNS step and optional DNS-to-LES filter."""
  step_fn = jax.jit(lambda s: solver.step(s, element_forcing=None))
  if les_solver is not None:
    filter_fn = jax.jit(
        lambda u, p: solvers.filter_dns_to_les(
            u,
            p,
            dns_solver=solver,
            les_solver=les_solver,
            dealias_fraction=dealias_fraction,
        )
    )
  else:
    filter_fn = None
  return step_fn, filter_fn


def _run_kolmogorov_trajectory(
    solver: solvers.SemCoarseSolver,
    *,
    num_steps: int,
    save_every: int,
    warmup_steps: int,
    init_state: solvers.SemState | None,
    step_fn: Callable[..., Any],
    filter_fn: Callable[..., Any] | None,
) -> tuple[dict[str, np.ndarray], solvers.SemState]:
  """Runs a Kolmogorov trajectory using pre-jitted `step_fn` and `filter_fn`."""
  if init_state is None:
    u0 = jax.vmap(solvers.kolmogorov_initial_velocity)(
        solver.sem.velocity.mesh.node_coords
    )
    p0 = jnp.zeros((solver.num_pressure_nodes,), dtype=u0.dtype)
    u_hist = jnp.stack([u0] * solver.time_order, axis=0)
    p_hist = jnp.stack([p0] * solver.time_order, axis=0)
    state = solver.init_state(u_hist, p_hist)
  else:
    state = init_state

  for _ in range(warmup_steps):
    state, _ = step_fn(state)

  us_out: list[np.ndarray] = []
  ps_out: list[np.ndarray] = []
  ts_out: list[float] = []

  def _record(cur_state: solvers.SemState, t_val: float) -> None:
    u_cur = cur_state.us[-1]
    p_cur = cur_state.ps[-1]
    if filter_fn is not None:
      u_cur, p_cur = filter_fn(u_cur, p_cur)
    us_out.append(np.asarray(u_cur, dtype=np.float64))
    ps_out.append(np.asarray(p_cur, dtype=np.float64))
    ts_out.append(t_val)

  _record(state, 0.0)
  for step_idx in range(1, num_steps + 1):
    state, _ = step_fn(state)
    if step_idx % save_every == 0:
      _record(state, step_idx * solver.dt)

  trajectory = {
      "u": np.stack(us_out, axis=0),
      "p": np.stack(ps_out, axis=0),
      "t": np.asarray(ts_out, dtype=np.float64),
  }
  return trajectory, state


def generate_kolmogorov_trajectory(
    solver: solvers.SemCoarseSolver,
    *,
    num_steps: int,
    save_every: int = 1,
    warmup_steps: int = 0,
    init_state: solvers.SemState | None = None,
    les_solver: solvers.SemCoarseSolver | None = None,
    dealias_fraction: float = 2.0 / 3.0,
) -> tuple[dict[str, np.ndarray], solvers.SemState]:
  """Generates a Kolmogorov trajectory and optionally filters to LES."""
  if num_steps < 0:
    raise ValueError(f"num_steps must be non-negative, got {num_steps}.")
  if warmup_steps < 0:
    raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
  if save_every <= 0:
    raise ValueError(f"save_every must be positive, got {save_every}.")
  step_fn, filter_fn = _make_kolmogorov_fns(
      solver, les_solver=les_solver, dealias_fraction=dealias_fraction
  )
  return _run_kolmogorov_trajectory(
      solver,
      num_steps=num_steps,
      save_every=save_every,
      warmup_steps=warmup_steps,
      init_state=init_state,
      step_fn=step_fn,
      filter_fn=filter_fn,
  )


def run_datagen(config: ml_collections.ConfigDict, workdir: str) -> None:
  """Runs multi-shard Kolmogorov DNS simulation and writes HDF5 shards.

  Each shard starts from the terminal solver state of the previous shard and
  records that initial snapshot as frame 0 (followed by snapshots every
  `save_every_steps`), making every HDF5 shard self-contained for
  `Hdf5TrajectoryWindowSource` without windowing across shard boundaries.

  Note: `hdf5_utils.save_array_dict` buffers each shard in memory via `BytesIO`
  (peak host RAM ~4x raw shard size when `filter_to_les=False`), writes directly
  without temp-file atomic rename, and `run_datagen` does not checkpoint
  `SemState` across shards.

  Args:
    config: Dataset generation `ConfigDict` (see `get_default_datagen_config`).
    workdir: Output directory where HDF5 shards are written.

  Raises:
    ValueError: If launched with `jax.process_count() > 1`, if `num_shards`,
      `steps_per_shard`, or `save_every_steps` is not positive, or if
      `warmup_steps` is negative.
  """
  if jax.process_count() > 1:
    raise ValueError(
        f"run_datagen is single-process only, got"
        f" jax.process_count()={jax.process_count()}."
    )
  if config.num_shards <= 0:
    raise ValueError(f"num_shards must be positive, got {config.num_shards}.")
  if config.steps_per_shard <= 0:
    raise ValueError(
        f"steps_per_shard must be positive, got {config.steps_per_shard}."
    )
  if config.save_every_steps <= 0:
    raise ValueError(
        f"save_every_steps must be positive, got {config.save_every_steps}."
    )
  if config.warmup_steps < 0:
    raise ValueError(
        f"warmup_steps must be non-negative, got {config.warmup_steps}."
    )
  dns_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
      element_grid_size=config.dns_element_grid_size,
      order=config.dns_order,
      reynolds_number=config.reynolds_number,
      dt=config.dns_dt,
      time_order=config.time_order,
      drag_coeff=config.drag_coeff,
      forcing_wavenumber=config.forcing_wavenumber,
      alpha=config.dns_alpha,
      cg_tol=config.dns_cg_tol,
      cg_atol=config.dns_cg_atol,
      permute_elements=False,
  )
  les_solver = None
  if config.filter_to_les:
    les_solver = solvers.SemCoarseSolver.create_periodic_kolmogorov(
        element_grid_size=config.les_element_grid_size,
        order=config.les_order,
        reynolds_number=config.reynolds_number,
        dt=config.dns_dt * config.save_every_steps,
        time_order=config.time_order,
        drag_coeff=config.drag_coeff,
        forcing_wavenumber=config.forcing_wavenumber,
        permute_elements=False,
    )

  step_fn, filter_fn = _make_kolmogorov_fns(
      dns_solver,
      les_solver=les_solver,
      dealias_fraction=config.dealias_fraction,
  )
  state = None
  t_offset = 0.0
  for shard_idx in range(config.num_shards):
    t0 = time.time()
    warmup = config.warmup_steps if shard_idx == 0 else 0
    traj, state = _run_kolmogorov_trajectory(
        dns_solver,
        num_steps=config.steps_per_shard,
        save_every=config.save_every_steps,
        warmup_steps=warmup,
        init_state=state,
        step_fn=step_fn,
        filter_fn=filter_fn,
    )
    traj["t"] = traj["t"] + t_offset
    t_offset += config.steps_per_shard * dns_solver.dt

    out_path = str(
        epath.Path(workdir) / config.shard_filename_template.format(shard_idx)
    )
    # TODO: Switch to streaming HDF5 writes and cross-shard
    # SemState checkpointing if large unfiltered DNS runs become preemption- or
    # memory-bound.
    hdf5_utils.save_array_dict(out_path, traj)
    logging.info(
        "Wrote shard %d/%d (%d frames) to %s in %.2fs",
        shard_idx + 1,
        config.num_shards,
        len(traj["t"]),
        out_path,
        time.time() - t0,
    )
