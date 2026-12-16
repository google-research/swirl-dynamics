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

"""NiLES hyperparameter configuration for 2D Kolmogorov flow at Re = 20,000."""

from collections.abc import Callable
from typing import Any

import ml_collections


def get_config() -> ml_collections.ConfigDict:
  """Returns the Re=20,000 Kolmogorov flow NiLES training configuration."""
  config = ml_collections.ConfigDict()
  config.seed = 0

  # Coarse spectral-element solver configuration.
  config.solver = ml_collections.ConfigDict()
  config.solver.element_grid_size = 12
  config.solver.order = 4
  config.solver.reynolds_number = 20000.0
  config.solver.dt = 1e-3
  config.solver.time_order = 3
  config.solver.drag_coeff = 0.04
  config.solver.forcing_wavenumber = 4.0
  config.solver.alpha = 0.0
  config.solver.cg_tol = 1e-8
  config.solver.cg_atol = 1e-7
  config.solver.permute_elements = True
  config.solver.num_convection_overint_nodes = 2

  # Multiscale Transformer + Latent SDE closure configuration.
  config.model = ml_collections.ConfigDict()
  config.model.width = 48
  config.model.depth = 6
  config.model.pooling_layers = (2, 4)
  config.model.pooling_kernel = 5
  config.model.pooling_stride_q = 4
  config.model.initial_kv_pooling_stride = 4
  config.model.num_initial_heads = 1
  config.model.use_residuals = True
  config.model.use_bias = False
  config.model.pool_q_every_layer = True
  config.model.dropout_rate = 0.0
  config.model.mode = "sde"
  config.model.num_samples = 4
  config.model.mean_after_decoder = True
  config.model.num_sde_steps = 16
  config.model.num_sde_layers = 4
  config.model.sde_num_heads = 2
  config.model.sde_mlp_dim = ml_collections.config_dict.placeholder(int)
  config.model.diffusion_hidden_size = 32
  config.model.prior_scale = 0.1
  config.model.min_diffusion = 1e-2
  config.model.init_diffusion = 0.1
  config.model.sde_solver = "reversible_heun"
  config.model.learn_q0_scale = False
  config.model.use_time_embed = False

  # Data pipeline configuration.
  config.data = ml_collections.ConfigDict()
  config.data.dataset_dir = ""
  config.data.filename_template = "filtered_dns_shard_{:02d}.hdf5"
  config.data.train_shards = tuple(range(0, 24))
  config.data.eval_shards = tuple(range(24, 28))
  config.data.window_step = 1
  config.data.train_window_stride = 1
  config.data.eval_window_stride = 4
  config.data.worker_count = 0

  # Training configuration.
  config.train = ml_collections.ConfigDict()
  config.train.use_distributed = True
  config.train.batch_size = 128
  config.train.num_rollout_steps = 8
  config.train.num_pushforward_steps = 4
  config.train.total_train_steps = 18000
  config.train.warmup_steps = 1200
  config.train.learning_rate = 3.75e-3
  config.train.weight_decay = 0.05
  config.train.grad_clip_norm = 0.01
  config.train.kl_penalty = 0.01
  config.train.kl_zero_steps = 0
  config.train.kl_transition_steps = 12000
  config.train.normalize_loss_by_dofs = False
  config.train.remat_rollout = True
  config.train.num_steps_to_compile = 1
  config.train.metric_aggregation_steps = 100
  config.train.checkpoint_every_steps = 1000
  config.train.max_checkpoints_to_keep = 5

  # Evaluation configuration.
  config.eval = ml_collections.ConfigDict()
  config.eval.batch_size = 32
  config.eval.num_rollout_steps = 128
  config.eval.horizons = (8, 16, 32, 64, 128)
  config.eval.eval_every_steps = 500
  config.eval.num_batches_per_eval = 4
  config.eval.run_sanity_eval_batch = True
  config.eval.collect_plot_data = True

  return config


def sweep(add: Callable[..., Any]) -> None:
  """Sweeps NiLES vs Neural ODE vs Deterministic MViT closures.

  Args:
    add: Callback accepting keyword config overrides (e.g. XManager sweep
      builder `add(**{"model.mode": ...})`).
  """
  for num_samples in (2, 4, 8):
    add(**{"model.mode": "sde", "model.num_samples": num_samples})
  add(**{"model.mode": "ode", "model.num_samples": 1, "train.kl_penalty": 0.0})
  add(**{
      "model.mode": "deterministic",
      "model.num_samples": 1,
      "train.kl_penalty": 0.0,
  })
