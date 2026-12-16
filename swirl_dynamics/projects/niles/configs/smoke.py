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

"""Tiny fast smoke-test configuration for NiLES end-to-end verification."""

import ml_collections


def get_config() -> ml_collections.ConfigDict:
  """Returns a lightweight configuration runnable on CPU in seconds."""
  config = ml_collections.ConfigDict()
  config.seed = 0

  config.solver = ml_collections.ConfigDict()
  config.solver.element_grid_size = 4
  config.solver.order = 2
  config.solver.reynolds_number = 500.0
  config.solver.dt = 5e-3
  config.solver.time_order = 3
  config.solver.drag_coeff = 0.1
  config.solver.forcing_wavenumber = 2.0
  config.solver.alpha = 0.0
  config.solver.cg_tol = 0.0
  config.solver.cg_atol = 1e-6
  config.solver.permute_elements = True
  config.solver.num_convection_overint_nodes = 1

  config.model = ml_collections.ConfigDict()
  config.model.width = 4
  config.model.depth = 2
  config.model.pooling_layers = (1,)
  config.model.pooling_kernel = 3
  config.model.pooling_stride_q = 4
  config.model.initial_kv_pooling_stride = 2
  config.model.num_initial_heads = 1
  config.model.use_residuals = True
  config.model.use_bias = False
  config.model.pool_q_every_layer = True
  config.model.dropout_rate = 0.0
  config.model.mode = "sde"
  config.model.num_samples = 2
  config.model.mean_after_decoder = True
  config.model.num_sde_steps = 2
  config.model.num_sde_layers = 1
  config.model.sde_num_heads = 2
  config.model.sde_mlp_dim = ml_collections.config_dict.placeholder(int)
  config.model.diffusion_hidden_size = 4
  config.model.prior_scale = 0.1
  config.model.min_diffusion = 1e-2
  config.model.init_diffusion = 0.1
  config.model.sde_solver = "reversible_heun"
  config.model.learn_q0_scale = False
  config.model.use_time_embed = False

  config.data = ml_collections.ConfigDict()
  config.data.dataset_dir = ""
  config.data.filename_template = "filtered_dns_shard_{:02d}.hdf5"
  config.data.train_shards = (0,)
  config.data.eval_shards = (1,)
  config.data.window_step = 1
  config.data.train_window_stride = 1
  config.data.eval_window_stride = 1
  config.data.worker_count = 0

  config.train = ml_collections.ConfigDict()
  config.train.use_distributed = False
  config.train.batch_size = 2
  config.train.num_rollout_steps = 2
  config.train.num_pushforward_steps = 1
  config.train.total_train_steps = 2
  config.train.warmup_steps = 1
  config.train.learning_rate = 1e-3
  config.train.weight_decay = 0.01
  config.train.grad_clip_norm = 1.0
  config.train.kl_penalty = 0.01
  config.train.kl_zero_steps = 0
  config.train.kl_transition_steps = 2
  config.train.normalize_loss_by_dofs = False
  config.train.remat_rollout = False
  config.train.num_steps_to_compile = 1
  config.train.metric_aggregation_steps = 1
  config.train.checkpoint_every_steps = 2
  config.train.max_checkpoints_to_keep = 2

  config.eval = ml_collections.ConfigDict()
  config.eval.batch_size = 2
  config.eval.num_rollout_steps = 2
  config.eval.horizons = (1, 2)
  config.eval.eval_every_steps = 2
  config.eval.num_batches_per_eval = 1
  config.eval.run_sanity_eval_batch = True
  config.eval.collect_plot_data = True

  return config
