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

"""NiLES hyperparameter configuration for 2D Kolmogorov flow at Re = 1,000."""

import ml_collections
from swirl_dynamics.projects.niles.configs import kolmogorov_re20k


def get_config() -> ml_collections.ConfigDict:
  """Returns the Re=1,000 moderate-turbulence Kolmogorov flow config."""
  config = kolmogorov_re20k.get_config()
  config.solver.element_grid_size = 8
  config.solver.order = 4
  config.solver.reynolds_number = 1000.0
  config.solver.dt = 2e-3
  config.solver.drag_coeff = 0.1

  config.model.width = 32
  config.model.depth = 6
  config.model.pooling_layers = (2, 4)
  config.model.num_samples = 2
  config.model.num_sde_steps = 8
  config.model.num_sde_layers = 2

  config.train.use_distributed = False
  config.train.batch_size = 32
  config.train.total_train_steps = 4000
  config.train.warmup_steps = 200
  config.train.learning_rate = 1e-3
  config.train.kl_transition_steps = 2000
  config.train.checkpoint_every_steps = 500

  config.eval.batch_size = 16
  config.eval.num_rollout_steps = 64
  config.eval.horizons = (8, 16, 32, 64)
  config.eval.eval_every_steps = 200
  config.eval.num_batches_per_eval = 2
  return config
