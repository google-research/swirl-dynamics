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

"""Registered hyperparameter presets for NiLES."""

from swirl_dynamics.projects.niles.configs import kolmogorov_re1000
from swirl_dynamics.projects.niles.configs import kolmogorov_re20k
from swirl_dynamics.projects.niles.configs import registry
from swirl_dynamics.projects.niles.configs import smoke

register_config = registry.register_config
get_config = registry.get_config
list_configs = registry.list_configs

register_config("kolmogorov_re20k")(kolmogorov_re20k.get_config)
register_config("kolmogorov_re1000")(kolmogorov_re1000.get_config)
register_config("smoke_test")(smoke.get_config)

__all__ = [
    "get_config",
    "kolmogorov_re1000",
    "kolmogorov_re20k",
    "list_configs",
    "register_config",
    "registry",
    "smoke",
]
