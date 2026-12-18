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

"""Neural Ideal Large Eddy Simulation (NiLES) in `swirl_dynamics`.

Submodules requiring the optional `swirl_fem` package are intentionally not
imported eagerly so pure-JAX utilities remain importable without `swirl_fem`.
"""

from swirl_dynamics.projects.niles import data_pipelines
from swirl_dynamics.projects.niles import metrics
from swirl_dynamics.projects.niles import networks
from swirl_dynamics.projects.niles import plot_figures
from swirl_dynamics.projects.niles import sde_solvers

__all__ = [
    "data_pipelines",
    "metrics",
    "networks",
    "plot_figures",
    "sde_solvers",
]
