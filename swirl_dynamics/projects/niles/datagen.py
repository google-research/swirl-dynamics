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

"""CLI entrypoint for Kolmogorov DNS and filtered-LES dataset generation."""

from collections.abc import Sequence

from absl import app
from absl import flags
import jax
from ml_collections import config_flags
from swirl_dynamics.projects.niles import experiment

_WORKDIR = flags.DEFINE_string(
    "workdir", None, "Output directory for generated HDF5 shards."
)
_CONFIG = config_flags.DEFINE_config_file(
    "config",
    None,
    "Path to dataset generation configuration.",
    lock_config=True,
)


def main(argv: Sequence[str]) -> None:
  """Parses CLI flags, enables JAX x64, and generates Kolmogorov HDF5 shards."""
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  jax.config.update("jax_enable_x64", True)
  cfg = (
      _CONFIG.value
      if _CONFIG.value is not None
      else experiment.get_default_datagen_config()
  )
  if not _WORKDIR.value:
    raise app.UsageError("--workdir must be provided.")
  experiment.run_datagen(cfg, _WORKDIR.value)


if __name__ == "__main__":
  jax.config.config_with_absl()
  flags.mark_flag_as_required("workdir")
  app.run(main)
