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

"""CLI entrypoint for NiLES training via `swirl_dynamics.templates.train`."""

from collections.abc import Sequence
import os

from absl import app
from absl import flags
from absl import logging
import jax
from ml_collections import config_flags
from swirl_dynamics.projects.niles import experiment


_WORKDIR = flags.DEFINE_string(
    "workdir", None, "Working directory for checkpoints and TensorBoard logs."
)
_DATASET_DIR = flags.DEFINE_string(
    "dataset_dir",
    "",
    "Optional override for dataset directory containing filtered DNS shards.",
)
_CONFIG = config_flags.DEFINE_config_file(
    "config",
    None,
    "File path to the training hyperparameter configuration.",
    lock_config=True,
)


def main(argv: Sequence[str]) -> None:
  """Parses CLI flags, enables JAX x64, and runs NiLES training & evaluation."""
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  jax.config.update("jax_enable_x64", True)
  logging.info("JAX x64 enabled: %s", jax.config.x64_enabled)
  logging.info(
      "JAX process %d / %d, local devices: %r",
      jax.process_index(),
      jax.process_count(),
      jax.local_devices(),
  )

  if not _WORKDIR.value:
    raise app.UsageError("--workdir must be provided.")
  if _CONFIG.value is None:
    raise app.UsageError("--config must be provided.")
  experiment.train_and_evaluate(
      _CONFIG.value,
      os.fspath(_WORKDIR.value),
      dataset_dir_override=_DATASET_DIR.value,
  )


if __name__ == "__main__":
  jax.config.config_with_absl()
  flags.mark_flags_as_required(["config", "workdir"])
  handler = app.run
  handler(main)
