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

r"""Configuration for time-coherent parallel LENS2-to-ERA5 debiasing inference.

Runs Hierarchical Sharded MultiFlow (`DebiasingTrajectorySamplerParallel`) to
debias multi-year to 140-year LENS2 trajectories (e.g. 1960-2099) without
segment boundary discontinuities.

"""

import ml_collections

_ERA5_VARIABLES = {
    "10m_magnitude_of_wind": None,
    "2m_temperature": None,
    "geopotential": {"level": [200, 500]},
    "mean_sea_level_pressure": None,
    "specific_humidity": {"level": 1000},
    "u_component_of_wind": {"level": [200, 850]},
    "v_component_of_wind": {"level": [200, 850]},
}

_LENS2_MEMBER_INDEXER = ("cmip6_1001_001",)

_LENS2_VARIABLE_NAMES = (
    "WSPDSRFAV",
    "TREFHT",
    "Z200",
    "Z500",
    "PSL",
    "QREFHT",
    "U200",
    "U850",
    "V200",
    "V850",
)

# pylint: disable=line-too-long,invalid-name
_ERA5_DATASET_PATH = "data/era5/era5_240x121_lonlat_1980-2020_10_vars.zarr"
_ERA5_STATS_PATH = "data/era5/1p5deg_11vars_windspeed_1961-2000_daily_v2.zarr"
_LENS2_DATASET_PATH = (
    "data/lens2/lens2_240x121_lonlat_1960-2020_10_vars_4_train_members.zarr"
)
_LENS2_STATS_PATH = "data/lens2/lens2_240x121_10_vars_4_members_lonlat_clim_daily_1961_to_2000_31_dw.zarr"
_LENS2_MEAN_CLIMATOLOGY_PATH = (
    "data/lens2/mean_lens2_240x121_10_vars_lonlat_clim_daily_1961_to_2000.zarr"
)
_LENS2_STD_CLIMATOLOGY_PATH = (
    "data/lens2/std_lens2_240x121_10_vars_lonlat_clim_daily_1961_to_2000.zarr"
)

# pylint: enable=line-too-long,invalid-name


def get_config() -> ml_collections.ConfigDict:
  """Returns the default time-coherent parallel debiasing configuration."""
  config = ml_collections.ConfigDict()
  config.experiment = "inference_parallel_reflow_lens2_to_era5"
  config.model_dir = "experiments/001"
  config.date_range = ("1960", "2100")
  config.batch_size_eval = 32
  config.variables = (
      "wind_speed",
      "temperature",
      "geopotential_200",
      "geopotential_500",
      "mean_sea_level_pressure",
      "specific_humidity",
      "u_component_of_wind_200",
      "u_component_of_wind_850",
      "v_component_of_wind_200",
      "v_component_of_wind_850",
  )

  config.lens2_variable_names = _LENS2_VARIABLE_NAMES
  config.lens2_member_indexer = _LENS2_MEMBER_INDEXER
  config.era5_variables = _ERA5_VARIABLES

  config.input_dataset_path = _LENS2_DATASET_PATH
  config.input_climatology = _LENS2_STATS_PATH
  config.input_mean_stats_path = _LENS2_MEAN_CLIMATOLOGY_PATH
  config.input_std_stats_path = _LENS2_STD_CLIMATOLOGY_PATH
  config.output_dataset_path = _ERA5_DATASET_PATH
  config.output_climatology = _ERA5_STATS_PATH
  config.num_sampling_steps = 100
  config.reverse_flow = False

  # Time-coherent parallel MultiFlow parameters.
  config.use_parallel_sampling = True
  config.overlap_days = 2  # 0 <= overlap_days <= time_batch_size // 2.
  config.solver_type = "rk4"  # One of "rk4", "heun", "euler".
  config.blend_mode = "uniform"  # One of "uniform", "linear", "cosine".
  config.micro_batch_size = 4  # Segments evaluated per local scan step.
  # Cap segments per device per super-window (multiple of `micro_batch_size`).
  # `64` bounds HBM (~0.6 GiB/device state) and host RAM (~3.6 GB/window on 8
  # GPUs) with preemption-safe HDF5 checkpoints on 140-year runs, while shorter
  # multi-year runs automatically collapse to a single exact global solve. Set
  # to `None` to force a single bidirectional window on high-memory clusters.
  config.max_segments_per_device = ml_collections.FieldReference(
      64, field_type=object
  )
  config.gather_slab_size = 8
  config.use_ema = False
  config.cond_dtype = "float32"
  config.time_chunk = 128

  return config
