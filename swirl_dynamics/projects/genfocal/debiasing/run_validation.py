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

r"""The main entry point for running evaluation loops."""

import functools
import hashlib
import json
import logging
from os import path as osp
from typing import Any

from absl import app
from absl import flags
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import ml_collections
from ml_collections import config_flags
import numpy as np
from swirl_dynamics.data import hdf5_utils
from swirl_dynamics.projects.genfocal.debiasing import dataloaders
from swirl_dynamics.projects.genfocal.debiasing import evaluation_metrics as metrics
from swirl_dynamics.projects.genfocal.debiasing import inference_utils
from swirl_dynamics.projects.genfocal.debiasing import sampling
from swirl_dynamics.projects.genfocal.debiasing import trainers
from swirl_dynamics.projects.genfocal.debiasing import utils
import tensorflow as tf


FLAGS = flags.FLAGS

flags.DEFINE_string("model_dir", None, "Directory to store model data.")
flags.DEFINE_string("workdir", None, "Directory to store model data.")

config_flags.DEFINE_config_file(
    "config",
    None,
    "File path to the training hyperparameter configuration.",
    lock_config=True,
)


def evaluation_pipeline(
    model_dir: str,
    config_eval: ml_collections.ConfigDict,
    workdir_path: str,
    lens2_member_indexer: tuple[dict[str, str], ...],
    lens2_variable_names: tuple[str, ...],
    era5_variables: dict[str, dict[str, int] | None],
    date_range: tuple[str, str] | None = None,
    verbose: bool = False,
    batch_size_eval: int = 16,
    variables: tuple[str, ...] = (
        "wind_speed",
        "temperature",
        "geopotential_200",
        "geopotential_200",
        "mean_sea_level_pressure",
        "specific_humidity",
        "u_component_of_wind_200",
        "u_component_of_wind_850",
        "v_component_of_wind_200",
        "v_component_of_wind_850",
    ),
    num_sampling_steps: int = 100,
    overlap_days: int = 0,
    use_parallel_sampling: bool = False,
    solver_type: sampling.SolverType = "rk4",
    blend_mode: sampling.BlendMode = "uniform",
    micro_batch_size: int = 1,
    max_segments_per_device: int | None = None,
    gather_slab_size: int = 8,
    use_ema: bool = False,
    cond_dtype: Any = jnp.float32,
    time_chunk: int = 128,
) -> dict[str, dict[str, dict[str, jax.Array]]]:
  """The evaluation pipeline.

  Unlike `run_inference.py`, parallel validation intentionally omits per-window
  HDF5 checkpoints and `.in_progress` markers (saving via
  `utils.save_data_in_zarr`), so preemption mid-member restarts from scratch
  and preemption mid-Zarr-write leaves a partial store skipped on restart. It
  also runs `sampler.sample_trajectory()` with `collect_on_all_hosts=True`, so
  every host loads the full input/target arrays and computes metrics.

  Args:
    model_dir: The directory to load the model checkpoint from.
    config_eval: The configuration dictionary (ConfigDict) containing the
      parameters for the evaluation.
    workdir_path: The path to the work directory for saving the evaluation
      snapshots, and the metrics.
    lens2_member_indexer: The member indexer for the LENS2 dataset. This is a
      tuple of dictionaries of the form: ({"member": "cmip6_1001_001"},).
    lens2_variable_names: The names of the variables in the LENS2 dataset. This
      is a tuple of strings containing the names of the fields to be extracted
      from the LENS2 dataset. E.g., ("TREFHT", "QREFHT", "PSL", "WSPDSRFAV").
    era5_variables: The names of the variables in the ERA5 dataset. This is a
      dictionary that follows the format of the ERA5 dataset, using Xarray,
      where the keys represent the field and the items represent the levels at
      which the variables are extracted (if None, the variables are surface
      variables). E.g., {"2m_temperature": None, "specific_humidity": {"level":
      1000}, "mean_sea_level_pressure": None, "10m_magnitude_of_wind": None}.
    date_range: The date range for the evaluation.
    verbose: Whether to print the config file.
    batch_size_eval: The batch size for the evaluation.
    variables: Names of physical fields that are saved in the files.
    num_sampling_steps: The number of sampling steps for solving the ODE.
    overlap_days: Number of overlapping days between consecutive segments for
      time-coherent MultiFlow debiasing (`0 <= overlap_days <= L // 2`). Setting
      `overlap_days > 0` activates `DebiasingTrajectorySamplerParallel`.
    use_parallel_sampling: Explicitly activates
      `DebiasingTrajectorySamplerParallel` even when `overlap_days == 0`.
    solver_type: Explicit ODE integrator for parallel mode (`"euler"`, `"heun"`,
      or `"rk4"`).
    blend_mode: Overlap blending profile for parallel mode (`"uniform"`,
      `"linear"`, or `"cosine"`).
    micro_batch_size: Local micro-batch size per device in parallel mode.
    max_segments_per_device: Optional cap on segments per device per
      super-window in parallel mode.
    gather_slab_size: Number of local segments gathered per `process_allgather`
      slab in parallel mode.
    use_ema: If True, extracts EMA model weights from the checkpoint (parallel
      mode only; raises `ValueError` in legacy mode).
    cond_dtype: Dtype for replicated climatology conditioning tables in parallel
      mode (e.g., `"float32"` or `"bfloat16"`).
    time_chunk: Zarr time chunk size passed to `utils.save_data_in_zarr`.

  Returns:
    A dictionary with the data both input and output with their corresponding
    time stamps.
  """
  del verbose  # Not used for now.

  if overlap_days is None:
    overlap_days = 0
  if overlap_days < 0:
    raise ValueError(f"`overlap_days` must be >= 0, got {overlap_days}.")
  parallel_mode = overlap_days > 0 or use_parallel_sampling
  if not parallel_mode and use_ema:
    raise ValueError(
        "`use_ema=True` is only supported in parallel sampling mode "
        "(`overlap_days > 0` or `use_parallel_sampling=True`)."
    )

  # This is within the lens2_member_indexer tuple of dictionaries.
  lens2_indexer = lens2_member_indexer[0]["member"]

  # We leverage parallelization among current devices.
  num_devices = jax.local_device_count()
  logging.info("number of devices: %d", num_devices)

  # Loads the json file with the network configuration.
  with tf.io.gfile.GFile(osp.join(model_dir, "config.json"), "r") as f:
    args = json.load(f)
    if isinstance(args, str):
      args = json.loads(args)

  logging.info("Loading config file")
  config = ml_collections.ConfigDict(args)

  # Checks that the number of channels in the input and output are the same.
  if (
      config.input_shapes[0][-1] != config.input_shapes[1][-1]
      or config.input_shapes[0][-1] != config.out_channels
  ):
    raise ValueError(
        "The number of channels in the input and output must be the same."
    )

  logging.info("Building the model.")
  model = inference_utils.build_model_from_config(config)
  try:
    trained_state = trainers.TrainState.restore_from_orbax_ckpt(
        f"{model_dir}/checkpoints", step=None
    )
  except FileNotFoundError:
    print(f"Could not load checkpoint from {model_dir}/checkpoints.")
    return {}
  logging.info("Model loaded.")

  if parallel_mode:
    logging.info(
        "Running time-coherent parallel MultiFlow validation "
        "(overlap_days=%d, solver=%s, blend=%s).",
        overlap_days,
        solver_type,
        blend_mode,
    )
    segment_length = int(config.time_batch_size)
    input_loader = sampling.DebiasingInputLoader.from_configs(
        config=config,
        config_eval=config_eval,
        lens2_member_indexer=lens2_member_indexer,
        lens2_variable_names=lens2_variable_names,
        era5_variables=era5_variables,
        date_range=date_range,
        reverse_flow=False,
        load_target=True,
        max_lookahead_days=max(0, segment_length - 1),
    )
    model_variables = inference_utils.extract_model_variables(
        trained_state, use_ema=use_ema
    )
    default_time_to_channel = not bool(config.get("use_3d_model", False))
    time_to_channel = config.get("time_to_channel", None)
    if time_to_channel is None:
      time_to_channel = default_time_to_channel
    sampler = sampling.DebiasingTrajectorySamplerParallel(
        input_loader=input_loader,
        flow_model=model.flow_model,
        model_variables=model_variables,
        segment_length=segment_length,
        overlap_days=overlap_days,
        num_sampling_steps=num_sampling_steps,
        solver_type=solver_type,
        blend_mode=blend_mode,
        time_to_channel=time_to_channel,
        reverse_flow=False,
        micro_batch_size=micro_batch_size,
        max_segments_per_device=max_segments_per_device,
        gather_slab_size=gather_slab_size,
        cond_dtype=cond_dtype,
    )
    sample_dict = sampler.sample_trajectory()
    output_array = sample_dict["output_array"]
    time_stamps_array = sample_dict["time_stamps"]
    input_array, target_array = input_loader.load_input_and_target_arrays()
  else:
    # Instantiating the sampling function.
    sampling_from_batch_partial = functools.partial(
        inference_utils.sampling_from_batch,
        model=model,
        trained_state=trained_state,
        num_sampling_steps=num_sampling_steps,
        time_chunk_size=config.time_batch_size,  # This is the time chunk size.
        time_to_channel=config.get("time_to_channel", default=True),
        reverse_flow=False,
    )

    logging.info("Pmapping the sampling function.")
    parallel_sampling_fn = jax.pmap(
        sampling_from_batch_partial, in_axes=0, out_axes=0
    )

    logging.info("Building the data loader.")
    eval_dataloader = dataloaders.build_inference_dataloader(
        config=config,
        config_eval=config_eval,
        batch_size=batch_size_eval * num_devices,
        lens2_member_indexer=lens2_member_indexer,
        lens2_variable_names=lens2_variable_names,
        era5_variables=era5_variables,  # pyrefly: ignore[bad-argument-type]
        date_range=date_range,
        regime="eval",
    )

    input_list = []
    target_list = []
    output_list = []
    time_stamps = []

    # TODO: These are hardcoded for now. To be changed.
    n_lon = 240
    n_lat = 121
    n_field = len(variables)
    par_keys = (
        "channel:mean",
        "channel:std",
        "output_mean",
        "output_std",
        "x_0",
    )

    logging.info("Batch size per device: %d", batch_size_eval)

    for ii, batch in enumerate(eval_dataloader):

      logging.info("Iteration: %d", ii)

      # Saves the time stamps, regardless of whether the checkpoint exists.
      time_stamps.append(batch["input_time_stamp"])

      # Running the inference loop.
      batch_par = {key: batch[key] for key in par_keys}
      parallel_batch = jax.tree.map(
          lambda x: x.reshape(
              (
                  num_devices,
                  -1,
              )
              + x.shape[1:]
          ),
          batch_par,
      )

      # Running the parallel sampling and saving the output.
      samples = np.array(parallel_sampling_fn(parallel_batch))
      samples = samples.reshape((-1, n_lon, n_lat, n_field))

      input_samples = batch["x_0"] * batch["input_std"] + batch["input_mean"]
      target_samples = batch["x_1"] * batch["output_std"] + batch["output_mean"]
      output_list.append(samples)
      target_list.append(target_samples)
      input_list.append(input_samples)

    output_array = np.concatenate(output_list, axis=0)
    input_array = np.concatenate(input_list, axis=0)
    target_array = np.concatenate(target_list, axis=0)
    time_stamps_array = np.concatenate(time_stamps, axis=0).reshape((-1,))

  # Computing metrics.
  transport_error = np.mean(
      np.sqrt(np.sum(np.square(output_array - target_array), axis=(1, 2))),
      axis=0,
  ) / np.mean(np.sqrt(np.sum(np.square(target_array), axis=(1, 2))), axis=0)

  wass_err_dict = metrics.wass1_error(
      input_array, output_array, target_array, variables=variables  # pyrefly: ignore[bad-argument-type]
  )
  log_energy_dict = metrics.log_energy_error(
      input_array, output_array, target_array, variables=variables  # pyrefly: ignore[bad-argument-type]
  )

  mean_err_dict = metrics.smoothed_average_l1_error(
      input_array,  # pyrefly: ignore[bad-argument-type]
      output_array,  # pyrefly: ignore[bad-argument-type]
      target_array,  # pyrefly: ignore[bad-argument-type]
      variables=variables,
  )

  err_dict = dict(
      transport_error=transport_error,
      wass_err=wass_err_dict,
      energy_err=log_energy_dict,
      mean_err=mean_err_dict,
  )

  # Saving evaluation snapshots in Zarr format.
  sampling.run_rank0_checked(
      lambda: utils.save_data_in_zarr(
          time_stamps_array,
          input_array,
          output_array,
          model_dir,
          workdir_path,
          lens2_indexer,
          target_array,
          time_chunk=time_chunk,
      ),
      f"validation_zarr_save_{lens2_indexer}",
  )

  return err_dict  # pyrefly: ignore[bad-return]


def parse_experiment_dirs(exp_dir):
  """Parse directory to load arguments json."""
  dirs_list = []
  if tf.io.gfile.exists(exp_dir):
    dirs = tf.io.gfile.listdir(exp_dir)
  else:
    raise FileNotFoundError(f"Could not list directory: {exp_dir}.")
  for d in dirs:
    try:
      if isinstance(int(d), int):
        dirs_list.append(osp.join(exp_dir, d))
    except ValueError:
      continue
  dirs_list.sort(key=lambda p: int(osp.basename(p.rstrip("/"))))
  return dirs_list


def main(argv):
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  # Gets the regular config file here.
  config_eval = FLAGS.config
  model_dir = config_eval.model_dir
  date_range = config_eval.date_range
  batch_size_eval = config_eval.batch_size_eval
  variables = config_eval.variables

  # Only 0-th process creates `workdir` and writes `config.json` to avoid race
  # conditions; broadcast status so peers fail together instead of hanging.
  workdir = FLAGS.workdir

  def _write_config() -> None:
    if not tf.io.gfile.exists(workdir):
      tf.io.gfile.makedirs(workdir)
    with tf.io.gfile.GFile(
        name=osp.join(workdir, "config.json"), mode="w"
    ) as f:
      conf_json = config_eval.to_json_best_effort()
      if isinstance(conf_json, str):  # Sometimes `.to_json()` returns string
        conf_json = json.loads(conf_json)
      json.dump(conf_json, f)

  sampling.run_rank0_checked(_write_config, "validation_write_config")

  tf.config.experimental.set_visible_devices([], "GPU")

  ## Use the for loop here.
  logging.info("Parsing the experiment directories in %s", model_dir)
  model_dir_array = parse_experiment_dirs(model_dir)
  if jax.process_count() > 1:
    trial_ids = ",".join(osp.basename(p.rstrip("/")) for p in model_dir_array)
    digest = hashlib.sha256(trial_ids.encode("utf-8")).hexdigest()[:16]
    multihost_utils.sync_global_devices(f"validation_experiment_dirs_{digest}")
  logging.info("model_dir_array")
  print(model_dir_array)

  err_dict_global = {}
  # We add the xm to keep track of the experiment.
  xm = model_dir.rstrip("/").split("/")[-1]
  logging.info("Evaluating xm experiment %s", xm)
  err_dict_global[xm] = {}

  # Loading the variables from the config file.
  variable_dict = utils.parse_vars_from_config_to_dict(config_eval)
  era5_variables = variable_dict["era5_variables"]
  lens2_variable_names = variable_dict["lens2_variable_names"]
  lens2_member_indexer_tuple = variable_dict["lens2_member_indexer_tuple"]

  num_sampling_steps = config_eval.get("num_sampling_steps", default=100)
  logging.info("Number of sampling steps %d", num_sampling_steps)
  overlap_days = config_eval.get("overlap_days", default=0)
  if overlap_days is None:
    overlap_days = 0
  if overlap_days < 0:
    raise ValueError(f"`overlap_days` must be >= 0, got {overlap_days}.")
  use_parallel_sampling = config_eval.get(
      "use_parallel_sampling", default=False
  )
  use_ema = config_eval.get("use_ema", default=False)
  time_chunk = config_eval.get("time_chunk", default=128)
  parallel_mode = overlap_days > 0 or use_parallel_sampling
  if (
      "use_parallel_sampling" in config_eval
      and not use_parallel_sampling
      and overlap_days > 0
  ):
    logging.warning(
        "`use_parallel_sampling=False` was set with `overlap_days=%d > 0`; "
        "parallel mode remains enabled. Also pass `--config.overlap_days=0` "
        "to use legacy `pmap` mode.",
        overlap_days,
    )
  if not parallel_mode and use_ema:
    raise ValueError(
        "`use_ema=True` is only supported in parallel sampling mode "
        "(`overlap_days > 0` or `use_parallel_sampling=True`)."
    )
  parallel_kwargs: dict[str, Any] = {}
  if parallel_mode:
    parallel_kwargs = dict(
        overlap_days=overlap_days,
        use_parallel_sampling=use_parallel_sampling,
        solver_type=config_eval.get("solver_type", default="rk4"),
        blend_mode=config_eval.get("blend_mode", default="uniform"),
        micro_batch_size=config_eval.get("micro_batch_size", default=1),
        max_segments_per_device=config_eval.get(
            "max_segments_per_device", default=None
        ),
        gather_slab_size=config_eval.get("gather_slab_size", default=8),
        use_ema=use_ema,
        cond_dtype=config_eval.get("cond_dtype", default="float32"),
        time_chunk=time_chunk,
    )
  elif "time_chunk" in config_eval:
    parallel_kwargs = dict(time_chunk=time_chunk)

  print("Indexers")
  print(lens2_member_indexer_tuple, flush=True)

  if tf.io.gfile.exists(workdir + "/err_dict.hdf5"):
    logging.info(
        "File %s already exists, reading from file", workdir + "/err_dict.hdf5"
    )
    err_dict_global.update(
        hdf5_utils.read_all_arrays_as_dict(workdir + "/err_dict.hdf5")
    )

  for model_dir_idx in model_dir_array:
    logging.info("Evaluating %s", model_dir_idx)
    xm, idx_exp = model_dir_idx.rstrip("/").split("/")[-2:]
    # if a given idx_exp is not in the dictionary, we create it as empty.
    err_dict_global.setdefault(xm, {})
    if idx_exp not in err_dict_global[xm]:
      err_dict_global[xm][idx_exp] = {}

    # Recall that lens2_member_indexer is a tuple of dictionaries.
    for index_member in lens2_member_indexer_tuple:

      path_zarr = (
          f"{workdir}/debiasing_lens2_to_era5_xm_{xm}_{idx_exp}_"
          f"{index_member}.zarr"
      )
      local_exists = sampling.run_rank0_checked(
          lambda p=path_zarr: tf.io.gfile.exists(p),
          f"validation_zarr_exists_{xm}_{idx_exp}_{index_member}",
      )
      if jax.process_count() > 1:
        zarr_exists = bool(
            multihost_utils.broadcast_one_to_all(np.asarray(bool(local_exists)))
        )
      else:
        zarr_exists = bool(local_exists)
      if zarr_exists:
        logging.info("File %s already exists, skipping", path_zarr)
      else:
        print("Evaluating on CMIP dataset indexer: ", index_member)
        err_dict_global[xm][idx_exp][index_member] = evaluation_pipeline(
            model_dir=model_dir_idx,
            config_eval=config_eval,
            workdir_path=workdir,
            date_range=date_range,
            batch_size_eval=batch_size_eval,
            variables=variables,
            lens2_member_indexer=(
                {"member": index_member},  # It needs to be a tuple.
            ),
            lens2_variable_names=lens2_variable_names,
            era5_variables=era5_variables,
            num_sampling_steps=num_sampling_steps,
            **parallel_kwargs,
        )

    # Save all the error into a file.
    logging.info("Saving the error dictionary")
    sampling.run_rank0_checked(
        lambda: hdf5_utils.save_array_dict(
            workdir + "/err_dict.hdf5", err_dict_global
        ),
        f"validation_err_dict_save_{xm}_{idx_exp}",
    )
    if jax.process_count() > 1:
      multihost_utils.sync_global_devices(
          f"validation_err_dict_saved_{xm}_{idx_exp}"
      )


if __name__ == "__main__":
  # Provide access to --jax_backend_target and --jax_xla_backend flags.
  jax.config.config_with_absl()
  handler = app.run
  handler(main)
