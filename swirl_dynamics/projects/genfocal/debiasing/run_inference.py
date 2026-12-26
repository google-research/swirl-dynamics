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

r"""The entry point for running inference loops with climatology.

In this case we suppose that we have a model trained with climatology and
contiguous time chunks, which are embedded either in an additional dimension or
in the channel dimension.

In addition, we add a checkpointing mechanism to save the intermediate results
of the inference loop. This is useful for long running inference loops, which
might be interrupted for various reasons (e.g. preemption).
"""

import functools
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
from swirl_dynamics.projects.genfocal.debiasing import inference_utils
from swirl_dynamics.projects.genfocal.debiasing import sampling
from swirl_dynamics.projects.genfocal.debiasing import trainers
from swirl_dynamics.projects.genfocal.debiasing import utils
import tensorflow as tf
import xarray as xr


FLAGS = flags.FLAGS

flags.DEFINE_string("model_dir", None, "Directory to store model data.")
flags.DEFINE_string("workdir", None, "Directory to store model data.")

config_flags.DEFINE_config_file(
    "config",
    None,
    "File path to the training hyperparameter configuration.",
    lock_config=True,
)


def _extract_checkpoint_step(trained_state: Any) -> int | None:
  """Extracts an integer checkpoint step from `trained_state`, if present."""
  step = getattr(trained_state, "step", None)
  if step is None:
    return None
  if isinstance(step, jax.Array) and not step.is_fully_addressable:
    if not step.addressable_shards:
      return None
    step = step.addressable_data(0)
  arr = np.asarray(step)
  return None if arr.size == 0 else int(arr.reshape(-1)[0])


def inference_pipeline(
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
        "temperature",
        "specific_humidity",
        "mean_sea_level_pressure",
        "wind_speed",
    ),
    num_sampling_steps: int = 100,
    reverse_flow: bool = False,
    overlap_days: int = 0,
    use_parallel_sampling: bool = False,
    solver_type: sampling.SolverType = "rk4",
    blend_mode: sampling.BlendMode = "uniform",
    micro_batch_size: int = 1,
    max_segments_per_device: int | None = None,
    gather_slab_size: int = 8,
    use_ema: bool = False,
    cond_dtype: Any = jnp.float32,
    store_path: str | None = None,
    time_chunk: int = 128,
) -> dict[str, np.ndarray]:
  """The evaluation pipeline.

  This function is used to run the inference pipeline. It loads the model,
  builds the dataloader (or parallel time-coherent MultiFlow sampler when
  `overlap_days > 0` or `use_parallel_sampling=True`), runs the inference loop,
  and saves intermediate checkpoints (and optionally streams directly to Zarr).

  Args:
    model_dir: The directory with the model to infer.
    config_eval: The config file for the evaluation.
    workdir_path: The path to the work directory for saving the checkpoints.
    lens2_member_indexer: The member indexer for the LENS2 dataset.
    lens2_variable_names: The names of the variables in the LENS2 dataset.
    era5_variables: The names of the variables in the ERA5 dataset.
    date_range: The date range for the evaluation.
    verbose: Whether to print the config file.
    batch_size_eval: The batch size for the evaluation (legacy `pmap` mode).
    variables: Names of physical fields.
    num_sampling_steps: The number of sampling steps for solving the ODE.
    reverse_flow: Whether to reverse the flow. If True, it debiases ERA5 to
      LENS2. If False, it debiases LENS2 to ERA5.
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
    store_path: Optional Zarr path for direct chunk-aligned streaming in
      parallel mode.
    time_chunk: Zarr time chunk size when `store_path` is provided.

  Returns:
    A dictionary with `"time_stamps"` and `"output_array"` (unless `store_path`
    is set in parallel mode, in which case `"time_stamps"` is returned after
    streaming directly to `store_path`).
  """
  del verbose  # Not used for now.

  if overlap_days is None:
    overlap_days = 0
  if overlap_days < 0:
    raise ValueError(f"`overlap_days` must be >= 0, got {overlap_days}.")
  parallel_mode = overlap_days > 0 or use_parallel_sampling
  if not parallel_mode:
    if use_ema:
      raise ValueError(
          "`use_ema=True` is only supported in parallel sampling mode "
          "(`overlap_days > 0` or `use_parallel_sampling=True`)."
      )
    if store_path is not None:
      raise ValueError(
          "`store_path` is only supported in parallel sampling mode "
          "(`overlap_days > 0` or `use_parallel_sampling=True`)."
      )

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

  # Checks the shapes of the inputs and the channels.
  utils.checks_input_shapes(config.input_shapes, config.out_channels)

  logging.info("Building the model")
  model = inference_utils.build_model_from_config(config)

  try:
    trained_state = trainers.TrainState.restore_from_orbax_ckpt(
        f"{model_dir}/checkpoints", step=None
    )
  except FileNotFoundError:
    print(f"Could not load checkpoint from {model_dir}/checkpoints.")
    return {}
  logging.info("Model loaded")

  if parallel_mode:
    logging.info(
        "Running time-coherent parallel MultiFlow debiasing "
        "(global_devices=%d, local_devices=%d, overlap_days=%d, solver=%s, "
        "blend=%s, micro_batch=%d, max_k=%s).",
        jax.device_count(),
        num_devices,
        overlap_days,
        solver_type,
        blend_mode,
        micro_batch_size,
        max_segments_per_device,
    )
    segment_length = int(config.time_batch_size)
    input_loader = sampling.DebiasingInputLoader.from_configs(
        config=config,
        config_eval=config_eval,
        lens2_member_indexer=lens2_member_indexer,
        lens2_variable_names=lens2_variable_names,
        era5_variables=era5_variables,
        date_range=date_range,
        reverse_flow=reverse_flow,
        load_target=False,
        max_lookahead_days=max(0, segment_length - 1),
    )
    model_variables = inference_utils.extract_model_variables(
        trained_state, use_ema=use_ema
    )
    default_time_to_channel = not bool(config.get("use_3d_model", False))
    time_to_channel = config.get("time_to_channel", None)
    if time_to_channel is None:
      time_to_channel = default_time_to_channel
    ckpt_step = _extract_checkpoint_step(trained_state)
    model_identity = json.dumps(
        {
            "model_dir": model_dir.rstrip("/"),
            "checkpoint_step": ckpt_step,
            "use_ema": bool(use_ema),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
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
        reverse_flow=reverse_flow,
        micro_batch_size=micro_batch_size,
        max_segments_per_device=max_segments_per_device,
        gather_slab_size=gather_slab_size,
        cond_dtype=cond_dtype,
        model_identity=model_identity,
    )
    model_parts = [p for p in model_dir.rstrip("/").split("/") if p]
    model_tag = "_".join(model_parts[-2:]) if model_parts else "model"
    direction_prefix = "era5_to_lens2" if reverse_flow else "lens2_to_era5"
    run_hash = sampler.checkpoint_fingerprint[:12]
    ckpt_dir = osp.join(
        workdir_path,
        "window_checkpoints",
        f"{direction_prefix}_{model_tag}_{input_loader.member_name}_{run_hash}",
    )
    if store_path is not None:
      sampler.generate_and_save(
          store_path=store_path,
          variables=variables,
          time_chunk=time_chunk,
          checkpoint_dir=ckpt_dir,
          member_tag=input_loader.member_name,
      )
      return {"time_stamps": input_loader.time_coords}
    return sampler.sample_trajectory(
        checkpoint_dir=ckpt_dir,
        member_tag=input_loader.member_name,
    )

  sampling_from_batch_partial = functools.partial(
      inference_utils.sampling_from_batch,
      model=model,
      trained_state=trained_state,
      num_sampling_steps=num_sampling_steps,
      time_chunk_size=config.time_batch_size,  # This is the time chunk size.
      time_to_channel=config.get("time_to_channel", default=True),
      reverse_flow=reverse_flow,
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
      regime="test" if not reverse_flow else "eval",
  )

  output_list = []
  time_stamps = []

  # TODO: These are hardcoded for now. To be changed.
  n_lon = 240
  n_lat = 121
  n_field = len(variables)
  # We can debias either LENS2 to ERA5 or ERA5 to LENS2, by reversing the flow.
  if reverse_flow:
    par_keys = {
        "channel:mean": "channel:mean",
        "channel:std": "channel:std",
        "output_mean": "input_mean",
        "output_std": "input_std",
        "x_0": "x_1",
    }
  else:
    par_keys = {
        "channel:mean": "channel:mean",
        "channel:std": "channel:std",
        "output_mean": "output_mean",
        "output_std": "output_std",
        "x_0": "x_0",
    }

  logging.info("Batch size per device: %d", batch_size_eval)

  # Running the inference loop.
  for ii, batch in enumerate(eval_dataloader):

    logging.info("Iteration: %d", ii)

    # Saves the time stamps, regardless of whether the checkpoint exists or not.
    time_stamps.append(batch["input_time_stamp"])

    # Check if the sample already exists in a checkpoint file. If so, skip.
    path_checkpoint = f"{workdir_path}/checkpoint_{ii}.hdf5"
    if tf.io.gfile.exists(path_checkpoint):
      logging.info("Checkpoint %s already exists, skipping", path_checkpoint)
      saved_dict = hdf5_utils.read_all_arrays_as_dict(path_checkpoint)
      output_list.append(saved_dict["samples"])
      continue

    # Extractin only the fiekds that are needed for the parallel sampling.
    batch_par = {key1: batch[key2] for key1, key2 in par_keys.items()}
    # Reshaping the batch to be compatible with the parallel sampling function.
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

    # Saving the current output to disk as a checkpoint.
    dict_to_save = dict(
        samples=samples,
    )
    hdf5_utils.save_array_dict(path_checkpoint, dict_to_save)

    output_list.append(samples)

  # Concatenating the output and the time stamps.
  output_array = np.concatenate(output_list, axis=0)
  time_stamps = np.concatenate(time_stamps, axis=0).reshape((-1,))

  data_dict = dict(
      time_stamps=time_stamps,
      output_array=output_array,
  )

  return data_dict


def main(argv):
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  # Gets the regular config file here.
  config = FLAGS.config
  model_dir = config.model_dir
  date_range = config.date_range
  batch_size_eval = config.batch_size_eval
  variables = config.variables
  reverse_flow = config.get("reverse_flow", default=False)

  # Only 0-th process creates `workdir` and writes `config.json` to avoid race
  # conditions; broadcast status so peers fail together instead of hanging.
  workdir = FLAGS.workdir

  def _write_config() -> None:
    if not tf.io.gfile.exists(workdir):
      tf.io.gfile.makedirs(workdir)
    with tf.io.gfile.GFile(
        name=osp.join(workdir, "config.json"), mode="w"
    ) as f:
      conf_json = config.to_json_best_effort()
      if isinstance(conf_json, str):  # Sometimes `.to_json()` returns string
        conf_json = json.loads(conf_json)
      json.dump(conf_json, f)

  sampling.run_rank0_checked(_write_config, "inference_write_config")

  tf.config.experimental.set_visible_devices([], "GPU")

  ## Use the for loop here.
  logging.info("Evaluating %s", model_dir)

  lens2_variable_names = config.get("lens2_variable_names")
  lens2_member_indexer = config.get("lens2_member_indexer")
  era5_variables = config.get("era5_variables")
  if None in (era5_variables, lens2_variable_names, lens2_member_indexer):
    raise ValueError(
        "ERA5 variables, LENS2 variable names and LENS2 member "
        "indexer should all be specified in the config file."
    )

  # This is necessary due to ConfigDict issues with nested containers.
  if isinstance(era5_variables, ml_collections.ConfigDict):
    era5_variables = era5_variables.to_dict()

  num_sampling_steps = config.get("num_sampling_steps", default=100)
  logging.info("Using %d discretization steps.", num_sampling_steps)
  overlap_days = config.get("overlap_days", default=0)
  if overlap_days is None:
    overlap_days = 0
  if overlap_days < 0:
    raise ValueError(f"`overlap_days` must be >= 0, got {overlap_days}.")
  use_parallel_sampling = config.get("use_parallel_sampling", default=False)
  solver_type = config.get("solver_type", default="rk4")
  blend_mode = config.get("blend_mode", default="uniform")
  micro_batch_size = config.get("micro_batch_size", default=1)
  max_segments_per_device = config.get("max_segments_per_device", default=None)
  gather_slab_size = config.get("gather_slab_size", default=8)
  use_ema = config.get("use_ema", default=False)
  cond_dtype = config.get("cond_dtype", default="float32")
  time_chunk = config.get("time_chunk", default=128)
  parallel_mode = overlap_days > 0 or use_parallel_sampling
  if (
      "use_parallel_sampling" in config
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

  for lens2_indexer in lens2_member_indexer:
    logging.info("Evaluating on CMIP dataset indexer: %s", lens2_indexer)
    index_member = lens2_indexer

    # Changing the prefix path depending on whether we are debiasing LENS2 to
    # ERA5 or vice versa.
    prefix_path = "era5_to_lens2" if reverse_flow else "lens2_to_era5"

    # Completed output stores are skipped strictly by `path_zarr` before
    # restoring the checkpoint (preserving legacy filenames and avoiding
    # unnecessary checkpoint reads). Use a fresh `workdir` when changing run
    # settings or advancing checkpoints within the same `model_dir`.
    path_zarr = f"{workdir}/debiasing_{prefix_path}_{index_member}.zarr"

    local_exists = sampling.run_rank0_checked(
        lambda p=path_zarr: (
            sampling.is_zarr_complete(p)
            if parallel_mode
            else tf.io.gfile.exists(p)
        ),
        f"inference_zarr_exists_{index_member}",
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
      parallel_kwargs: dict[str, Any] = {}
      if parallel_mode:
        parallel_kwargs = dict(
            overlap_days=overlap_days,
            use_parallel_sampling=use_parallel_sampling,
            solver_type=solver_type,
            blend_mode=blend_mode,
            micro_batch_size=micro_batch_size,
            max_segments_per_device=max_segments_per_device,
            gather_slab_size=gather_slab_size,
            use_ema=use_ema,
            cond_dtype=cond_dtype,
            store_path=path_zarr,
            time_chunk=time_chunk,
        )
      # Runs the inference pipeline on a single LENS2 member.
      data_dict = inference_pipeline(
          model_dir=model_dir,
          config_eval=config,
          workdir_path=workdir,
          date_range=date_range,
          batch_size_eval=batch_size_eval,
          variables=variables,
          lens2_member_indexer=(
              {"member": lens2_indexer},  # It needs to be a tuple.
          ),
          lens2_variable_names=lens2_variable_names,
          era5_variables=era5_variables,
          num_sampling_steps=num_sampling_steps,
          reverse_flow=reverse_flow,
          **parallel_kwargs,
      )

      if not parallel_mode and data_dict:

        def _save_legacy_zarr(out_dict=data_dict, out_path=path_zarr) -> None:
          logging.info("Saving data in Zarr format")

          print(f"Shape of time stamps {out_dict['time_stamps'].shape}")

          # TODO: Add the variable names to the zarr file here.
          ds = {}
          ds["reflow"] = xr.DataArray(
              out_dict["output_array"],
              dims=["time", "longitude", "latitude", "variables"],
              coords={"time": out_dict["time_stamps"]},
          )

          ds = xr.Dataset(ds)
          ds = ds.chunk({
              "time": time_chunk,
              "longitude": -1,
              "latitude": -1,
              "variables": -1,
          })
          ds.to_zarr(out_path)
          logging.info("Data saved in Zarr format in %s", out_path)

        sampling.run_rank0_checked(
            _save_legacy_zarr, f"inference_legacy_zarr_save_{index_member}"
        )


if __name__ == "__main__":
  # Provide access to --jax_backend_target and --jax_xla_backend flags.
  jax.config.config_with_absl()
  handler = app.run
  handler(main)
