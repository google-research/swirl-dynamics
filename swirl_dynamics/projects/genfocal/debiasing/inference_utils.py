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

"""Utility functions for inference."""

from collections.abc import Mapping
import functools
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
from swirl_dynamics.lib.diffusion import unets
from swirl_dynamics.lib.solvers import ode as ode_solvers
from swirl_dynamics.projects.genfocal.debiasing import models as reflow_models
from swirl_dynamics.templates import models
from swirl_dynamics.templates import train_states


def extract_model_variables(
    trained_state: train_states.BasicTrainState,
    use_ema: bool = False,
) -> train_states.FrozenVariableDict:
  """Extracts Flax model variables from a restored train state.

  Supports both `BasicTrainState` and `ReFlowTrainState`, as well as Orbax
  restores where `ema_state` is materialized as a raw dictionary instead of an
  `optax.EmaState`.

  Args:
    trained_state: Restored train state containing model parameters.
    use_ema: If True, extracts EMA parameters from `trained_state.ema_state`.

  Returns:
    Frozen variable dictionary containing `"params"` and any `flax_mutables`.

  Raises:
    ValueError: If `use_ema=True` but `ema_state` is absent, `None`, missing
      the `'ema'` entry/attribute, or has `ema=None`.
  """
  if not use_ema:
    if trained_state.flax_mutables is None:
      return flax.core.freeze(dict(params=trained_state.params))
    return trained_state.model_variables

  ema_state: Any = getattr(trained_state, "ema_state", None)
  if ema_state is None:
    raise ValueError(
        "Requested `use_ema=True`, but `trained_state.ema_state` is None."
    )
  if isinstance(ema_state, Mapping):
    if "ema" not in ema_state:
      raise ValueError(
          "Requested `use_ema=True`, but `trained_state.ema_state` mapping is "
          f"missing key `'ema'` (keys={tuple(ema_state.keys())})."
      )
    ema_params = ema_state["ema"]
  elif hasattr(ema_state, "ema"):
    ema_params = ema_state.ema
  else:
    raise ValueError(
        "Requested `use_ema=True`, but `trained_state.ema_state` of type "
        f"`{type(ema_state).__name__}` has no `.ema` attribute."
    )
  if ema_params is None:
    raise ValueError(
        "Requested `use_ema=True`, but `trained_state.ema_state` has "
        "`ema=None`."
    )
  return flax.core.freeze(
      dict(params=ema_params, **(trained_state.flax_mutables or {}))
  )


def move_time_to_channel(
    input_array: jax.Array, time_chunk_size: int, time_to_channel: bool = True
) -> jax.Array:
  """Moves the time dimension to a new or the channel dimension.

  This function is used to reshape a sequence of samples to a batch of samples
  with a time dimension, into smaller subsequences of length time_chunk_size.
  If time_to_channel is True, the time dimension is moved to the channel
  dimension. Otherwise, it is added to another dimension between the batch and
  the spatial dimensions. The former is prefered when using a model with a
  two-dimensional topology, where the time dimension is aggregated in the
  channel dimension, whereas the latter is preferred when using a model with a
  three-dimensional topology, where the time dimension is not aggregated.

  Args:
    input_array: The input array to move the time dimension.
    time_chunk_size: The size of the time chunks in the batch.
    time_to_channel: Whether to move the time dimension to the channel dimension
      or add it to another dimension between the batch and the spatial
      dimensions.

  Returns:
    The input array with the time dimension moved to the channel dimension or a
    new dimension between the batch and the spatial dimensions.
  """
  if input_array.shape[0] % time_chunk_size != 0:
    raise ValueError("Batch dimension should be multiple a time chunk size.")

  new_chunk = input_array.shape[0] // time_chunk_size
  new_channel = input_array.shape[-1] * time_chunk_size

  # Shape: (new_chunk, time_chunk_size, lon, lat, channel)
  input_new = jnp.reshape(
      input_array, (new_chunk, time_chunk_size, *input_array.shape[1:])
  )

  if time_to_channel:
    # Shape: (new_chunk, lon, lat, channel, time_chunk_size)
    input_new = jnp.moveaxis(input_new, 1, -1)
    # Shape: (new_chunk, lon, lat, new_channel)
    input_new = jnp.reshape(input_new, (*input_new.shape[:-2], new_channel))

  return input_new


def move_channel_to_time(
    input_array: jax.Array, time_chunk_size: int, time_to_channel: bool = True
) -> jax.Array:
  """Moves the time dimension back to the batch dimension.

  Args:
    input_array: The input array to move the time dimension.
    time_chunk_size: The size of the time chunks in the batch.
    time_to_channel: Whether to move the time dimension back from the channel
      dimension or to squeeze the first two dimensions together.

  Returns:
    The input array with the time dimension moved back to the batch dimension.
    The output of this function is the inverse of the move_time_to_channel
    function.
  """
  new_chunk = input_array.shape[0] * time_chunk_size
  new_channel = input_array.shape[-1] // time_chunk_size

  if time_to_channel:
    # Shape: (batch, lon, lat, new_channel, time_chunk_size)
    input_new = jnp.reshape(
        input_array, (*input_array.shape[:-1], new_channel, time_chunk_size)
    )
    # Shape: (batch, time_chunk_size, lon, lat, new_channel)
    input_new = jnp.moveaxis(input_new, -1, 1)
    # Shape: (new_batch, lon, lat, new_channel)
    input_new = jnp.reshape(input_new, (new_chunk, *input_new.shape[2:]))
  else:
    input_new = jnp.reshape(input_array, (new_chunk, *input_array.shape[2:]))
  return input_new


def sampling_from_batch(
    batch: models.BatchType,
    model: reflow_models.ReFlowModel | reflow_models.ConditionalReFlowModel,
    trained_state: train_states.BasicTrainState,
    num_sampling_steps: int,
    time_chunk_size: int,
    time_to_channel: bool = False,
    reverse_flow: bool = False,
    use_jit_dynamics_fn: bool = False,
) -> jax.Array:
  """Sampling from a batch using a reflow model.

  Here the batch is expected to have the following keys:
    - x_0: The initial state of the ODE.
    - channel:mean: The normalized mean of the LENS2 input, which is fed to the
      model as a conditioning field.
    - channel:std:  The normalized standard deviation of the LENS2 input, which
      is fed to the model as a conditioning field.
    - output_mean: The mean of the output distribution.
    - output_std: The standard deviation of the output distribution.

  The output is expected to have the same shape as the input given by
  batch["x_0"].

  Args:
    batch: The batch to sample from.
    model: The model that encapsulates the flow model.
    trained_state: The trained state of the model.
    num_sampling_steps: The number of sampling steps for solving the ODE.
    time_chunk_size: The size of the time chunks in the batch.
    time_to_channel: Whether to move the time dimension to the channel
      dimension. Or just another dimension between the batch and the spatial
      dimensions.
    reverse_flow: Whether to use the reverse flow, i.e., integrate from 1 to 0,
      instead of 0 to 1.
    use_jit_dynamics_fn: Whether to use jax.jit on the dynamics function only.
      This is useful for using in a constrained memory environment, where
      jitting the full roll out may be too memory intensive.

  Returns:
    The sampled output.
  """
  # Checks the keys in the batch.
  if "channel:mean" not in batch or "channel:std" not in batch:
    raise ValueError("Batch does not contain the channel:mean or channel:std.")
  if "output_mean" not in batch or "output_std" not in batch:
    raise ValueError("Batch does not contain the output_mean or output_std.")
  if "x_0" not in batch:
    raise ValueError("Batch does not contain the x_0 field.")

  # Setting up the conditional ODE for the sampling.
  cond = {
      "channel:mean": move_time_to_channel(
          batch["channel:mean"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
      ),
      "channel:std": move_time_to_channel(
          batch["channel:std"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
      ),
  }

  # Sets up the vector field for the sampling. This is a temporal one in order
  # to easily compute the reverse flow.
  latent_dynamics_fn_tmp = ode_solvers.nn_module_to_dynamics(
      model.flow_model,
      autonomous=False,
      cond=cond,
      is_training=False,
  )

  # If we want to use the reverse flow, we need to change the sign of the
  # dynamics function and the evaluation time.
  if reverse_flow:
    latent_dynamics_fn = lambda x, t, params: -latent_dynamics_fn_tmp(
        x, 1.0 - t, params
    )
  else:
    latent_dynamics_fn = latent_dynamics_fn_tmp

  if use_jit_dynamics_fn:
    latent_dynamics_fn = jax.jit(latent_dynamics_fn)

  integrator = ode_solvers.RungeKutta4()
  integrate_fn = functools.partial(
      integrator,
      latent_dynamics_fn,
      tspan=jnp.arange(0.0, 1.0, 1.0 / num_sampling_steps),
      params=trained_state.model_variables,
  )

  # Running the integration. Then take the last state.
  out = integrate_fn(
      move_time_to_channel(batch["x_0"], time_chunk_size, time_to_channel)  # pyrefly: ignore[bad-argument-type]
  )[-1, :]

  # Denormalize the output according to output (ERA5) climatology.
  # In the case we use the reverse flow, the output is the LENS2 climatology.
  # Thus, it needs to be changed outside this function by modifying the
  # statistics.
  era5_std = move_time_to_channel(
      batch["output_std"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  era5_mean = move_time_to_channel(
      batch["output_mean"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  out = out * era5_std + era5_mean

  # Move the channel dimension to the time dimension if necessary.
  out = move_channel_to_time(out, time_chunk_size, time_to_channel)

  return out


def sampling_era5_to_era5_from_batch(
    batch: models.BatchType,
    model: reflow_models.ReFlowModel | reflow_models.ConditionalReFlowModel,
    trained_state: train_states.BasicTrainState,
    num_sampling_steps: int,
    time_chunk_size: int,
    dims_geopotential: tuple[int, ...],
    time_to_channel: bool = True,
) -> jax.Array:
  """Sampling from a batch using a reflow model.

  Here the batch is expected to have the following keys:
    - x_1: The initial state of the ODE corresponding to a normalized ERA5
      sample.
    - channel:mean: The normalized mean of the LENS2 input, which is fed to the
      model as a conditioning field.
    - channel:std:  The normalized standard deviation of the LENS2 input, which
      is fed to the model as a conditioning field.
    - output_mean: The mean of the output distribution.
    - output_std: The standard deviation of the output distribution.
    - input_mean: The mean (unnormalized) of the input distribution.
    - input_std: The standard deviation  (unnormalized) of the input
      distribution.

  The output is expected to have the same shape as the input given by
  batch["x_1"].

  Args:
    batch: The batch to sample from.
    model: The model that encapsulates the flow model.
    trained_state: The trained state of the model.
    num_sampling_steps: The number of sampling steps for solving the ODE.
    time_chunk_size: The size of the time chunks in the batch.
    dims_geopotential: The indices of the fields corresponding to the
      geopotentials. They needs to be normalized by the universal gravitational
      constant. This is necessary as ERA5 and LENS2 use different units for the
      geopotentials.
    time_to_channel: Whether to move the time dimension to the channel
      dimension. Or just another dimension between the batch and the spatial
      dimensions.

  Returns:
    The sampled output.
  """
  # Checks the keys in the batch.
  if "channel:mean" not in batch or "channel:std" not in batch:
    raise ValueError("Batch does not contain the channel:mean or channel:std.")
  if "input_mean" not in batch or "input_std" not in batch:
    raise ValueError("Batch does not contain the input_mean or input_std.")
  if "output_mean" not in batch or "output_std" not in batch:
    raise ValueError("Batch does not contain the output_mean or output_std.")
  if "x_1" not in batch:
    raise ValueError("Batch does not contain the x_1 field.")

  # Setting up the conditional ODE for the sampling.
  cond = {
      "channel:mean": move_time_to_channel(
          batch["channel:mean"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
      ),
      "channel:std": move_time_to_channel(
          batch["channel:std"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
      ),
  }

  # Extracts the (unnormalized) climatology for the input and output.
  lens2_std = move_time_to_channel(
      batch["input_std"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  lens2_mean = move_time_to_channel(
      batch["input_mean"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  era5_std = move_time_to_channel(
      batch["output_std"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  era5_mean = move_time_to_channel(
      batch["output_mean"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )

  latent_dynamics_fn = ode_solvers.nn_module_to_dynamics(
      model.flow_model,
      autonomous=False,
      cond=cond,
      is_training=False,
  )

  integrator = ode_solvers.RungeKutta4()
  integrate_fn = functools.partial(
      integrator,
      latent_dynamics_fn,
      tspan=jnp.arange(0.0, 1.0, 1.0 / num_sampling_steps),
      params=trained_state.model_variables,
  )

  # Denormalizes the input according to the output (ERA5) climatology and it
  # normalizes according to the input (LENS2) climatology.
  era5_norm_era5 = move_time_to_channel(
      batch["x_1"], time_chunk_size, time_to_channel  # pyrefly: ignore[bad-argument-type]
  )
  denorm = era5_norm_era5 * era5_std + era5_mean
  # Normalize by the universal gravitational constant the geopotentials.
  norm_factor_geo_pot = jnp.ones(
      (lens2_std.ndim - 1) * (1,) + (lens2_std.shape[-1],)
  )
  norm_factor_geo_pot = norm_factor_geo_pot.at[..., dims_geopotential].set(9.8)
  denorm = denorm / norm_factor_geo_pot
  # Normalize using the lens2 statistics.
  era5_norm_lens2 = (denorm - lens2_mean) / lens2_std

  # Running the integration. Then take the last state.
  out = integrate_fn(era5_norm_lens2)[-1, :]

  # Denormalize the output according to output (ERA5) Climatology.
  out = out * era5_std + era5_mean

  # Move the channel dimension to the time dimension.
  out = move_channel_to_time(out, time_chunk_size, time_to_channel)

  return out


def _as_tuple_or_scalar(val: Any) -> Any:
  """Converts JSON list sequences to hashable tuples for Flax modules."""
  if isinstance(val, list):
    return tuple(val)
  return val


def build_model_from_config(
    config: ml_collections.ConfigDict | Mapping[str, Any],
) -> reflow_models.ReFlowModel:
  """Builds the model from config file.

  This function is used to build the model from the config file as saved in the
  training step. This function will become obsolete once the code is migrated to
  fiddle, but we will keep it for now to be able to load the models saved in
  previous experiments.

  Args:
    config: The config file for the model as saved in the training step.

  Returns:
    The model as a ReflowModel or ConditionalReFlowModel.
  """

  # Adding the conditional embedding for the FILM layer.
  if config.get("conditional_embedding", False):
    print("Using conditional embedding")
    cond_embed_fn = unets.EmbConvMerge
  else:
    cond_embed_fn = None

  dtype = jnp.bfloat16 if config.get("bfloat16", False) else jnp.float32
  # Do not forward `cond_embed_dim`: neither `utils.build_model_from_config` nor
  # `projects/debiasing/rectified_flow/main_train_ens.py` forwards it during
  # training, so checkpoints always use the module default (128) even when
  # `config.json` records a different value.
  ffn_type = config.get("ffn_type", "dense")
  if ffn_type is None:
    ffn_type = "dense"
  num_channels = tuple(config["num_channels"])
  downsample_ratio = tuple(config["downsample_ratio"])
  resize_to_shape = config.get("resize_to_shape", None)
  if resize_to_shape is not None:
    resize_to_shape = tuple(resize_to_shape)

  if config.get("use_3d_model", False):
    print("Using 3D U-ViT model")
    flow_model = reflow_models.RescaledUnet3d(
        out_channels=config["out_channels"],
        num_channels=num_channels,
        downsample_ratio=downsample_ratio,
        num_blocks=config["num_blocks"],
        noise_embed_dim=config["noise_embed_dim"],
        padding=config["padding"],
        dropout_rate=config["dropout_rate"],
        use_spatial_attention=_as_tuple_or_scalar(
            config["use_spatial_attention"]
        ),
        use_temporal_attention=_as_tuple_or_scalar(
            config["use_temporal_attention"]
        ),
        resize_to_shape=resize_to_shape,
        use_position_encoding=config["use_position_encoding"],
        num_heads=config["num_heads"],
        normalize_qk=config["normalize_qk"],
        ffn_type=ffn_type,
        dtype=dtype,
        param_dtype=dtype,
    )
  else:
    print("Using 2D U-ViT model")
    use_attention = config["use_attention"]
    if not isinstance(use_attention, bool):
      raise ValueError(
          "2D `RescaledUnet` requires a boolean `use_attention`, got "
          f"{use_attention!r} ({type(use_attention).__name__})."
      )
    flow_model = reflow_models.RescaledUnet(
        out_channels=config["out_channels"],
        num_channels=num_channels,
        downsample_ratio=downsample_ratio,
        num_blocks=config["num_blocks"],
        noise_embed_dim=config["noise_embed_dim"],
        padding=config["padding"],
        dropout_rate=config["dropout_rate"],
        use_attention=use_attention,
        resize_to_shape=resize_to_shape,
        use_position_encoding=config["use_position_encoding"],
        num_heads=config["num_heads"],
        cond_embed_fn=cond_embed_fn,
        normalize_qk=config["normalize_qk"],
        dtype=dtype,
        param_dtype=dtype,
    )

  # Building the model. By default the input shape doesn't include the batch
  # dimension, wheres the input_shapes in the config file includes a dummy batch
  # dimension of size 1.
  input_shape = tuple(config["input_shapes"][0][1:])
  model = reflow_models.ConditionalReFlowModel(
      input_shape=input_shape,
      cond_shape={
          "channel:mean": input_shape,
          "channel:std": input_shape,
      },
      flow_model=flow_model,
  )

  return model
