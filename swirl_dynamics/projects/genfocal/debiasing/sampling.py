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

"""Parallel time-coherent MultiFlow sampling for GenFocal debiasing.

This module implements Hierarchical Sharded MultiFlow for long-horizon
time-coherent climate debiasing with Rectified Flow models (`RescaledUnet3d`
and `RescaledUnet`).

Unlike the super-resolution sampler (`super_resolution/sampling.py`), which
assigns one segment per device and runs stochastic/exponential diffusion steps,
climate debiasing must integrate a deterministic ODE (`dX/dt = v_theta(X, t;
c)`)
over multi-year to 140-year daily horizons (tens of thousands of days) on a
fixed accelerator mesh of `D` devices.

To achieve exact temporal coherence across arbitrary horizons, this sampler:
  1. Partitions the timeline into `M` overlapping `L`-day segments with overlap
     `O` (`0 <= O <= L // 2`, stride `S = L - O`) and shards `K >= 1`
     contiguous segments per device (`M <= D * K`).
  2. Projects the stage velocity field onto the temporal consensus subspace at
     every explicit Runge-Kutta stage (`euler`, `heun`, `rk4`) via fused
     intra-device blending and nearest-neighbor ring `jax.lax.ppermute` inside
     `jax.shard_map`, preserving exact overlap agreement across all ODE steps.
  3. Evaluates local segments in micro-batches via `jax.lax.scan` while looking
     up daily climatology conditioning from replicated `(366, lon, lat, C)`
     tables indexed by day-of-year, keeping memory independent of horizon.
  4. Optionally splits unbounded horizons into aligned super-windows coupled by
     causal left-boundary velocity pinning (window `w` pins its left overlap
     to window `w - 1`'s recorded stage velocities, guaranteeing exact `C^0`
     boundary continuity as a one-way causal approximation to single-window
     bidirectional MultiFlow), with multi-host-safe HDF5 window checkpointing
     and chunk-aligned incremental Zarr writes.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import importlib
import math
from typing import Any, Literal

from absl import logging
import dask.array as da
from etils import epath
import flax.linen as nn
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import ml_collections
import numpy as np
from swirl_dynamics.data import hdf5_utils
from swirl_dynamics.projects.genfocal.debiasing import dataloaders
import xarray as xr
import xarray_tensorstore as xrts

Array = jax.Array
P = jax.sharding.PartitionSpec
BlendMode = Literal["uniform", "linear", "cosine"]
SolverType = Literal["euler", "heun", "rk4"]
FlowFn = Callable[[Array, Array, Mapping[str, Array], Any], Array]

_SOLVER_STAGES: dict[SolverType, int] = {
    "euler": 1,
    "heun": 2,
    "rk4": 4,
}

# Slab size (days) for in-place climatology normalization / denormalization so
# 140-year single-window runs do not allocate full-horizon fancy-index copies.
_NORM_SLAB_DAYS = 256

filesys = epath.backend.tf_backend


def _make_segment_mesh(devices: Sequence[jax.Device]) -> jax.sharding.Mesh:
  """Builds a 1D `'segment'` mesh compatible across JAX versions."""
  if hasattr(jax, "make_mesh") and hasattr(jax.sharding, "AxisType"):
    return jax.make_mesh(
        (len(devices),),
        ("segment",),
        axis_types=(jax.sharding.AxisType.Auto,),
        devices=devices,
    )
  return jax.sharding.Mesh(np.array(devices), ("segment",))


def _shard_map(
    fn: Callable[..., Any],
    *,
    mesh: jax.sharding.Mesh,
    in_specs: Any,
    out_specs: Any,
) -> Callable[..., Any]:
  """Wraps `jax.shard_map` with fallback for older JAX (< 0.8.0)."""
  if hasattr(jax, "shard_map"):
    return jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=True,
    )
  exp_shard_map = importlib.import_module("jax.experimental.shard_map")
  return exp_shard_map.shard_map(
      fn,
      mesh=mesh,
      in_specs=in_specs,
      out_specs=out_specs,
      check_rep=True,
  )


# ---------------------------------------------------------------------------
# Section 1: Geometry, Blending, & MultiFlow Core Primitives
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SegmentLayout:
  """Geometry of overlapping temporal segments sharded across devices.

  Attributes:
    total_days: Requested number of unpadded output days `N`.
    segment_length: Fixed temporal window length `L` expected by the flow model.
    overlap_days: Number of overlapping days `O` between adjacent segments.
    num_devices: Number of devices `D` in the 1D `"segment"` mesh.
    micro_batch_size: Local micro-batch size `B_m` dividing
      `segments_per_device`.
    stride: Step between consecutive segment starts, `S = L - O`.
    num_active_segments: Number of active segments `M` covering `total_days`.
    padded_days: Padded timeline length `(M - 1) * S + L >= total_days`.
    pad_right: Number of right-padded days `padded_days - total_days`.
    segments_per_device: Local shard slot count `K` (multiple of `B_m`).
  """

  total_days: int
  segment_length: int
  overlap_days: int
  num_devices: int
  micro_batch_size: int
  stride: int
  num_active_segments: int
  padded_days: int
  pad_right: int
  segments_per_device: int

  @property
  def total_slots(self) -> int:
    """Total allocated segment slots `D * K >= num_active_segments`."""
    return self.num_devices * self.segments_per_device


@dataclasses.dataclass(frozen=True)
class SuperWindowSpec:
  """Specification for one super-window in a bounded-memory rollout.

  Attributes:
    window_idx: Zero-based super-window index.
    start_day: Starting index in the global timeline (`0..total_days - 1`).
    window_days: Number of unpadded days solved by this window.
    emit_offset_in_window: Leading days already written by the previous window
      (`0` for window 0, `overlap_days` for subsequent windows).
    global_write_start: Inclusive start index in the global output timeline.
    global_write_end: Exclusive end index in the global output timeline.
    layout: `SegmentLayout` for this window.
    apply_left_pin: Whether to pin segment 0's left overlap to the previous
      window's recorded consolidated stage velocities.
    record_right_pin: Whether to record the last active segment's right overlap
      stage velocities for the next window.
  """

  window_idx: int
  start_day: int
  window_days: int
  emit_offset_in_window: int
  global_write_start: int
  global_write_end: int
  layout: SegmentLayout
  apply_left_pin: bool
  record_right_pin: bool


def compute_segment_layout(
    total_days: int,
    segment_length: int,
    overlap_days: int,
    num_devices: int,
    micro_batch_size: int = 1,
    fixed_segments_per_device: int | None = None,
) -> SegmentLayout:
  """Computes and validates a sharded overlapping segment layout.

  Args:
    total_days: Number of days `N >= 1` to cover.
    segment_length: Fixed temporal length `L >= 1` expected by the flow model.
    overlap_days: Overlap `O` between consecutive segments (`0 <= O <= L // 2`).
    num_devices: Number of mesh devices `D >= 1`.
    micro_batch_size: Local micro-batch size `B_m >= 1` scanned per device.
    fixed_segments_per_device: Optional fixed `K` per device (must be `>=
      aligned_k` and divisible by `micro_batch_size`) to keep static XLA shapes
      across super-windows.

  Returns:
    Validated `SegmentLayout`.
  """
  if segment_length < 1:
    raise ValueError(f"`segment_length` must be >= 1, got {segment_length}.")
  if overlap_days < 0 or overlap_days > segment_length // 2:
    raise ValueError(
        f"`overlap_days` ({overlap_days}) must satisfy "
        f"0 <= overlap_days <= segment_length // 2 ({segment_length // 2})."
    )
  if total_days < 1:
    raise ValueError(f"`total_days` must be >= 1, got {total_days}.")
  if num_devices < 1:
    raise ValueError(f"`num_devices` must be >= 1, got {num_devices}.")
  if micro_batch_size < 1:
    raise ValueError(
        f"`micro_batch_size` must be >= 1, got {micro_batch_size}."
    )

  stride = segment_length - overlap_days
  num_active = math.ceil(max(0, total_days - segment_length) / stride) + 1
  padded_days = (num_active - 1) * stride + segment_length
  pad_right = padded_days - total_days

  min_k = math.ceil(num_active / num_devices)
  aligned_k = math.ceil(min_k / micro_batch_size) * micro_batch_size
  if fixed_segments_per_device is not None:
    if fixed_segments_per_device < aligned_k:
      raise ValueError(
          f"`fixed_segments_per_device` ({fixed_segments_per_device}) is "
          f"smaller than required ({aligned_k})."
      )
    if fixed_segments_per_device % micro_batch_size != 0:
      raise ValueError(
          f"`fixed_segments_per_device` ({fixed_segments_per_device}) must be "
          f"divisible by `micro_batch_size` ({micro_batch_size})."
      )
    segs_per_device = fixed_segments_per_device
  else:
    segs_per_device = aligned_k

  return SegmentLayout(
      total_days=total_days,
      segment_length=segment_length,
      overlap_days=overlap_days,
      num_devices=num_devices,
      micro_batch_size=micro_batch_size,
      stride=stride,
      num_active_segments=num_active,
      padded_days=padded_days,
      pad_right=pad_right,
      segments_per_device=segs_per_device,
  )


def compute_window_plan(
    total_days: int,
    segment_length: int,
    overlap_days: int,
    num_devices: int,
    micro_batch_size: int = 1,
    max_segments_per_device: int | None = None,
) -> list[SuperWindowSpec]:
  """Computes a single-window or super-windowed execution plan.

  When `max_segments_per_device` is `None` or large enough to cover the entire
  timeline in one shot, returns a single exact global MultiFlow window.
  Otherwise, partitions the timeline into overlapping super-windows that share
  the exact static shard shape `(D, max_segments_per_device, L, H, W, C)` so
  XLA compiles once across all windows (including a shorter tail window).

  Args:
    total_days: Total days `N` to debias.
    segment_length: Fixed temporal length `L` of the model.
    overlap_days: Overlap `O` between consecutive segments (`0 <= O <= L // 2`).
    num_devices: Number of mesh devices `D`.
    micro_batch_size: Local micro-batch size `B_m`.
    max_segments_per_device: Optional cap `K_max` on segments per device per
      super-window. Must be a positive multiple of `micro_batch_size`.

  Returns:
    Ordered list of `SuperWindowSpec` partitioning `[0, total_days)`.
  """
  full_layout = compute_segment_layout(
      total_days=total_days,
      segment_length=segment_length,
      overlap_days=overlap_days,
      num_devices=num_devices,
      micro_batch_size=micro_batch_size,
  )
  if max_segments_per_device is None:
    return [
        SuperWindowSpec(
            window_idx=0,
            start_day=0,
            window_days=total_days,
            emit_offset_in_window=0,
            global_write_start=0,
            global_write_end=total_days,
            layout=full_layout,
            apply_left_pin=False,
            record_right_pin=False,
        )
    ]

  if max_segments_per_device < 1:
    raise ValueError(
        "`max_segments_per_device` must be >= 1, got "
        f"{max_segments_per_device}."
    )
  if max_segments_per_device % micro_batch_size != 0:
    raise ValueError(
        f"`max_segments_per_device` ({max_segments_per_device}) must be "
        f"divisible by `micro_batch_size` ({micro_batch_size})."
    )

  window_segments = num_devices * max_segments_per_device
  if full_layout.num_active_segments <= window_segments:
    return [
        SuperWindowSpec(
            window_idx=0,
            start_day=0,
            window_days=total_days,
            emit_offset_in_window=0,
            global_write_start=0,
            global_write_end=total_days,
            layout=full_layout,
            apply_left_pin=False,
            record_right_pin=False,
        )
    ]

  stride = segment_length - overlap_days
  window_step = window_segments * stride
  full_window_days = window_step + overlap_days

  plan: list[SuperWindowSpec] = []
  start_day = 0
  window_idx = 0
  while True:
    remaining = total_days - start_day
    is_last = remaining <= full_window_days
    window_days = remaining if is_last else full_window_days
    layout = compute_segment_layout(
        total_days=window_days,
        segment_length=segment_length,
        overlap_days=overlap_days,
        num_devices=num_devices,
        micro_batch_size=micro_batch_size,
        fixed_segments_per_device=max_segments_per_device,
    )
    emit_offset = 0 if window_idx == 0 else overlap_days
    global_write_start = start_day + emit_offset
    global_write_end = start_day + window_days
    plan.append(
        SuperWindowSpec(
            window_idx=window_idx,
            start_day=start_day,
            window_days=window_days,
            emit_offset_in_window=emit_offset,
            global_write_start=global_write_start,
            global_write_end=global_write_end,
            layout=layout,
            apply_left_pin=(window_idx > 0 and overlap_days > 0),
            record_right_pin=(not is_last and overlap_days > 0),
        )
    )
    if is_last:
      break
    start_day += window_step
    window_idx += 1

  return plan


def make_blend_weights(
    overlap_days: int, blend_mode: BlendMode = "uniform"
) -> Array:
  """Returns right-segment overlap blend weights of shape `(O, 1, 1, 1)`.

  For each overlap index `i` in `0..O-1`, the consolidated velocity is
  `(1 - alpha[i]) * v_left[L - O + i] + alpha[i] * v_right[i]`.

  Args:
    overlap_days: Number of overlapping days `O >= 0`.
    blend_mode: Blending profile across the overlap window: `"uniform"` (`0.5`),
      `"linear"` (`(i + 1) / (O + 1)`), or `"cosine"` (raised cosine).

  Returns:
    `float32` JAX array of shape `(O, 1, 1, 1)`.
  """
  if overlap_days < 0:
    raise ValueError(f"`overlap_days` must be >= 0, got {overlap_days}.")
  if overlap_days == 0:
    return jnp.zeros((0, 1, 1, 1), dtype=jnp.float32)

  idx = jnp.arange(1, overlap_days + 1, dtype=jnp.float32)
  if blend_mode == "uniform":
    alpha = jnp.full((overlap_days,), 0.5, dtype=jnp.float32)
  elif blend_mode == "linear":
    alpha = idx / float(overlap_days + 1)
  elif blend_mode == "cosine":
    alpha = 0.5 * (1.0 - jnp.cos(jnp.pi * idx / float(overlap_days + 1)))
  else:
    raise ValueError(
        f"Unsupported `blend_mode`: {blend_mode!r}. "
        "Expected one of ('uniform', 'linear', 'cosine')."
    )
  return alpha[:, None, None, None]


def consolidate_overlaps(
    v: Array,
    overlap_days: int,
    blend_weights: Array | np.ndarray,
    num_active_segments: Array,
    *,
    apply_left_pin: Array | None = None,
    left_pin: Array | None = None,
) -> Array:
  """Projects sharded local velocities onto the temporal consensus subspace.

  Must be invoked inside `jax.shard_map` with mesh axis `"segment"`. Both
  adjacent copies of every overlap pair evaluate the identical floating-point
  expression `(1 - w) * left + w * right`, guaranteeing bit-for-bit overlap
  agreement and invariance to device count `D`.

  Args:
    v: Local velocity shard of shape `(K, L, H, W, C)`.
    overlap_days: Static overlap `O` satisfying `0 <= O <= L // 2`.
    blend_weights: Right-segment weights of shape `(O, 1, 1, 1)`.
    num_active_segments: Traced `int32` scalar giving active segment count `M`.
    apply_left_pin: Optional traced `bool` scalar enabling left-boundary pin.
    left_pin: Optional replicated `(O, H, W, C)` velocity pinned to segment 0.

  Returns:
    Consolidated local velocity shard of shape `(K, L, H, W, C)`.
  """
  if v.ndim != 5:
    raise ValueError(
        f"`v` must be 5D `(K, L, H, W, C)`, got shape {v.shape}."
    )
  if overlap_days < 0 or overlap_days > v.shape[1] // 2:
    raise ValueError(
        f"`overlap_days` ({overlap_days}) must satisfy "
        f"0 <= overlap_days <= v.shape[1] // 2 ({v.shape[1] // 2})."
    )
  if overlap_days == 0:
    return v
  if blend_weights.shape != (overlap_days, 1, 1, 1):
    raise ValueError(
        f"`blend_weights` must have shape {(overlap_days, 1, 1, 1)}, got "
        f"{blend_weights.shape}."
    )

  k_local = v.shape[0]
  n_devices = jax.lax.axis_size("segment")
  dev_idx = jax.lax.axis_index("segment")
  w_right = jnp.asarray(blend_weights, dtype=v.dtype)
  w_left = jnp.asarray(1.0, dtype=v.dtype) - w_right

  # Step 1: Intra-device boundary consolidation (disjoint from shard edges).
  if k_local > 1:
    global_k = dev_idx * k_local + jnp.arange(k_local - 1, dtype=jnp.int32)
    pair_valid = (global_k + 1) < num_active_segments
    pair_mask = pair_valid[:, None, None, None, None]
    merged_local = (
        w_left[None] * v[:-1, -overlap_days:]
        + w_right[None] * v[1:, :overlap_days]
    )
    v = v.at[:-1, -overlap_days:].set(
        jnp.where(pair_mask, merged_local, v[:-1, -overlap_days:])
    )
    v = v.at[1:, :overlap_days].set(
        jnp.where(pair_mask, merged_local, v[1:, :overlap_days])
    )

  # Step 2: Inter-device ring ppermute consolidation on shard boundaries.
  if n_devices > 1:
    rhs = jax.lax.ppermute(
        v[0, :overlap_days],
        axis_name="segment",
        perm=[(j, (j - 1) % n_devices) for j in range(n_devices)],
    )
    lhs = jax.lax.ppermute(
        v[-1, -overlap_days:],
        axis_name="segment",
        perm=[(j, (j + 1) % n_devices) for j in range(n_devices)],
    )
    has_right = (dev_idx < n_devices - 1) & (
        (dev_idx * k_local + k_local) < num_active_segments
    )
    has_left = (dev_idx > 0) & ((dev_idx * k_local) < num_active_segments)
    merged_rhs = w_left * v[-1, -overlap_days:] + w_right * rhs
    merged_lhs = w_left * lhs + w_right * v[0, :overlap_days]
    v = v.at[-1, -overlap_days:].set(
        jnp.where(has_right, merged_rhs, v[-1, -overlap_days:])
    )
    v = v.at[0, :overlap_days].set(
        jnp.where(has_left, merged_lhs, v[0, :overlap_days])
    )

  # Step 3: Optional super-window left-boundary velocity pin on global seg 0.
  if apply_left_pin is not None and left_pin is not None:
    pin_here = apply_left_pin & (dev_idx == 0)
    v = v.at[0, :overlap_days].set(
        jnp.where(pin_here, left_pin.astype(v.dtype), v[0, :overlap_days])
    )

  return v


def _extract_last_active_tail(
    v: Array,
    overlap_days: int,
    num_active_segments: Array,
) -> Array:
  """Extracts replicated `(O, H, W, C)` right overlap of the last active seg.

  Must be invoked inside `jax.shard_map` with mesh axis `"segment"`.

  Args:
    v: Local velocity shard of shape `(K, L, H, W, C)`.
    overlap_days: Static overlap `O >= 1`.
    num_active_segments: Traced `int32` scalar giving active segment count `M`.

  Returns:
    Replicated `(O, H, W, C)` slice from global segment `M - 1`, days `[-O:]`.
  """
  k_local = v.shape[0]
  dev_idx = jax.lax.axis_index("segment")
  last_global = num_active_segments - 1
  last_dev = last_global // k_local
  last_slot = last_global % k_local
  local_tail = v[last_slot, -overlap_days:]
  contrib = jnp.where(
      dev_idx == last_dev, local_tail, jnp.zeros_like(local_tail)
  )
  return jax.lax.psum(contrib, axis_name="segment")


def _pad_series_to_layout(
    series: np.ndarray, layout: SegmentLayout
) -> np.ndarray:
  """Slices or right-edge-pads `series` to exact length `layout.padded_days`."""
  if series.shape[0] < layout.total_days:
    raise ValueError(
        f"`series` length ({series.shape[0]}) is smaller than "
        f"`layout.total_days` ({layout.total_days})."
    )
  if series.shape[0] >= layout.padded_days:
    return series[: layout.padded_days]
  pad_count = layout.padded_days - series.shape[0]
  pad_tail = np.repeat(series[-1:], pad_count, axis=0)
  return np.concatenate([series, pad_tail], axis=0)


def _segment_start_indices(layout: SegmentLayout) -> np.ndarray:
  """Returns start day index for all `D * K` slots (padding repeats tail)."""
  starts = np.arange(layout.num_active_segments, dtype=np.int64) * layout.stride
  if layout.total_slots > layout.num_active_segments:
    pad_starts = np.full(
        layout.total_slots - layout.num_active_segments,
        starts[-1],
        dtype=np.int64,
    )
    starts = np.concatenate([starts, pad_starts], axis=0)
  return starts


def extract_segments(series: np.ndarray, layout: SegmentLayout) -> np.ndarray:
  """Extracts overlapping segments of shape `(D, K, L, ...)` from a time series.

  Inactive padding slots (`m >= layout.num_active_segments`) are populated with
  copies of the last active segment so neural backbones never observe degenerate
  all-zero inputs.

  Args:
    series: Input array with leading time axis of length `>= layout.total_days`.
    layout: Target `SegmentLayout`.

  Returns:
    Array of shape `(D, K, L, *series.shape[1:])`.
  """
  padded = _pad_series_to_layout(series, layout)
  starts = _segment_start_indices(layout)
  indices = (
      starts[:, None]
      + np.arange(layout.segment_length, dtype=np.int64)[None, :]
  )
  segments = padded[indices]
  return segments.reshape((
      layout.num_devices,
      layout.segments_per_device,
      layout.segment_length,
      *series.shape[1:],
  ))


def stitch_segments(
    segments: np.ndarray,
    layout: SegmentLayout,
    check_overlap_atol: float | None = 1e-4,
    *,
    is_sharded: bool | None = None,
) -> np.ndarray:
  """Stitches overlapping segments back into a contiguous `(N, ...)` timeline.

  Args:
    segments: Array of shape `(D, K, L, ...)` or `(M, L, ...)` where `M >=
      layout.num_active_segments`.
    layout: `SegmentLayout` describing the segment geometry.
    check_overlap_atol: If not `None` and `layout.overlap_days > 0`, raises
      `ValueError` when the maximum absolute mismatch between adjacent overlap
      slices exceeds this tolerance.
    is_sharded: Optional explicit disambiguation (`True` for `(D, K, L, ...)`,
      `False` for `(M, L, ...)`). When `None`, rank `>= 6` is always treated as
      sharded and lower ranks infer sharded vs. flat from the prefix shape.

  Returns:
    Contiguous array of shape `(layout.total_days, *trailing_dims)`.
  """
  if segments.ndim < 2:
    raise ValueError(
        f"`segments` must have rank >= 2, got rank {segments.ndim} with shape "
        f"{segments.shape}."
    )
  expected_sharded = (
      layout.num_devices,
      layout.segments_per_device,
      layout.segment_length,
  )
  if is_sharded is not None:
    treat_as_sharded = is_sharded
  else:
    treat_as_sharded = (
        segments.ndim >= 6
        or (segments.ndim >= 3 and segments.shape[:3] == expected_sharded)
        or (
            segments.ndim >= 3
            and segments.shape[:2] == expected_sharded[:2]
            and segments.shape[1] != layout.segment_length
        )
    )
  if treat_as_sharded:
    if segments.ndim < 3 or segments.shape[:3] != expected_sharded:
      raise ValueError(
          f"Sharded `segments` prefix shape {segments.shape[:3]} does not "
          f"match expected `(D, K, L) = {expected_sharded}`."
      )
    trailing_shape = segments.shape[3:]
    flat = segments.reshape((-1, layout.segment_length, *trailing_shape))
  else:
    if segments.shape[1] != layout.segment_length:
      raise ValueError(
          f"Flat `segments` length axis ({segments.shape[1]}) does not match "
          f"`layout.segment_length` ({layout.segment_length})."
      )
    trailing_shape = segments.shape[2:]
    flat = segments

  if flat.shape[0] < layout.num_active_segments:
    raise ValueError(
        f"`segments` has {flat.shape[0]} segments, fewer than "
        f"`layout.num_active_segments` ({layout.num_active_segments})."
    )
  active = flat[: layout.num_active_segments]

  if (
      check_overlap_atol is not None
      and layout.overlap_days > 0
      and layout.num_active_segments > 1
  ):
    left_ov = active[:-1, -layout.overlap_days :]
    right_ov = active[1:, : layout.overlap_days]
    if not (np.all(np.isfinite(left_ov)) and np.all(np.isfinite(right_ov))):
      raise ValueError("Non-finite values detected in stitched overlap region.")
    max_diff = float(np.max(np.abs(left_ov - right_ov)))
    if max_diff > check_overlap_atol:
      raise ValueError(
          "Overlap inconsistency detected during stitching: max |diff| = "
          f"{max_diff:.3e} > atol = {check_overlap_atol:.3e}."
      )

  if layout.num_active_segments == 1:
    timeline = active[0]
  else:
    prefix = active[:-1, : layout.stride].reshape((-1, *trailing_shape))
    timeline = np.concatenate([prefix, active[-1]], axis=0)
  return timeline[: layout.total_days]


def _pack_time_to_channel(x: Array) -> Array:
  """Packs `(B, L, H, W, C)` into `(B, H, W, C * L)` for 2D U-Net backbones."""
  b, l_dim, h, w, c = x.shape
  return jnp.reshape(jnp.moveaxis(x, 1, -1), (b, h, w, c * l_dim))


def _unpack_channel_to_time(x: Array, time_chunk_size: int) -> Array:
  """Unpacks `(B, H, W, C * L)` back into `(B, L, H, W, C)`."""
  b, h, w, cl = x.shape
  c = cl // time_chunk_size
  return jnp.moveaxis(jnp.reshape(x, (b, h, w, c, time_chunk_size)), -1, 1)


def _identity(x: Any) -> Any:
  return x


def _replicate_to_mesh(tree: Any, mesh: jax.sharding.Mesh) -> Any:
  """Replicates a pytree of NumPy or JAX arrays onto `mesh`."""
  rep_sharding = jax.sharding.NamedSharding(mesh, P())
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  non_addr_indices = [
      i
      for i, x in enumerate(leaves)
      if isinstance(x, jax.Array)
      and x.sharding != rep_sharding
      and not x.is_fully_addressable
  ]
  if non_addr_indices:
    non_addr_tuple = tuple(leaves[i] for i in non_addr_indices)
    replicated_non_addr = jax.jit(
        _identity,
        out_shardings=(rep_sharding,) * len(non_addr_tuple),
    )(non_addr_tuple)
    for i, rep_val in zip(non_addr_indices, replicated_non_addr):
      leaves[i] = rep_val

  out_leaves = []
  for x in leaves:
    if isinstance(x, jax.Array) and x.sharding == rep_sharding:
      out_leaves.append(x)
    else:
      arr = np.asarray(x)
      out_leaves.append(
          jax.make_array_from_callback(
              arr.shape, rep_sharding, lambda _, a=arr: a
          )
      )
  return jax.tree_util.tree_unflatten(treedef, out_leaves)


def _shard_series_to_mesh(
    series: np.ndarray,
    layout: SegmentLayout,
    mesh: jax.sharding.Mesh,
    dtype: Any,
) -> Array:
  """Streams per-device segment shards directly onto `mesh` without full copy.

  Only the segments belonging to local addressable devices are materialized in
  host memory, reducing peak host RAM on multi-host clusters.

  Args:
    series: Array of shape `(T_avail, *trailing)` with `T_avail >= N`.
    layout: Target `SegmentLayout`.
    mesh: 1D `"segment"` device mesh of size `layout.num_devices`.
    dtype: Target array dtype on device.

  Returns:
    Sharded `jax.Array` of shape `(D, K, L, *trailing)` with sharding
    `NamedSharding(mesh, P("segment", None, ...))`.
  """
  padded = _pad_series_to_layout(series, layout)
  starts = _segment_start_indices(layout)
  k_local = layout.segments_per_device
  seg_len = layout.segment_length
  offsets = np.arange(seg_len, dtype=np.int64)[None, :]
  global_shape = (layout.num_devices, k_local, seg_len, *series.shape[1:])
  pspec = P("segment", *((None,) * (len(global_shape) - 1)))
  sharding = jax.sharding.NamedSharding(mesh, pspec)

  def _callback(index: tuple[slice, ...] | None) -> np.ndarray:
    if index is None:
      raise ValueError("Expected non-None shard index tuple.")
    dev_start = 0 if index[0].start is None else int(index[0].start)
    dev_stop = (
        layout.num_devices if index[0].stop is None else int(index[0].stop)
    )
    slot_starts = starts[dev_start * k_local : dev_stop * k_local]
    day_idx = slot_starts[:, None] + offsets
    shard = padded[day_idx].reshape(
        (dev_stop - dev_start, k_local, seg_len, *series.shape[1:])
    )
    return np.asarray(shard, dtype=dtype)

  return jax.make_array_from_callback(global_shape, sharding, _callback)


# ---------------------------------------------------------------------------
# Section 2: ParallelMultiFlowSolver (I/O-Free Sharded ODE Engine)
# ---------------------------------------------------------------------------


class ParallelMultiFlowSolver:
  """Sharded MultiFlow ODE solver over overlapping temporal segments.

  Executes explicit Runge-Kutta integration (`euler`, `heun`, or low-storage
  `rk4`) in `float32` inside `jax.shard_map`, consolidating overlapping segment
  velocities at every stage and micro-batching local segment evaluations via
  `jax.lax.scan`.
  """

  def __init__(
      self,
      flow_fn: FlowFn,
      segment_length: int,
      overlap_days: int = 2,
      solver_type: SolverType = "rk4",
      blend_mode: BlendMode = "uniform",
      time_to_channel: bool = False,
      reverse_flow: bool = False,
      micro_batch_size: int = 1,
      devices: Sequence[jax.Device] | None = None,
  ):
    """Initializes the sharded MultiFlow solver.

    Args:
      flow_fn: Pure callable `(x, t, cond, params) -> v` evaluating the velocity
        field on a micro-batch. `x` has shape `(B_m, L, H, W, C)` when
        `time_to_channel=False` or `(B_m, H, W, C * L)` when
        `time_to_channel=True`; `t` has shape `(B_m,)`; `cond` has keys
        `"channel:mean"` and `"channel:std"` matching `x`'s shape.
      segment_length: Fixed temporal length `L` expected by the flow model.
      overlap_days: Number of overlapping days `O` (`0 <= O <= L // 2`).
      solver_type: Explicit ODE integrator (`"euler"`, `"heun"`, or `"rk4"`).
      blend_mode: Overlap blending weights (`"uniform"`, `"linear"`,
        `"cosine"`).
      time_to_channel: If True, packs time into the channel axis for 2D models.
      reverse_flow: If True, integrates the reverse ODE `dX/ds = -v_theta(X, 1 -
        s; c)`.
      micro_batch_size: Local micro-batch size scanned per device.
      devices: Optional explicit device list (defaults to `jax.devices()`).
    """
    if segment_length < 1:
      raise ValueError(f"`segment_length` must be >= 1, got {segment_length}.")
    if overlap_days < 0 or overlap_days > segment_length // 2:
      raise ValueError(
          f"`overlap_days` ({overlap_days}) must satisfy "
          f"0 <= overlap_days <= segment_length // 2 ({segment_length // 2})."
      )
    if solver_type not in _SOLVER_STAGES:
      raise ValueError(
          f"Unsupported `solver_type`: {solver_type!r}. "
          f"Expected one of {tuple(_SOLVER_STAGES.keys())}."
      )
    if micro_batch_size < 1:
      raise ValueError(
          f"`micro_batch_size` must be >= 1, got {micro_batch_size}."
      )

    self.flow_fn = flow_fn
    self.segment_length = segment_length
    self.overlap_days = overlap_days
    self.solver_type = solver_type
    self.blend_mode = blend_mode
    self.time_to_channel = time_to_channel
    self.reverse_flow = reverse_flow
    self.micro_batch_size = micro_batch_size
    self.num_stages = _SOLVER_STAGES[solver_type]

    mesh_devices = list(jax.devices() if devices is None else devices)
    if not mesh_devices:
      raise ValueError("At least one JAX device is required.")
    self.devices = mesh_devices
    self.mesh = _make_segment_mesh(mesh_devices)
    # Keep blend weights as a host NumPy constant so `shard_map` embeds them
    # directly onto `self.mesh` even when `self.mesh` excludes `devices()[0]`.
    self._blend_weights_np = np.asarray(
        make_blend_weights(overlap_days, blend_mode), dtype=np.float32
    )
    self._velocity_fn_cache: dict[tuple[int, bool], Callable[..., Any]] = {}

  @classmethod
  def from_flax_module(
      cls,
      flow_model: nn.Module,
      segment_length: int,
      overlap_days: int = 2,
      solver_type: SolverType = "rk4",
      blend_mode: BlendMode = "uniform",
      time_to_channel: bool = False,
      reverse_flow: bool = False,
      micro_batch_size: int = 1,
      devices: Sequence[jax.Device] | None = None,
  ) -> "ParallelMultiFlowSolver":
    """Builds a solver wrapping a Flax `RescaledUnet3d` or `RescaledUnet`."""

    def _flax_flow_fn(
        x: Array, t: Array, cond: Mapping[str, Array], variables: Any
    ) -> Array:
      out = flow_model.apply(
          variables, x=x, sigma=t, cond=cond, is_training=False
      )
      return jnp.asarray(out)

    return cls(
        flow_fn=_flax_flow_fn,
        segment_length=segment_length,
        overlap_days=overlap_days,
        solver_type=solver_type,
        blend_mode=blend_mode,
        time_to_channel=time_to_channel,
        reverse_flow=reverse_flow,
        micro_batch_size=micro_batch_size,
        devices=devices,
    )

  def _get_velocity_fn(
      self, segments_per_device: int, use_pin_io: bool
  ) -> Callable[..., Any]:
    """Returns a cached, JIT-compiled `shard_map` stage velocity function.

    Compiling a single consolidated-velocity stage (instead of inlining 4 RK4
    stages into one XLA executable) reduces HLO size 4x and avoids quadratic
    compile-time blowup on large 3D U-ViT backbones.

    Args:
      segments_per_device: Local shard slot count `K` per device.
      use_pin_io: Whether the compiled velocity function accepts left-boundary
        pin inputs and returns the last active segment's right-overlap tail.

    Returns:
      JIT-compiled `shard_map` callable evaluating one consolidated stage.
    """
    cache_key = (segments_per_device, use_pin_io)
    if cache_key in self._velocity_fn_cache:
      return self._velocity_fn_cache[cache_key]

    if segments_per_device % self.micro_batch_size != 0:
      raise ValueError(
          f"`segments_per_device` ({segments_per_device}) must be divisible "
          f"by `micro_batch_size` ({self.micro_batch_size})."
      )
    num_mb = segments_per_device // self.micro_batch_size
    mb_size = self.micro_batch_size
    seg_len = self.segment_length
    overlap_days = self.overlap_days
    blend_weights = self._blend_weights_np
    flow_fn = self.flow_fn
    time_to_channel = self.time_to_channel
    reverse_flow = self.reverse_flow

    def _eval_micro_batch(
        x_b: Array,
        doy_b: Array,
        t_vec: Array,
        cond_mean_table: Array,
        cond_std_table: Array,
        params: Any,
    ) -> Array:
      cond_mean_b = cond_mean_table[doy_b]
      cond_std_b = cond_std_table[doy_b]
      if time_to_channel:
        x_in = _pack_time_to_channel(x_b)
        cond_in = {
            "channel:mean": _pack_time_to_channel(cond_mean_b),
            "channel:std": _pack_time_to_channel(cond_std_b),
        }
      else:
        x_in = x_b
        cond_in = {
            "channel:mean": cond_mean_b,
            "channel:std": cond_std_b,
        }
      v_b = flow_fn(x_in, t_vec, cond_in, params)
      if time_to_channel:
        v_b = _unpack_channel_to_time(v_b, seg_len)
      v_b = jnp.asarray(v_b, dtype=jnp.float32)
      if reverse_flow:
        v_b = -v_b
      return v_b

    def _eval_local_velocity(
        x_local: Array,
        t_scalar: Array,
        doy_local: Array,
        cond_mean_table: Array,
        cond_std_table: Array,
        params: Any,
        num_active_segments: Array,
        apply_left_pin: Array | None,
        left_pin_stage: Array | None,
    ) -> tuple[Array, Array | None]:
      h, w, c = x_local.shape[2:]
      t_eval = (
          jnp.asarray(1.0, dtype=jnp.float32) - t_scalar
          if reverse_flow
          else t_scalar
      )
      t_vec = jnp.broadcast_to(t_eval, (mb_size,))

      if num_mb == 1:
        v_local = _eval_micro_batch(
            x_local, doy_local, t_vec, cond_mean_table, cond_std_table, params
        )
      else:
        x_mb = jnp.reshape(x_local, (num_mb, mb_size, seg_len, h, w, c))
        doy_mb = jnp.reshape(doy_local, (num_mb, mb_size, seg_len))

        def _scan_body(carry: None, inputs: tuple[Array, Array]):
          x_b, doy_b = inputs
          v_b = _eval_micro_batch(
              x_b, doy_b, t_vec, cond_mean_table, cond_std_table, params
          )
          return carry, v_b

        _, v_mb = jax.lax.scan(_scan_body, None, (x_mb, doy_mb))
        v_local = jnp.reshape(v_mb, (segments_per_device, seg_len, h, w, c))

      v_local = consolidate_overlaps(
          v_local,
          overlap_days=overlap_days,
          blend_weights=blend_weights,
          num_active_segments=num_active_segments,
          apply_left_pin=apply_left_pin,
          left_pin=left_pin_stage,
      )
      tail = (
          _extract_last_active_tail(v_local, overlap_days, num_active_segments)
          if (use_pin_io and overlap_days > 0)
          else None
      )
      return v_local, tail

    x_spec = P("segment", None, None, None, None, None)
    doy_spec = P("segment", None, None)

    if use_pin_io and overlap_days > 0:
      in_specs = (
          x_spec,  # x
          P(),  # t
          doy_spec,  # doy_indices
          P(),  # cond_mean_table
          P(),  # cond_std_table
          P(),  # params
          P(),  # num_active_segments
          P(),  # apply_left_pin
          P(),  # left_pin_stage
      )
      out_specs = (x_spec, P())

      def _vel_with_pin(
          x: Array,
          t_val: Array,
          doy: Array,
          cond_mean_table: Array,
          cond_std_table: Array,
          params: Any,
          num_active_segments: Array,
          apply_left_pin: Array,
          left_pin_stage: Array,
      ) -> tuple[Array, Array]:
        v_loc, tail = _eval_local_velocity(
            x[0],
            t_val,
            doy[0],
            cond_mean_table,
            cond_std_table,
            params,
            num_active_segments,
            apply_left_pin,
            left_pin_stage,
        )
        if tail is None:
          raise RuntimeError(
              "Expected non-None right-overlap tail when `use_pin_io=True`."
          )
        return v_loc[None], tail

      vel_fn = jax.jit(
          _shard_map(
              _vel_with_pin,
              mesh=self.mesh,
              in_specs=in_specs,
              out_specs=out_specs,
          )
      )
    else:
      in_specs = (
          x_spec,  # x
          P(),  # t
          doy_spec,  # doy_indices
          P(),  # cond_mean_table
          P(),  # cond_std_table
          P(),  # params
          P(),  # num_active_segments
      )
      out_specs = x_spec

      def _vel_no_pin(
          x: Array,
          t_val: Array,
          doy: Array,
          cond_mean_table: Array,
          cond_std_table: Array,
          params: Any,
          num_active_segments: Array,
      ) -> Array:
        v_loc, _ = _eval_local_velocity(
            x[0],
            t_val,
            doy[0],
            cond_mean_table,
            cond_std_table,
            params,
            num_active_segments,
            None,
            None,
        )
        return v_loc[None]

      vel_fn = jax.jit(
          _shard_map(
              _vel_no_pin,
              mesh=self.mesh,
              in_specs=in_specs,
              out_specs=out_specs,
          )
      )

    self._velocity_fn_cache[cache_key] = vel_fn
    return vel_fn

  def integrate_window(
      self,
      x_init: np.ndarray,
      doy_indices: np.ndarray,
      cond_mean_table: Array,
      cond_std_table: Array,
      params: Any,
      layout: SegmentLayout,
      tspan: Array,
      *,
      left_pin_history: np.ndarray | None = None,
      record_right_pin: bool = False,
      use_pin_io: bool = False,
      gather_slab_size: int = 8,
      check_overlap_atol: float | None = 1e-4,
      return_on_host0_only: bool = False,
  ) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrates a single (super-)window from `tspan[0]` to `tspan[-1]`.

    Args:
      x_init: Normalized initial trajectory `(T_avail, H, W, C)` with `T_avail
        >= layout.total_days`.
      doy_indices: Zero-based climatology table indices `(T_avail,)` (`int32`).
      cond_mean_table: Replicated `(N_doy, H, W, C)` conditioning mean table.
      cond_std_table: Replicated `(N_doy, H, W, C)` conditioning std table.
      params: Replicated model variables/parameters on `self.mesh`.
      layout: `SegmentLayout` for this window.
      tspan: 1D `float32` time grid of length `num_steps + 1 >= 2`.
      left_pin_history: Optional `(num_steps, num_stages, O, H, W, C)` array of
        recorded consolidated velocities from the preceding super-window.
      record_right_pin: If True and `overlap_days > 0`, records and returns the
        last active segment's consolidated right-overlap stage velocities.
      use_pin_io: If True, compiles the pin-capable `shard_map` velocity fn
        (enabling zero-recompilation reuse across all super-windows).
      gather_slab_size: Number of local segments per device gathered at once
        during slabbed `process_allgather`.
      check_overlap_atol: Overlap consistency tolerance checked during gather.
      return_on_host0_only: If True, only Process 0 materializes the stitched
        window array (non-0 hosts return an empty `(0, H, W, C)` array) while
        all hosts still participate in collective slab gathers and overlap
        checks.

    Returns:
      Tuple `(stitched_output, right_pin_history)` where `stitched_output` has
      shape `(layout.total_days, H, W, C)` (`float32`, or `(0, H, W, C)` on
      non-0 hosts when `return_on_host0_only=True`), and `right_pin_history` is
      either `None` or a `float32` NumPy array of shape
      `(num_steps, num_stages, O, H, W, C)`.
    """
    if x_init.ndim != 4:
      raise ValueError(
          f"`x_init` must be 4D `(T, H, W, C)`, got shape {x_init.shape}."
      )
    if doy_indices.ndim != 1 or doy_indices.shape[0] != x_init.shape[0]:
      raise ValueError(
          "`doy_indices` must be 1D with length matching `x_init.shape[0]` "
          f"({x_init.shape[0]}), got shape {doy_indices.shape}."
      )
    if not np.issubdtype(doy_indices.dtype, np.integer):
      raise ValueError(
          f"`doy_indices` must have an integer dtype, got {doy_indices.dtype}."
      )
    if cond_mean_table.ndim != 4:
      raise ValueError(
          "`cond_mean_table` must be 4D `(N_doy, H, W, C)`, got shape "
          f"{cond_mean_table.shape}."
      )
    if cond_std_table.shape != cond_mean_table.shape:
      raise ValueError(
          f"`cond_std_table` shape {cond_std_table.shape} does not match "
          f"`cond_mean_table` shape {cond_mean_table.shape}."
      )
    if cond_mean_table.shape[1:] != x_init.shape[1:]:
      raise ValueError(
          f"`cond_mean_table` trailing shape {cond_mean_table.shape[1:]} "
          f"does not match `x_init` trailing shape {x_init.shape[1:]}."
      )
    if doy_indices.size > 0:
      doy_min = int(np.min(doy_indices))
      doy_max = int(np.max(doy_indices))
      if doy_min < 0 or doy_max >= cond_mean_table.shape[0]:
        raise ValueError(
            f"`doy_indices` values [{doy_min}, {doy_max}] are out of bounds "
            f"for climatology table length {cond_mean_table.shape[0]}."
        )

    def _load_sharded() -> tuple[Array, Array]:
      state_s = _shard_series_to_mesh(
          x_init, layout, self.mesh, dtype=np.float32
      )
      doy_s = _shard_series_to_mesh(
          doy_indices, layout, self.mesh, dtype=np.int32
      )
      return state_s, doy_s

    return self._integrate_sharded_window(
        load_sharded_fn=_load_sharded,
        cond_mean_table=cond_mean_table,
        cond_std_table=cond_std_table,
        params=params,
        layout=layout,
        tspan=tspan,
        left_pin_history=left_pin_history,
        record_right_pin=record_right_pin,
        use_pin_io=use_pin_io,
        gather_slab_size=gather_slab_size,
        check_overlap_atol=check_overlap_atol,
        return_on_host0_only=return_on_host0_only,
    )

  def _integrate_sharded_window(
      self,
      load_sharded_fn: Callable[[], tuple[Array, Array]],
      cond_mean_table: Array,
      cond_std_table: Array,
      params: Any,
      layout: SegmentLayout,
      tspan: Array,
      *,
      left_pin_history: np.ndarray | None = None,
      record_right_pin: bool = False,
      use_pin_io: bool = False,
      gather_slab_size: int = 8,
      check_overlap_atol: float | None = 1e-4,
      return_on_host0_only: bool = False,
  ) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrates a window whose sharded inputs come from `load_sharded_fn`.

    Accepting a loader thunk lets callers release large host-side initial
    windows immediately after sharding (before ODE steps and
    `gather_and_stitch`) and lets XLA free initial state HBM right after Step 0.

    Args:
      load_sharded_fn: Zero-arg callable returning `(state, doy_sharded)`.
      cond_mean_table: Replicated `(N_doy, H, W, C)` conditioning mean table.
      cond_std_table: Replicated `(N_doy, H, W, C)` conditioning std table.
      params: Replicated model variables/parameters on `self.mesh`.
      layout: `SegmentLayout` for this window.
      tspan: 1D `float32` time grid of length `num_steps + 1 >= 2`.
      left_pin_history: Optional `(num_steps, num_stages, O, H, W, C)` array of
        recorded consolidated velocities from the preceding super-window.
      record_right_pin: If True and `overlap_days > 0`, records and returns the
        last active segment's consolidated right-overlap stage velocities.
      use_pin_io: If True, compiles the pin-capable `shard_map` velocity fn.
      gather_slab_size: Local segments gathered per `process_allgather` slab.
      check_overlap_atol: Overlap consistency tolerance checked during gather.
      return_on_host0_only: If True, only Process 0 materializes the stitched
        window array.

    Returns:
      Tuple `(stitched_output, right_pin_history)`.
    """
    if layout.segment_length != self.segment_length:
      raise ValueError(
          f"`layout.segment_length` ({layout.segment_length}) does not match "
          f"solver `segment_length` ({self.segment_length})."
      )
    if layout.overlap_days != self.overlap_days:
      raise ValueError(
          f"`layout.overlap_days` ({layout.overlap_days}) does not match "
          f"solver `overlap_days` ({self.overlap_days})."
      )
    if layout.num_devices != len(self.devices):
      raise ValueError(
          f"`layout.num_devices` ({layout.num_devices}) does not match "
          f"solver mesh size ({len(self.devices)})."
      )
    if layout.micro_batch_size != self.micro_batch_size:
      raise ValueError(
          f"`layout.micro_batch_size` ({layout.micro_batch_size}) does not "
          f"match solver `micro_batch_size` ({self.micro_batch_size})."
      )
    tspan_np = np.asarray(tspan, dtype=np.float32)
    if tspan_np.ndim != 1 or tspan_np.shape[0] < 2:
      raise ValueError(
          "`tspan` must be 1D with at least 2 points, got shape "
          f"{tspan_np.shape}."
      )
    if not np.all(np.isfinite(tspan_np)):
      raise ValueError("`tspan` must contain only finite values.")
    if gather_slab_size < 1:
      raise ValueError(
          f"`gather_slab_size` must be >= 1, got {gather_slab_size}."
      )

    num_steps = int(tspan_np.shape[0]) - 1
    pin_active = (
        use_pin_io or record_right_pin or left_pin_history is not None
    ) and (self.overlap_days > 0)

    state, doy_sharded = load_sharded_fn()
    h, w, c = state.shape[3:]
    num_active_dev = _replicate_to_mesh(
        np.int32(layout.num_active_segments), self.mesh
    )
    vel_fn = self._get_velocity_fn(layout.segments_per_device, pin_active)

    apply_left_pin_flag = left_pin_history is not None
    if apply_left_pin_flag and self.overlap_days > 0:
      expected_pin_shape = (
          num_steps,
          self.num_stages,
          self.overlap_days,
          h,
          w,
          c,
      )
      if left_pin_history.shape != expected_pin_shape:
        raise ValueError(
            f"`left_pin_history` shape {left_pin_history.shape} does not match "
            f"expected {expected_pin_shape}."
        )

    apply_pin_dev = (
        _replicate_to_mesh(np.bool_(apply_left_pin_flag), self.mesh)
        if pin_active
        else None
    )
    if pin_active and not apply_left_pin_flag:
      zero_stage_pin_dev = _replicate_to_mesh(
          np.zeros((self.overlap_days, h, w, c), dtype=np.float32),
          self.mesh,
      )
    else:
      zero_stage_pin_dev = None

    if record_right_pin and self.overlap_days > 0:
      right_pin_out = np.empty(
          (num_steps, self.num_stages, self.overlap_days, h, w, c),
          dtype=np.float32,
      )
    else:
      right_pin_out = None

    # Cache replicated `float32` scalars to avoid redundant H2D transfers for
    # repeated RK step coefficients (`dt/6`, `dt/3`, `0.5*dt`, `dt`).
    scalar_cache: dict[float, Array] = {}

    def _rep_f32(val: float) -> Array:
      f32 = np.float32(val)
      key = float(f32)
      cached = scalar_cache.get(key)
      if cached is None:
        cached = _replicate_to_mesh(f32, self.mesh)
        scalar_cache[key] = cached
      return cached

    # Double-buffer recorded right-overlap tails across consecutive ODE steps
    # so `np.asarray(...)` never stalls the active step's asynchronous dispatch.
    curr_step_tails: list[tuple[int, int, Array]] = []
    prev_step_tails: list[tuple[int, int, Array]] = []

    def _flush_tails(tails: list[tuple[int, int, Array]]) -> None:
      if right_pin_out is None:
        return
      for step_i, stage_i, tail_arr in tails:
        right_pin_out[step_i, stage_i] = np.asarray(
            tail_arr.addressable_data(0), dtype=np.float32
        )

    def _eval_stage(
        step_i: int, x_stage: Array, t_val: float, stage_idx: int
    ) -> Array:
      t_dev = _rep_f32(t_val)
      if pin_active:
        if left_pin_history is not None:
          pin_stage_dev = _replicate_to_mesh(
              np.asarray(left_pin_history[step_i, stage_idx], dtype=np.float32),
              self.mesh,
          )
        else:
          pin_stage_dev = zero_stage_pin_dev
        v_stage, tail = vel_fn(
            x_stage,
            t_dev,
            doy_sharded,
            cond_mean_table,
            cond_std_table,
            params,
            num_active_dev,
            apply_pin_dev,
            pin_stage_dev,
        )
        if right_pin_out is not None:
          curr_step_tails.append((step_i, stage_idx, tail))
        return v_stage
      return vel_fn(
          x_stage,
          t_dev,
          doy_sharded,
          cond_mean_table,
          cond_std_table,
          params,
          num_active_dev,
      )

    for step_idx in range(num_steps):
      t0_val = float(tspan_np[step_idx])
      dt_val = float(tspan_np[step_idx + 1] - tspan_np[step_idx])
      curr_step_tails = []
      state = _explicit_rk_step(
          state,
          t0_val,
          dt_val,
          self.solver_type,
          lambda x_s, t_v, s_i, idx=step_idx: _eval_stage(idx, x_s, t_v, s_i),
          _rep_f32,
      )
      if prev_step_tails:
        _flush_tails(prev_step_tails)
      prev_step_tails = curr_step_tails

    if prev_step_tails:
      _flush_tails(prev_step_tails)
    del doy_sharded

    stitched = self.gather_and_stitch(
        state,
        layout=layout,
        slab_size=gather_slab_size,
        check_overlap_atol=check_overlap_atol,
        return_on_host0_only=return_on_host0_only,
    )
    del state
    return stitched, right_pin_out

  def gather_and_stitch(
      self,
      state: Array,
      layout: SegmentLayout,
      slab_size: int = 8,
      check_overlap_atol: float | None = 1e-4,
      return_on_host0_only: bool = False,
  ) -> np.ndarray:
    """Gathers sharded segments in slabs and stitches into `(N, H, W, C)`.

    Uses `multihost_utils.process_allgather(..., tiled=True)` on slabs of at
    most `slab_size` local segments per device to cap device gather HBM and
    host RAM, while verifying 100% of adjacent segment overlaps.

    Args:
      state: Sharded `jax.Array` of shape `(D, K, L, H, W, C)`.
      layout: `SegmentLayout` for `state`.
      slab_size: Maximum local segments gathered per `process_allgather` call.
      check_overlap_atol: Maximum allowed absolute difference between adjacent
        overlap copies (disabled when `None`).
      return_on_host0_only: If True, skips allocating the full output array on
        non-0 hosts (returning a zero-byte `(0, H, W, C)` array) while still
        running collective slab gathers and overlap checks on every host.

    Returns:
      Contiguous `float32` NumPy array of shape `(layout.total_days, H, W, C)`,
      or `(0, H, W, C)` on non-0 hosts when `return_on_host0_only=True`.
    """
    if slab_size < 1:
      raise ValueError(f"`slab_size` must be >= 1, got {slab_size}.")
    expected_prefix = (
        layout.num_devices,
        layout.segments_per_device,
        layout.segment_length,
    )
    if state.ndim != 6 or state.shape[:3] != expected_prefix:
      raise ValueError(
          "`state` must have shape `(D, K, L, H, W, C)` with prefix "
          f"{expected_prefix}, got {state.shape}."
      )

    d_size = layout.num_devices
    k_local = layout.segments_per_device
    h, w, c = state.shape[3:]
    keep_output = (not return_on_host0_only) or (jax.process_index() == 0)
    out = np.empty(
        (layout.total_days if keep_output else 0, h, w, c), dtype=np.float32
    )

    check_ov = (
        check_overlap_atol is not None
        and layout.overlap_days > 0
        and layout.num_active_segments > 1
    )
    ov = layout.overlap_days
    prev_slab_right: dict[int, np.ndarray] = {}
    dev_left_edge: dict[int, np.ndarray] = {}
    dev_right_edge: dict[int, np.ndarray] = {}

    def _check_pair(left_arr: np.ndarray, right_arr: np.ndarray, seg_m: int):
      if not (np.all(np.isfinite(left_arr)) and np.all(np.isfinite(right_arr))):
        raise ValueError(
            "Non-finite values detected at overlap boundary"
            f" {seg_m}->{seg_m + 1}."
        )
      diff = float(np.max(np.abs(left_arr - right_arr)))
      if check_overlap_atol is not None and diff > check_overlap_atol:
        raise ValueError(
            f"Overlap mismatch at segment boundary {seg_m}->{seg_m + 1}: "
            f"max |diff| = {diff:.3e} > atol = {check_overlap_atol:.3e}."
        )

    def _check_intra_slab(dev_slab: np.ndarray, base_m: int):
      left_ov = dev_slab[:-1, -ov:]
      right_ov = dev_slab[1:, :ov]
      if not (np.all(np.isfinite(left_ov)) and np.all(np.isfinite(right_ov))):
        for offset in range(dev_slab.shape[0] - 1):
          _check_pair(left_ov[offset], right_ov[offset], base_m + offset)
      per_pair_max = np.max(np.abs(left_ov - right_ov), axis=(1, 2, 3, 4))
      worst_idx = int(np.argmax(per_pair_max))
      if (
          check_overlap_atol is not None
          and float(per_pair_max[worst_idx]) > check_overlap_atol
      ):
        bad_m = base_m + worst_idx
        raise ValueError(
            f"Overlap mismatch at segment boundary {bad_m}->{bad_m + 1}: "
            f"max |diff| = {float(per_pair_max[worst_idx]):.3e} > "
            f"atol = {check_overlap_atol:.3e}."
        )

    for s in range(0, k_local, slab_size):
      s_end = min(s + slab_size, k_local)
      slab_arr = state[:, s:s_end]
      if isinstance(slab_arr, jax.Array) and not slab_arr.is_fully_addressable:
        slab_arr = multihost_utils.process_allgather(slab_arr, tiled=True)
      slab = np.asarray(slab_arr, dtype=np.float32)
      slab_len = s_end - s
      for dev_idx in range(d_size):
        base_m = dev_idx * k_local + s
        if base_m >= layout.num_active_segments:
          break
        active_in_slab = min(slab_len, layout.num_active_segments - base_m)
        dev_slab = slab[dev_idx, :active_in_slab]

        if check_ov:
          if active_in_slab > 1:
            _check_intra_slab(dev_slab, base_m)
          if dev_idx in prev_slab_right:
            _check_pair(prev_slab_right[dev_idx], dev_slab[0, :ov], base_m - 1)
          if s == 0:
            dev_left_edge[dev_idx] = dev_slab[0, :ov].copy()
          if s + active_in_slab == k_local:
            dev_right_edge[dev_idx] = dev_slab[-1, -ov:].copy()
          prev_slab_right[dev_idx] = dev_slab[-1, -ov:].copy()

        if keep_output:
          for offset in range(active_in_slab):
            m = base_m + offset
            t0 = m * layout.stride
            if t0 >= layout.total_days:
              continue
            if m < layout.num_active_segments - 1:
              n_copy = min(layout.stride, layout.total_days - t0)
            else:
              n_copy = min(layout.segment_length, layout.total_days - t0)
            out[t0 : t0 + n_copy] = dev_slab[offset, :n_copy]

    if check_ov:
      for dev_idx in range(d_size - 1):
        if dev_idx in dev_right_edge and (dev_idx + 1) in dev_left_edge:
          _check_pair(
              dev_right_edge[dev_idx],
              dev_left_edge[dev_idx + 1],
              (dev_idx + 1) * k_local - 1,
          )

    return out


@jax.jit
def _axpy(a: Array, scale: Array, b: Array) -> Array:
  """Sharding-preserving fused `a + scale * b`."""
  return a + scale * b


@jax.jit
def _heun_update(x: Array, half_dt: Array, k1: Array, k2: Array) -> Array:
  """Sharding-preserving Heun update `x + 0.5 * dt * (k1 + k2)`."""
  return x + half_dt * (k1 + k2)


def _explicit_rk_step(
    x: Array,
    t0: float,
    dt: float,
    solver_type: SolverType,
    rhs_fn: Callable[[Array, float, int], Array],
    rep_f32: Callable[[float], Array],
) -> Array:
  """Runs one low-storage explicit Runge-Kutta step (`euler`/`heun`/`rk4`)."""
  if solver_type == "euler":
    k1 = rhs_fn(x, t0, 0)
    return _axpy(x, rep_f32(dt), k1)

  if solver_type == "heun":
    k1 = rhs_fn(x, t0, 0)
    x_pred = _axpy(x, rep_f32(dt), k1)
    k2 = rhs_fn(x_pred, t0 + dt, 1)
    del x_pred
    return _heun_update(x, rep_f32(0.5 * dt), k1, k2)

  if solver_type == "rk4":
    # Low-storage RK4 accumulator: keeps at most 3 state-sized buffers live
    # during each U-Net forward pass.
    k1 = rhs_fn(x, t0, 0)
    acc = _axpy(x, rep_f32(dt / 6.0), k1)
    x_stage = _axpy(x, rep_f32(0.5 * dt), k1)
    del k1

    k2 = rhs_fn(x_stage, t0 + 0.5 * dt, 1)
    del x_stage
    acc = _axpy(acc, rep_f32(dt / 3.0), k2)
    x_stage = _axpy(x, rep_f32(0.5 * dt), k2)
    del k2

    k3 = rhs_fn(x_stage, t0 + 0.5 * dt, 2)
    del x_stage
    acc = _axpy(acc, rep_f32(dt / 3.0), k3)
    x_stage = _axpy(x, rep_f32(dt), k3)
    del k3

    k4 = rhs_fn(x_stage, t0 + dt, 3)
    del x_stage
    return _axpy(acc, rep_f32(dt / 6.0), k4)

  raise ValueError(f"Unsupported `solver_type`: {solver_type!r}.")


# ---------------------------------------------------------------------------
# Section 3: Climate Data Loader & End-to-End Trajectory Sampler
# ---------------------------------------------------------------------------


def compute_dayofyear(dates: np.ndarray) -> np.ndarray:
  """Computes 1-based day-of-year (`1..366`) for `datetime64` or `cftime`."""
  dates_arr = np.asarray(dates)
  if np.issubdtype(dates_arr.dtype, np.datetime64):
    days = dates_arr.astype("datetime64[D]")
    years = days.astype("datetime64[Y]").astype("datetime64[D]")
    doy = ((days - years) // np.timedelta64(1, "D")).astype(np.int32) + 1
  else:
    doy = np.asarray([int(d.dayofyr) for d in dates_arr], dtype=np.int32)
  if np.any((doy < 1) | (doy > 366)):
    raise ValueError(
        f"Computed day-of-year outside [1, 366]: min={doy.min()},"
        f" max={doy.max()}"
    )
  return doy


def _select_and_stack_variables(
    ds: xr.Dataset,
    var_indexers: Sequence[tuple[str, Mapping[str, Any] | None]],
    lead_dim: str,
    suffix: str = "",
) -> np.ndarray:
  """Selects, transposes, asynchronously reads, and channel-stacks variables."""
  reads = []
  for var_name, indexers in var_indexers:
    da_var = ds[f"{var_name}{suffix}"]
    if indexers:
      # Normalize tuples (e.g. from ConfigDict.to_dict()) to lists so xarray
      # selects multi-level coordinates reliably instead of MultiIndex lookup.
      norm_indexers = {
          k: list(v) if isinstance(v, tuple) else v for k, v in indexers.items()
      }
      da_var = da_var.sel(norm_indexers)
    da_var = da_var.transpose(lead_dim, "longitude", "latitude", ...)
    reads.append(xrts.read(da_var))

  arrays = []
  for r in reads:
    arr = np.asarray(r.data, dtype=np.float32)
    if arr.ndim == 3:
      arr = arr[..., None]
    if arr.ndim != 4:
      raise ValueError(
          "Expected 3D or 4D variable array after selection, got shape "
          f"{arr.shape}."
      )
    arrays.append(arr)
  return np.concatenate(arrays, axis=-1)


def _date_slice_for_dataset(
    ds: xr.Dataset, date_range: tuple[str, str]
) -> slice:
  """Returns an xarray-compatible `time` slice matching `dataloaders.py`."""
  time_dtype = ds["time"].dtype
  if np.issubdtype(time_dtype, np.datetime64):
    start_dt = np.datetime64(date_range[0], "D")
    end_dt = np.datetime64(date_range[1], "D")
    return slice(start_dt, end_dt)
  return slice(str(date_range[0]), str(date_range[1]))


class DebiasingInputLoader:
  """Lazy climate data and 366-day climatology loader for parallel debiasing.

  Loads daily climatology tables `(N_doy, lon, lat, C)` once into compact host
  arrays (~850 MB total for 240x121x10, independent of rollout length) and
  streams daily physical trajectories on demand per super-window.

  In forward mode (`reverse_flow=False`, `load_target=False`), `output_dataset`
  (ERA5) is never opened, enabling bias correction of future climate periods
  (e.g. 2025-2100) where ERA5 does not exist.
  """

  def __init__(
      self,
      date_range: tuple[str, str],
      input_variable_names: Sequence[str],
      input_member_indexer: Mapping[str, Any] | str,
      input_climatology: epath.PathLike,
      input_mean_stats_path: epath.PathLike,
      input_std_stats_path: epath.PathLike,
      output_climatology: epath.PathLike,
      output_variables: Mapping[str, Mapping[str, Any] | None],
      input_dataset_path: epath.PathLike | None = None,
      output_dataset_path: epath.PathLike | None = None,
      reverse_flow: bool = False,
      load_target: bool = False,
      max_lookahead_days: int = 0,
  ):
    """Initializes the loader and precomputes climatology lookup tables."""
    if isinstance(input_member_indexer, str):
      member_indexer: dict[str, Any] = {"member": input_member_indexer}
    else:
      member_indexer = dict(input_member_indexer)
    if "member" not in member_indexer:
      raise ValueError(
          "`input_member_indexer` must contain key `'member'`, got "
          f"{member_indexer!r}."
      )

    self.date_range = date_range
    self.input_variable_names = tuple(input_variable_names)
    self.member_indexer = member_indexer
    self.member_name = str(member_indexer["member"])
    self.output_variables = dict(output_variables)
    self.reverse_flow = reverse_flow
    self.load_target = load_target

    if not reverse_flow and input_dataset_path is None:
      raise ValueError(
          "`input_dataset_path` is required when `reverse_flow=False`."
      )
    if (reverse_flow or load_target) and output_dataset_path is None:
      raise ValueError(
          "`output_dataset_path` is required when `reverse_flow=True` or "
          "`load_target=True`."
      )

    if max_lookahead_days < 0:
      raise ValueError(
          f"`max_lookahead_days` must be >= 0, got {max_lookahead_days}."
      )

    self._input_ds: xr.Dataset | None = (
        xrts.open_zarr(str(input_dataset_path))
        if input_dataset_path is not None
        else None
    )
    self._output_ds: xr.Dataset | None = (
        xrts.open_zarr(str(output_dataset_path))
        if (output_dataset_path is not None and (reverse_flow or load_target))
        else None
    )

    # Resolve target dates using actual dataset coordinates (no-leap safe).
    source_ds = self._output_ds if reverse_flow else self._input_ds
    if source_ds is None:
      raise RuntimeError("Source dataset was not initialized.")
    all_source_times = np.asarray(xrts.read(source_ds["time"]).data)
    selected_source_times = np.asarray(
        xrts.read(
            source_ds.sel(time=_date_slice_for_dataset(source_ds, date_range))[
                "time"
            ]
        ).data
    )

    if (reverse_flow or load_target) and (
        self._input_ds is not None and self._output_ds is not None
    ):
      other_ds = self._input_ds if reverse_flow else self._output_ds
      other_times = np.asarray(
          xrts.read(
              other_ds.sel(time=_date_slice_for_dataset(other_ds, date_range))[
                  "time"
              ]
          ).data
      )
      selected_times = np.intersect1d(selected_source_times, other_times)
    else:
      selected_times = selected_source_times

    if selected_times.size == 0:
      raise ValueError(
          f"No overlapping timestamps found in date_range={date_range!r}."
      )

    self.time_coords = selected_times
    self.lon_coords = np.asarray(xrts.read(source_ds["longitude"]).data)
    self.lat_coords = np.asarray(xrts.read(source_ds["latitude"]).data)

    # Load daily climatologies and intersect common `dayofyear` coordinates so
    # 365-day (no-leap) and 366-day (Gregorian) climatologies interoperate.
    input_clim_ds = xrts.open_zarr(str(input_climatology))
    output_clim_ds = xrts.open_zarr(str(output_climatology))
    input_doy = np.asarray(
        xrts.read(input_clim_ds["dayofyear"]).data, dtype=np.int32
    )
    output_doy = np.asarray(
        xrts.read(output_clim_ds["dayofyear"]).data, dtype=np.int32
    )
    self._doy_coord = np.intersect1d(input_doy, output_doy).astype(np.int32)
    if self._doy_coord.size == 0:
      raise ValueError(
          "Input and output climatologies share no common `dayofyear` values."
      )
    input_clim_ds = input_clim_ds.sel(dayofyear=self._doy_coord)
    output_clim_ds = output_clim_ds.sel(dayofyear=self._doy_coord)

    # Optional real lookahead days beyond `date_range[1]` to avoid edge padding,
    # keeping only contiguous tail days whose `dayofyear` exists in climatology.
    if max_lookahead_days > 0:
      tail_times = np.sort(
          all_source_times[all_source_times > selected_times[-1]]
      )[:max_lookahead_days]
      if tail_times.size > 0:
        tail_doys = compute_dayofyear(tail_times)
        valid_tail = np.isin(tail_doys, self._doy_coord)
        if not np.all(valid_tail):
          first_invalid = int(np.argmax(~valid_tail))
          tail_times = tail_times[:first_invalid]
      extended_times = np.concatenate([selected_times, tail_times], axis=0)
    else:
      extended_times = selected_times
    self._extended_times = extended_times

    input_var_specs = [(v, member_indexer) for v in self.input_variable_names]
    output_var_specs = list(self.output_variables.items())

    self.input_clim_mean = _select_and_stack_variables(
        input_clim_ds, input_var_specs, lead_dim="dayofyear", suffix=""
    )
    self.input_clim_std = _select_and_stack_variables(
        input_clim_ds, input_var_specs, lead_dim="dayofyear", suffix="_std"
    )
    self.output_clim_mean = _select_and_stack_variables(
        output_clim_ds, output_var_specs, lead_dim="dayofyear", suffix=""
    )
    self.output_clim_std = _select_and_stack_variables(
        output_clim_ds, output_var_specs, lead_dim="dayofyear", suffix="_std"
    )

    if self.input_clim_mean.shape != self.output_clim_mean.shape:
      raise ValueError(
          f"Input climatology shape {self.input_clim_mean.shape} does not "
          f"match output climatology shape {self.output_clim_mean.shape}."
      )

    # Conditioning fields match `dataloaders.py`: standardized LENS2 clim stats.
    clim_mean_of_mean = dataloaders.read_stats_simple(
        input_mean_stats_path, self.input_variable_names, "mean"
    )
    clim_std_of_mean = dataloaders.read_stats_simple(
        input_std_stats_path, self.input_variable_names, "mean"
    )
    clim_mean_of_std = dataloaders.read_stats_simple(
        input_mean_stats_path, self.input_variable_names, "std"
    )
    clim_std_of_std = dataloaders.read_stats_simple(
        input_std_stats_path, self.input_variable_names, "std"
    )

    mean_of_mean = np.concatenate(
        [
            np.asarray(clim_mean_of_mean[v], dtype=np.float32)
            for v in self.input_variable_names
        ],
        axis=-1,
    )
    std_of_mean = np.concatenate(
        [
            np.asarray(clim_std_of_mean[v], dtype=np.float32)
            for v in self.input_variable_names
        ],
        axis=-1,
    )
    mean_of_std = np.concatenate(
        [
            np.asarray(clim_mean_of_std[v], dtype=np.float32)
            for v in self.input_variable_names
        ],
        axis=-1,
    )
    std_of_std = np.concatenate(
        [
            np.asarray(clim_std_of_std[v], dtype=np.float32)
            for v in self.input_variable_names
        ],
        axis=-1,
    )

    expected_stats_shape = self.input_clim_mean.shape[1:]
    for name, arr in (
        ("mean_of_mean", mean_of_mean),
        ("std_of_mean", std_of_mean),
        ("mean_of_std", mean_of_std),
        ("std_of_std", std_of_std),
    ):
      if arr.shape != expected_stats_shape:
        raise ValueError(
            f"Climatology normalization stats `{name}` shape {arr.shape} does "
            f"not match `(lon, lat, C) = {expected_stats_shape}`."
        )

    self.cond_mean_table = (
        (self.input_clim_mean - mean_of_mean[None]) / std_of_mean[None]
    ).astype(np.float32)
    self.cond_std_table = (
        (self.input_clim_std - mean_of_std[None]) / std_of_std[None]
    ).astype(np.float32)

    if self.reverse_flow:
      self.source_clim_mean = self.output_clim_mean
      self.source_clim_std = self.output_clim_std
      self.target_clim_mean = self.input_clim_mean
      self.target_clim_std = self.input_clim_std
    else:
      self.source_clim_mean = self.input_clim_mean
      self.source_clim_std = self.input_clim_std
      self.target_clim_mean = self.output_clim_mean
      self.target_clim_std = self.output_clim_std

    self._selected_doy_indices = self._dates_to_doy_indices(self.time_coords)
    self._extended_doy_indices = self._dates_to_doy_indices(
        self._extended_times
    )

  @classmethod
  def from_configs(
      cls,
      config: ml_collections.ConfigDict | Mapping[str, Any],
      config_eval: ml_collections.ConfigDict | Mapping[str, Any],
      lens2_member_indexer: (
          Sequence[Mapping[str, Any]] | Mapping[str, Any] | str
      ),
      lens2_variable_names: Sequence[str] | None = None,
      era5_variables: Mapping[str, Any] | None = None,
      date_range: tuple[str, str] | None = None,
      reverse_flow: bool = False,
      load_target: bool = False,
      max_lookahead_days: int = 0,
  ) -> "DebiasingInputLoader":
    """Builds a `DebiasingInputLoader` from model and evaluation ConfigDicts."""
    if date_range is None:
      fallback_range = (
          config.get("date_range_eval")
          or config.get("data_range_eval")
          or config_eval.get("date_range")
      )
      if fallback_range is None:
        raise ValueError(
            "`date_range` was not provided and neither `date_range_eval`, "
            "`data_range_eval`, nor `config_eval.date_range` was found."
        )
      date_range = tuple(fallback_range)
    # pylint: disable=protected-access
    if lens2_variable_names is None:
      lens2_variable_names = tuple(
          config.get("lens2_variable_names", dataloaders._LENS2_VARIABLE_NAMES)
      )
    if era5_variables is None:
      era5_variables = config.get("era5_variables", dataloaders._ERA5_VARIABLES)
    if isinstance(era5_variables, ml_collections.ConfigDict):
      era5_variables = era5_variables.to_dict()

    if isinstance(lens2_member_indexer, Sequence) and not isinstance(
        lens2_member_indexer, str
    ):
      if len(lens2_member_indexer) != 1:
        raise ValueError(
            "Expected a single member indexer in `lens2_member_indexer`, got "
            f"{len(lens2_member_indexer)}."
        )
      member_idx = lens2_member_indexer[0]
    else:
      member_idx = lens2_member_indexer

    loader = cls(
        date_range=(str(date_range[0]), str(date_range[1])),
        input_dataset_path=config_eval.get(
            "input_dataset_path", dataloaders._LENS2_DATASET_PATH
        ),
        input_variable_names=lens2_variable_names,
        input_member_indexer=member_idx,
        input_climatology=config_eval.get(
            "input_climatology", dataloaders._LENS2_STATS_PATH
        ),
        input_mean_stats_path=config_eval.get(
            "input_mean_stats_path",
            dataloaders._LENS2_MEAN_CLIMATOLOGY_PATH,
        ),
        input_std_stats_path=config_eval.get(
            "input_std_stats_path",
            dataloaders._LENS2_STD_CLIMATOLOGY_PATH,
        ),
        output_dataset_path=config_eval.get(
            "output_dataset_path", dataloaders._ERA5_DATASET_PATH
        ),
        output_climatology=config_eval.get(
            "output_climatology", dataloaders._ERA5_STATS_PATH
        ),
        output_variables=era5_variables,
        reverse_flow=reverse_flow,
        load_target=load_target,
        max_lookahead_days=max_lookahead_days,
    )
    # pylint: enable=protected-access
    return loader

  @property
  def num_days(self) -> int:
    return int(self.time_coords.shape[0])

  @property
  def spatial_shape(self) -> tuple[int, int]:
    return (
        int(self.input_clim_mean.shape[1]),
        int(self.input_clim_mean.shape[2]),
    )

  @property
  def num_channels(self) -> int:
    return int(self.input_clim_mean.shape[3])

  def _dates_to_doy_indices(self, dates: np.ndarray) -> np.ndarray:
    doy = compute_dayofyear(dates)
    idx = np.searchsorted(self._doy_coord, doy)
    valid = (idx < self._doy_coord.shape[0]) & (
        self._doy_coord[np.minimum(idx, self._doy_coord.shape[0] - 1)] == doy
    )
    if not np.all(valid):
      missing = np.unique(doy[~valid])
      raise KeyError(
          f"Climatology dataset is missing dayofyear values: {missing.tolist()}"
      )
    return idx.astype(np.int32)

  def _read_source_slice(self, times: np.ndarray) -> np.ndarray:
    """Reads and channel-stacks physical source fields for `times`."""
    if self.reverse_flow:
      if self._output_ds is None:
        raise RuntimeError("`output_dataset` is not loaded for reverse flow.")
      sub_ds = self._output_ds.sel(time=times)
      return _select_and_stack_variables(
          sub_ds, list(self.output_variables.items()), lead_dim="time"
      )
    if self._input_ds is None:
      raise RuntimeError("`input_dataset` is not loaded for forward flow.")
    sub_ds = self._input_ds.sel(time=times)
    var_specs = [(v, self.member_indexer) for v in self.input_variable_names]
    return _select_and_stack_variables(sub_ds, var_specs, lead_dim="time")

  def load_normalized_window(
      self, start_day: int, padded_days: int
  ) -> tuple[np.ndarray, np.ndarray]:
    """Loads and climatology-normalizes a window slice `(padded_days, H, W, C)`.

    Uses real lookahead days past `date_range[1]` whenever present in the source
    Zarr and edge-pads only if the window extends past the end of the dataset.
    Reads and normalizes in `_NORM_SLAB_DAYS`-day slabs directly into the output
    buffer to avoid materializing full-horizon fancy-indexed climatology copies.

    Args:
      start_day: Starting index in `self.time_coords`.
      padded_days: Required padded timeline length for the window layout.

    Returns:
      Tuple `(x_norm, doy_indices)` of shapes `(padded_days, H, W, C)`
      (`float32`) and `(padded_days,)` (`int32`).
    """
    if start_day < 0 or start_day >= self.num_days:
      raise ValueError(
          f"`start_day` ({start_day}) out of bounds for `num_days` "
          f"({self.num_days})."
      )
    if padded_days < 1:
      raise ValueError(f"`padded_days` must be >= 1, got {padded_days}.")
    avail_end = min(start_day + padded_days, self._extended_times.shape[0])
    times_slice = self._extended_times[start_day:avail_end]
    doy_slice = self._extended_doy_indices[start_day:avail_end]
    avail_days = int(times_slice.shape[0])

    h, w = self.spatial_shape
    c = self.num_channels
    x_norm = np.empty((padded_days, h, w, c), dtype=np.float32)
    for s in range(0, avail_days, _NORM_SLAB_DAYS):
      e = min(s + _NORM_SLAB_DAYS, avail_days)
      phys = self._read_source_slice(times_slice[s:e])
      doy_s = doy_slice[s:e]
      np.subtract(phys, self.source_clim_mean[doy_s], out=x_norm[s:e])
      np.divide(x_norm[s:e], self.source_clim_std[doy_s], out=x_norm[s:e])

    if avail_days < padded_days:
      x_norm[avail_days:] = x_norm[avail_days - 1]
      doy_out = np.empty((padded_days,), dtype=np.int32)
      doy_out[:avail_days] = doy_slice
      doy_out[avail_days:] = doy_slice[-1]
      doy_slice = doy_out
    return x_norm, doy_slice

  def denormalize_window(
      self,
      x_norm: np.ndarray,
      start_day: int,
      *,
      in_place: bool = False,
  ) -> np.ndarray:
    """Converts normalized window `(window_days, H, W, C)` to physical units.

    Applies climatology denormalization in `_NORM_SLAB_DAYS`-day slabs to avoid
    allocating full-horizon fancy-indexed climatology temporaries.

    Args:
      x_norm: Normalized array of shape `(window_days, H, W, C)`.
      start_day: Starting index in `self.time_coords`.
      in_place: If True and `x_norm` is a writeable `float32` array, overwrites
        `x_norm` in place to avoid allocating a second full-window buffer.

    Returns:
      Physical-unit `float32` array of shape `(window_days, H, W, C)`.
    """
    window_days = x_norm.shape[0]
    if start_day < 0 or start_day + window_days > self.num_days:
      raise ValueError(
          f"Window [{start_day}, {start_day + window_days}) exceeds timeline "
          f"length `num_days` ({self.num_days})."
      )
    doy_idx = self._selected_doy_indices[start_day : start_day + window_days]
    if in_place and x_norm.dtype == np.float32 and x_norm.flags.writeable:
      out = x_norm
    else:
      out = np.empty(x_norm.shape, dtype=np.float32)
    for s in range(0, window_days, _NORM_SLAB_DAYS):
      e = min(s + _NORM_SLAB_DAYS, window_days)
      doy_s = doy_idx[s:e]
      np.multiply(x_norm[s:e], self.target_clim_std[doy_s], out=out[s:e])
      np.add(out[s:e], self.target_clim_mean[doy_s], out=out[s:e])
    return out

  def load_input_and_target_arrays(self) -> tuple[np.ndarray, np.ndarray]:
    """Loads paired physical `(input_array, target_array)` for validation."""
    if self._input_ds is None or self._output_ds is None:
      raise ValueError(
          "Both `input_dataset_path` and `output_dataset_path` (with "
          "`load_target=True`) are required to load input and target arrays."
      )
    input_sub = self._input_ds.sel(time=self.time_coords)
    output_sub = self._output_ds.sel(time=self.time_coords)
    in_specs = [(v, self.member_indexer) for v in self.input_variable_names]
    out_specs = list(self.output_variables.items())
    input_arr = _select_and_stack_variables(
        input_sub, in_specs, lead_dim="time"
    )
    target_arr = _select_and_stack_variables(
        output_sub, out_specs, lead_dim="time"
    )
    return input_arr, target_arr


def _broadcast_bool(flag: bool) -> bool:
  """Broadcasts process 0's boolean flag across all JAX hosts."""
  if jax.process_count() == 1:
    return bool(flag)
  val = np.asarray(bool(flag) if jax.process_index() == 0 else False)
  return bool(multihost_utils.broadcast_one_to_all(val))


def _sync_hosts(tag: str) -> None:
  """Synchronizes all JAX processes when running multi-host."""
  if jax.process_count() > 1:
    multihost_utils.sync_global_devices(tag)


def _atomic_save_hdf5(path: epath.Path, data: Mapping[str, Any]) -> None:
  """Atomically saves an HDF5 dict via a `.tmp` sibling and rename."""
  tmp_path = epath.Path(f"{path}.tmp")
  hdf5_utils.save_array_dict(tmp_path, data)
  filesys.replace(tmp_path, path)


def _zarr_in_progress_marker(store_path: epath.PathLike) -> epath.Path:
  """Returns the sibling `.in_progress` marker path for a Zarr store."""
  return epath.Path(f"{str(store_path).rstrip('/')}.in_progress")


def is_zarr_complete(store_path: epath.PathLike) -> bool:
  """Returns True if `store_path` exists and is not mid-write."""
  return filesys.exists(store_path) and not filesys.exists(
      _zarr_in_progress_marker(store_path)
  )


@dataclasses.dataclass
class DebiasingTrajectorySamplerParallel:
  """Parallel time-coherent MultiFlow sampler for long-horizon debiasing.

  Attributes:
    input_loader: `DebiasingInputLoader` providing daily trajectories and
      climatology tables.
    flow_model: Flax module (`RescaledUnet3d` or `RescaledUnet`) predicting the
      Rectified Flow velocity field.
    model_variables: Frozen Flax variable dict (`{"params": ...}`).
    segment_length: Fixed temporal length `L` of the trained model.
    overlap_days: Number of overlapping days `O` (`0 <= O <= L // 2`).
    num_sampling_steps: Number of ODE steps when `tspan` is not specified.
    tspan: Optional explicit 1D time grid (defaults to `linspace(0.0, 1.0,
      num_sampling_steps + 1)`). Unlike legacy
      `inference_utils.sampling_from_batch` (which used `jnp.arange(0.0, 1.0,
      1.0 / N)` stopping at `1 - 1/N`), this integrates the complete unit
      interval `[0.0, 1.0]`; pass an explicit `tspan` to reproduce legacy
      endpoint behavior.
    solver_type: Explicit ODE integrator (`"euler"`, `"heun"`, `"rk4"`).
    blend_mode: Overlap blending profile (`"uniform"`, `"linear"`, `"cosine"`).
    time_to_channel: Whether the backbone expects time stacked into channels.
    reverse_flow: If True, integrates ERA5 -> LENS2 via `-v(x, 1 - s)`.
    micro_batch_size: Local micro-batch size per device inside `jax.lax.scan`.
    max_segments_per_device: Optional super-window cap `K_max` per device. When
      `None`, runs a single exact global bidirectional MultiFlow solve. When
      set, partitions into overlapping super-windows coupled by causal
      left-boundary velocity pinning (guaranteeing exact `C^0` boundary
      continuity while truncating backward-in-time coupling across super-window
      seams).
    gather_slab_size: Local segments gathered per `process_allgather` slab.
    cond_dtype: Optional dtype for replicated climatology conditioning tables
      (defaults to `jnp.float32`; `None` also resolves to `jnp.float32`).
      Setting `jnp.bfloat16` halves conditioning table HBM (~0.4 GB vs ~0.8 GB)
      and slightly quantizes conditioning inputs (including on `float32`
      checkpoints whose conditioning resize/norm layers inherit the input
      conditioning dtype).
    check_overlap_atol: Tolerance for overlap consistency verification.
    devices: Optional explicit device list (defaults to `jax.devices()`).
  """

  input_loader: DebiasingInputLoader
  flow_model: nn.Module
  model_variables: Mapping[str, Any]
  segment_length: int
  overlap_days: int = 2
  num_sampling_steps: int = 100
  tspan: Array | None = None
  solver_type: SolverType = "rk4"
  blend_mode: BlendMode = "uniform"
  time_to_channel: bool = False
  reverse_flow: bool = False
  micro_batch_size: int = 1
  max_segments_per_device: int | None = None
  gather_slab_size: int = 8
  cond_dtype: Any = jnp.float32
  check_overlap_atol: float | None = 1e-4
  devices: Sequence[jax.Device] | None = None

  def __post_init__(self):
    if self.reverse_flow != self.input_loader.reverse_flow:
      raise ValueError(
          f"`reverse_flow` ({self.reverse_flow}) must match "
          f"`input_loader.reverse_flow` ({self.input_loader.reverse_flow})."
      )
    if self.tspan is None:
      if self.num_sampling_steps < 1:
        raise ValueError(
            f"`num_sampling_steps` must be >= 1, got {self.num_sampling_steps}."
        )
      self.tspan = jnp.linspace(
          0.0, 1.0, self.num_sampling_steps + 1, dtype=jnp.float32
      )
    else:
      tspan_np = np.asarray(self.tspan, dtype=np.float32)
      if tspan_np.ndim != 1 or tspan_np.shape[0] < 2:
        raise ValueError(
            "`tspan` must be 1D with at least 2 points, got shape "
            f"{tspan_np.shape}."
        )
      if not np.all(np.isfinite(tspan_np)):
        raise ValueError("`tspan` must contain only finite values.")
      self.tspan = jnp.asarray(tspan_np, dtype=jnp.float32)

    self._solver = ParallelMultiFlowSolver.from_flax_module(
        flow_model=self.flow_model,
        segment_length=self.segment_length,
        overlap_days=self.overlap_days,
        solver_type=self.solver_type,
        blend_mode=self.blend_mode,
        time_to_channel=self.time_to_channel,
        reverse_flow=self.reverse_flow,
        micro_batch_size=self.micro_batch_size,
        devices=self.devices,
    )
    # Validate window plan eagerly.
    self._window_plan = compute_window_plan(
        total_days=self.input_loader.num_days,
        segment_length=self.segment_length,
        overlap_days=self.overlap_days,
        num_devices=len(self._solver.devices),
        micro_batch_size=self.micro_batch_size,
        max_segments_per_device=self.max_segments_per_device,
    )

  @property
  def window_plan(self) -> list[SuperWindowSpec]:
    """Ordered list of `SuperWindowSpec` covering the full timeline."""
    return self._window_plan

  def _checkpoint_paths(
      self,
      checkpoint_dir: epath.PathLike,
      member_tag: str,
      window_idx: int,
  ) -> tuple[epath.Path, epath.Path]:
    base = epath.Path(checkpoint_dir)
    out_path = base / f"{member_tag}_window_{window_idx:04d}.hdf5"
    pin_path = base / f"{member_tag}_window_{window_idx:04d}_pin.hdf5"
    return out_path, pin_path

  def _iter_windows(
      self,
      checkpoint_dir: epath.PathLike | None = None,
      member_tag: str | None = None,
      collect_on_all_hosts: bool = True,
  ):
    """Yields `(window_spec, emitted_physical_array)` across all windows."""
    tspan = self.tspan
    if tspan is None:
      raise RuntimeError("`tspan` was not initialized.")
    tag = member_tag or self.input_loader.member_name
    plan = self._window_plan
    use_pin_io = len(plan) > 1 and self.overlap_days > 0
    keep_output = collect_on_all_hosts or (jax.process_index() == 0)
    h, w = self.input_loader.spatial_shape
    c = self.input_loader.num_channels
    num_steps = int(tspan.shape[0]) - 1
    expected_pin_shape = (
        num_steps,
        self._solver.num_stages,
        self.overlap_days,
        h,
        w,
        c,
    )

    cond_np_dtype = (
        jnp.float32 if self.cond_dtype is None else jnp.dtype(self.cond_dtype)
    )
    cond_mean_dev = _replicate_to_mesh(
        self.input_loader.cond_mean_table.astype(cond_np_dtype),
        self._solver.mesh,
    )
    cond_std_dev = _replicate_to_mesh(
        self.input_loader.cond_std_table.astype(cond_np_dtype),
        self._solver.mesh,
    )
    params_dev = _replicate_to_mesh(self.model_variables, self._solver.mesh)

    prev_pin_history: np.ndarray | None = None
    prev_tail_phys: np.ndarray | None = None

    for idx, spec in enumerate(plan):
      logging.info(
          "Debiasing window %d / %d (days [%d, %d), active_segs=%d, "
          "segs_per_device=%d, apply_pin=%s, record_pin=%s)",
          spec.window_idx + 1,
          len(plan),
          spec.start_day,
          spec.start_day + spec.window_days,
          spec.layout.num_active_segments,
          spec.layout.segments_per_device,
          spec.apply_left_pin,
          spec.record_right_pin,
      )

      ckpt_out_path = None
      ckpt_pin_path = None
      ckpt_ready = False
      if checkpoint_dir is not None:
        ckpt_out_path, ckpt_pin_path = self._checkpoint_paths(
            checkpoint_dir, tag, spec.window_idx
        )
        local_exists = False
        if jax.process_index() == 0:
          local_exists = filesys.exists(ckpt_out_path) and (
              not spec.record_right_pin or filesys.exists(ckpt_pin_path)
          )
        ckpt_ready = _broadcast_bool(local_exists)

      window_phys: np.ndarray | None = None
      if ckpt_ready and ckpt_out_path is not None:
        logging.info(
            "Resuming window %d from checkpoint %s",
            spec.window_idx,
            ckpt_out_path,
        )
        expected_win_shape = (spec.window_days, h, w, c)
        shape_ok = True
        bad_shape: tuple[int, ...] | None = None
        if keep_output:
          saved = hdf5_utils.read_all_arrays_as_dict(ckpt_out_path)
          window_phys = np.asarray(saved["samples"], dtype=np.float32)
          if window_phys.shape != expected_win_shape:
            shape_ok = False
            bad_shape = window_phys.shape
        if not _broadcast_bool(shape_ok):
          raise ValueError(
              f"Checkpoint {ckpt_out_path} has shape {bad_shape}, "
              f"expected {expected_win_shape}. Clear stale window "
              "checkpoints before changing horizon or windowing config."
          )
        # Only load `right_pin_history` when the next window is not yet cached.
        need_pin_for_next = False
        if (
            spec.record_right_pin
            and ckpt_pin_path is not None
            and checkpoint_dir is not None
            and idx + 1 < len(plan)
        ):
          next_spec = plan[idx + 1]
          next_out, next_pin = self._checkpoint_paths(
              checkpoint_dir, tag, next_spec.window_idx
          )
          next_exists = False
          if jax.process_index() == 0:
            next_exists = filesys.exists(next_out) and (
                not next_spec.record_right_pin or filesys.exists(next_pin)
            )
          need_pin_for_next = not _broadcast_bool(next_exists)
        if need_pin_for_next and ckpt_pin_path is not None:
          pin_saved = hdf5_utils.read_all_arrays_as_dict(ckpt_pin_path)
          prev_pin_history = np.asarray(
              pin_saved["right_pin_history"], dtype=np.float32
          )
          if prev_pin_history.shape != expected_pin_shape:
            raise ValueError(
                f"Pin checkpoint {ckpt_pin_path} has shape "
                f"{prev_pin_history.shape}, expected {expected_pin_shape}. "
                "Clear stale window checkpoints before changing solver or "
                "step configuration."
            )
        else:
          prev_pin_history = None
      else:

        def _load_and_shard_window(
            win_spec: SuperWindowSpec = spec,
        ) -> tuple[Array, Array]:
          x_norm, doy_idx = self.input_loader.load_normalized_window(
              win_spec.start_day, win_spec.layout.padded_days
          )
          state_s = _shard_series_to_mesh(
              x_norm, win_spec.layout, self._solver.mesh, dtype=np.float32
          )
          doy_s = _shard_series_to_mesh(
              doy_idx, win_spec.layout, self._solver.mesh, dtype=np.int32
          )
          return state_s, doy_s

        # pylint: disable=protected-access
        stitched_norm, right_pin = self._solver._integrate_sharded_window(
            load_sharded_fn=_load_and_shard_window,
            cond_mean_table=cond_mean_dev,
            cond_std_table=cond_std_dev,
            params=params_dev,
            layout=spec.layout,
            tspan=tspan,
            left_pin_history=prev_pin_history if spec.apply_left_pin else None,
            record_right_pin=spec.record_right_pin,
            use_pin_io=use_pin_io,
            gather_slab_size=self.gather_slab_size,
            check_overlap_atol=self.check_overlap_atol,
            return_on_host0_only=not collect_on_all_hosts,
        )
        # pylint: enable=protected-access
        if keep_output:
          window_phys = self.input_loader.denormalize_window(
              stitched_norm, start_day=spec.start_day, in_place=True
          )
        del stitched_norm
        prev_pin_history = right_pin

        if checkpoint_dir is not None and ckpt_out_path is not None:
          if jax.process_index() == 0:
            if window_phys is None:
              raise RuntimeError(
                  "Process 0 expected non-None `window_phys` for checkpointing."
              )
            _atomic_save_hdf5(ckpt_out_path, {"samples": window_phys})
            if (
                spec.record_right_pin
                and right_pin is not None
                and ckpt_pin_path is not None
            ):
              _atomic_save_hdf5(ckpt_pin_path, {"right_pin_history": right_pin})
          _sync_hosts(f"debiasing_window_ckpt_{spec.window_idx}")

      # Verify super-window boundary continuity on the pinned overlap region.
      boundary_ok = True
      max_diff = 0.0
      if (
          window_phys is not None
          and spec.apply_left_pin
          and prev_tail_phys is not None
          and self.check_overlap_atol is not None
      ):
        head_phys = window_phys[: self.overlap_days]
        max_diff = float(np.max(np.abs(head_phys - prev_tail_phys)))
        # Denormalized physical fields can have O(10^5) scale (e.g. MSLP in Pa),
        # so check relative + absolute tolerance via np.allclose.
        if not np.allclose(
            head_phys,
            prev_tail_phys,
            rtol=1e-4,
            atol=self.check_overlap_atol,
        ):
          boundary_ok = False
      if spec.apply_left_pin and self.check_overlap_atol is not None:
        if not _broadcast_bool(boundary_ok):
          raise ValueError(
              "Super-window boundary mismatch between windows "
              f"{spec.window_idx - 1} and {spec.window_idx}: "
              f"max |diff| = {max_diff:.3e}."
          )

      if window_phys is not None and self.overlap_days > 0:
        prev_tail_phys = window_phys[-self.overlap_days :].copy()

      emitted = (
          window_phys[spec.emit_offset_in_window :]
          if window_phys is not None
          else np.empty((0, h, w, c), dtype=np.float32)
      )
      del window_phys
      yield spec, emitted

  def sample_trajectory(
      self,
      checkpoint_dir: epath.PathLike | None = None,
      member_tag: str | None = None,
  ) -> dict[str, np.ndarray]:
    """Runs time-coherent parallel debiasing and returns the full trajectory.

    Args:
      checkpoint_dir: Optional directory for per-window HDF5 checkpoints.
      member_tag: Optional unique tag prefixing checkpoint filenames (defaults
        to `input_loader.member_name`).

    Returns:
      Dictionary with `"time_stamps"` `(N,)` and `"output_array"`
      `(N, lon, lat, vars)` in physical units (`float32`).
    """
    h, w = self.input_loader.spatial_shape
    c = self.input_loader.num_channels
    output_array = np.empty(
        (self.input_loader.num_days, h, w, c), dtype=np.float32
    )
    for spec, emitted in self._iter_windows(
        checkpoint_dir=checkpoint_dir,
        member_tag=member_tag,
        collect_on_all_hosts=True,
    ):
      output_array[spec.global_write_start : spec.global_write_end] = emitted
    return {
        "time_stamps": self.input_loader.time_coords,
        "output_array": output_array,
    }

  def generate_and_save(
      self,
      store_path: epath.PathLike,
      variables: Sequence[str] | None = None,
      time_chunk: int = 128,
      checkpoint_dir: epath.PathLike | None = None,
      member_tag: str | None = None,
      overwrite: bool = True,
      checkpoint_single_window: bool = False,
  ) -> None:
    """Debiases the trajectory and streams chunk-aligned writes to a Zarr store.

    Pre-initializes the Zarr store lazily with Dask zeros and flushes strictly
    `time_chunk`-aligned `region={"time": slice(...)}` blocks from Process 0,
    bounding host RAM to a single super-window plus `< time_chunk` days even
    for 140-year trajectories. Writes a sibling `.in_progress` marker before
    initialization and removes it only after all days are written, so
    preempted runs are reliably detected and resumed via `is_zarr_complete`.

    Args:
      store_path: Destination `.zarr` directory path.
      variables: Optional variable name coordinate values of length `C`.
      time_chunk: Zarr chunk size along `"time"`.
      checkpoint_dir: Optional directory for per-window HDF5 resume checkpoints.
      member_tag: Optional tag prefixing checkpoint filenames.
      overwrite: If True, removes any pre-existing store at `store_path`.
      checkpoint_single_window: If False (default) and the rollout consists of a
        single window (`len(self.window_plan) == 1`), skips writing a redundant
        full-horizon HDF5 checkpoint immediately prior to Zarr streaming (which
        would otherwise triple peak host RAM inside `hdf5_utils.save_array_dict`
        without enabling mid-rollout resume).

    Raises:
      ValueError: If `time_chunk < 1` or `len(variables) != num_channels`.
      FileExistsError: If `overwrite=False` and `store_path` already exists.
      RuntimeError: If the final written day count does not match `num_days`.
    """
    if time_chunk < 1:
      raise ValueError(f"`time_chunk` must be >= 1, got {time_chunk}.")

    n_days = self.input_loader.num_days
    h, w = self.input_loader.spatial_shape
    c = self.input_loader.num_channels
    effective_chunk = min(time_chunk, n_days)

    coords: dict[str, Any] = {
        "time": self.input_loader.time_coords,
        "longitude": self.input_loader.lon_coords,
        "latitude": self.input_loader.lat_coords,
    }
    if variables is not None:
      if len(variables) != c:
        raise ValueError(
            f"Length of `variables` ({len(variables)}) does not match "
            f"channel count ({c})."
        )
      coords["variables"] = np.asarray(list(variables))

    store_exists = _broadcast_bool(
        filesys.exists(store_path) if jax.process_index() == 0 else False
    )
    if not overwrite and store_exists:
      raise FileExistsError(
          f"Zarr store already exists at {store_path} and `overwrite=False`."
      )

    marker_path = _zarr_in_progress_marker(store_path)
    if jax.process_index() == 0:
      logging.info("Initializing debiasing Zarr store at %s", store_path)
      parent_dir = epath.Path(store_path).parent
      if str(parent_dir) and not filesys.exists(parent_dir):
        filesys.makedirs(parent_dir, exist_ok=True)
      # Create `.in_progress` marker before initializing Zarr so a preemption
      # at any point cannot leave a partial store mistaken as complete.
      with filesys.open(marker_path, "w") as f:
        f.write("in_progress\n")
      if overwrite and filesys.exists(store_path):
        logging.info("Existing Zarr store found at %s. Removing.", store_path)
        filesys.rmtree(store_path)
      init_ds = xr.Dataset({
          "reflow": xr.DataArray(
              da.zeros((n_days, h, w, c), dtype=np.float32),
              dims=["time", "longitude", "latitude", "variables"],
              coords=coords,
          )
      }).chunk({
          "time": effective_chunk,
          "longitude": -1,
          "latitude": -1,
          "variables": -1,
      })
      init_ds.to_zarr(store_path, consolidated=True, compute=False)

    _sync_hosts("debiasing_zarr_init")

    pending: list[np.ndarray] = []
    written_up_to = 0
    num_windows = len(self._window_plan)
    effective_ckpt_dir = checkpoint_dir
    if (
        checkpoint_dir is not None
        and num_windows == 1
        and not checkpoint_single_window
    ):
      logging.info(
          "Skipping redundant single-window HDF5 checkpoint in "
          "`generate_and_save` (streaming directly to %s).",
          store_path,
      )
      effective_ckpt_dir = None

    for spec, emitted in self._iter_windows(
        checkpoint_dir=effective_ckpt_dir,
        member_tag=member_tag,
        collect_on_all_hosts=False,
    ):
      if jax.process_index() != 0:
        continue

      pending.append(emitted)
      buf_len = sum(arr.shape[0] for arr in pending)
      is_last = spec.window_idx == num_windows - 1

      if is_last:
        to_write = (
            pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
        )
        pending = []
      else:
        n_flush = (buf_len // effective_chunk) * effective_chunk
        if n_flush == 0:
          continue
        merged = (
            pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
        )
        to_write = merged[:n_flush]
        remainder = merged[n_flush:]
        # Copy the small `< effective_chunk` tail so the full window buffer
        # `merged` can be freed immediately after writing.
        pending = [remainder.copy()] if remainder.shape[0] > 0 else []
        del merged, remainder

      write_end = written_up_to + to_write.shape[0]
      chunk_ds = xr.Dataset({
          "reflow": xr.DataArray(
              to_write,
              dims=["time", "longitude", "latitude", "variables"],
          )
      }).chunk({
          "time": effective_chunk,
          "longitude": -1,
          "latitude": -1,
          "variables": -1,
      })
      chunk_ds.to_zarr(
          store_path,
          compute=True,
          region={"time": slice(written_up_to, write_end)},
      )
      del to_write, chunk_ds
      written_up_to = write_end

    if jax.process_index() == 0:
      if written_up_to != n_days:
        raise RuntimeError(
            f"Expected to write {n_days} days to {store_path}, but wrote "
            f"{written_up_to}."
        )
      if filesys.exists(marker_path):
        filesys.remove(marker_path)
    _sync_hosts("debiasing_zarr_done")
    logging.info("Time-coherent debiasing saved to %s", store_path)
