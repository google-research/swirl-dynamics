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
     bidirectional MultiFlow).
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import importlib
import math
from typing import Any, Literal

import flax.linen as nn
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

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

  if isinstance(max_segments_per_device, bool) or not isinstance(
      max_segments_per_device, int
  ):
    raise ValueError(
        "`max_segments_per_device` must be an int or None, got "
        f"{max_segments_per_device!r} "
        f"({type(max_segments_per_device).__name__})."
    )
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
      Must be provided together with `left_pin`.
    left_pin: Optional replicated `(O, H, W, C)` velocity pinned to segment 0.
      Must be provided together with `apply_left_pin`.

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
  if (apply_left_pin is None) != (left_pin is None):
    raise ValueError(
        "`apply_left_pin` and `left_pin` must either both be provided or both "
        "be `None`."
    )
  if overlap_days == 0:
    return v
  if blend_weights.shape != (overlap_days, 1, 1, 1):
    raise ValueError(
        f"`blend_weights` must have shape {(overlap_days, 1, 1, 1)}, got "
        f"{blend_weights.shape}."
    )
  if left_pin is not None and left_pin.shape != (overlap_days, *v.shape[2:]):
    raise ValueError(
        f"`left_pin` must have shape {(overlap_days, *v.shape[2:])}, got "
        f"{left_pin.shape}."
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


def replicate_to_mesh(tree: Any, mesh: jax.sharding.Mesh) -> Any:
  """Replicates a pytree of NumPy or JAX arrays onto `mesh`.

  On single-host runs (`jax.process_count() == 1`), `jax.Array` leaves are
  transferred via `jax.device_put` to avoid host round-trips. On multi-host
  runs (`jax.process_count() > 1`), every leaf must be either host-replicated
  identical data (e.g., a NumPy array or fully addressable `jax.Array`) or a
  global `jax.Array` already sharded over `mesh.devices`; any remaining
  non-fully-addressable leaf raises `ValueError` instead of entering an
  asymmetric collective.

  Args:
    tree: Pytree of NumPy arrays, scalars, or `jax.Array`s.
    mesh: Target `jax.sharding.Mesh`.

  Returns:
    Pytree with the same structure whose leaves are replicated on `mesh`.
  """
  rep_sharding = jax.sharding.NamedSharding(mesh, P())
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  is_multihost = jax.process_count() > 1
  if is_multihost:
    mesh_is_multihost = (
        len({d.process_index for d in rep_sharding.device_set}) > 1
    )
    if mesh_is_multihost:
      # Only reshard arrays whose global device set matches `mesh.devices` so
      # all processes agree before entering the collective `jax.jit`.
      reshard_indices = [
          i
          for i, x in enumerate(leaves)
          if isinstance(x, jax.Array)
          and x.sharding != rep_sharding
          and x.sharding.device_set == rep_sharding.device_set
      ]
      if reshard_indices:
        reshard_tuple = tuple(leaves[i] for i in reshard_indices)
        replicated = jax.jit(
            _identity,
            out_shardings=(rep_sharding,) * len(reshard_tuple),
        )(reshard_tuple)
        for i, rep_val in zip(reshard_indices, replicated):
          leaves[i] = rep_val

  out_leaves = []
  for x in leaves:
    if isinstance(x, jax.Array) and x.sharding == rep_sharding:
      out_leaves.append(x)
    elif isinstance(x, jax.Array) and not is_multihost:
      out_leaves.append(jax.device_put(x, rep_sharding))
    elif isinstance(x, jax.Array) and not x.is_fully_addressable:
      raise ValueError(
          "Cannot replicate a non-fully-addressable `jax.Array` whose device "
          "set does not match `mesh.devices`."
      )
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
  if series.shape[0] < layout.total_days:
    raise ValueError(
        f"`series` length ({series.shape[0]}) is smaller than "
        f"`layout.total_days` ({layout.total_days})."
    )
  max_idx = min(series.shape[0], layout.padded_days) - 1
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
    day_idx = np.minimum(slot_starts[:, None] + offsets, max_idx)
    shard = series[day_idx].reshape(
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
      cond_mean_table: Replicated `(N_doy, H, W, C)` conditioning mean table
        (see `replicate_to_mesh`).
      cond_std_table: Replicated `(N_doy, H, W, C)` conditioning std table (see
        `replicate_to_mesh`).
      params: Replicated model variables/parameters on `self.mesh` (see
        `replicate_to_mesh`).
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
      cond_mean_table: Replicated `(N_doy, H, W, C)` conditioning mean table
        (see `replicate_to_mesh`).
      cond_std_table: Replicated `(N_doy, H, W, C)` conditioning std table (see
        `replicate_to_mesh`).
      params: Replicated model variables/parameters on `self.mesh` (see
        `replicate_to_mesh`).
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
    num_active_dev = replicate_to_mesh(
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
        replicate_to_mesh(np.bool_(apply_left_pin_flag), self.mesh)
        if pin_active
        else None
    )
    if pin_active and not apply_left_pin_flag:
      zero_stage_pin_dev = replicate_to_mesh(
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
        cached = replicate_to_mesh(f32, self.mesh)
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
          pin_stage_dev = replicate_to_mesh(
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
