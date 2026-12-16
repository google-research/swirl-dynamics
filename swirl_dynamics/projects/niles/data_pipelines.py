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

"""Lazy Grain-based HDF5 trajectory window data pipelines for NiLES.

Eliminates eager full-dataset window stacking and removes `tensorflow_datasets`
and `tf.data` dependencies in favor of `grain.python.DataLoader` and
`etils.epath` (supporting both local and remote filesystems).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from etils import epath
import grain.python as pygrain
import h5py
import jax
import numpy as np
from swirl_dynamics.data import pygrain_sources


def _read_only_view(array: Any, *, dtype: Any = None) -> np.ndarray:
  """Returns a read-only view of `array` without altering the caller's array."""
  view = np.asarray(array, dtype=dtype).view()
  view.flags.writeable = False
  return view


def _validate_positive_int(name: str, value: int) -> int:
  """Validates that `value` is a positive non-boolean integer."""
  if (
      isinstance(value, (bool, np.bool_))
      or not isinstance(value, (int, np.integer))
      or value <= 0
  ):
    raise ValueError(f"{name} must be a positive integer, got {value!r}.")
  return int(value)


def _compute_num_windows(
    num_frames: int,
    num_window_frames: int,
    window_stride: int,
    window_step: int,
) -> int:
  """Computes the number of valid strided trajectory windows in a shard."""
  num_window_frames = _validate_positive_int(
      "num_window_frames", num_window_frames
  )
  window_stride = _validate_positive_int("window_stride", window_stride)
  window_step = _validate_positive_int("window_step", window_step)
  effective_span = (num_window_frames - 1) * window_step + 1
  if num_frames < effective_span:
    raise ValueError(
        f"Shard length {num_frames} is smaller than required window span"
        f" {effective_span} ({num_window_frames=}, {window_step=})."
    )
  return (num_frames - effective_span) // window_stride + 1


def _resolve_window_slice(
    cum_windows: np.ndarray,
    total_windows: int,
    record_key: int,
    window_stride: int,
    effective_span: int,
) -> tuple[int, int, int]:
  """Resolves a global window index to `(shard_idx, start, stop)`."""
  if record_key < 0:
    record_key += total_windows
  if record_key < 0 or record_key >= total_windows:
    raise IndexError(
        f"Index {record_key} out of bounds for length {total_windows}."
    )
  shard_idx = int(np.searchsorted(cum_windows, record_key, side="right"))
  shard_offset = 0 if shard_idx == 0 else int(cum_windows[shard_idx - 1])
  local_window_idx = record_key - shard_offset
  start = local_window_idx * window_stride
  stop = start + effective_span
  return shard_idx, start, stop


class Hdf5TrajectoryWindowSource(pygrain.RandomAccessDataSource):
  """Lazy `RandomAccessDataSource` slicing `(u, p)` windows from HDF5 shards.

  Only reads shard metadata (frame counts) at construction time. Individual
  windows are sliced directly from HDF5 datasets on demand, avoiding O(N*W)
  in-memory duplication of overlapping windows.
  """

  def __init__(
      self,
      file_paths: Sequence[epath.PathLike],
      *,
      num_window_frames: int,
      window_stride: int = 1,
      window_step: int = 1,
      keys: Sequence[str] = ("u", "p"),
      dtype: Any = np.float64,
  ):
    """Initializes the HDF5 window data source.

    Args:
      file_paths: Ordered sequence of HDF5 shard paths. Each shard must contain
        datasets for every key in `keys` with matching leading time axis.
      num_window_frames: Number of frames per returned window (e.g. `time_order
        + num_rollout_steps`).
      window_stride: Step size between consecutive window start indices.
      window_step: Temporal subsampling stride within each window.
      keys: Dataset keys to slice from each shard (default `("u", "p")`).
      dtype: Output NumPy dtype for sliced arrays (default `np.float64` for
        SEM).

    Raises:
      ValueError: If `file_paths` or `keys` is empty, or shard datasets have
        mismatched leading time dimensions.
      FileNotFoundError: If any shard path in `file_paths` does not exist.
    """
    if not file_paths:
      raise ValueError("file_paths must be non-empty.")
    if not keys:
      raise ValueError("keys must be non-empty.")
    self._file_paths = [epath.Path(p) for p in file_paths]
    self._num_window_frames = _validate_positive_int(
        "num_window_frames", num_window_frames
    )
    self._window_stride = _validate_positive_int("window_stride", window_stride)
    self._window_step = _validate_positive_int("window_step", window_step)
    self._keys = tuple(keys)
    self._dtype = dtype
    self._effective_span = (self._num_window_frames - 1) * self._window_step + 1

    shard_window_counts: list[int] = []
    for path in self._file_paths:
      if not path.exists():
        raise FileNotFoundError(f"HDF5 shard not found: {path}")
      with path.open("rb") as f:
        with h5py.File(f, "r") as hf:
          lengths: dict[str, int] = {}
          for k in self._keys:
            ds = hf[k]
            if ds.ndim < 1:
              raise ValueError(
                  f"Dataset {k!r} in {path} must have a leading time axis"
                  f" (ndim >= 1), got shape {ds.shape}."
              )
            lengths[k] = int(ds.shape[0])
          unique_lengths = set(lengths.values())
          if len(unique_lengths) != 1:
            raise ValueError(
                f"Mismatched time axis lengths in {path}: {lengths}."
            )
          num_frames = next(iter(unique_lengths))
      shard_window_counts.append(
          _compute_num_windows(
              num_frames,
              self._num_window_frames,
              self._window_stride,
              self._window_step,
          )
      )

    self._cum_windows = np.cumsum(shard_window_counts, dtype=np.int64)
    self._total_windows = int(self._cum_windows[-1])

  def __len__(self) -> int:
    return self._total_windows

  def __repr__(self) -> str:
    return (
        f"{type(self).__name__}(num_windows={self._total_windows}, "
        f"num_window_frames={self._num_window_frames}, "
        f"window_stride={self._window_stride}, "
        f"window_step={self._window_step})"
    )

  def __getitem__(self, record_key: int) -> dict[str, np.ndarray]:
    shard_idx, start, stop = _resolve_window_slice(
        self._cum_windows,
        self._total_windows,
        record_key,
        self._window_stride,
        self._effective_span,
    )

    path = self._file_paths[shard_idx]
    sample: dict[str, np.ndarray] = {}
    # TODO: Cache bounded per-process/thread-local HDF5 handles
    # (with PID check, cleared in __getstate__) if remote shard I/O becomes a
    # bottleneck.
    with path.open("rb") as f:
      with h5py.File(f, "r") as hf:
        for key in self._keys:
          sample[key] = np.asarray(
              hf[key][start : stop : self._window_step], dtype=self._dtype
          )
    return sample


class InMemoryTrajectoryWindowSource(pygrain.RandomAccessDataSource):
  """Lazy windowing `RandomAccessDataSource` over in-memory trajectories."""

  def __init__(
      self,
      trajectories: Sequence[Mapping[str, np.ndarray]],
      *,
      num_window_frames: int,
      window_stride: int = 1,
      window_step: int = 1,
      keys: Sequence[str] = ("u", "p"),
      dtype: Any = np.float64,
  ):
    """Initializes the in-memory trajectory window data source.

    Args:
      trajectories: Sequence of trajectory dictionaries containing arrays for
        every key in `keys` with matching leading time dimensions.
      num_window_frames: Number of frames per returned window.
      window_stride: Step size between consecutive window start indices.
      window_step: Temporal subsampling stride within each window.
      keys: Dictionary keys to extract from each trajectory.
      dtype: Output NumPy dtype for stored arrays.

    Raises:
      ValueError: If `trajectories` or `keys` is empty, any array has
        `ndim < 1`, keys have mismatched leading time lengths, or window
        parameters are invalid.
    """
    if not trajectories:
      raise ValueError("trajectories must be non-empty.")
    if not keys:
      raise ValueError("keys must be non-empty.")
    self._num_window_frames = _validate_positive_int(
        "num_window_frames", num_window_frames
    )
    self._window_stride = _validate_positive_int("window_stride", window_stride)
    self._window_step = _validate_positive_int("window_step", window_step)
    self._keys = tuple(keys)
    self._effective_span = (self._num_window_frames - 1) * self._window_step + 1
    self._trajectories = [
        {k: _read_only_view(traj[k], dtype=dtype) for k in self._keys}
        for traj in trajectories
    ]

    counts = []
    for traj in self._trajectories:
      lengths: dict[str, int] = {}
      for k in self._keys:
        if traj[k].ndim < 1:
          raise ValueError(
              f"Trajectory array for key {k!r} must have ndim >= 1, got shape"
              f" {traj[k].shape}."
          )
        lengths[k] = int(traj[k].shape[0])
      if len(set(lengths.values())) != 1:
        raise ValueError(f"Mismatched trajectory lengths: {lengths}.")
      counts.append(
          _compute_num_windows(
              next(iter(lengths.values())),
              self._num_window_frames,
              self._window_stride,
              self._window_step,
          )
      )
    self._cum_windows = np.cumsum(counts, dtype=np.int64)
    self._total_windows = int(self._cum_windows[-1])

  def __len__(self) -> int:
    return self._total_windows

  def __repr__(self) -> str:
    return (
        f"{type(self).__name__}(num_windows={self._total_windows}, "
        f"num_window_frames={self._num_window_frames}, "
        f"window_stride={self._window_stride}, "
        f"window_step={self._window_step})"
    )

  def __setstate__(self, state: dict[str, Any]) -> None:
    # Arrays become writable again after unpickling; restore read-only views.
    self.__dict__.update(state)
    self._trajectories = [
        {k: _read_only_view(arr) for k, arr in traj.items()}
        for traj in self._trajectories
    ]

  def __getitem__(self, record_key: int) -> dict[str, np.ndarray]:
    traj_idx, start, stop = _resolve_window_slice(
        self._cum_windows,
        self._total_windows,
        record_key,
        self._window_stride,
        self._effective_span,
    )
    traj = self._trajectories[traj_idx]
    return {k: traj[k][start : stop : self._window_step] for k in self._keys}


def resolve_shard_paths(
    dataset_dir: epath.PathLike,
    shard_indices: Sequence[int],
    filename_template: str = "filtered_dns_shard_{:02d}.hdf5",
) -> list[str]:
  """Constructs ordered HDF5 shard paths from a directory and index list."""
  base = epath.Path(dataset_dir)
  return [str(base / filename_template.format(i)) for i in shard_indices]


def create_niles_dataloader(
    data_source: pygrain.RandomAccessDataSource,
    *,
    batch_size: int,
    seed: int = 0,
    shuffle: bool = True,
    num_epochs: int | None = None,
    drop_remainder: bool = True,
    worker_count: int = 0,
    shard_by_process: bool = True,
    read_options: pygrain.ReadOptions | None = None,
) -> pygrain.DataLoader:
  """Wraps a `RandomAccessDataSource` in a sharded `grain.python.DataLoader`.

  Args:
    data_source: Lazy trajectory window data source.
    batch_size: Global batch size across all JAX processes. Must be divisible by
      `jax.process_count()` when `shard_by_process=True`.
    seed: Random seed for shuffling.
    shuffle: Whether to shuffle window indices.
    num_epochs: Number of epochs (`None` yields an infinite stream suitable for
      `swirl_dynamics.templates.train.run`).
    drop_remainder: Whether to drop trailing partial batches.
    worker_count: Number of background worker processes (`0` runs in-process).
    shard_by_process: Whether to shard records across JAX hosts. Uses
      shard-level `drop_remainder=True`, so up to `jax.process_count() - 1`
      trailing windows are dropped per epoch even when `drop_remainder=False`
      (pass `shard_by_process=False` for full multi-host evaluation coverage).
    read_options: Optional `pygrain.ReadOptions` forwarded to
      `pygrain.DataLoader`. Defaults to
      `pygrain_sources.in_memory_read_options()` when `data_source` is an
      `InMemoryTrajectoryWindowSource`, and PyGrain's defaults otherwise.

  Returns:
    A configured `pygrain.DataLoader` yielding dicts of batched NumPy arrays.

  Raises:
    ValueError: If `data_source` is empty, `batch_size` is not a positive
      integer, `worker_count` is not a non-negative integer, or sharding /
      `drop_remainder` requirements cannot be satisfied.
  """
  if len(data_source) <= 0:
    raise ValueError("data_source must be non-empty.")
  batch_size = _validate_positive_int("batch_size", batch_size)
  if (
      isinstance(worker_count, (bool, np.bool_))
      or not isinstance(worker_count, (int, np.integer))
      or worker_count < 0
  ):
    raise ValueError(
        f"worker_count must be a non-negative integer, got {worker_count!r}."
    )
  worker_count = int(worker_count)

  if shard_by_process:
    process_count = jax.process_count()
    process_index = jax.process_index()
    if batch_size % process_count != 0:
      raise ValueError(
          f"Global batch_size={batch_size} must be divisible by"
          f" jax.process_count()={process_count}."
      )
    local_batch_size = batch_size // process_count
    shard_records = len(data_source) // process_count
    if shard_records < 1:
      raise ValueError(
          f"Data source has {len(data_source)} records, which is fewer than"
          f" jax.process_count()={process_count} for shard_by_process=True."
      )
    # Drop shard-level remainder across hosts so every process receives the
    # exact same record count and batch count (no-op when process_count == 1).
    shard_options = pygrain.ShardOptions(
        shard_index=process_index,
        shard_count=process_count,
        drop_remainder=True,
    )
  else:
    local_batch_size = batch_size
    shard_records = len(data_source)
    shard_options = pygrain.NoSharding()

  if drop_remainder and shard_records < local_batch_size:
    raise ValueError(
        f"Data source provides only {shard_records} records per process, which"
        f" is smaller than local batch_size={local_batch_size} with"
        " drop_remainder=True."
    )
  if (
      drop_remainder
      and num_epochs is not None
      and num_epochs > 0
      and worker_count > 1
      and (shard_records * num_epochs + worker_count - 1) // worker_count
      < local_batch_size
  ):
    raise ValueError(
        f"Data source provides {shard_records} records/process over"
        f" {num_epochs} epoch(s) across {worker_count} workers, so no worker"
        f" reaches local batch_size={local_batch_size} with"
        " drop_remainder=True."
    )

  resolved_read_options = read_options
  if resolved_read_options is None and isinstance(
      data_source, InMemoryTrajectoryWindowSource
  ):
    resolved_read_options = pygrain_sources.in_memory_read_options()

  sampler = pygrain.IndexSampler(
      num_records=len(data_source),
      shuffle=shuffle,
      seed=seed,
      shard_options=shard_options,
      num_epochs=num_epochs,
  )
  return pygrain.DataLoader(
      data_source=data_source,
      sampler=sampler,
      operations=[
          pygrain.Batch(
              batch_size=local_batch_size, drop_remainder=drop_remainder
          )
      ],
      worker_count=worker_count,
      shard_options=shard_options,
      read_options=resolved_read_options,
  )
