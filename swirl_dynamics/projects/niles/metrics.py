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

"""Quadrature-weighted, spectral, and probabilistic metrics for NiLES.

All scalar metrics logged to `clu.metrics` are explicitly cast to `jnp.float32`
so they compose cleanly when `jax_enable_x64=True` is active for spectral-
element time stepping.
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from swirl_dynamics.lib.metrics import probabilistic_forecast

Array = jax.Array


def weighted_l2_loss(
    preds: Array,
    targets: Array,
    weights: Array | None = None,
    *,
    normalize_by_dofs: bool = False,
) -> Array:
  """Computes quadrature-weighted `L^2(Omega)` rollout loss per trajectory step.

  With GLL nodal quadrature weights `w_i >= 0` normalized to `w_tilde_i = w_i /
  sum_j w_j` (so `sum_i w_tilde_i = 1`), the per-step domain MSE is:

    domain_mse(t) = (1 / ndim) * sum_{i, c} w_tilde_i (u_{t,i,c} - u*_{t,i,c})^2

  When `normalize_by_dofs=False` (default, matching NeurIPS 2023 Paper Eq. 17
  and upstream `optax.l2_loss(...).sum(axis=(-2, -1))` relative to the summed
  latent KL), multiplies by `0.5 * num_nodes * ndim`, preserving the exact
  Gaussian negative log-likelihood scale while remaining quadrature-exact on
  non-uniform GLL and warped meshes. When `normalize_by_dofs=True`, returns the
  scale-free `domain_mse`.

  Args:
    preds: Predicted velocity fields of shape `(..., num_nodes, ndim)`.
    targets: Reference velocity fields matching `preds.shape`.
    weights: Optional 1D non-negative nodal quadrature weights of shape
      `(num_nodes,)`. Weights must partition the domain measure without
      double-counting shared/duplicated SEM or periodic boundary nodes (so
      `sum_i w_i` is proportional to `|Omega|`). If `None`, uses uniform weights
      `1 / num_nodes`.
    normalize_by_dofs: If `False` (default), scale by `0.5 * num_nodes * ndim`
      to match the ELBO likelihood term in Paper Eq. 17. If `True`, return
      scale-free mean squared error over `(num_nodes, ndim)`.

  Returns:
    Array of shape `preds.shape[:-2]` containing the per-example / per-step
    loss.

  Raises:
    ValueError: If `preds.shape != targets.shape`, `preds.ndim < 2`, or
      `weights` has invalid shape. Non-positive total weight is guarded inside
      JIT to avoid division by zero.
  """
  if preds.ndim < 2:
    raise ValueError(
        f"Expected preds with shape (..., num_nodes, ndim), got {preds.shape}."
    )
  if preds.shape != targets.shape:
    raise ValueError(
        f"preds shape {preds.shape} does not match targets shape"
        f" {targets.shape}."
    )
  num_nodes = preds.shape[-2]
  ndim = preds.shape[-1]
  if weights is not None:
    w_shape = np.shape(weights)
    if w_shape != (num_nodes,):
      raise ValueError(f"Expected weights shape ({num_nodes},), got {w_shape}.")
  sq_err = jnp.square(preds - targets)
  domain_mse = _spatial_weighted_mean(sq_err, weights)

  if normalize_by_dofs:
    return domain_mse
  return 0.5 * float(num_nodes * ndim) * domain_mse


def _safe_sqrt(x: Array) -> Array:
  """Computes ``sqrt(max(x, 0))`` with zero VJP at ``x <= 0``, keeping NaN."""
  is_nonpos = x <= 0.0
  safe_x = jnp.where(is_nonpos, jnp.ones_like(x), x)
  return jnp.where(is_nonpos, jnp.zeros_like(x), jnp.sqrt(safe_x))


def _spatial_weighted_mean(field: Array, weights: Array | None) -> Array:
  """Averages `field` over spatial and component axes using `weights`.

  Args:
    field: Array of shape `(..., num_nodes, ndim)` when `weights is None`, or
      `(..., *weights.shape, ndim)` when `weights` is provided.
    weights: Optional non-negative quadrature weights matching `field` spatial
      axes. If `None`, computes a uniform mean over the last two axes
      `(num_nodes, ndim)`.

  Returns:
    Array with spatial and component axes reduced.

  Raises:
    ValueError: If `weights is None` and `field.ndim < 2`, or if `weights` is
      0D or does not match `field`'s spatial axes.
  """
  if weights is None:
    if field.ndim < 2:
      raise ValueError(
          "Expected field with shape (..., num_nodes, ndim) when weights is"
          f" None, got {field.shape}."
      )
    return jnp.mean(field, axis=(-2, -1))
  w = jnp.asarray(weights, dtype=field.dtype)
  if w.ndim < 1:
    raise ValueError(f"Expected weights with ndim >= 1, got shape {w.shape}.")
  if field.ndim < w.ndim + 1 or field.shape[-1 - w.ndim : -1] != w.shape:
    raise ValueError(
        f"weights shape {w.shape} does not match field spatial axes"
        f" for field shape {field.shape}."
    )
  comp_mean = jnp.mean(field, axis=-1)
  spatial_axes = tuple(range(-w.ndim, 0))
  w_sum = jnp.sum(w)
  w_nonpos = w_sum <= 0.0
  safe_w_sum = jnp.where(w_nonpos, jnp.ones_like(w_sum), w_sum)
  w_norm = jnp.where(w_nonpos, jnp.zeros_like(w), w / safe_w_sum)
  return jnp.sum(comp_mean * w_norm, axis=spatial_axes)


def domain_rmse(
    preds: Array,
    targets: Array,
    weights: Array | None = None,
) -> Array:
  """Computes VJP-safe quadrature-weighted RMSE over `(nodes, ndim)`."""
  mse = weighted_l2_loss(
      preds, targets, weights=weights, normalize_by_dofs=True
  )
  return _safe_sqrt(mse)


def radial_tke_spectrum(
    u_grid: Array,
    dealias_fraction: float = 2.0 / 3.0,
) -> tuple[Array, Array]:
  """Computes the isotropic radial turbulent kinetic energy (TKE) spectrum.

  Expects periodic uniform velocity grids with duplicated periodic endpoints
  already trimmed so that grid spacing is `dx = dy = 1 / N`. Uses `1 / N**2`
  FFT normalization so that Parseval's identity holds directly:
    sum_{kx, ky} 0.5 * |u_hat(kx, ky)|^2 == mean_{x, y} 0.5 * |u(x, y)|^2.

  Args:
    u_grid: Velocity field of shape `(..., N, N, 2)` on a periodic uniform grid.
    dealias_fraction: Fraction of Nyquist wavenumber `N // 2` retained for
      dealiased spectral evaluation (standard 2/3 rule by default).

  Returns:
    A tuple `(wavenumbers, spectrum)` where:
      * `wavenumbers` is a 1D `float32` array `[1, 2, ..., k_max]` of integer
        radial shells (excluding the `k = 0` spatially uniform mean-flow mode).
      * `spectrum` has shape `(..., k_max)` containing the TKE summed in each
        integer shell `round(sqrt(kx^2 + ky^2)) == k`.
  """
  if u_grid.ndim < 3 or u_grid.shape[-1] != 2:
    raise ValueError(
        f"Expected u_grid of shape (..., N, N, 2), got {u_grid.shape}."
    )
  nx, ny = u_grid.shape[-3], u_grid.shape[-2]
  if nx != ny:
    raise ValueError(f"Expected square spatial grid, got ({nx}, {ny}).")
  n = nx
  if n < 2:
    raise ValueError(f"Expected grid resolution >= 2, got {n}.")
  if not (0.0 < dealias_fraction <= 1.0):
    raise ValueError(
        f"dealias_fraction must lie in (0, 1], got {dealias_fraction}."
    )

  u_hat = jnp.fft.fft2(u_grid, axes=(-3, -2)) / (n * n)
  tke_2d = 0.5 * jnp.sum(jnp.abs(u_hat) ** 2, axis=-1)

  freqs = np.fft.fftfreq(n, d=1.0 / n)
  kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
  k_rad = np.rint(np.sqrt(kx**2 + ky**2)).astype(np.int32)

  k_max = max(1, int(np.floor(dealias_fraction * (n // 2))))
  wavenumbers_np = np.arange(1, k_max + 1, dtype=np.int32)
  bin_idx = jnp.asarray(
      np.where(k_rad.ravel() <= k_max, k_rad.ravel(), 0), dtype=jnp.int32
  )
  tke_flat = tke_2d.reshape(tke_2d.shape[:-2] + (n * n,))
  spectrum = (
      jnp.zeros(tke_2d.shape[:-2] + (k_max + 1,), dtype=tke_2d.dtype)
      .at[..., bin_idx]
      .add(tke_flat)[..., 1:]
  )
  return jnp.asarray(wavenumbers_np, dtype=jnp.float32), spectrum


def log_spectral_error(
    pred_spectrum: Array,
    target_spectrum: Array,
    eps: float = 1e-12,
) -> Array:
  """Computes guarded mean squared log-spectrum error across radial shells.

  Args:
    pred_spectrum: Predicted radial TKE spectrum of shape `(..., k_max)`.
    target_spectrum: Reference radial TKE spectrum of shape `(..., k_max)`.
    eps: Positivity floor preventing `log(0)` NaNs/infs.

  Returns:
    Array of shape `(...)` containing the mean squared log-spectral error.
  """
  if pred_spectrum.shape != target_spectrum.shape:
    raise ValueError(
        f"pred_spectrum shape {pred_spectrum.shape} does not match"
        f" target_spectrum shape {target_spectrum.shape}."
    )
  if eps <= 0.0:
    raise ValueError(f"eps must be positive, got {eps}.")
  log_pred = jnp.log(jnp.maximum(pred_spectrum, eps))
  log_target = jnp.log(jnp.maximum(target_spectrum, eps))
  return jnp.mean(jnp.square(log_pred - log_target), axis=-1)


def rollout_mse_per_step(
    preds: Array,
    targets: Array,
    weights: Array | None = None,
) -> Array:
  """Computes per-step (optionally quadrature-weighted) MSE over batch & space.

  Args:
    preds: Predicted trajectories of shape `(batch, num_steps, num_nodes, ndim)`
      (or general `(batch, num_steps, ...)` when `weights is None`).
    targets: Target trajectories matching `preds.shape`.
    weights: Optional 1D nodal quadrature weights of shape `(num_nodes,)`.

  Returns:
    Array of shape `(num_steps,)` with the mean squared error at each step.
  """
  if preds.ndim < 2:
    raise ValueError(
        f"Expected preds with shape (batch, num_steps, ...), got {preds.shape}."
    )
  if preds.shape != targets.shape:
    raise ValueError(
        f"preds shape {preds.shape} does not match targets shape"
        f" {targets.shape}."
    )
  if weights is not None:
    if preds.ndim != 4:
      raise ValueError(
          "Expected preds with shape (batch, num_steps, num_nodes, ndim) when"
          f" weights is provided, got {preds.shape}."
      )
    per_step = weighted_l2_loss(
        preds, targets, weights=weights, normalize_by_dofs=True
    )
    return jnp.mean(per_step, axis=0)
  reduce_axes = (0,) + tuple(range(2, preds.ndim))
  return jnp.mean(jnp.square(preds - targets), axis=reduce_axes)


def horizon_mse_metrics(
    mse_per_step: Array,
    horizons: Sequence[int],
) -> dict[str, Array]:
  """Extracts validated 1-indexed horizon MSE metrics cast to `float32`.

  Args:
    mse_per_step: 1D array of per-step MSEs of length `num_steps`.
    horizons: Sequence of 1-indexed evaluation horizons (e.g. `(8, 16, 32)`).

  Returns:
    Dictionary mapping `f"mse_step_{h}"` to scalar `float32` JAX arrays.

  Raises:
    ValueError: If `mse_per_step` is not 1D or any horizon is outside
      `[1, len(mse_per_step)]`.
  """
  if mse_per_step.ndim != 1:
    raise ValueError(
        f"Expected 1D mse_per_step array, got shape {mse_per_step.shape}."
    )
  num_steps = mse_per_step.shape[0]
  out: dict[str, Array] = {}
  for h in horizons:
    if h < 1 or h > num_steps:
      raise ValueError(f"Evaluation horizon {h} out of range [1, {num_steps}].")
    out[f"mse_step_{h}"] = mse_per_step[h - 1].astype(jnp.float32)
  return out


def divergence_horizon(
    rmse_curve: Array | np.ndarray,
    threshold: float = 0.25,
) -> int:
  """Returns the number of accurate steps before RMSE exceeds `threshold`.

  Args:
    rmse_curve: 1D sequence of per-step RMSE values.
    threshold: Divergence threshold.

  Returns:
    Number of consecutive accurate steps before crossing `threshold`
    (`len(rmse_curve)` if every step stays finite and `<= threshold`).
  """
  arr = np.asarray(rmse_curve)
  if arr.ndim != 1:
    raise ValueError(f"Expected 1D rmse_curve, got shape {arr.shape}.")
  exceeded = (~np.isfinite(arr)) | (arr > threshold)
  if not np.any(exceeded):
    return int(arr.shape[0])
  return int(np.argmax(exceeded))


def is_rollout_stable(
    u: Array | np.ndarray,
    max_norm: float = 1e3,
) -> bool:
  """Checks whether all rollout values are finite and bounded by `max_norm`."""
  arr = np.asarray(u)
  if arr.size == 0:
    return True
  return bool(
      np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) < max_norm
  )


def ensemble_spread(
    samples: Array,
    *,
    weights: Array | None = None,
    ensemble_axis: int = 0,
    ddof: int = 0,
) -> Array:
  """Computes VJP-safe quadrature-weighted RMS ensemble spread.

  Uses the empirical `M`-member variance (`ddof=0` by default, matching the
  empirical plug-in estimator in `ensemble_crps`); set `ddof=1` for
  Bessel-corrected sample variance when `M > 1`.

  Args:
    samples: Ensemble samples of shape `(..., num_nodes, ndim)` (plus an
      ensemble axis at `ensemble_axis`), or `(..., *weights.shape, ndim)` when
      `weights` is provided.
    weights: Optional non-negative quadrature weights over spatial axes. If
      `None`, averages uniformly over the last two axes `(num_nodes, ndim)`.
    ensemble_axis: Axis corresponding to ensemble members.
    ddof: Delta degrees of freedom passed to `jnp.var` (`0 <= ddof < M`).

  Returns:
    Quadrature-weighted RMS spread with ensemble, spatial, and component axes
    reduced.

  Raises:
    ValueError: If `ddof` is not a valid integer in `[0, M - 1]` or `weights`
      is incompatible with `samples`.
  """
  if (
      isinstance(ddof, (bool, np.bool_))
      or not isinstance(ddof, (int, np.integer))
      or ddof < 0
  ):
    raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}.")
  ensemble_size = samples.shape[ensemble_axis]
  if ddof >= ensemble_size:
    raise ValueError(
        f"ddof ({ddof}) must be smaller than ensemble size ({ensemble_size})."
    )
  var = jnp.var(samples, axis=ensemble_axis, ddof=int(ddof))
  return _safe_sqrt(_spatial_weighted_mean(var, weights))


def ensemble_crps(
    samples: Array,
    targets: Array,
    *,
    weights: Array | None = None,
    ensemble_axis: int = 0,
) -> Array:
  """Computes quadrature-weighted spatial-mean empirical CRPS.

  Uses the empirical `M`-member plug-in estimator
  `(1 / M) * sum_i |X_i - y| - (1 / (2 * M^2)) * sum_{i, j} |X_i - X_j|` via
  `probabilistic_forecast.crps` (consistent with `ensemble_spread(..., ddof=0)`
  and reducing cleanly to MAE at `M = 1`). Relative to the unbiased fair CRPS
  denominator `2 * M * (M - 1)`, this carries an upward bias of
  `+(1 / (2 * M)) * E|X - X'|`.

  Args:
    samples: Ensemble samples with an ensemble axis at `ensemble_axis` and
      remaining axes matching `targets`.
    targets: Reference fields of shape `(..., num_nodes, ndim)` when `weights is
      None`, or `(..., *weights.shape, ndim)` when `weights` is provided.
    weights: Optional non-negative quadrature weights over spatial axes. If
      `None`, averages uniformly over the last two axes `(num_nodes, ndim)`.
    ensemble_axis: Axis corresponding to ensemble members in `samples`.

  Returns:
    Quadrature-weighted spatial-mean CRPS with spatial and component axes
    reduced.

  Raises:
    ValueError: If `samples` has an empty ensemble axis (`M == 0`).
  """
  if samples.shape[ensemble_axis] == 0:
    raise ValueError("samples must contain at least one ensemble member.")
  _ = jnp.result_type(samples, targets)
  # probabilistic_forecast.crps promotes forecasts, observations, and
  # dtype=jnp.float32 internally via jnp.result_type, which fails under
  # jax_numpy_dtype_promotion=strict for float64 inputs.
  with jax.numpy_dtype_promotion("standard"):
    pointwise = probabilistic_forecast.crps(
        forecasts=samples,
        observations=targets,
        ensemble_axis=ensemble_axis,
    )
  return _spatial_weighted_mean(pointwise, weights)
