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

"""Pure-JAX Stratonovich SDE solvers for Neural Latent SDEs.

Provides:
  * `reversible_heun_solve`: Kidger et al. (2021) Reversible Heun solver with an
    exact discrete adjoint in O(1) solver-state and activation memory via
    `jax.custom_vjp` (caller-supplied `dw` scales as O(`num_steps`)).
  * `euler_heun_solve`: Standard Stratonovich Euler-Heun solver with optional
    gradient checkpointing for stiff-drift ablations.

Both solvers take explicit `(params, *args)` pytrees without requiring
`flax.core.lift` or `jax.extend`, and compose cleanly with `jax.jit`,
`jax.vmap`, `jax.grad`, and `jax.pmap`.
"""

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

Array = jax.Array
PyTree = Any
VectorFieldFn = Callable[..., tuple[Array, Array]]


def brownian_increments(
    rng: Array,
    num_steps: int,
    shape: tuple[int, ...],
    dt: float | np.floating[Any] | Array | None = None,
    dtype: Any = jnp.float32,
) -> Array:
  """Samples i.i.d. Brownian increments dW ~ N(0, dt * I).

  Args:
    rng: JAX PRNG key.
    num_steps: Number of uniform integration steps.
    shape: Spatial/state shape of each increment.
    dt: Time step size. Defaults to `1.0 / num_steps` (unit interval [0, 1]).
      Finiteness and non-negativity are validated eagerly for Python and NumPy
      scalars; `jax.Array` and traced inputs check only scalar real-numeric
      rank and dtype to avoid device-to-host synchronization.
    dtype: Floating-point dtype of the increments.

  Returns:
    Array of shape `(num_steps, *shape)` containing Brownian increments.

  Raises:
    ValueError: If `num_steps` is not a positive integer or `dt` is not a
      non-negative finite scalar.
  """
  if (
      isinstance(num_steps, (bool, np.bool_))
      or not isinstance(num_steps, (int, np.integer))
      or num_steps <= 0
  ):
    raise ValueError(
        f"num_steps must be a positive integer, got {num_steps!r}."
    )
  num_steps_int = int(num_steps)
  if dt is not None:
    if isinstance(dt, (bool, np.bool_)):
      raise ValueError(f"dt must be a non-negative finite scalar, got {dt!r}.")
    if isinstance(dt, (jax.core.Tracer, jax.Array)):
      if (
          dt.ndim != 0
          or dt.dtype == jnp.bool_
          or not jnp.issubdtype(dt.dtype, jnp.number)
          or jnp.issubdtype(dt.dtype, jnp.complexfloating)
      ):
        raise ValueError(
            f"dt must be a non-negative finite scalar, got shape={dt.shape},"
            f" dtype={dt.dtype}."
        )
    else:
      dt_np = np.asarray(dt)
      if (
          dt_np.ndim != 0
          or dt_np.dtype == np.bool_
          or not jnp.issubdtype(dt_np.dtype, jnp.number)
          or jnp.issubdtype(dt_np.dtype, jnp.complexfloating)
          or not np.isfinite(float(dt_np))
          or float(dt_np) < 0.0
      ):
        raise ValueError(
            f"dt must be a non-negative finite scalar, got {dt!r}."
        )
  step_dt = (
      jnp.asarray(1.0 / num_steps_int, dtype=dtype)
      if dt is None
      else jnp.asarray(dt, dtype=dtype)
  )
  scale = jnp.sqrt(step_dt)
  return scale * jax.random.normal(rng, (num_steps_int, *shape), dtype=dtype)


def _validate_sde_inputs(dw: Array, y0: Array, t0: Array, t1: Array) -> None:
  """Validates state dtype, time endpoints, and Brownian increment shape."""
  if not jnp.issubdtype(y0.dtype, jnp.floating):
    raise ValueError(
        f"y0 must have a real floating-point dtype, got {y0.dtype}."
    )
  if t0.ndim != 0 or t1.ndim != 0:
    raise ValueError(
        f"t0 and t1 must be scalar endpoints, got shapes {t0.shape} and"
        f" {t1.shape}."
    )
  if dw.ndim < 1 or dw.shape[0] <= 0:
    raise ValueError(
        "dw must have shape (num_steps, *y0.shape) with num_steps > 0, got"
        f" {dw.shape}."
    )
  if dw.shape[1:] != y0.shape:
    raise ValueError(
        f"dw spatial shape {dw.shape[1:]} does not match y0 shape {y0.shape}."
    )


def _is_inexact_leaf(x: Any) -> bool:
  """Returns whether ``x`` is a differentiable float/complex array or scalar."""
  if x is None:
    return False
  dt = jax.dtypes.result_type(x)
  return not jax.dtypes.issubdtype(dt, jax.dtypes.prng_key) and jnp.issubdtype(
      dt, jnp.inexact
  )


def _zero_accum_like(x: Any) -> Any:
  """Creates a scan-safe zero accumulator (None for non-inexact leaves)."""
  if _is_inexact_leaf(x):
    dt = jax.dtypes.canonicalize_dtype(jax.dtypes.result_type(x))
    return jnp.zeros(np.shape(x), dtype=dt)
  return None


def _add_accum(acc: Any, grad: Any) -> Any:
  if acc is None:
    return None
  return acc + grad


def _finalize_cotangent(acc: Any, primal: Any) -> Any:
  if acc is not None:
    return acc
  if primal is None:
    return None
  return jnp.zeros(np.shape(primal), dtype=jax.dtypes.float0)


def _reversible_heun_forward_scan(
    vector_field_fn: VectorFieldFn,
    y0: Array,
    t0: Array,
    t1: Array,
    dw: Array,
    params: PyTree,
    *args: Any,
) -> tuple[Array, Array, Array, Array]:
  """Runs the Reversible Heun forward integration without custom VJP."""
  num_steps = dw.shape[0]
  dt = (t1 - t0) / num_steps
  f0, g0 = vector_field_fn(t0, y0, params, *args)
  z0 = y0

  def step_fn(carry, step_inputs):
    y_n, z_n, f_n, g_n = carry
    step_idx, dw_n = step_inputs
    t_next = t0 + (step_idx.astype(y0.dtype) + 1.0) * dt
    y_next = 2.0 * z_n - y_n + f_n * dt + g_n * dw_n
    f_next, g_next = vector_field_fn(t_next, y_next, params, *args)
    z_next = z_n + 0.5 * (f_n + f_next) * dt + 0.5 * (g_n + g_next) * dw_n
    return (y_next, z_next, f_next, g_next), None

  step_indices = jnp.arange(num_steps, dtype=jnp.int32)
  (y_end, z_end, f_end, g_end), _ = lax.scan(
      step_fn, (y0, z0, f0, g0), (step_indices, dw)
  )
  return y_end, z_end, f_end, g_end


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _reversible_heun_impl(
    vector_field_fn: VectorFieldFn,
    y0: Array,
    t0: Array,
    t1: Array,
    dw: Array,
    params: PyTree,
    *args: Any,
) -> Array:
  """Reversible Heun integration with O(1) state-memory exact VJP."""
  _, z_end, _, _ = _reversible_heun_forward_scan(
      vector_field_fn, y0, t0, t1, dw, params, *args
  )
  return z_end


def _reversible_heun_fwd(
    vector_field_fn: VectorFieldFn,
    y0: Array,
    t0: Array,
    t1: Array,
    dw: Array,
    params: PyTree,
    *args: Any,
):
  """Forward pass for `_reversible_heun_impl` saving terminal endpoint state."""
  y_end, z_end, f_end, g_end = _reversible_heun_forward_scan(
      vector_field_fn, y0, t0, t1, dw, params, *args
  )
  residuals = (y_end, z_end, f_end, g_end, t0, t1, dw, params, args)
  return z_end, residuals


def _reversible_heun_rev(
    vector_field_fn: VectorFieldFn,
    residuals: tuple[Any, ...],
    z_bar_end: Array,
):
  """Exact discrete adjoint of Reversible Heun in O(1) state memory."""
  y_end, z_end, f_end, g_end, t0, t1, dw, params, args = residuals
  num_steps = dw.shape[0]
  dtype = y_end.dtype
  dt = (t1 - t0) / num_steps

  def rev_step_fn(carry, step_inputs):
    (
        y_next,
        z_next,
        f_next,
        g_next,
        y_bar_next,
        z_bar_next,
        f_bar_next,
        g_bar_next,
        params_bar,
        args_bar,
        t0_bar,
        dt_bar,
    ) = carry
    step_idx, dw_n = step_inputs
    step_f = step_idx.astype(dtype)
    t_n = t0 + step_f * dt
    t_next = t0 + (step_f + 1.0) * dt

    # Algebraically reverse the forward step without storing intermediate state.
    y_n = 2.0 * z_next - y_next - f_next * dt - g_next * dw_n
    f_n, g_n = vector_field_fn(t_n, y_n, params, *args)
    z_n = z_next - 0.5 * (f_n + f_next) * dt - 0.5 * (g_n + g_next) * dw_n

    # Pull back through z_next = z_n + 0.5*(f_n + f_next)*dt
    #                                + 0.5*(g_n + g_next)*dw_n.
    f_bar_next_tot = f_bar_next + 0.5 * dt * z_bar_next
    g_bar_next_tot = g_bar_next + 0.5 * dw_n * z_bar_next

    # Pull back through (f_next, g_next) = vector_field_fn(t_next, y_next, ...).
    _, vjp_fn = jax.vjp(vector_field_fn, t_next, y_next, params, *args)
    dt_next_bar, dy_next, dparams, *dargs = vjp_fn(
        (f_bar_next_tot, g_bar_next_tot)
    )

    y_bar_next_tot = y_bar_next + dy_next
    params_bar = jax.tree.map(
        _add_accum, params_bar, dparams, is_leaf=lambda x: x is None
    )
    args_bar = jax.tree.map(
        _add_accum, args_bar, tuple(dargs), is_leaf=lambda x: x is None
    )

    # Pull back through y_next = 2*z_n - y_n + f_n*dt + g_n*dw_n.
    z_bar_n = z_bar_next + 2.0 * y_bar_next_tot
    y_bar_n = -y_bar_next_tot
    f_bar_n = 0.5 * dt * z_bar_next + dt * y_bar_next_tot
    g_bar_n = 0.5 * dw_n * z_bar_next + dw_n * y_bar_next_tot

    dw_n_bar = 0.5 * (g_n + g_next) * z_bar_next + g_n * y_bar_next_tot
    dt_bar = (
        dt_bar
        + jnp.sum(0.5 * (f_n + f_next) * z_bar_next + f_n * y_bar_next_tot)
        + (step_f + 1.0) * dt_next_bar
    )
    t0_bar = t0_bar + dt_next_bar

    new_carry = (
        y_n,
        z_n,
        f_n,
        g_n,
        y_bar_n,
        z_bar_n,
        f_bar_n,
        g_bar_n,
        params_bar,
        args_bar,
        t0_bar,
        dt_bar,
    )
    return new_carry, dw_n_bar

  init_carry = (
      y_end,
      z_end,
      f_end,
      g_end,
      jnp.zeros_like(y_end),
      z_bar_end,
      jnp.zeros_like(f_end),
      jnp.zeros_like(g_end),
      jax.tree.map(_zero_accum_like, params),
      jax.tree.map(_zero_accum_like, args),
      jnp.zeros_like(t0),
      jnp.zeros_like(t0),
  )
  step_indices = jnp.arange(num_steps, dtype=jnp.int32)
  final_carry, dw_bar = lax.scan(
      rev_step_fn, init_carry, (step_indices, dw), reverse=True
  )
  (
      y_0,
      _,
      _,
      _,
      y_bar_0,
      z_bar_0,
      f_bar_0,
      g_bar_0,
      params_bar,
      args_bar,
      t0_bar,
      dt_bar,
  ) = final_carry

  # Pull back through initialization (f0, g0) = vector_field_fn(t0, y0, ...)
  # and z0 = y0.
  _, vjp0 = jax.vjp(vector_field_fn, t0, y_0, params, *args)
  dt0_bar, dy0, dparams0, *dargs0 = vjp0((f_bar_0, g_bar_0))

  y0_bar = y_bar_0 + z_bar_0 + dy0
  params_bar = jax.tree.map(
      _add_accum, params_bar, dparams0, is_leaf=lambda x: x is None
  )
  args_bar = jax.tree.map(
      _add_accum, args_bar, tuple(dargs0), is_leaf=lambda x: x is None
  )
  params_bar = jax.tree.map(
      _finalize_cotangent, params_bar, params, is_leaf=lambda x: x is None
  )
  args_bar = jax.tree.map(
      _finalize_cotangent, args_bar, args, is_leaf=lambda x: x is None
  )

  inv_n = jnp.asarray(1.0 / num_steps, dtype=dtype)
  t0_bar_total = t0_bar + dt0_bar - dt_bar * inv_n
  t1_bar_total = dt_bar * inv_n
  return (y0_bar, t0_bar_total, t1_bar_total, dw_bar, params_bar, *args_bar)


_reversible_heun_impl.defvjp(_reversible_heun_fwd, _reversible_heun_rev)


def reversible_heun_solve(
    vector_field_fn: VectorFieldFn,
    y0: Array,
    t0: float | Array,
    t1: float | Array,
    dw: Array,
    params: PyTree,
    *args: Any,
) -> Array:
  """Solves a Stratonovich SDE on `[t0, t1]` via Reversible Heun.

  Integrates `dY_t = f(t, Y_t, params, *args) dt + g(t, Y_t, params, *args) o
  dW_t`
  using Kidger et al. (2021) Reversible Heun, which provides algebraically exact
  discrete gradients in O(1) solver-state and activation memory with respect to
  the number of SDE steps (the caller-supplied `dw` array of shape
  `(num_steps, *y0.shape)` is retained in residuals and scales as
  O(`num_steps`)).

  Args:
    vector_field_fn: Callable `(t, y, params, *args) -> (drift, diffusion)`
      where `drift` and `diffusion` both have the same shape and dtype as `y0`.
    y0: Initial state array.
    t0: Initial time.
    t1: Final time.
    dw: Brownian increments of shape `(num_steps, *y0.shape)`.
    params: Differentiable parameter pytree passed to `vector_field_fn`.
    *args: Additional differentiable arguments (e.g., conditioning context).

  Returns:
    Final state `Y(t1)` with the same shape and dtype as `y0`.

  Raises:
    ValueError: If `y0` does not have a real floating-point dtype, `t0`/`t1`
      are non-scalar, or `dw` shape does not match `(num_steps, *y0.shape)`.
  """
  t0_arr = jnp.asarray(t0, dtype=y0.dtype)
  t1_arr = jnp.asarray(t1, dtype=y0.dtype)
  _validate_sde_inputs(dw, y0, t0_arr, t1_arr)
  dw_arr = jnp.asarray(dw, dtype=y0.dtype)
  return _reversible_heun_impl(
      vector_field_fn, y0, t0_arr, t1_arr, dw_arr, params, *args
  )


def euler_heun_solve(
    vector_field_fn: VectorFieldFn,
    y0: Array,
    t0: float | Array,
    t1: float | Array,
    dw: Array,
    params: PyTree,
    *args: Any,
    remat_step: bool = True,
) -> Array:
  """Solves a Stratonovich SDE on `[t0, t1]` via Euler-Heun.

  Uses standard reverse-mode AD through `lax.scan` (optionally checkpointed per
  step via `jax.checkpoint`) for exact discrete gradients even on stiff drifts.

  Args:
    vector_field_fn: Callable `(t, y, params, *args) -> (drift, diffusion)`.
    y0: Initial state array.
    t0: Initial time.
    t1: Final time.
    dw: Brownian increments of shape `(num_steps, *y0.shape)`.
    params: Differentiable parameter pytree passed to `vector_field_fn`.
    *args: Additional differentiable arguments.
    remat_step: Whether to apply `jax.checkpoint` to each SDE step.

  Returns:
    Final state `Y(t1)` with the same shape and dtype as `y0`.

  Raises:
    ValueError: If `y0` does not have a real floating-point dtype, `t0`/`t1`
      are non-scalar, or `dw` shape does not match `(num_steps, *y0.shape)`.
  """
  t0_arr = jnp.asarray(t0, dtype=y0.dtype)
  t1_arr = jnp.asarray(t1, dtype=y0.dtype)
  _validate_sde_inputs(dw, y0, t0_arr, t1_arr)
  dw_arr = jnp.asarray(dw, dtype=y0.dtype)
  num_steps = dw_arr.shape[0]
  dt = (t1_arr - t0_arr) / num_steps

  def step_fn(y_n, step_inputs):
    step_idx, dw_n = step_inputs
    t_n = t0_arr + step_idx.astype(y0.dtype) * dt
    t_next = t_n + dt
    drift, diff = vector_field_fn(t_n, y_n, params, *args)
    y_tilde = y_n + diff * dw_n
    _, diff_tilde = vector_field_fn(t_next, y_tilde, params, *args)
    y_next = y_n + drift * dt + 0.5 * (diff + diff_tilde) * dw_n
    return y_next, None

  if remat_step:
    step_fn = jax.checkpoint(step_fn)

  step_indices = jnp.arange(num_steps, dtype=jnp.int32)
  y_end, _ = lax.scan(step_fn, y0, (step_indices, dw_arr))
  return y_end
