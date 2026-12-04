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

"""Coarse-grid spectral element solver wrapper and DNS-to-LES filters for NiLES.

Wraps `swirl_fem.navier_stokes.navier_stokes.StokesSEM` behind a clean
`CoarseSolver` interface with:
  * Periodic-continuous normalized element-to-node closure forcing
    (`exchange(scatter(f)) / diag_qqt`), eliminating 2x edge / 4x corner
    distortion and periodic boundary discontinuities.
  * Pure-NumPy `np.lexsort` GLL-to-uniform grid projection via
    `BarycentricInterpolator`.
  * Alias-free Legendre modal DNS-to-LES filtering (for matching element grids),
    Galerkin L^2 nested `SemRestrictionOperator` (for divisible element grids
    such as `48 -> 12`), and separable circular Fourier low-pass synthesis (for
    arbitrary non-divisible periodic DNS -> LES ratios).
  * Smoothly deformed periodic quad mesh factory
    (`create_warped_periodic_premesh`) and GLL `quadrature_weights`.
"""

import abc
from collections.abc import Callable, Mapping
import dataclasses
import functools
import operator
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from swirl_dynamics.projects.niles import networks

try:
  # pylint: disable=g-import-not-at-top
  from swirl_fem.common import premesh_commons
  from swirl_fem.core import interpolation
  from swirl_fem.core import mesh as sem_mesh
  from swirl_fem.core import mesh_refiner
  from swirl_fem.core import premesh as sem_premesh
  from swirl_fem.navier_stokes import navier_stokes
  # pylint: enable=g-import-not-at-top
except ImportError as exc:
  raise ImportError(
      "swirl_dynamics.projects.niles.solvers requires `swirl_fem`. Install it"
      " with: pip install"
      ' "swirl_fem @ git+https://github.com/google-research/swirl-fem.git"'
  ) from exc

Array = jax.Array
BodyForceFn = Callable[[Array, Array], Array]


def create_warped_periodic_premesh(
    element_grid_size: int,
    warp_amplitude: float = 0.05,
) -> sem_premesh.Premesh:
  """Creates a smoothly deformed periodic quadrilateral `Premesh` on `[0, 1]^2`.

  Args:
    element_grid_size: Number of quadrilateral elements per spatial axis.
    warp_amplitude: Smooth sinusoidal interior displacement amplitude; must be
      finite with `|warp_amplitude| < 0.15` and yield strictly positive signed
      corner Jacobians on all bilinear quadrilateral elements.

  Returns:
    A first-order doubly periodic `Premesh` of straight-sided bilinear
    quadrilaterals with displaced interior vertices (elements remain
    straight-sided after `refine_premesh`).

  Raises:
    ValueError: If `element_grid_size <= 0`, `warp_amplitude` is non-finite or
      has `|warp_amplitude| >= 0.15`, or any bilinear quad is degenerate or
      inverted.
  """
  if element_grid_size <= 0:
    raise ValueError(
        f"element_grid_size must be positive, got {element_grid_size}."
    )
  if not np.isfinite(warp_amplitude) or abs(warp_amplitude) >= 0.15:
    raise ValueError(
        "Expected finite |warp_amplitude| < 0.15 for positive Jacobians, got"
        f" {warp_amplitude}."
    )
  base = premesh_commons.unit_cube_mesh(
      element_grid_size, ndim=2, periodic_dims=(0, 1)
  )
  xy = base.node_coords
  disp = (
      warp_amplitude
      * np.sin(2.0 * np.pi * xy[:, 0])
      * np.sin(2.0 * np.pi * xy[:, 1])
  )
  warped_xy = np.stack([xy[:, 0] + disp, xy[:, 1] + disp], axis=-1)

  # Since det(J) of a bilinear quad is affine on [0, 1]^2, it is strictly
  # positive everywhere iff all four signed corner cross products are positive.
  # unit_cube_mesh orders quad vertices as [p00, p01, p10, p11].
  def _cross2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

  elems = np.asarray(base.elements)
  p00 = warped_xy[elems[:, 0]]
  p01 = warped_xy[elems[:, 1]]
  p10 = warped_xy[elems[:, 2]]
  p11 = warped_xy[elems[:, 3]]
  min_jac = float(
      min(
          np.min(_cross2d(p10 - p00, p01 - p00)),
          np.min(_cross2d(p10 - p00, p11 - p10)),
          np.min(_cross2d(p11 - p01, p01 - p00)),
          np.min(_cross2d(p11 - p01, p11 - p10)),
      )
  )
  if min_jac <= 1e-12 / (element_grid_size**2):
    raise ValueError(
        f"warp_amplitude={warp_amplitude} produces degenerate or inverted"
        f" bilinear quad(s) for element_grid_size={element_grid_size} (min"
        f" corner cross product={min_jac:.3e})."
    )
  return sem_premesh.Premesh.create(
      node_coords=warped_xy,
      elements=base.elements,
      periodic_links=base.periodic_links,
      physical_groups=base.physical_groups,
  )


def _galerkin_l2_projection_1d(
    src_nodes: interpolation.Nodes1D,
    dst_nodes: interpolation.Nodes1D,
    ratio: int,
    *,
    modal_cutoff_order: int | None = None,
) -> np.ndarray:
  """Returns 1D Galerkin L^2 projection matrix from `ratio` fine sub-elements.

  Projects a piecewise polynomial of degree `P_f = src_nodes.num_points - 1`
  defined on `ratio` uniform fine sub-elements of `[-1, 1]` onto the coarse
  Lagrange basis on `dst_nodes` (degree `P_c = dst_nodes.num_points - 1`),
  integrating every inner product exactly via Gauss-Legendre quadrature with
  `Q = (P_f + P_c) // 2 + 1` points per sub-element.

  Args:
    src_nodes: Fine 1D reference nodes on `[-1, 1]` (`num_points = P_f + 1`).
    dst_nodes: Coarse 1D reference nodes on `[-1, 1]` (`num_points = P_c + 1`).
    ratio: Number of uniform fine sub-elements spanning one coarse element.
    modal_cutoff_order: Optional coarse Legendre modal cutoff `<= P_c`. If
      provided, coarse Legendre modes of degree `> modal_cutoff_order` are
      zeroed after projection.

  Returns:
    Projection array of shape `(P_c + 1, ratio, P_f + 1)` in `float64`.

  Raises:
    ValueError: If `ratio <= 0` or `modal_cutoff_order` lies outside `[0, P_c]`.
  """
  if ratio <= 0:
    raise ValueError(f"ratio must be positive, got {ratio}.")
  p_f = src_nodes.num_points - 1
  p_c = dst_nodes.num_points - 1
  if modal_cutoff_order is not None and not (0 <= modal_cutoff_order <= p_c):
    raise ValueError(
        f"Expected 0 <= modal_cutoff_order <= {p_c}, got {modal_cutoff_order}."
    )

  # Q = (P_f + P_c) // 2 + 1 Gauss-Legendre points integrate polynomials up to
  # degree 2*Q - 1 >= P_f + P_c exactly on each fine sub-element.
  q_pts = (p_f + p_c) // 2 + 1
  quad = interpolation.Quadrature1D.create(
      num_points=q_pts, quadrature_type=interpolation.NodeType.GAUSS_LEGENDRE
  )
  e_fine = interpolation.BarycentricInterpolator(
      ndim=1, gridpoints_1d=src_nodes, evalpoints_1d=quad.nodes
  ).interpolation_matrix()

  # Map fine reference quadrature points xi_q in [-1, 1] into sub-element s:
  # eta_{s, q} = -1 + (2*s + xi_q + 1) / ratio.
  sub_indices = np.arange(ratio, dtype=np.float64)[:, None]
  eta_sq = (
      -1.0 + (2.0 * sub_indices + quad.nodes.node_values[None, :] + 1.0) / ratio
  )
  v_leg = np.polynomial.legendre.legvander(eta_sq, p_c)

  # Coarse Legendre coefficients:
  # c_k = ((2k + 1) / (2 * ratio)) * sum_{s, q} w_q * L_k(eta_{s, q}) * f.
  modal_scale = (2.0 * np.arange(p_c + 1, dtype=np.float64) + 1.0) / (
      2.0 * ratio
  )
  if modal_cutoff_order is not None:
    modal_scale[modal_cutoff_order + 1 :] = 0.0
  coeff_mat = np.einsum(
      "k,q,sqk,qp->ksp", modal_scale, quad.weights, v_leg, e_fine
  )
  v_coarse = np.polynomial.legendre.legvander(dst_nodes.node_values, p_c)
  return np.einsum("ak,ksp->asp", v_coarse, coeff_mat).astype(np.float64)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SemRestrictionOperator:
  """Galerkin L^2 nested spectral-element restriction operator.

  Supports divisible periodic element grids (`N_fine = ratio * N_coarse`, e.g.
  `48 -> 12` or `8 -> 4`), applying exact element-wise 2D tensor-product
  Galerkin L^2 projection onto the coarse GLL velocity (`P_{P_c}`) and GL
  pressure (`P_{P_c - 2}`) bases (with optional coarse Legendre modal cutoff on
  velocity), followed by periodic-continuous nodal averaging for velocity.

  Attributes:
    vel_proj_1d: 1D Galerkin L^2 velocity projection tensor of shape `(P_c + 1,
      ratio, P_f + 1)`.
    pres_proj_1d: 1D Galerkin L^2 pressure projection tensor of shape `(P_c - 1,
      ratio, P_f - 1)`.
    coarse_grid: Number of coarse elements along each spatial axis.
    ratio: Fine-to-coarse element refinement ratio `N_fine // N_coarse`.
  """

  vel_proj_1d: Array
  pres_proj_1d: Array
  coarse_grid: int = jax.tree.static()
  ratio: int = jax.tree.static()

  @classmethod
  def create(
      cls,
      fine_solver: "SemCoarseSolver",
      coarse_solver: "SemCoarseSolver",
      *,
      modal_cutoff_order: int | None = None,
  ) -> "SemRestrictionOperator":
    """Precomputes 1D Galerkin L^2 restriction tensors for velocity & pressure.

    Args:
      fine_solver: Fine periodic square `SemCoarseSolver`.
      coarse_solver: Coarse periodic square `SemCoarseSolver` dividing
        `fine_solver`'s element grid.
      modal_cutoff_order: Optional coarse Legendre modal cutoff (`<= P_c`)
        applied after Galerkin L^2 projection on velocity. If `None`, retains
        all coarse polynomial modes `0..P_c`.

    Returns:
      Precomputed `SemRestrictionOperator`.

    Raises:
      ValueError: If either solver is not 2D, does not support a structured
        uniform grid, or if element grids are non-square, non-divisible, or
        `modal_cutoff_order` is out of bounds.
    """
    if fine_solver.ndim != 2 or coarse_solver.ndim != 2:
      raise ValueError(
          "SemRestrictionOperator requires 2D solvers; got ndim="
          f"{fine_solver.ndim} and {coarse_solver.ndim}."
      )
    if (
        not fine_solver.supports_uniform_grid
        or not coarse_solver.supports_uniform_grid
    ):
      raise ValueError(
          "SemRestrictionOperator requires structured uniform periodic grids"
          " on both solvers."
      )
    fg = int(round(np.sqrt(fine_solver.num_elements)))
    cg = int(round(np.sqrt(coarse_solver.num_elements)))
    if (
        fg * fg != fine_solver.num_elements
        or cg * cg != coarse_solver.num_elements
    ):
      raise ValueError(
          "SemRestrictionOperator requires square element grids; got"
          f" {fine_solver.num_elements} and {coarse_solver.num_elements}."
      )
    if fg % cg != 0:
      raise ValueError(
          f"Fine element grid ({fg}) must be divisible by coarse grid ({cg})."
      )
    ratio = fg // cg
    dtype = fine_solver.sem.velocity.mesh.node_coords.dtype
    fv_nodes = fine_solver.sem.velocity.mesh.gridpoints_1d
    cv_nodes = coarse_solver.sem.velocity.mesh.gridpoints_1d
    v_proj = _galerkin_l2_projection_1d(
        fv_nodes, cv_nodes, ratio, modal_cutoff_order=modal_cutoff_order
    )
    fp_nodes = fine_solver.sem.pressure.pspace.mesh.gridpoints_1d
    cp_nodes = coarse_solver.sem.pressure.pspace.mesh.gridpoints_1d
    p_proj = _galerkin_l2_projection_1d(fp_nodes, cp_nodes, ratio)
    return cls(
        vel_proj_1d=jnp.asarray(v_proj, dtype=dtype),
        pres_proj_1d=jnp.asarray(p_proj, dtype=dtype),
        coarse_grid=cg,
        ratio=ratio,
    )

  def restrict_velocity(
      self,
      u_fine: Array,
      fine_solver: "SemCoarseSolver",
      coarse_solver: "SemCoarseSolver",
  ) -> Array:
    """Projects `u_fine` via Galerkin L^2 onto coarse GLL velocity nodes."""
    nc, _, nf = self.vel_proj_1d.shape
    cg = self.coarse_grid
    u_grid = fine_solver.sem.velocity.gather(u_fine).reshape(
        (cg, self.ratio, cg, self.ratio, nf, nf, -1)
    )
    # Sum-factorized 2D tensor-product Galerkin L^2 projection.
    u_x = jnp.einsum("asp,isjtpqd->iajtqd", self.vel_proj_1d, u_grid)
    c_loc = jnp.einsum("btq,iajtqd->ijabd", self.vel_proj_1d, u_x).reshape(
        (cg * cg, nc * nc, -1)
    )
    return (
        coarse_solver.sem.velocity.exchange(
            coarse_solver.sem.velocity.scatter(c_loc)
        )
        / coarse_solver.sem.velocity.diag_qqt[:, None]
    )

  def restrict_pressure(
      self,
      p_fine: Array,
      fine_solver: "SemCoarseSolver",
      coarse_solver: "SemCoarseSolver",
  ) -> Array:
    """Projects `p_fine` via Galerkin L^2 onto coarse GL pressure nodes."""
    npc, _, npf = self.pres_proj_1d.shape
    cg = self.coarse_grid
    p_grid = fine_solver.sem.pressure.gather(p_fine).reshape(
        (cg, self.ratio, cg, self.ratio, npf, npf)
    )
    p_x = jnp.einsum("asp,isjtpq->iajtq", self.pres_proj_1d, p_grid)
    pc_loc = jnp.einsum("btq,iajtq->ijab", self.pres_proj_1d, p_x).reshape(
        (cg * cg, npc * npc)
    )
    return coarse_solver.sem.pressure.scatter(pc_loc)


class SemState(NamedTuple):
  """Opaque BDFk/EXk time-stepping state for `SemCoarseSolver`."""

  us: tuple[Array, ...]  # Length time_order, each (num_nodes, ndim)
  ps: tuple[Array, ...]  # Length time_order, each (num_p_nodes,)
  cus: tuple[Array, ...]  # Length time_order, each (num_nodes, ndim)


def kolmogorov_body_force(
    x: Array,
    u: Array,
    *,
    wavenumber: float = 4.0,
    drag_coeff: float = 0.04,
) -> Array:
  """2D Kolmogorov flow body forcing with linear Ekman drag."""
  f0 = jnp.sin(2.0 * jnp.pi * wavenumber * x[1])
  f1 = jnp.zeros_like(f0)
  return jnp.stack([f0, f1], axis=-1) - drag_coeff * u


def kolmogorov_initial_velocity(x: Array, wavenumber: float = 2.0) -> Array:
  """Divergence-free Taylor-Green-style initial condition on [0, 1]^2."""
  u0 = jnp.cos(2.0 * wavenumber * jnp.pi * x[0]) * jnp.sin(
      2.0 * wavenumber * jnp.pi * x[1]
  )
  u1 = -jnp.sin(2.0 * wavenumber * jnp.pi * x[0]) * jnp.cos(
      2.0 * wavenumber * jnp.pi * x[1]
  )
  return jnp.stack([u0, u1], axis=-1)


def legendre_modal_filter_1d(
    fine_nodes_1d: interpolation.Nodes1D,
    coarse_nodes_1d: interpolation.Nodes1D,
) -> np.ndarray:
  """Computes the alias-free 1D Legendre modal truncation matrix.

  Projects nodal values on `fine_nodes_1d` (order `P_f`) onto Legendre modes
  `0..P_c` and evaluates on `coarse_nodes_1d` (order `P_c <= P_f`):
    F_1d = V_c @ V_f^{-1}[:P_c + 1, :].

  Args:
    fine_nodes_1d: Fine 1D reference nodes on `[-1, 1]`.
    coarse_nodes_1d: Coarse 1D reference nodes on `[-1, 1]`.

  Returns:
    Projection matrix of shape `(P_c + 1, P_f + 1)` in `float64`.
  """
  p_fine = fine_nodes_1d.num_points - 1
  p_coarse = coarse_nodes_1d.num_points - 1
  if p_coarse > p_fine:
    raise ValueError(
        f"Coarse order ({p_coarse}) cannot exceed fine order ({p_fine})."
    )
  v_fine = np.polynomial.legendre.legvander(fine_nodes_1d.node_values, p_fine)
  v_coarse = np.polynomial.legendre.legvander(
      coarse_nodes_1d.node_values, p_coarse
  )
  v_fine_inv = np.linalg.inv(v_fine)
  return (v_coarse @ v_fine_inv[: p_coarse + 1, :]).astype(np.float64)


def legendre_modal_filter_2d(
    fine_nodes_1d: interpolation.Nodes1D,
    coarse_nodes_1d: interpolation.Nodes1D,
) -> np.ndarray:
  """Returns the 2D tensor-product Legendre modal filter matrix."""
  f_1d = legendre_modal_filter_1d(fine_nodes_1d, coarse_nodes_1d)
  return np.kron(f_1d, f_1d)


def compute_uniform_grid_lex_perm(
    node_coords: np.ndarray,
    resolution: int,
) -> np.ndarray:
  """Computes lexicographic `(ix, iy)` node permutation on `[0, 1]^2`.

  Replaces `scipy.spatial.KDTree` with O(N log N) exact integer rounding and
  `np.lexsort`.

  Args:
    node_coords: Array of shape `((resolution + 1)^2, 2)` with uniform grid
      coordinates in `[0, 1]^2`.
    resolution: Number of uniform cells per spatial dimension (`N_elem *
      order`).

  Returns:
    Integer permutation array of shape `((resolution + 1)^2,)` ordering nodes
    in row-major `(ix, iy)` order.
  """
  coords = np.asarray(node_coords, dtype=np.float64)
  expected = (resolution + 1) ** 2
  if coords.shape != (expected, 2):
    raise ValueError(
        f"Expected node_coords shape {(expected, 2)}, got {coords.shape}."
    )
  grid_idx = np.rint(coords * resolution).astype(np.int64)
  return np.lexsort((grid_idx[:, 1], grid_idx[:, 0])).astype(np.int32)


def _fourier_lowpass_eval_at_coords(
    field_fine_grid: Array,
    target_coords: Array,
    cutoff_k: int,
) -> Array:
  """Evaluates a Fourier low-pass filtered periodic field at arbitrary coords.

  Args:
    field_fine_grid: Periodic uniform array of shape `(N_f, N_f, ...)` on `[0,
      1)^2` (periodic endpoint already trimmed).
    target_coords: Evaluation coordinates of shape `(num_nodes, 2)` in `[0,
      1]^2`.
    cutoff_k: Maximum retained integer wavenumber along each axis (`|kx|, |ky|
      <= cutoff_k`).

  Returns:
    Filtered field evaluated at `target_coords`, shape `(num_nodes, ...)`.
  """
  n_f = field_fine_grid.shape[0]
  if field_fine_grid.shape[1] != n_f:
    raise ValueError(
        f"Expected square fine grid, got {field_fine_grid.shape[:2]}."
    )
  if n_f < 2:
    raise ValueError(f"Fine grid resolution must be >= 2, got {n_f}.")
  if cutoff_k < 0:
    raise ValueError(f"cutoff_k must be non-negative, got {cutoff_k}.")
  k_eff = min(cutoff_k, (n_f - 1) // 2)
  # Shifted 2D FFT normalized by 1 / N_f^2.
  f_hat = jnp.fft.fftshift(
      jnp.fft.fft2(field_fine_grid, axes=(0, 1)) / (n_f * n_f), axes=(0, 1)
  )
  center = n_f // 2
  sl = slice(center - k_eff, center + k_eff + 1)
  f_hat_trunc = f_hat[sl, sl]

  # Apply circular sharp spectral cutoff sqrt(kx^2 + ky^2) <= k_eff.
  real_dtype = np.promote_types(np.dtype(field_fine_grid.dtype), np.float32)
  ks = jnp.arange(-k_eff, k_eff + 1, dtype=real_dtype)
  kx, ky = jnp.meshgrid(ks, ks, indexing="ij")
  circ_mask = (kx**2 + ky**2) <= (k_eff**2)
  mask_shape = circ_mask.shape + (1,) * (f_hat_trunc.ndim - 2)
  f_hat_trunc = jnp.where(
      circ_mask.reshape(mask_shape), f_hat_trunc, jnp.zeros_like(f_hat_trunc)
  )

  # Separable Fourier synthesis at arbitrary target coordinates.
  coords = jnp.asarray(target_coords, dtype=real_dtype)
  phase_x = (2.0 * np.pi) * coords[:, 0:1] * ks[None, :]
  phase_y = (2.0 * np.pi) * coords[:, 1:2] * ks[None, :]
  ex = jax.lax.complex(jnp.cos(phase_x), jnp.sin(phase_x)).astype(
      f_hat_trunc.dtype
  )
  ey = jax.lax.complex(jnp.cos(phase_y), jnp.sin(phase_y)).astype(
      f_hat_trunc.dtype
  )
  tmp = jnp.einsum("nk,kl...->nl...", ex, f_hat_trunc)
  val = jnp.einsum("nl,nl...->n...", ey, tmp)
  return jnp.real(val).astype(field_fine_grid.dtype)


class CoarseSolver(metaclass=abc.ABCMeta):
  """Abstract interface for differentiable coarse-grid PDE solvers in NiLES."""

  @property
  @abc.abstractmethod
  def num_elements(self) -> int:
    """Number of element tokens fed into `NiLESClosure`."""

  @property
  @abc.abstractmethod
  def num_channels(self) -> int:
    """Feature dimension per element token."""

  @property
  @abc.abstractmethod
  def num_nodes(self) -> int:
    """Total number of nodal velocity degrees of freedom."""

  @property
  @abc.abstractmethod
  def ndim(self) -> int:
    """Spatial dimension (2 for 2D Navier-Stokes)."""

  @property
  @abc.abstractmethod
  def time_order(self) -> int:
    """Number of historical steps required by the time integrator."""

  @property
  @abc.abstractmethod
  def dt(self) -> float:
    """Coarse solver time step."""

  @property
  def supports_uniform_grid(self) -> bool:
    """Whether `velocity_to_uniform_grid` is available (structured meshes)."""
    return False

  @property
  def quadrature_weights(self) -> Array | None:
    """Optional nodal GLL quadrature weights of shape `(num_nodes,)`."""
    return None

  @abc.abstractmethod
  def init_state(self, u_history: Array, p_history: Array) -> Any:
    """Constructs initial opaque solver state from `time_order` snapshots."""

  @abc.abstractmethod
  def extract_closure_input(self, state: Any) -> Array:
    """Extracts `(num_elements, num_channels)` `float32` closure input."""

  @abc.abstractmethod
  def step(self, state: Any, element_forcing: Array) -> tuple[Any, Array]:
    """Advances one step given per-element closure forcing."""

  def velocity_to_uniform_grid(self, u: Array) -> Array:
    """Projects nodal velocity onto a periodic uniform `(N, N, 2)` grid."""
    raise NotImplementedError

  def vorticity_to_uniform_grid(self, u: Array) -> Array:
    """Projects nodal vorticity onto a periodic uniform `(N, N)` grid."""
    raise NotImplementedError


class SemCoarseSolver(CoarseSolver):
  """Differentiable spectral-element Navier-Stokes wrapper around StokesSEM."""

  def __init__(
      self,
      sem: navier_stokes.StokesSEM,
      *,
      reynolds_number: float,
      dt: float,
      time_order: int = 3,
      alpha: float = 0.0,
      cg_tol: float = 0.0,
      cg_atol: float = 1e-7,
      body_force_fn: BodyForceFn | None = None,
      element_perm: np.ndarray | None = None,
      uniform_mesh: sem_mesh.Mesh | None = None,
      uniform_resolution: int | None = None,
      project_out_nullspace: bool = True,
  ):
    """Initializes the SEM coarse solver.

    Args:
      sem: Pre-built `swirl_fem.navier_stokes.navier_stokes.StokesSEM` instance.
      reynolds_number: Reynolds number `Re` (`mu = 1 / Re`).
      dt: Time step size.
      time_order: BDF/EX multistep order (typically 3).
      alpha: Spectral-element modal filter stabilization strength.
      cg_tol: Relative CG tolerance in `stokes_one_step`.
      cg_atol: Absolute CG tolerance in `stokes_one_step`.
      body_force_fn: Optional `(x, u) -> f` body force function evaluated at
        velocity nodes (e.g. `kolmogorov_body_force`).
      element_perm: Optional permutation of `[0, num_elements)` applied before
        the closure network and inverted on its output.
      uniform_mesh: Optional Newton-Cotes uniform mesh sharing topology with
        `sem.velocity.mesh` (for uniform-grid spectral diagnostics).
      uniform_resolution: Uniform grid resolution `element_grid_size * order`
        corresponding to `uniform_mesh`.
      project_out_nullspace: Passed to `stokes_one_step` to subtract mean
        pressure when no open Neumann boundary fixes the pressure constant.
    """
    if reynolds_number <= 0.0:
      raise ValueError(
          f"reynolds_number must be positive, got {reynolds_number}."
      )
    if dt <= 0.0:
      raise ValueError(f"dt must be positive, got {dt}.")
    if time_order < 2:
      raise ValueError(
          "time_order must be >= 2 for StokesSEM fractional stepping, got"
          f" {time_order}."
      )
    if alpha < 0.0:
      raise ValueError(f"alpha must be non-negative, got {alpha}.")
    self.sem = sem
    self.reynolds_number = float(reynolds_number)
    self._dt = float(dt)
    self._time_order = int(time_order)
    self.alpha = float(alpha)
    self.cg_tol = float(cg_tol)
    self.cg_atol = float(cg_atol)
    self.body_force_fn = body_force_fn
    self.project_out_nullspace = bool(project_out_nullspace)

    # Periodic-continuous nodal multiplicity: `StokesVelocity.diag_qqt` already
    # holds `vmesh.nodal_multiplicity` (full periodic & partition exchange).
    self._vel_node_mult = sem.velocity.diag_qqt
    self._ext_coeffs = tuple(
        float(c) for c in navier_stokes.extk_coeffs(k=self._time_order - 1)
    )

    if element_perm is not None:
      perm = np.asarray(element_perm, dtype=np.int32)
      num_el = sem.velocity.mesh.num_elements
      if perm.shape != (num_el,):
        raise ValueError(
            f"element_perm shape {perm.shape} does not match"
            f" num_elements={num_el}."
        )
      if not np.array_equal(np.sort(perm), np.arange(num_el, dtype=np.int32)):
        raise ValueError(
            f"element_perm must be a permutation of [0, {num_el})."
        )
      self._element_perm: np.ndarray | None = perm
      self._element_inv_perm: np.ndarray | None = np.argsort(perm).astype(
          np.int32
      )
    else:
      self._element_perm = None
      self._element_inv_perm = None

    if (uniform_mesh is None) != (uniform_resolution is None):
      raise ValueError(
          "uniform_mesh and uniform_resolution must either both be provided"
          " or both be None."
      )
    self._uniform_mesh: sem_mesh.Mesh | None = uniform_mesh
    self._uniform_resolution: int | None = uniform_resolution
    if uniform_mesh is not None and uniform_resolution is not None:
      interp = interpolation.BarycentricInterpolator(
          ndim=sem.velocity.mesh.ndim,
          gridpoints_1d=sem.velocity.mesh.gridpoints_1d,
          evalpoints_1d=uniform_mesh.gridpoints_1d,
      )
      self._gll_to_uniform_mat = jnp.asarray(
          interp.interpolation_matrix(),
          dtype=sem.velocity.mesh.node_coords.dtype,
      )
      p_interp = interpolation.BarycentricInterpolator(
          ndim=sem.velocity.mesh.ndim,
          gridpoints_1d=sem.pressure.pspace.mesh.gridpoints_1d,
          evalpoints_1d=uniform_mesh.gridpoints_1d,
      )
      self._gl_to_uniform_mat: Array | None = jnp.asarray(
          p_interp.interpolation_matrix(),
          dtype=sem.velocity.mesh.node_coords.dtype,
      )
      self._uniform_mult: Array | None = uniform_mesh.nodal_multiplicity(
          dtype=uniform_mesh.node_coords.dtype
      )
      self._uniform_lex_perm: Array | None = jnp.asarray(
          compute_uniform_grid_lex_perm(
              np.asarray(uniform_mesh.node_coords), uniform_resolution
          ),
          dtype=jnp.int32,
      )
    else:
      self._gll_to_uniform_mat = None
      self._gl_to_uniform_mat = None
      self._uniform_mult = None
      self._uniform_lex_perm = None

  @classmethod
  def create_periodic_kolmogorov(
      cls,
      *,
      element_grid_size: int = 12,
      order: int = 4,
      reynolds_number: float = 20000.0,
      dt: float = 1e-3,
      time_order: int = 3,
      drag_coeff: float = 0.04,
      forcing_wavenumber: float = 4.0,
      alpha: float = 0.0,
      cg_tol: float = 0.0,
      cg_atol: float = 1e-7,
      permute_elements: bool = True,
      num_pooling_levels: int = 2,
      num_convection_overint_nodes: int = 2,
      premesh: sem_premesh.Premesh | None = None,
  ) -> "SemCoarseSolver":
    """Creates a periodic 2D Kolmogorov flow `SemCoarseSolver` on `[0, 1]^2`."""
    if element_grid_size <= 0:
      raise ValueError(
          f"element_grid_size must be positive, got {element_grid_size}."
      )
    if order < 2:
      raise ValueError(
          "SEM polynomial order must be >= 2 for P_N-P_(N-2) Stokes, got"
          f" {order}."
      )
    is_custom_premesh = premesh is not None
    if premesh is None:
      premesh = premesh_commons.unit_cube_mesh(
          element_grid_size, ndim=2, periodic_dims=(0, 1)
      )
    sem = navier_stokes.StokesSEM.create(
        premesh,
        boundary_conditions={},
        order=order,
        num_convection_overint_nodes=num_convection_overint_nodes,
    )
    if is_custom_premesh:
      uniform_mesh = None
      uniform_resolution = None
    else:
      uniform_1d = interpolation.Nodes1D.create(
          num_points=order + 1, node_type=interpolation.NodeType.NEWTON_COTES
      )
      uniform_mesh = mesh_refiner.refine_premesh(
          premesh, gridpoints_1d=uniform_1d
      ).finalize()
      uniform_resolution = element_grid_size * order

    if permute_elements:
      element_perm = networks.make_multiscale_perm(
          grid_size=element_grid_size,
          num_pooling_levels=num_pooling_levels,
      )
    else:
      element_perm = None

    def _body_force(x: Array, u: Array) -> Array:
      return kolmogorov_body_force(
          x, u, wavenumber=forcing_wavenumber, drag_coeff=drag_coeff
      )

    return cls(
        sem=sem,
        reynolds_number=reynolds_number,
        dt=dt,
        time_order=time_order,
        alpha=alpha,
        cg_tol=cg_tol,
        cg_atol=cg_atol,
        body_force_fn=_body_force,
        element_perm=element_perm,
        uniform_mesh=uniform_mesh,
        uniform_resolution=uniform_resolution,
    )

  @classmethod
  def create_from_premesh(
      cls,
      premesh: sem_premesh.Premesh,
      *,
      boundary_conditions: Mapping[str, Any],
      order: int,
      reynolds_number: float,
      dt: float,
      time_order: int = 3,
      alpha: float = 0.0,
      cg_tol: float = 0.0,
      cg_atol: float = 1e-7,
      body_force_fn: BodyForceFn | None = None,
      num_convection_overint_nodes: int = 2,
      project_out_nullspace: bool = True,
  ) -> "SemCoarseSolver":
    """Creates a `SemCoarseSolver` on an arbitrary (e.g. unstructured) mesh.

    Note that `StokesVelocity.create` discards numeric values in
    `(BCType.DIRICHLET, value)` entries and builds homogeneous boundary masks;
    pass `0.0` here and supply any inhomogeneous Dirichlet velocity field per
    step via `step(..., u_boundary=...)`. Set `project_out_nullspace=False` for
    open Neumann outflow boundaries where pressure has no constant nullspace.
    """
    if order < 2:
      raise ValueError(
          "SEM polynomial order must be >= 2 for P_N-P_(N-2) Stokes, got"
          f" {order}."
      )
    for group, bc_spec in boundary_conditions.items():
      if not isinstance(bc_spec, tuple) or len(bc_spec) != 2:
        continue
      bc_type, bc_val = bc_spec
      if bc_type == navier_stokes.BCType.DIRICHLET and (
          callable(bc_val) or not bool(np.all(np.asarray(bc_val) == 0.0))
      ):
        raise ValueError(
            f"Dirichlet boundary condition for group {group!r} has a non-zero"
            " or callable value, which StokesVelocity.create discards. Pass"
            " 0.0 here and supply inhomogeneous values per step via"
            " `step(..., u_boundary=...)`."
        )
    sem = navier_stokes.StokesSEM.create(
        premesh,
        boundary_conditions=boundary_conditions,
        order=order,
        num_convection_overint_nodes=num_convection_overint_nodes,
    )
    return cls(
        sem=sem,
        reynolds_number=reynolds_number,
        dt=dt,
        time_order=time_order,
        alpha=alpha,
        cg_tol=cg_tol,
        cg_atol=cg_atol,
        body_force_fn=body_force_fn,
        element_perm=None,
        uniform_mesh=None,
        uniform_resolution=None,
        project_out_nullspace=project_out_nullspace,
    )

  @property
  def num_elements(self) -> int:
    return self.sem.velocity.mesh.num_elements

  @property
  def num_channels(self) -> int:
    return self.sem.velocity.mesh.num_nodes_per_element * self.ndim

  @property
  def num_nodes(self) -> int:
    return self.sem.velocity.mesh.num_nodes

  @property
  def num_pressure_nodes(self) -> int:
    """Total number of discontinuous Gauss-Legendre pressure nodes."""
    return self.sem.pressure.pspace.mesh.num_nodes

  @property
  def ndim(self) -> int:
    return self.sem.velocity.mesh.ndim

  @property
  def time_order(self) -> int:
    return self._time_order

  @property
  def dt(self) -> float:
    return self._dt

  @property
  def supports_uniform_grid(self) -> bool:
    return self._uniform_mesh is not None

  @property
  def quadrature_weights(self) -> Array:
    """Unassembled GLL nodal quadrature weights summing to domain area."""
    return self.sem.velocity_mass_diag[:, 0]

  @property
  def uniform_resolution(self) -> int | None:
    """Uniform grid resolution per axis, or `None` for unstructured meshes."""
    return self._uniform_resolution

  def init_state(self, u_history: Array, p_history: Array) -> SemState:
    """Initializes BDF/EX multistep state from `(time_order, ...)` histories."""
    solver_dtype = self.sem.velocity.mesh.node_coords.dtype
    u_hist = jnp.asarray(u_history, dtype=solver_dtype)
    p_hist = jnp.asarray(p_history, dtype=solver_dtype)
    if (
        u_hist.shape[0] != self._time_order
        or p_hist.shape[0] != self._time_order
    ):
      raise ValueError(
          f"Expected history length {self._time_order}, got u={u_hist.shape},"
          f" p={p_hist.shape}."
      )
    us = tuple(u_hist[i] for i in range(self._time_order))
    ps = tuple(p_hist[i] for i in range(self._time_order))
    cus = tuple(self.sem.C(u) for u in us)
    return SemState(us=us, ps=ps, cus=cus)

  def extract_closure_input(self, state: SemState) -> Array:
    """Gathers latest velocity onto elements in `float32` for `NiLESClosure`."""
    u_local = self.sem.velocity.gather(state.us[-1])
    u_tokens = u_local.reshape((self.num_elements, self.num_channels))
    if self._element_perm is not None:
      u_tokens = u_tokens[self._element_perm]
    return u_tokens.astype(jnp.float32)

  def scatter_element_forcing(self, element_forcing: Array) -> Array:
    """Maps per-element forcing to periodic-continuous nodal forcing.

    Applies `exchange(scatter(f_local)) / diag_qqt` so shared element edges,
    corners, and periodic boundary twins are averaged rather than over-counted.

    Args:
      element_forcing: Per-element closure forcing array of shape
        `(num_elements, num_channels)`.

    Returns:
      Periodic-continuous nodal forcing array of shape `(num_nodes, ndim)`.
    """
    solver_dtype = self.sem.velocity.mesh.node_coords.dtype
    f_tokens = jnp.asarray(element_forcing, dtype=solver_dtype)
    if self._element_inv_perm is not None:
      f_tokens = f_tokens[self._element_inv_perm]
    f_local = f_tokens.reshape((
        self.num_elements,
        self.sem.velocity.mesh.num_nodes_per_element,
        self.ndim,
    ))
    f_scattered = self.sem.velocity.scatter(f_local)
    f_exchanged = self.sem.velocity.exchange(f_scattered)
    return f_exchanged / self._vel_node_mult[:, None]

  def step(
      self,
      state: SemState,
      element_forcing: Array | None = None,
      *,
      u_boundary: Array | None = None,
  ) -> tuple[SemState, Array]:
    """Advances Navier-Stokes by one BDFk/EXk fractional step."""
    solver_dtype = self.sem.velocity.mesh.node_coords.dtype
    cu_ext = functools.reduce(
        operator.add,
        (
            self._ext_coeffs[-i] * state.cus[-i]
            for i in range(1, len(self._ext_coeffs) + 1)
        ),
    )

    if element_forcing is not None:
      f_nodal = self.scatter_element_forcing(element_forcing)
    else:
      f_nodal = jnp.zeros((self.num_nodes, self.ndim), dtype=solver_dtype)

    if self.body_force_fn is not None:
      coords = self.sem.velocity.mesh.node_coords
      body_force_vmap = jax.vmap(self.body_force_fn)
      f_body = functools.reduce(
          operator.add,
          (
              self._ext_coeffs[-i] * body_force_vmap(coords, state.us[-i])
              for i in range(1, len(self._ext_coeffs) + 1)
          ),
      )
      f_nodal = f_nodal + f_body

    rhs = -cu_ext + self.sem.B(f_nodal)
    u_next, p_next, _ = self.sem.stokes_one_step(
        state.us,
        state.ps,
        rhs,
        mu=1.0 / self.reynolds_number,
        dt=self._dt,
        alpha=self.alpha,
        time_order=self._time_order,
        u_boundary=u_boundary,
        project_out_nullspace=self.project_out_nullspace,
        tol=self.cg_tol,
        atol=self.cg_atol,
    )
    cu_next = self.sem.C(u_next)
    next_state = SemState(
        us=state.us[1:] + (u_next,),
        ps=state.ps[1:] + (p_next,),
        cus=state.cus[1:] + (cu_next,),
    )
    return next_state, u_next

  def _scatter_elem_to_uniform_grid(self, u_unif_elem: Array) -> Array:
    """Scatters element-local uniform values onto periodic `(R, R)` grid."""
    if (
        self._uniform_mesh is None
        or self._uniform_resolution is None
        or self._uniform_mult is None
        or self._uniform_lex_perm is None
    ):
      raise ValueError(
          "Uniform grid projection is only available for structured periodic"
          " meshes."
      )
    u_unif_nodal = (
        self._uniform_mesh.exchange(self._uniform_mesh.scatter(u_unif_elem))
        / self._uniform_mult.astype(u_unif_elem.dtype)
    )
    r = self._uniform_resolution
    grid_with_bc = u_unif_nodal[self._uniform_lex_perm].reshape((r + 1, r + 1))
    # Trim duplicated periodic boundary nodes (x=1 and y=1).
    return grid_with_bc[:-1, :-1]

  def _scalar_nodal_to_uniform_grid(self, scalar_nodal: Array) -> Array:
    """Projects a scalar nodal SEM field onto periodic uniform `(R, R)` grid."""
    if self._gll_to_uniform_mat is None:
      raise ValueError(
          "Uniform grid projection is only available for structured periodic"
          " meshes."
      )
    u_elem = self.sem.velocity.mesh.gather(scalar_nodal)
    u_unif_elem = jnp.einsum("ij,ej->ei", self._gll_to_uniform_mat, u_elem)
    return self._scatter_elem_to_uniform_grid(u_unif_elem)

  def pressure_to_uniform_grid(self, p: Array) -> Array:
    """Projects GL nodal pressure `(num_pressure_nodes,)` to `(R, R)` grid."""
    if self._gl_to_uniform_mat is None:
      raise ValueError(
          "Uniform grid projection is only available for structured periodic"
          " meshes."
      )
    p_mat = self._gl_to_uniform_mat.astype(p.dtype)
    p_unif_elem = jnp.einsum("ij,ej->ei", p_mat, self.sem.pressure.gather(p))
    return self._scatter_elem_to_uniform_grid(p_unif_elem)

  def velocity_to_uniform_grid(self, u: Array) -> Array:
    """Projects nodal velocity `(num_nodes, 2)` to periodic `(R, R, 2)` grid."""
    return jax.vmap(
        self._scalar_nodal_to_uniform_grid, in_axes=-1, out_axes=-1
    )(u)

  def vorticity(self, u: Array) -> Array:
    """Computes periodic-continuous nodal vorticity `du1/dx0 - du0/dx1`."""
    return self.sem.vorticity(u)

  def vorticity_to_uniform_grid(self, u: Array) -> Array:
    """Computes vorticity and projects it to periodic `(R, R)` uniform grid."""
    return self._scalar_nodal_to_uniform_grid(self.vorticity(u))


def filter_dns_to_les(
    u_dns: Array,
    p_dns: Array,
    dns_solver: SemCoarseSolver,
    les_solver: SemCoarseSolver,
    *,
    dealias_fraction: float = 2.0 / 3.0,
    use_nested_sem_restriction: bool = True,
) -> tuple[Array, Array]:
  """Filters a DNS `(u, p)` snapshot onto a coarse LES `SemCoarseSolver` mesh.

  Dispatches automatically across three alias-free strategies:
    1. Element-wise Legendre modal truncation when DNS and LES element topology
       and geometry match (`E_dns == E_les`, `P_dns >= P_les`). On matched
       warped meshes this is unweighted reference-element Legendre truncation
       rather than Jacobian-weighted physical L^2 projection.
    2. Galerkin L^2 nested SEM restriction (`SemRestrictionOperator`) when both
       grids are square and divisible (`N_dns % N_les == 0`, e.g. `48 -> 12`)
       and `use_nested_sem_restriction=True`.
    3. Circular Fourier low-pass synthesis at exact LES GLL/GL node coordinates
       for arbitrary non-divisible structured periodic ratios (e.g. `64 -> 12`).

  Args:
    u_dns: DNS velocity of shape `(num_dns_nodes, 2)`.
    p_dns: DNS pressure of shape `(num_dns_p_nodes,)`.
    dns_solver: Fine DNS `SemCoarseSolver`.
    les_solver: Coarse LES `SemCoarseSolver`.
    dealias_fraction: Fraction of LES Nyquist wavenumber kept by Fourier filter.
    use_nested_sem_restriction: Whether to use `SemRestrictionOperator` for
      divisible square element grids.

  Returns:
    Tuple `(u_les, p_les)` on `les_solver`'s velocity and pressure meshes.
  """
  dns_sem = dns_solver.sem
  les_sem = les_solver.sem

  dns_mesh = dns_sem.velocity.mesh
  les_mesh = les_sem.velocity.mesh

  # Fast element-wise Legendre modal projection when element topology matches.
  if (
      dns_mesh.num_elements == les_mesh.num_elements
      and dns_mesh.order >= les_mesh.order
  ):
    if dns_solver.ndim != 2 or les_solver.ndim != 2:
      raise ValueError(
          "Same-topology filter_dns_to_les requires 2D solvers; got ndim="
          f"{dns_solver.ndim} and {les_solver.ndim}."
      )
    if dns_solver.supports_uniform_grid != les_solver.supports_uniform_grid:
      raise ValueError(
          "Same-topology filter_dns_to_les requires matching"
          " supports_uniform_grid between DNS and LES solvers."
      )
    if set(dns_mesh.physical_masks.keys()) != set(
        les_mesh.physical_masks.keys()
    ):
      raise ValueError(
          "Same-topology filter_dns_to_les requires matching physical boundary"
          f" groups; got {sorted(dns_mesh.physical_masks.keys())} vs"
          f" {sorted(les_mesh.physical_masks.keys())}."
      )
    if bool(dns_mesh.exchange_unique_indices) != bool(
        les_mesh.exchange_unique_indices
    ):
      raise ValueError(
          "Same-topology filter_dns_to_les requires matching periodicity"
          " between DNS and LES solvers."
      )
    if not any(
        isinstance(arr, jax.core.Tracer)
        for arr in (
            dns_mesh.node_coords,
            les_mesh.node_coords,
            dns_mesh.elements,
            les_mesh.elements,
        )
    ):
      def _elem_corners(mesh: sem_mesh.Mesh) -> np.ndarray:
        n_1d = mesh.order + 1
        el = np.asarray(mesh.elements).reshape((mesh.num_elements, n_1d, n_1d))
        corner_idx = np.stack(
            [el[:, 0, 0], el[:, 0, -1], el[:, -1, 0], el[:, -1, -1]], axis=1
        )
        return np.asarray(mesh.node_coords)[corner_idx]

      if not np.allclose(
          _elem_corners(dns_mesh), _elem_corners(les_mesh), rtol=1e-7, atol=1e-7
      ):
        raise ValueError(
            "Same-topology filter_dns_to_les requires matching element corner"
            " coordinates between DNS and LES solvers."
        )
    f_vel = jnp.asarray(
        legendre_modal_filter_2d(
            dns_sem.velocity.mesh.gridpoints_1d,
            les_sem.velocity.mesh.gridpoints_1d,
        ),
        dtype=u_dns.dtype,
    )
    u_elem = dns_sem.velocity.gather(u_dns)
    u_les_elem = jnp.einsum("ij,ejd->eid", f_vel, u_elem)
    u_les = (
        les_sem.velocity.exchange(les_sem.velocity.scatter(u_les_elem))
        / les_sem.velocity.diag_qqt[:, None]
    )

    f_pres = jnp.asarray(
        legendre_modal_filter_2d(
            dns_sem.pressure.pspace.mesh.gridpoints_1d,
            les_sem.pressure.pspace.mesh.gridpoints_1d,
        ),
        dtype=p_dns.dtype,
    )
    p_elem = dns_sem.pressure.gather(p_dns)
    p_les_elem = jnp.einsum("ij,ej->ei", f_pres, p_elem)
    p_mult = les_sem.pressure.pspace.mesh.nodal_multiplicity(dtype=p_dns.dtype)
    p_les = (
        les_sem.pressure.exchange(les_sem.pressure.scatter(p_les_elem)) / p_mult
    )
    return u_les, p_les

  if (
      use_nested_sem_restriction
      and dns_solver.supports_uniform_grid
      and les_solver.supports_uniform_grid
  ):
    fg = int(round(np.sqrt(dns_solver.num_elements)))
    cg = int(round(np.sqrt(les_solver.num_elements)))
    if (
        fg * fg == dns_solver.num_elements
        and cg * cg == les_solver.num_elements
        and fg > cg
        and fg % cg == 0
    ):
      op = SemRestrictionOperator.create(dns_solver, les_solver)
      return (
          op.restrict_velocity(u_dns, dns_solver, les_solver),
          op.restrict_pressure(p_dns, dns_solver, les_solver),
      )

  if (
      not dns_solver.supports_uniform_grid
      or les_solver.uniform_resolution is None
  ):
    raise ValueError(
        "Cross-topology DNS-to-LES filtering requires structured periodic"
        " uniform grids on both solvers."
    )

  # Project DNS velocity onto its periodic uniform grid and synthesize
  # circularly low-pass-filtered Fourier modes at exact LES GLL coordinates.
  u_fine_grid = dns_solver.velocity_to_uniform_grid(u_dns)
  cutoff_k = max(
      1, int(np.floor(dealias_fraction * (les_solver.uniform_resolution // 2)))
  )
  u_les = _fourier_lowpass_eval_at_coords(
      u_fine_grid, les_sem.velocity.mesh.node_coords, cutoff_k=cutoff_k
  )

  # Project DNS pressure from Gauss-Legendre element nodes to uniform DNS grid,
  # then evaluate filtered Fourier modes at LES GL nodes.
  p_fine_grid = dns_solver.pressure_to_uniform_grid(p_dns)
  p_les = _fourier_lowpass_eval_at_coords(
      p_fine_grid, les_sem.pressure.pspace.mesh.node_coords, cutoff_k=cutoff_k
  )
  return u_les, p_les
