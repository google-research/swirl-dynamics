# Entropic Optimal Transport Debiasing

JAX implementation of entropic optimal transport (OT) for correcting the
statistical bias of physical fields without paired samples.

The package starts from two unpaired sets of snapshots: domain A comes from a
biased or coarse solver, and domain B is the reference. It works in two steps:

1. `SinkhornSolver` computes the entropic optimal coupling between the two sets
   with a log-domain Sinkhorn algorithm [1, 7].
2. `transport_fn` maps new snapshots from A to B with the entropic barycentric
   projection of Pooladian and Niles-Weed [2].

The optional module `divergence.py` adds the Sinkhorn divergence [4], a centered
transport map that reduces the entropic bias [5], and a diagnostic for the
monotonicity of that map [5].

Use this package as a non-parametric baseline, or as the debiasing stage of the
two-step downscaling method of Wan et al. [8]. The solver and the divergence
live in
[`lib/ot`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/ot),
and the modules here re-export them. Related packages:

| Package | Contents |
| :--- | :--- |
| [`rectified_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/rectified_flow) | Transport along nearly straight ODE trajectories. |
| [`stochastic_interpolants`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/stochastic_interpolants) | A generalization that also supports stochastic paths. |
| [`cycle_gan`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/cycle_gan) | An adversarial baseline. |

## Quick Start

### Solver and transport map

```python
import jax
import jax.numpy as jnp
from swirl_dynamics.lib.ot import divergence
from swirl_dynamics.lib.ot import sinkhorn

jax.config.update("jax_enable_x64", True)

key_x, key_y, key_q = jax.random.split(jax.random.PRNGKey(0), 3)
x = jax.random.normal(key_x, (256, 8), dtype=jnp.float64) + 1.0
y = 1.5 * jax.random.normal(key_y, (256, 8), dtype=jnp.float64)
queries = jax.random.normal(key_q, (64, 8), dtype=jnp.float64) + 1.0

solver = sinkhorn.SinkhornSolver(
    epsilon=1.0,
    num_iterations=1000,
    threshold=1e-4,
    criterion="marginal",
    inner_iterations=10,
)
out = solver(x, y)

# Out-of-sample entropic barycentric projection:
t_map = solver.transport_fn(out.gv, y, batch_size=32)
mapped = t_map(queries)

# Optional centered (debiased) map and Sinkhorn divergence:
deb_map = divergence.debiased_transport_fn(solver, x, y, batch_size=32)
mapped_debiased = deb_map(queries)
sink_div = divergence.sinkhorn_divergence(mapped_debiased, y, solver=solver)
```

### Kuramoto-Sivashinsky experiment

The Kuramoto-Sivashinsky (KS) benchmark maps a coarse finite-volume solver onto
a high-resolution pseudo-spectral solver in 1-D. Download the data and run the
experiment from this directory:

```bash
gcloud storage cp gs://gresearch/swirl_dynamics/downscaling/KS_finite_volumes_vs_pseudo_spectral.hdf5 /tmp/ks.hdf5
python main_ot_debiasing.py --config=configs/config_ks_1d.py --workdir=/tmp/ot_ks \
  --config.dataset_path=/tmp/ks.hdf5
```

The same experiment in Python:

```python
from swirl_dynamics.projects.debiasing.optimal_transport import experiment
from swirl_dynamics.projects.debiasing.optimal_transport.configs import config_ks_1d

config = config_ks_1d.get_config()
config.dataset_path = "/tmp/ks.hdf5"
metrics = experiment.run_experiment(config, workdir="/tmp/ot_ks")
```

[`colab/optimal_transport_sinkhorn.ipynb`](colab/optimal_transport_sinkhorn.ipynb)
covers the KS benchmark, simple 1-D and 2-D examples, and the effect of entropic
regularization on Gaussian distributions.

### Data

The public KS file contains the trajectories of a low-order finite-volume solver
(`u_fd`, domain A) and of a pseudo-spectral solver with four times the
resolution (`u_sp`, domain B). `experiment.load_datasets` prepares them as
follows:

1. Subsample `u_sp` in space by `downsample_factor = 4`.
2. Hold out the last `num_test_trajectories = 16` trajectories for evaluation.
3. Flatten the training snapshots to shape `(n, 48)`.

If `config.dataset_path` is empty, the experiment uses a small synthetic dataset
that is meant only for smoke tests.

## Method

### Notation and cost

Let $X = (x_1, \dots, x_n)^\top \in \mathbb{R}^{n \times d}$ and $Y = (y_1,
\dots, y_m)^\top \in \mathbb{R}^{m \times d}$ be the flattened source and target
samples, with probability weights $a \in \Delta_n$ ($\sum_i a_i = 1$,
defaulting to $a_i = 1/n$) and $b \in \Delta_m$ ($\sum_j b_j = 1$, defaulting to
$b_j = 1/m$). `SinkhornSolver` constructs the pairwise cost matrix $C \in
\mathbb{R}^{n \times m}$ by summing a user-supplied elementwise `metric` across
the feature dimension:

$$
C_{ij} = \sum_{k=1}^d \texttt{metric}(x_{ik} - y_{jk}).
$$

For the default `metric(t) = jnp.pow(t, 2)`, $C_{ij} = \lVert x_i - y_j
\rVert_2^2$ is the **unscaled** squared Euclidean distance (with **no**
$\tfrac{1}{2}$ prefactor).

### Primal and dual problems

Given an entropic regularization parameter $\varepsilon > 0$, the primal
entropic OT problem [1, 7] over the transport polytope $U(a, b)$ is

$$
U(a, b) = \lbrace P \in \mathbb{R}_+^{n \times m} : P\mathbf{1}_m = a, P^\top\mathbf{1}_n = b \rbrace, \qquad
\mathrm{OT}_\varepsilon(a, b) = \min_{P \in U(a, b)} \langle P, C \rangle + \varepsilon\thinspace\mathrm{KL}(P \Vert a \otimes b),
$$

where $\langle P, C \rangle = \sum_{i, j} P_{ij} C_{ij}$ is the bare transport
cost and $\mathrm{KL}(P \Vert a \otimes b)$ is the generalized Kullback-Leibler
divergence with respect to the product measure $a \otimes b$, whose entries are
$a_i b_j$:

$$
\mathrm{KL}(P \Vert a \otimes b) = \sum_{i=1}^n \sum_{j=1}^m P_{ij}\left(\log\frac{P_{ij}}{a_i b_j} - 1\right) + \left(\sum_{i=1}^n a_i\right)\left(\sum_{j=1}^m b_j\right).
$$

The Fenchel-Rockafellar dual maximizes over Kantorovich potentials $(f, g) \in
\mathbb{R}^n \times \mathbb{R}^m$:

$$
\mathrm{OT}_\varepsilon(a, b) = \max_{f \in \mathbb{R}^n, g \in \mathbb{R}^m} \langle f, a \rangle + \langle g, b \rangle + \varepsilon\left(\left(\sum_{i=1}^n a_i\right)\left(\sum_{j=1}^m b_j\right) - \sum_{i=1}^n \sum_{j=1}^m a_i b_j \exp\left(\frac{f_i + g_j - C_{ij}}{\varepsilon}\right)\right).
$$

### Two conventions for the dual potentials

The literature and software use two conventions for the dual potentials. This
package stores the first and can compute the second.

**Scaling-gauge potentials $(u, v)$** (`SinkhornOutput.potentials = (fu, gv)`)
include the log-weights $\varepsilon \log a_i$ and $\varepsilon \log b_j$, so
the coupling has no explicit factor $a_i b_j$:

$$
P_{ij} = \exp\left(\frac{u_i + v_j - C_{ij}}{\varepsilon}\right).
$$

Where a weight is zero ($a_i = 0$ or $b_j = 0$, with `eps_marginal = 0.0`), the
potential is $-\infty$, which makes $P_{ij} = 0$ exactly.

**Kantorovich-gauge potentials $(f, g)$**
(`SinkhornOutput.kantorovich_potentials`) factor out the reference measure
$a \otimes b$:

$$
P_{ij} = a_i b_j \exp\left(\frac{f_i + g_j - C_{ij}}{\varepsilon}\right).
$$

Where the weights are positive, the two conventions are related by
$f_i = u_i - \varepsilon \log a_i$ and $g_j = v_j - \varepsilon \log b_j$. Where
a weight is zero, `SinkhornOutput.kantorovich_potentials` returns the finite
entropic $c$-transform instead:

$$
f_i = -\varepsilon \log \sum_{j : b_j > 0} \exp\left(\frac{v_j - C_{ij}}{\varepsilon}\right), \qquad g_j = -\varepsilon \log \sum_{i : a_i > 0} \exp\left(\frac{u_i - C_{ij}}{\varepsilon}\right).
$$

Therefore, $f$ and $g$ are finite at every index.

### Sinkhorn updates

`SinkhornSolver` updates the scaling-gauge potentials $(u, v)$ in turn. It works
in the log domain with `jax.scipy.special.logsumexp`, because the kernel
$K_{ij} = \exp(-C_{ij}/\varepsilon)$ would underflow at small $\varepsilon$:

$$
u_i^{(t+1)} = \varepsilon \log a_i - \varepsilon \log \sum_{j=1}^m \exp\left(\frac{v_j^{(t)} - C_{ij}}{\varepsilon}\right), \qquad v_j^{(t+1)} = \varepsilon \log b_j - \varepsilon \log \sum_{i=1}^n \exp\left(\frac{u_i^{(t+1)} - C_{ij}}{\varepsilon}\right).
$$

When `eps_marginal > 0`, the solver replaces $a$ and $b$ with `a + eps_marginal`
and `b + eps_marginal` in these updates.

### Stopping criteria

The `criterion` argument selects one of two stopping criteria. The solver checks
it after every `inner_iterations` sweeps.

**L1 marginal violation (`criterion="marginal"`, default):**

$$
E_{\text{marg}}(u, v) = \lVert P\mathbf{1}_m - a \rVert_1 + \lVert P^\top\mathbf{1}_n - b \rVert_1 \le \tau,
$$

where the row and column marginals are computed in log space:

$$
(P\mathbf{1}_m)_i = \exp\big(\mathrm{logsumexp}_j\big((u_i + v_j - C_{ij})/\varepsilon\big)\big), \qquad
(P^\top\mathbf{1}_n)_j = \exp\big(\mathrm{logsumexp}_i\big((u_i + v_j - C_{ij})/\varepsilon\big)\big).
$$

Because $v^{(t+1)}$ is updated last in each sweep, the column marginal
$`P^\top\mathbf{1}_n = b`$ is satisfied to machine precision when
`eps_marginal = 0.0`, and $E_{\text{marg}}$ directly bounds the L1 distance
between the coupling's row marginal and $a$ [6, 7].

**Potential increment (`criterion="potentials"`, legacy):**

$$
E_{\text{pot}}(u, v) = \lVert u^{(t)} - u^{(t-1)} \rVert_2 + \lVert v^{(t)} - v^{(t-1)} \rVert_2 \le \tau.
$$

Prefer the marginal criterion. In one sweep, $u_i$ changes by

$$
u_i^{(t)} - u_i^{(t-1)} = \varepsilon\left(\log a_i - \log(P^{(t-1)}\mathbf{1}_m)_i\right) \approx -\varepsilon\thinspace\frac{(P^{(t-1)}\mathbf{1}_m)_i - a_i}{a_i}.
$$

The increment is proportional to $\varepsilon$, so the potential criterion
bounds the marginal error only at the scale $O(\tau / \varepsilon)$ [6, 7]. When
$\varepsilon \ll \mathrm{median}(C)$, it stops while the coupling still violates
the marginal constraints by a large fraction. The marginal criterion does not
depend on this scaling.

Setting `inner_iterations` above 1 reduces the cost of these checks. The KS
configuration uses 10.

With either criterion, `SinkhornOutput.marginal_error` reports
$E_{\text{marg}}(u, v)$. `SinkhornOutput.converged` is `True` if and only if the
error of the selected criterion is finite and at most $\tau$.

### Transport map for new samples

After `out = solver(x, y, a, b)` converges, `solver.transport_fn(out.gv, y)`
returns the entropic barycentric projection [2]. It maps any query point
$x \in \mathbb{R}^d$, or a batch of them, to a weighted average of the target
samples:

$$
T_\varepsilon(x) = \sum_{j=1}^m w_j(x)\thinspace y_j, \qquad w_j(x) = \frac{\exp\big((v_j - c(x, y_j))/\varepsilon\big)}{\sum_{k=1}^m \exp\big((v_k - c(x, y_k))/\varepsilon\big)},
$$

where $c(x, y_j) = \sum_k \texttt{metric}(x_k - y_{jk})$ and $v =
\texttt{out.gv}$ is the target scaling-gauge potential.

*   **Any metric works.** The map is the conditional expectation
    $`\mathbb{E}_{P_\varepsilon}[Y \mid X = x]`$, so it is valid for every
    user-supplied `metric`.
*   **Do not pass `weights`.** The scaling-gauge potential
    $v_j = g_j + \varepsilon \log b_j$ already contains the target weight $b_j$.
    Applying it again would weight the samples by $b_j^2$, so `transport_fn`
    raises a `ValueError` if `weights` is set.

**Relation to the potential.** For the default cost, the map is also a gradient
step on the entropic dual potential

$$
f_\varepsilon(x) = -\varepsilon \log \sum_{j=1}^m \exp\left(\frac{v_j - c(x, y_j)}{\varepsilon}\right).
$$

With $c(x, y) = \lVert x - y \rVert_2^2$, differentiating with respect to $x$
gives

$$
\nabla f_\varepsilon(x) = \sum_{j=1}^m w_j(x)\thinspace\nabla_x \lVert x - y_j \rVert_2^2 = 2 \sum_{j=1}^m w_j(x)(x - y_j) = 2\big(x - T_\varepsilon(x)\big),
$$

and therefore

$$
T_\varepsilon(x) = x - \frac{1}{2}\nabla f_\varepsilon(x).
$$

The factor $\tfrac{1}{2}$ is absent in [2], where the cost is
$\tfrac{1}{2}\lVert x - y \rVert_2^2$.

### Sinkhorn divergence and centered map

Entropic regularization shrinks the transported samples toward their mean. Even
when the two distributions are identical, the transport cost
$`\mathrm{OT}_\varepsilon(a, a)`$ is positive, and the map
$T_{\varepsilon, x \to x}(q)$ contracts query points more strongly as
$\varepsilon$ increases [3, 4, 5]. The module `divergence.py` provides two
corrections.

**Sinkhorn divergence** (`sinkhorn_divergence`) [4] subtracts the self-transport
costs:

$$
S_\varepsilon(a, b) = \mathrm{OT}_\varepsilon(a, b) - \frac{1}{2}\mathrm{OT}_\varepsilon(a, a) - \frac{1}{2}\mathrm{OT}_\varepsilon(b, b),
$$

where $`\mathrm{OT}_\varepsilon(a, b)`$ is `ot_xy.entropic_ot_cost` and the
symmetric self-potentials $u_{xx}$ on $(X, a)$ and $v_{yy}$ on $(Y, b)$ are
computed with a damped symmetric fixed-point iteration (Eq. 25 of [4]):

$$
u_{xx}^{(t+1)} = \frac{1}{2}\left(u_{xx}^{(t)} + \varepsilon \log a - \varepsilon \log \sum_{j=1}^n \exp\left(\frac{u_{xx,j}^{(t)} - C_{ij}^{XX}}{\varepsilon}\right)\right).
$$

By construction, $S_\varepsilon(a, a) = 0$. Moreover, $S_\varepsilon(a, b)
\ge 0$ for positive-definite universal kernels [4].

**Centered map** (`debiased_transport_fn`) [5], also called the debiased map,
subtracts the displacement of the self-transport map:

$$
T^{\text{deb}}_\varepsilon(q) = q + T_{\varepsilon, x \to y}(q) - T_{\varepsilon, x \to x}(q),
$$

where $T_{\varepsilon, x \to y}$ is `solver.transport_fn(ot_xy.gv, y)` and
$T_{\varepsilon, x \to x}$ is `solver.transport_fn(self_potential_x, x)`. When
the two distributions are identical, the centered map is the identity for every
$\varepsilon > 0$.

**The centered map may fold.** As shown in [5], the entropic map
$T_{\varepsilon, x \to y}$ is the gradient of a convex potential
($\tfrac{1}{2}\lVert q \rVert_2^2 - \tfrac{1}{2}f_{\varepsilon, x \to y}(q)$ has
a positive-semidefinite Hessian). The centered map is a **difference** of such
gradients:

$$
T^{\text{deb}}_\varepsilon(q) = q - \frac{1}{2}\nabla\big(f_{\varepsilon, x \to y}(q) - f_{\varepsilon, x \to x}(q)\big).
$$

When $\varepsilon$ is small or the supports of the two distributions are
misaligned, the symmetrized Jacobian

$$
J_{\text{sym}}(q) = \frac{1}{2}\left(DT^{\text{deb}}_\varepsilon(q) + DT^{\text{deb}}_\varepsilon(q)^\top\right)
$$

can have negative eigenvalues, and the map is then not monotone. To check for
this, compute the smallest eigenvalue at a set of points with
`divergence.jacobian_min_eigenvalue(map_fn, points)`. Negative values indicate
local folding.

## Configuration

### Regularization strength

The coupling depends on the ratio $C_{ij}/\varepsilon$, so scale $\varepsilon$
to the typical pairwise cost of the data. Values from 0.01 to 0.1 times
$\mathrm{median}(C)$ usually balance accurate tails against smooth
interpolation. `experiment.resolve_epsilon` computes
`epsilon_scale * median(C)`, and the KS configuration sets
`epsilon_scale = 0.01`.

**If $\varepsilon$ is too large**, the map shrinks the samples [3, 5]. The
weights $w_j(x)$ approach $b_j$, and every sample moves toward the target mean
$\sum_j b_j y_j$. For the 1-D Gaussians $\mathcal{N}(0, \sigma_A^2)$ and
$\mathcal{N}(0, \sigma_B^2)$, the map has a closed form [3]. Its slope
$\alpha_\varepsilon$ is below the slope $\sigma_B / \sigma_A$ of the exact map:

$$
T_\varepsilon^{\text{Gauss}}(x) = \alpha_\varepsilon x, \qquad \alpha_\varepsilon = \frac{\sqrt{\sigma_A^2\sigma_B^2 + \varepsilon^2/16} - \varepsilon/4}{\sigma_A^2} = \frac{2\sigma_B^2}{\sqrt{4\sigma_A^2\sigma_B^2 + \varepsilon^2/4} + \varepsilon/2} < \frac{\sigma_B}{\sigma_A}.
$$

**If $\varepsilon$ is too small**, the solver is slow and the map is not smooth.
For uniform weights on $n$ samples, the excess cost satisfies [1, 6]

$$
0 \le \langle P_\varepsilon, C \rangle - W_2^2(a, b) \le \varepsilon \log n,
$$

so the bias decreases linearly with $\varepsilon$. However, the number of
iterations grows as $O(\varepsilon^{-1})$ to $O(\varepsilon^{-2})$ [6]. When
$\varepsilon$ is much smaller than the squared distance between neighboring
samples, the map reduces to a piecewise-constant nearest-neighbor lookup.

### Floating-point precision

In `float32`, the updates and the marginal error lose accuracy when
$\varepsilon / \mathrm{median}(C)$ is about $10^{-2}$ or less. The package does
not change the global JAX configuration when imported, but `SinkhornSolver` logs
a warning if 64-bit precision is off. Enable it at program startup:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

In the KS experiment, `config.enable_x64 = True` (the default) does this and
casts the snapshots to `jnp.float64`.

### Memory

*   **Cost matrix**: `SinkhornSolver` stores several dense $n \times m$ arrays.
    With $n = m = 20{,}000$ in `float64`, each array takes 3.2 GB. The KS
    configuration limits the training set to `max_train_samples = 4096`, so each
    array takes about 134 MB.
*   **Sharding (`sharding`)**: Pass a
    `jax.sharding.NamedSharding(mesh, PartitionSpec("x", None))` to
    `SinkhornSolver(..., sharding=...)` to partition $C$ across devices via
    `jax.lax.with_sharding_constraint`. The mesh axes must evenly divide the
    sharded dimensions of the matrix. Otherwise, XLA replicates the matrix and
    `SinkhornSolver` logs a warning.
*   **Queries in chunks (`batch_size`)**: `SinkhornSolver.transport_fn` and
    `divergence.debiased_transport_fn` accept a `batch_size`. They then process
    the queries in chunks, which limits the peak memory to
    `O(batch_size * m)`.
*   **Larger problems**: This package suits up to about 20,000 samples per
    domain. For larger problems, use `ott-jax` [9]. It can evaluate costs
    without storing the matrix, and it offers low-rank solvers and accelerated
    iterations.

## Evaluation Metrics

`experiment.evaluate` compares the transported snapshots with the held-out
high-fidelity snapshots `test_b`, in physical units. Each metric has a version
with the suffix `_reference` for the untransported low-fidelity snapshots. The
experiment writes them to `<workdir>/metrics.json`:

*   `pdf_l1_error`: the $L^1$ distance between the normalized histograms.
*   `wasserstein1`: the 1-D Wasserstein-1 distance, pooled over all grid points.
*   `spectral_log_ratio`: the energy-weighted mean absolute $\log_{10}$ ratio of
    the energy spectra.
*   `sinkhorn_divergence`: the Sinkhorn divergence $S_\varepsilon$ between the
    flattened snapshots, computed on up to
    `sinkhorn_divergence_max_samples = 512` samples.

The file also contains these solver diagnostics: `epsilon`, `num_iterations`,
`converged`, `marginal_error`, `reg_ot_cost` (the transport cost
$\langle P_\varepsilon, C \rangle$), and `entropic_ot_cost` (the dual value).

## Comparison with Other Conventions

This table maps the conventions of this package to those of Pooladian and
Niles-Weed [2] and of `ott-jax` [9]:

<!-- mdformat off(prevent table wrapping) -->

| Aspect | This package (`swirl_dynamics`) | Pooladian & Niles-Weed [2] | OTT-JAX (`ott`, [9]) |
| :--- | :--- | :--- | :--- |
| **Quadratic cost $C(x, y)$** | $C(x, y) = \lVert x - y \rVert_2^2$ (default `metric(t) = t**2`, **no** $\tfrac{1}{2}$ factor) | $c(x, y) = \tfrac{1}{2}\lVert x - y \rVert_2^2$ | `costs.SqEuclidean()` defines $C(x, y) = \lVert x - y \rVert_2^2$ with `scale_cost=1.0` |
| **Regularization $\varepsilon$** | Absolute $\varepsilon > 0$ in `SinkhornSolver`; `experiment.resolve_epsilon` supports `epsilon_scale * median(C)` | Absolute $\varepsilon > 0$ ($\varepsilon_{\text{here}} = 2\thinspace\varepsilon_{\text{[2]}}$ yields the identical coupling $P$) | `PointCloud(x, y, epsilon=...)` defaults to relative (`0.05 * mean_cost`); set `relative_epsilon=False` for absolute $\varepsilon$ |
| **Stored dual potentials** | `potentials = (fu, gv)` in scaling gauge ($u_i = f_i + \varepsilon \log a_i$, $v_j = g_j + \varepsilon \log b_j$); `kantorovich_potentials` returns $(f, g)$ | Kantorovich potentials $(f, g)$ relative to $\mu \otimes \nu$ | `out.f, out.g` stored in scaling gauge (matching `fu, gv`) |
| **Transport cost properties** | `reg_ot_cost` $= \langle P_\varepsilon, C \rangle$; `entropic_ot_cost` = Fenchel-Rockafellar dual value $\langle f, a \rangle + \langle g, b \rangle + \varepsilon(\sum a \sum b - \sum P_\varepsilon)$, equal to $\langle P_\varepsilon, C \rangle + \varepsilon\thinspace\mathrm{KL}(P_\varepsilon \Vert a \otimes b)$ at marginal convergence | $S_\varepsilon(\mu, \nu) = \min_{P \in U(\mu, \nu)} \langle P, c \rangle + \varepsilon\thinspace\mathrm{KL}(P \Vert \mu \otimes \nu)$ | `out.primal_cost` $= \langle P_\varepsilon, C \rangle$; `out.reg_ot_cost` (`kl_reg_cost`) $= \langle P_\varepsilon, C \rangle + \varepsilon\thinspace\mathrm{KL}(P_\varepsilon \Vert a \otimes b)$; `out.ent_reg_cost` $= \langle P_\varepsilon, C \rangle - \varepsilon H(P_\varepsilon)$, equal to `out.kl_reg_cost` $- \varepsilon(H(a) + H(b))$ with $H(p) = -\sum_i p_i \log p_i$ |
| **Out-of-sample potential & map** | `_potential_fn` and `transport_fn` consume scaling-gauge `gv` directly and are exact for arbitrary non-uniform weights $(a, b)$; $T_\varepsilon(x) = x - \tfrac{1}{2}\nabla f_\varepsilon(x)$ for $C = \lVert x - y \rVert_2^2$ | $f_\varepsilon(x) = -\varepsilon \log \sum_j b_j \exp((g_j - \tfrac{1}{2}\lVert x - y_j \rVert_2^2)/\varepsilon)$ using Kantorovich $g_j$; $T_\varepsilon(x) = x - \nabla f_\varepsilon(x)$ | `out.to_dual_potentials()` (`EntropicPotentials`) passes scaling-gauge `out.g` into a $c$-transform that adds $\varepsilon \log b_j$ again (`lse_step`), double-counting $\varepsilon \log b_j$ when target weights `b` are non-uniform |

<!-- mdformat on -->

## Code Map

| File | Contents |
| :--- | :--- |
| `sinkhorn.py` | Re-exports `SinkhornSolver` and `SinkhornOutput` from `lib/ot`. |
| `divergence.py` | Re-exports `sinkhorn_divergence`, `sinkhorn_divergence_with_potentials`, `debiased_transport_fn`, and `jacobian_min_eigenvalue` from `lib/ot`. |
| `experiment.py` | The KS experiment: `load_datasets`, `resolve_epsilon`, `fit_ot_map`, `apply_ot_map`, `evaluate`, and `run_experiment`. |
| `configs/config_ks_1d.py` | Configuration of the KS experiment. |
| `main_ot_debiasing.py` | Command-line entry point. |
| `colab/optimal_transport_sinkhorn.ipynb` | The demo notebook. |

## References

1.  Marco Cuturi, *"Sinkhorn Distances: Lightspeed Computation of Optimal
    Transport,"* Advances in Neural Information Processing Systems (NeurIPS) 26,
    pp. 2292–2300, 2013 ([arXiv:1306.0895](https://arxiv.org/abs/1306.0895)).
2.  Aram-Alexandre Pooladian and Jonathan Niles-Weed, *"Entropic estimation of
    optimal transport maps,"* arXiv preprint
    [arXiv:2109.12004](https://arxiv.org/abs/2109.12004), 2021.
3.  Hicham Janati, Boris Muzellec, Gabriel Peyré, and Marco Cuturi, *"Entropic
    Optimal Transport between Unbalanced Gaussian Measures has a Closed Form,"*
    Advances in Neural Information Processing Systems (NeurIPS) 33, pp.
    10468–10479, 2020 ([arXiv:2006.02572](https://arxiv.org/abs/2006.02572)).
4.  Jean Feydy, Thibault Séjourné, François-Xavier Vialard, Shun-ichi Amari,
    Alain Trouvé, and Gabriel Peyré, *"Interpolating between Optimal Transport
    and MMD using Sinkhorn Divergences,"* International Conference on Artificial
    Intelligence and Statistics (AISTATS), PMLR 89, pp. 2681–2690, 2019
    ([arXiv:1810.08278](https://arxiv.org/abs/1810.08278)).
5.  Aram-Alexandre Pooladian, Marco Cuturi, and Jonathan Niles-Weed, *"Debiaser
    Beware: Pitfalls of Centering Regularized Transport Maps,"* International
    Conference on Machine Learning (ICML), PMLR 162, pp. 17830–17847, 2022
    ([arXiv:2202.08919](https://arxiv.org/abs/2202.08919)).
6.  Jason Altschuler, Jonathan Weed, and Philippe Rigollet, *"Near-linear time
    approximation algorithms for optimal transport via Sinkhorn iteration,"*
    Advances in Neural Information Processing Systems (NeurIPS) 30, pp.
    1964–1974, 2017 ([arXiv:1705.09634](https://arxiv.org/abs/1705.09634)).
7.  Gabriel Peyré and Marco Cuturi, *"Computational Optimal Transport,"*
    Foundations and Trends in Machine Learning 11(5–6):355–607, 2019
    ([arXiv:1803.00567](https://arxiv.org/abs/1803.00567)).
8.  Zhong Yi Wan, Ricardo Baptista, Anudhyan Boral, Yi-Fan Chen, John Anderson,
    Fei Sha, and Leonardo Zepeda-Núñez, *"Debias Coarsely, Sample Conditionally:
    Statistical Downscaling through Optimal Transport and Probabilistic
    Diffusion Models,"* Advances in Neural Information Processing Systems
    (NeurIPS) 36, pp. 47749–47763, 2023
    ([arXiv:2305.15618](https://arxiv.org/abs/2305.15618),
    [OpenReview:5NxJuc0T1P](https://openreview.net/forum?id=5NxJuc0T1P)).
9.  Marco Cuturi, Laetitia Meng-Papaxanthos, Yingtao Tian, Charlotte Bunne,
    Geoff Davis, and Olivier Teboul, *"Optimal Transport Tools (OTT): A JAX
    Toolbox for all things Wasserstein,"* arXiv preprint
    [arXiv:2201.12324](https://arxiv.org/abs/2201.12324), 2022.
