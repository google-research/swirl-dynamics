# NiLES: Neural Ideal Large Eddy Simulation

Clean, modular implementation of Neural Ideal Large Eddy Simulation (NiLES)
built natively on `swirl_dynamics.templates` and the open-source spectral
element solver `swirl_fem` (`google-research/swirl-fem`).

## Architecture & `swirl_dynamics.templates` Conformance

- **`sde_solvers.py`**: Pure-JAX Stratonovich `reversible_heun_solve` (Kidger
  et al., 2021) with an exact discrete adjoint in $O(1)$ solver-state and
  activation memory via `jax.custom_vjp` (caller-supplied `dw` scales as
  `O(num_steps)`), plus `euler_heun_solve` for stiff-drift ablations. No
  `flax.core.lift`, `distrax`, or `jax.extend` dependencies.
- **`networks.py`**: `NiLESClosure` — MViT-style multiscale Transformer
  encoder-decoder supporting 3-mode ablations (`mode="sde"` / `"ode"` /
  `"deterministic"`), exact Paper Appendix G parameter parity (`4,615,155`
  parameters for `Re=20k`), optional learned `q0` scale (Paper Eq. 29), and
  optional sample return (`return_samples=True`). Uses block-preserving
  `jnp.repeat` upsampling, properly initialized diagonal diffusion MLPs with a
  strictly positive `softplus` floor, and analytical diagonal Gaussian KL.
- **`solvers.py`**: `CoarseSolver` interface and `SemCoarseSolver` wrapping
  `swirl_fem.navier_stokes.navier_stokes.StokesSEM` (BDFk/EXk fractional step),
  with periodic-continuous normalized closure forcing
  (`exchange(scatter(f)) / diag_qqt`), GLL `quadrature_weights`,
  `create_warped_periodic_premesh`, pure-NumPy `np.lexsort` GLL-to-uniform
  projection, Galerkin $L^2$ nested `SemRestrictionOperator`, and alias-free
  Legendre modal / Fourier-spectral DNS-to-LES filtering.
- **`metrics.py`**: Quadrature-weighted DOF-sum `weighted_l2_loss` (Paper
  Eq. 17 ELBO scaling), `domain_rmse`, Parseval-exact isotropic radial TKE
  spectrum (with periodic endpoint trimming and 2/3 dealiasing), guarded
  `log_spectral_error`, `divergence_horizon`, `is_rollout_stable`, and
  probabilistic `ensemble_spread` / `ensemble_crps`.
- **`data_pipelines.py`**: Lazy `grain.python.RandomAccessDataSource` slicing
  `(u, p)` windows directly from HDF5 shards via `etils.epath` (eliminating
  eager full-dataset window stacking and `tensorflow_datasets`).
- **`models.py` / `trainers.py`**: `NiLESModel(templates.BaseModel)`,
  `NiLESTrainer(templates.BasicTrainer)`, and
  `NiLESDistributedTrainer(templates.BasicDistributedTrainer)` supporting
  corrected pushforward gradient detachment + KL masking, delayed linear KL
  annealing, quadrature-weighted DOF-sum ELBO (`normalize_loss_by_dofs=False`),
  and `float64` SEM / `float32` neural network mixed precision with
  `float32`-cast `clu.metrics`.
- **`evaluate.py` / `colabs/niles_demo.ipynb`**: `NiLESRolloutBenchmark` and
  `NiLESEvaluator` conforming to `swirl_dynamics.templates.evaluate`, plus a
  self-contained SEM-native 5-method showcase (`Unclosed LES`, `ILES`,
  `Deterministic MViT`, `Neural ODE`, `NiLES`) and interactive Colab notebook.
- **`configs/registry.py`**: Lightweight `@register_config` / `get_config(name)`
  preset registry over `ml_collections` (note `configs/smoke.py` is registered
  under `"smoke_test"`).
- **`plot_figures.py`**: `NiLESPlotFigures(callbacks.MatplotlibFigureAsImage)`
  logging dealiased radial TKE spectra, rollout MSE curves, and vorticity
  comparisons to TensorBoard.
- **`datagen.py` / `main.py`**: Configurable Kolmogorov flow DNS + filtered-LES
  dataset generator and `swirl_dynamics.templates.train.run` training binary.

## Running Locally

Install `swirl_dynamics` from the repository root (so its dependencies such as
`flax>=0.12.8`, `h5py`, and `grain-nightly`, as well as relative `--config`
paths below, resolve) together with the optional spectral element solver
`swirl_fem`:

```bash
pip install -e .
pip install "swirl_fem @ git+https://github.com/google-research/swirl-fem.git"
```

Then generate filtered DNS shards and launch training. Note that the default
`datagen` configuration targets cluster/accelerator scale: it runs a `32x32`
order-8 DNS for 1,000 warmup steps plus 28 x 64,000 = 1,792,000 steps
(1,793,000 `float64` SEM steps total, 6,401 frames per shard), and
`kolmogorov_re20k.py` runs 18,000 distributed steps with `batch_size=128`:

```bash
# 1. Generate filtered DNS HDF5 shards (default: 12x12 order-4 LES at Re=20k):
python -m swirl_dynamics.projects.niles.datagen --workdir=/tmp/niles_data

# 2. Train with swirl_dynamics.templates.train.run (matching 12x12 Re=20k grid):
python -m swirl_dynamics.projects.niles.main \
  --config=swirl_dynamics/projects/niles/configs/kolmogorov_re20k.py \
  --dataset_dir=/tmp/niles_data \
  --workdir=/tmp/niles_run
```

For faster local iteration, pass a custom `--config` file to `datagen` returning
the **flat** `ConfigDict` schema from `experiment.get_default_datagen_config()`
(`dns_element_grid_size`, `les_element_grid_size`, `les_order`, `num_shards`,
`steps_per_shard`, etc.) — do **not** pass the nested training presets in
`configs/*.py` (`config.solver.*`, `config.model.*`, `config.data.*`) directly
to `datagen`. Match the LES grid, `dt = dns_dt * save_every_steps`,
`reynolds_number`, and shard counts expected by the target training preset:

- `configs/smoke.py` (registered as `"smoke_test"`): `4x4` order-2 LES,
  `Re=500`, `dt=5e-3`, 2 shards (`00`–`01`).
- `configs/kolmogorov_re1000.py`: `8x8` order-4 LES, `Re=1000`, `dt=2e-3`, 28
  shards (`00`–`27`).
- `configs/kolmogorov_re20k.py`: `12x12` order-4 LES, `Re=20000`, `dt=1e-3`, 28
  shards (`00`–`27`).

## References

- Boral et al. (NeurIPS 2023). *Neural Ideal Large Eddy Simulation: Modeling
  Turbulence with Neural Stochastic Differential Equations.* arXiv:2306.01174.
- Kidger et al. (NeurIPS 2021). *Efficient and Accurate Gradients for Neural
  SDEs.*
