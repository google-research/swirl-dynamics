# Rectified Flow Debiasing

Unpaired statistical debiasing of climate and fluid-dynamics fields via
**Rectified Flow** [1, 2], implemented in JAX/Flax. Given unpaired ensembles
from a biased climate model or coarse numerical solver ($x_0 \sim \mu_0$, e.g.,
CESM2-LENS2 or finite-volume Kuramoto-Sivashinsky) and a reference distribution
($x_1 \sim \mu_1$, e.g., ERA5 or pseudo-spectral KS), this package trains a
time-dependent velocity field $v_\theta(x_t, t)$ that transports $\mu_0$ onto
$\mu_1$ along nearly straight ODE trajectories.

Within `swirl_dynamics.projects.debiasing`, this package sits alongside
`../stochastic_interpolants`, `../optimal_transport`, and `../cycle_gan`. Core
reusable single-time flow-matching schedules and losses have graduated to
`swirl_dynamics.lib.flow_matching`, while the operational multi-variable climate
debiasing pipelines derived from this work also appear in
`../../genfocal/debiasing` [3].

## Mathematical Formulation & Conventions

For paired or unpaired samples $(x_0, x_1) \sim \pi$ with $t \in [0, 1]$, the
linear rectified-flow interpolant and target velocity are

$$
x_t = (1 - t) x_0 + t x_1, \qquad v^{\ast}(x_t, t) = \mathbb{E}[x_1 - x_0 \mid x_t].
$$

`ReFlowModel` (unconditional) and `ConditionalReFlowModel` (conditioning on
`{"channel:mean", "channel:std"}`) minimize the elementwise
spatially/channel-weighted mean squared velocity error:

$$
\mathcal{L}(\theta) = \mathbb{E}_{(x_0, x_1), t}\Big[
  \mathrm{mean}\big(
    \Lambda \odot (v_\theta(x_t, t \mid c) - (x_1 - x_0))^2
  \big)
\Big],
$$

where $t$ is sampled from a configurable schedule (uniform or logit-normal via
`lognormal_sampler`) on `[min_train_time, max_train_time]` and $\Lambda$ is an
optional time-independent spatial/channel weight array `weighted_norm` of shape
`(1, *input_shape)` (e.g., latitude weighting in `main_train_ens.py`; defaults
to `1.0`). Note that the objective computes an elementwise mean (`jnp.mean`)
rather than a summed squared $L^2$ norm. At inference, samples are transported
from $x_0$ to $`\hat{x}_1`$ by integrating the probability-flow ODE

$$
\frac{d x_t}{dt} = v_\theta(x_t, t \mid c), \qquad t \in [0, 1],
$$

using the ODE integrators in `swirl_dynamics.lib.solvers` (wrapped in
`inference_utils.py`).

### Boundary-Conditioned 3D UNet & Mini-Batch OT

* **`RescaledSubstractedUnet3d`**: Evaluates `unets3d.UNet3d` at both
  `sigma * time_rescale` and `1.0 * time_rescale` and returns
  `x + m_theta_t - m_theta_1`, enforcing the boundary condition $v(x, 1) = x$
  (assuming $\mathbb{E}[x_0] = 0$, Eq. 10 of [4]). Optional conditioning
  (`channel:mean`, `channel:std`) is supplied by `ConditionalReFlowModel` and is
  equally supported by the standard `RescaledUnet` and `RescaledUnet3d`
  re-exported from `swirl_dynamics.lib.flow_matching.models`.
* **PyGrain Transforms (`pygrain_transforms.py`)**: Provides streaming
  standardization (`Standardize`, `StandardizeNested`,
  `StandardizeNestedWithStats`), wind-speed diagnostics (`ComputeWindSpeed`,
  `ComputeWindSpeedExact`), temporal reshaping (`TimeToChannel`, `TimeSplit`),
  and mini-batch optimal transport coupling (`BatchOT`) to straighten training
  trajectories prior to velocity regression.

### Evaluation Metrics (`evaluation_metrics.py`)

`evaluation_metrics.py` compares input ($x_0$), debiased ($`\hat{x}_1`$), and
reference ($x_1$) ensembles across climate variables:

* **`radial_spectra` & `log_energy_error`**: Sums 2D FFT squared-magnitude
  energy per annular wavenumber bin (`radial_spectra`, averaged across samples
  by `build_vectorized_function`) and computes unweighted and energy-weighted
  *absolute* $\log_{10}$ spectral energy ratios (`mean_log_ratio`,
  `weighted_log_ratio`).
* **`wass1_error`**: Despite its legacy function name, computes the **histogram
  $L^1$ probability-density distance**
  $\int \lvert p_{\mathrm{out}}(u) - p_{\mathrm{ref}}(u) \rvert\thinspace du$
  (`l1_error` and `l1_ref_error`) over `bins_hist` uniform bins per variable,
  not the 1-D Wasserstein-1 (earth-mover) distance between CDFs.
* **`smoothed_average_l1_error`**: Computes each snapshot's global spatial
  average (optionally weighted by `weighted_norm`), smooths the resulting 1-D
  time series with a temporal moving average (`window_size=365`,
  `mode="valid"`), and returns the mean absolute differences across time
  (`err_mean`, `ref_err_mean`, `diff_mean`).

## Code Map

| File | Role |
| :--- | :--- |
| `models.py` | `ReFlowModel`, `ConditionalReFlowModel`, `RescaledSubstractedUnet3d`, `lognormal_sampler`. |
| `trainers.py` | `ReFlowTrainState`, `ReFlowTrainer`, `DistributedReFlowTrainer`. |
| `pygrain_transforms.py` | Streaming PyGrain transforms including `BatchOT`, standardization, and temporal chunking. |
| `dataloaders.py` & `data_utils.py` | LENS2-to-ERA5 and Zarr dataset loaders and climatology utilities. |
| `inference_utils.py` | ODE sampling helpers for checkpoint evaluation and ensemble generation. |
| `evaluation_metrics.py` | Spectral (`log_energy_error`), PDF $L^1$ (`wass1_error`), and temporally smoothed global-mean $L^1$ metrics. |
| `main_train_ens.py` | CLI training entry point (`configs/config_train_lens2_to_era5.py`). |
| `inference_clim_time_ckpts_main.py` | Resumable single-checkpoint ODE inference saving per-batch `checkpoint_{ii}.hdf5` files over `lens2_member_indexer` (`configs/config_inference_lens2_to_era5.py`). |
| `evaluation_main.py` | CLI evaluation entry point sweeping experiment subdirectories (`configs/config_eval_lens2_to_era5.py`). |
| `colab/demo_reflow.ipynb` | Interactive Kuramoto-Sivashinsky and rectified-flow debiasing demo notebook. |

## Quick Start

### Python API

```python
import jax
import optax
from swirl_dynamics.lib import flow_matching
from swirl_dynamics.projects.debiasing.rectified_flow import models
from swirl_dynamics.projects.debiasing.rectified_flow import trainers

flow_net = flow_matching.RescaledUnet(
    out_channels=1,
    num_channels=(32, 64),
    downsample_ratio=(2, 2),
    num_blocks=2,
)
model = models.ReFlowModel(
    input_shape=(48, 1),
    flow_model=flow_net,
)
trainer = trainers.ReFlowTrainer(
    model=model,
    rng=jax.random.PRNGKey(0),
    optimizer=optax.adam(1e-3),
    ema_decay=0.99,
)
```

### CLI Entry Points

```bash
# Train a LENS2-to-ERA5 rectified-flow model:
python -m swirl_dynamics.projects.debiasing.rectified_flow.main_train_ens \
  --config=swirl_dynamics/projects/debiasing/rectified_flow/configs/config_train_lens2_to_era5.py \
  --workdir=/tmp/reflow_train

# Run resumable single-checkpoint ODE inference (saves per-batch HDF5 checkpoints):
python -m swirl_dynamics.projects.debiasing.rectified_flow.inference_clim_time_ckpts_main \
  --config=swirl_dynamics/projects/debiasing/rectified_flow/configs/config_inference_lens2_to_era5.py \
  --workdir=/tmp/reflow_infer

# Evaluate spectral and histogram L1 errors:
python -m swirl_dynamics.projects.debiasing.rectified_flow.evaluation_main \
  --config=swirl_dynamics/projects/debiasing/rectified_flow/configs/config_eval_lens2_to_era5.py \
  --workdir=/tmp/reflow_eval
```

## Interactive Notebook

See [`colab/demo_reflow.ipynb`](colab/demo_reflow.ipynb) for an interactive
walkthrough of rectified-flow debiasing.

## References

1. Xingchao Liu, Chengyue Gong, and Qiang Liu. *Flow Straight and Fast:
   Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023
   (`arXiv:2209.03003`).
2. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt
   Le. *Flow Matching for Generative Modeling*. ICLR 2023 (`arXiv:2210.02747`).
3. Zhong Yi Wan, Ignacio Lopez-Gomez, Robert Carver, Tapio Schneider, John
   Anderson, Fei Sha, and Leonardo Zepeda-Núñez. *Regional climate risk
   assessment from climate models using probabilistic machine learning*. Nature
   Machine Intelligence, 2026 (`arXiv:2412.08079`).
4. Xixi Hu, Runlong Liao, Keyang Xu, Bo Liu, Yeqing Li, Eugene Ie, Hongliang
   Fei, and Qiang Liu. *Improving Rectified Flow with Boundary Conditions*.
   2025.
