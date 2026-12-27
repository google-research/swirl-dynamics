# Rectified Flow Debiasing

JAX/Flax implementation of **Rectified Flow** [1, 2] for correcting the
statistical bias of climate and fluid-dynamics fields without paired samples.

The package starts from two unpaired datasets. One holds samples
$x_0 \sim \mu_0$ from a biased climate model or a coarse solver, such as
CESM2-LENS2 or a finite-volume solver of the Kuramoto-Sivashinsky (KS) equation.
The other holds samples $x_1 \sim \mu_1$ from a reference, such as ERA5 or a
pseudo-spectral KS solver. The package trains a velocity field
$v_\theta(x_t, t)$ that transports $\mu_0$ onto $\mu_1$ along nearly straight
trajectories. Related packages:

| Package | Contents |
| :--- | :--- |
| [`stochastic_interpolants`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/stochastic_interpolants) | A generalization that also supports stochastic paths. |
| [`optimal_transport`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/optimal_transport) | A non-parametric baseline based on entropic optimal transport. |
| [`cycle_gan`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/cycle_gan) | An adversarial baseline. |
| [`lib/flow_matching`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/flow_matching) | Shared flow-matching schedules, losses, and models. |
| [`genfocal/debiasing`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/genfocal/debiasing) | The operational climate debiasing pipeline derived from this work [3]. |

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

To train, call `trainer.train(batch_iterator, num_steps=...)`. Each batch is a
dictionary with the keys `x_0` and `x_1`, whose arrays have the shape
`(batch, *input_shape)`.

### Command line

The three entry points train, sample, and evaluate a model that maps LENS2 to
ERA5:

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

### Notebook

[`colab/demo_reflow.ipynb`](colab/demo_reflow.ipynb) debiases KS fields from a
coarse finite-volume solver step by step.

## Method

### Training objective

For samples $(x_0, x_1)$ and a time $t \in [0, 1]$, the linear interpolant and
its target velocity are

$$
x_t = (1 - t) x_0 + t x_1, \qquad v^{\ast}(x_t, t) = \mathbb{E}[x_1 - x_0 \mid x_t].
$$

The model minimizes the weighted mean squared error

$$
\mathcal{L}(\theta) = \mathbb{E}_{(x_0, x_1), t}\Big[
  \mathrm{mean}\big(
    \Lambda \odot (v_\theta(x_t, t \mid c) - (x_1 - x_0))^2
  \big)
\Big],
$$

where:

* $c$ is the optional conditioning. `ReFlowModel` is unconditional, and
  `ConditionalReFlowModel` conditions on `channel:mean` and `channel:std`.
* $t$ lies in `[min_train_time, max_train_time]`. It is uniform by default, or
  logit-normal with `lognormal_sampler`.
* $\Lambda$ is an optional weight array, `weighted_norm`, of shape
  `(1, *input_shape)`. For example, `main_train_ens.py` uses it to weight by
  latitude. The default weight is 1.
* $\mathrm{mean}$ averages over all entries, so the loss is not a sum of
  squares.

### Sampling

To debias a sample $x_0$, integrate the probability-flow ODE from $t = 0$ to
$t = 1$:

$$
\frac{d x_t}{dt} = v_\theta(x_t, t \mid c).
$$

The solution at $t = 1$ is the debiased sample $`\hat{x}_1`$.
`inference_utils.py` wraps the integrators of `swirl_dynamics.lib.solvers` for
this purpose.

### Network with a boundary condition

`RescaledSubstractedUnet3d` enforces the boundary condition $v(x, 1) = x$, which
holds when $\mathbb{E}[x_0] = 0$ (Eq. 10 of [4]). It evaluates a `UNet3d` at the
times $t$ and $1$, and adds the difference to its input. The standard
`RescaledUnet` and `RescaledUnet3d` from `lib/flow_matching` do not impose this
condition. All three accept the conditioning inputs above.

### Data transforms

`pygrain_transforms.py` provides the streaming transforms used in training:

* **Standardization**: `Standardize`, `StandardizeNested`, and
  `StandardizeNestedWithStats`.
* **Wind speed**: `ComputeWindSpeed` and `ComputeWindSpeedExact`.
* **Time axis**: `TimeToChannel` and `TimeSplit`.
* **Coupling**: `BatchOT` pairs the samples of each mini-batch by optimal
  transport, which straightens the training trajectories.

## Evaluation Metrics

`evaluation_metrics.py` compares the input ($x_0$), debiased ($`\hat{x}_1`$),
and reference ($x_1$) ensembles for each climate variable:

* **Energy spectra (`log_energy_error`)**: Computes the energy of the 2-D
  Fourier modes in each wavenumber band with `radial_spectra`. It then reports
  the mean absolute $\log_{10}$ ratio of two spectra, both unweighted
  (`mean_log_ratio`) and weighted by energy (`weighted_log_ratio`).
* **Histograms (`wass1_error`)**: Reports the $L^1$ distance between probability
  densities,
  $\int \lvert p_{\mathrm{out}}(u) - p_{\mathrm{ref}}(u) \rvert\thinspace du$,
  using `bins_hist` uniform bins for each variable. Despite the function name,
  this is not the Wasserstein-1 distance.
* **Global means (`smoothed_average_l1_error`)**: Averages each snapshot over
  space, smooths the resulting time series with a moving average
  (`window_size=365`), and reports the mean absolute difference between series.

## Code Map

| File | Contents |
| :--- | :--- |
| `models.py` | `ReFlowModel`, `ConditionalReFlowModel`, `RescaledSubstractedUnet3d`, and `lognormal_sampler`. |
| `trainers.py` | `ReFlowTrainer`, `DistributedReFlowTrainer`, and `ReFlowTrainState`. |
| `pygrain_transforms.py` | The streaming transforms described above. |
| `dataloaders.py`, `data_utils.py` | Loaders for LENS2, ERA5, and other Zarr or HDF5 datasets, and climatology utilities. |
| `inference_utils.py` | Helpers for ODE sampling and ensemble generation. |
| `evaluation_metrics.py` | The metrics described above. |
| `main_train_ens.py` | Training entry point. |
| `inference_clim_time_ckpts_main.py` | Inference entry point. It samples every member in `lens2_member_indexer`, saves each batch as `checkpoint_{ii}.hdf5`, and can resume. |
| `evaluation_main.py` | Evaluation entry point. It processes every experiment subdirectory. |
| `configs/` | One configuration for each entry point. |
| `colab/demo_reflow.ipynb` | The KS demo notebook. |

## References

1. Xingchao Liu, Chengyue Gong, and Qiang Liu. *Flow Straight and Fast:
   Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023
   ([arXiv:2209.03003](https://arxiv.org/abs/2209.03003)).
2. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt
   Le. *Flow Matching for Generative Modeling*. ICLR 2023
   ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747)).
3. Zhong Yi Wan, Ignacio Lopez-Gomez, Robert Carver, Tapio Schneider, John
   Anderson, Fei Sha, and Leonardo Zepeda-Núñez. *Regional climate risk
   assessment from climate models using probabilistic machine learning*. Nature
   Machine Intelligence, 2026
   ([arXiv:2412.08079](https://arxiv.org/abs/2412.08079)).
4. Xixi Hu, Runlong Liao, Keyang Xu, Bo Liu, Yeqing Li, Eugene Ie, Hongliang
   Fei, and Qiang Liu. *Improving Rectified Flow with Boundary Conditions*. 2025
   ([arXiv:2506.15864](https://arxiv.org/abs/2506.15864)).
