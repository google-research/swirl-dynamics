<!-- disableFinding(SNIPPET_INVALID_LANGUAGE) -->

# CycleGAN Debiasing

JAX/Flax implementation of **CycleGAN** [1] for translating between two
distributions of physical fields without paired samples.

The example is the public Kuramoto-Sivashinsky (KS) benchmark that the related
packages also use [6]. It maps snapshots of a low-order finite-volume solver
(domain A) onto the distribution of a pseudo-spectral solver (domain B). Related
packages:

| Package | Contents |
| :--- | :--- |
| [`rectified_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/rectified_flow) | Transport along nearly straight ODE trajectories. |
| [`stochastic_interpolants`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/stochastic_interpolants) | A generalization that also supports stochastic paths. |
| [`optimal_transport`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/optimal_transport) | A non-parametric baseline based on entropic optimal transport. |

## Quick Start

Download the KS data, then train and evaluate from the command line. Run the
commands from this directory:

```bash
gcloud storage cp gs://gresearch/swirl_dynamics/downscaling/KS_finite_volumes_vs_pseudo_spectral.hdf5 /tmp/ks.hdf5
python main_train.py --config=configs/config_ks_1d.py --workdir=/tmp/cycle_gan_ks \
  --config.dataset_path=/tmp/ks.hdf5
python evaluation_main.py --config=configs/config_ks_1d.py --workdir=/tmp/cycle_gan_ks \
  --config.dataset_path=/tmp/ks.hdf5
```

The same experiment in Python, followed by inference from the checkpoint:

```python
import jax
from swirl_dynamics.projects.debiasing.cycle_gan import experiment
from swirl_dynamics.projects.debiasing.cycle_gan import trainers
from swirl_dynamics.projects.debiasing.cycle_gan.configs import config_ks_1d

config = config_ks_1d.get_config()
config.dataset_path = "/tmp/ks.hdf5"
experiment.train_experiment(config, "/tmp/cycle_gan_ks")
metrics = experiment.evaluate_experiment(config, "/tmp/cycle_gan_ks")

# Inference from the checkpoint.
model = experiment.build_model(config)
state = trainers.CycleGANTrainState.restore_from_orbax_ckpt(
    "/tmp/cycle_gan_ks/checkpoints"
)
to_b = jax.jit(
    trainers.CycleGANTrainer.inference_fn_from_state_dict(
        state,
        model,
        direction="a2b",
        use_ema=config.ema_decay is not None,
    )
)
```

Pass the dataset path to both commands. If `config.dataset_path` is empty,
training and evaluation use a small synthetic dataset that is meant only for
smoke tests.

[`colab/demo_cycle_gan.ipynb`](colab/demo_cycle_gan.ipynb) runs the full KS
example in a notebook.

### Data

The KS file contains four arrays: `u_fd` (finite-volume trajectories, domain A),
`u_sp` (pseudo-spectral trajectories at four times the spatial resolution,
domain B), `x`, and `t`. `dataloaders.load_ks_snapshots` prepares them as
follows:

1. Subsample `u_sp` in space by `downsample_factor=4`.
2. Hold out the last 16 trajectories for evaluation.
3. Flatten the trajectories into snapshots of shape `(48, 1)`.

Each batch is a dictionary with the keys `real_data_a` and `real_data_b`. Both
arrays have the shape `(batch, length, 1)` and are sampled independently. The
evaluation loader reuses the normalization statistics of the training split.

## Notation

| Symbol | Meaning |
| :--- | :--- |
| $a \sim \mu_A$, $b \sim \mu_B$ | Samples of the two domains |
| $G$, $F$ | The generators `generator_a2b` ($A \to B$) and `generator_b2a` ($B \to A$) |
| $D_A$, $D_B$ | The discriminators for samples of $A$ and of $B$ |
| $\lVert\cdot\rVert_1$ | The **mean** absolute error over all entries (`l1_loss`) |
| $\ell(p, y)$ | The adversarial loss of a prediction map $p$ for the scalar label $y$: 1 for real, 0 for fake |
| $\overline{x}$ or $\bar x$ | The mean of $x$ over all entries |
| $\mathrm{sg}(\cdot)$ | Stop-gradient: returns its argument unchanged, with zero derivative (`jax.lax.stop_gradient`) |

The discriminators are named after the domain that they judge. The PyTorch
reference implementation [7] names them after the generators instead.

## Method

Each training step updates the generators once and then updates the
discriminators `n_critic` times.

### Generator loss

`CycleGANModel.generator_loss_and_samples` computes the adversarial, cycle, and
identity terms, one per line:

```math
\begin{aligned}
\mathcal{L}_{G,F} &= \ell\big(D_B(G(a)), 1\big) + \ell\big(D_A(F(b)), 1\big) \\
&\quad + \lambda_A \lVert F(G(a)) - a\rVert_1 + \lambda_B \lVert G(F(b)) - b\rVert_1 \\
&\quad + \lambda_{id}\big(\lambda_B \lVert G(b) - b\rVert_1 + \lambda_A \lVert F(a) - a\rVert_1\big).
\end{aligned}
```

`use_cycle_loss` enables the cycle terms. The identity terms require both
`same_dimension` and $\lambda_{id} > 0$. Otherwise, the model skips the two
extra generator passes. This step does not update the discriminators.

### Discriminator loss

`CycleGANModel.discriminator_loss_and_metrics` uses the real batch and the
samples generated in the generator step:

```math
\begin{aligned}
\mathcal{L}_D &= \tfrac12\big[\ell(D_A(a), 1) + \ell(D_A(\mathrm{sg}(F(b))), 0)\big] \\
&\quad + \tfrac12\big[\ell(D_B(b), 1) + \ell(D_B(\mathrm{sg}(G(a))), 0)\big] \\
&\quad + \underbrace{\tfrac12\big[\ell(D_A(b), 0) + \ell(D_B(a), 0)\big]}_{\texttt{use\_crossed\_dis\_loss}}.
\end{aligned}
```

The factor $\tfrac12$ follows [1], which divides the objective by 2 while
optimizing $D$. The last line is an extension of this package and is off by
default. It trains each discriminator to reject real samples of the other
domain.

### Adversarial losses

`loss_functions.GanLoss` implements three choices of $\ell$. The option
`target_real_label` smooths the real label.

*   **LSGAN** [3]: $\ell(p, y) = \overline{(p - y)^2}$.
*   **Binary cross-entropy with logits**:
    $\ell(p, y) = \overline{(1 - y)p + \mathrm{softplus}(-p)}$. This is a
    numerically stable form of
    $-\overline{y \log \sigma(p) + (1 - y)\log(1-\sigma(p))}$.
*   **Wasserstein critic** [4]: $\ell(p, 1) = -\bar p$ and
    $\ell(p, 0) = +\bar p$.

The Wasserstein critic needs a gradient penalty (WGAN-GP), implemented in
`loss_functions.gradient_penalty`. For a real sample $u$ and a generated sample
$\tilde u$, take the random interpolate
$\hat u = \alpha u + (1 - \alpha)\thinspace\mathrm{sg}(\tilde u)$ with
$\alpha \sim \mathcal{U}(0, 1)$, and let $s(\hat u)$ be the mean of $D(\hat u)$
over patches. Each discriminator then minimizes

```math
\mathcal{L}_D^{\text{WGAN-GP}} = \tfrac12\big[\bar D(\tilde u) - \bar D(u) + \lambda_{gp}\thinspace\mathrm{GP}\big],
\qquad
\mathrm{GP} = \mathbb{E}_{\hat u}\Big[\big(\sqrt{\lVert\nabla_{\hat u} s(\hat u)\rVert_2^2 + \varepsilon_{\text{stab}}} - 1\big)^2\Big].
```

*   The common factor $\tfrac12$ preserves the ratio between the critic term and
    the penalty in [4], so `lambda_gp = 10` means the same as in the paper.
*   The stabilizer $\varepsilon_{\text{stab}}$ keeps the derivative of the
    penalty finite where the critic gradient vanishes.
*   One backward pass of $\sum_b s(\hat u_b)$ gives the gradients of all
    samples. This is valid only if the critic does not couple samples. Group
    normalization is safe, but batch normalization is not.

### Training loop

`trainers.CycleGANTrainer` reuses the same real batch and generated samples for
all updates in a step, and the step counter advances once.

It uses two optimizers, one for both generators and one for both discriminators.
For element-wise methods such as Adam, this is the same as one optimizer per
network. It differs for transforms that mix parameters, such as clipping by the
global norm.

Two options are off by default:

*   `pool_size` sets the size of a replay pool of generated samples for the
    discriminators [5]. The Wasserstein critic ignores it, because the penalty
    needs current samples.
*   `ema_decay` maintains an exponential moving average of the generator
    parameters for inference.

### Agreement with the reference implementation

The loss weights and the update order match [7]:

*   The identity terms have the weights $\lambda_B\lambda_{id}$ and
    $\lambda_A\lambda_{id}$.
*   The factor $\tfrac12$ applies to $\mathcal L_D$ but not to the generator
    loss.
*   The discriminator step uses samples generated before the generator update.

The default weights are $\lambda_A = \lambda_B = \lambda_{id} = 1$. The paper
and the KS configuration use $\lambda_A = \lambda_B = 10$, $\lambda_{id} = 0.5$,
Adam with learning rate $2\cdot10^{-4}$ and $\beta_1 = 0.5$, a linear
learning-rate decay, and a pool of 50 samples.

## Networks and Scale Sensitivity

`swirl_dynamics.lib.networks.cycle_gan` provides a ResNet or U-Net `Generator`,
a PatchGAN `Discriminator` [2], and a `FilteredInterpolation` layer. Inputs have
the shape `(batch, *spatial, channels)` with one or two spatial dimensions.

The defaults suit image translation. For physical fields, follow these rules:

*   **Do not use instance normalization in the discriminator.** It makes the
    discriminator nearly blind to amplitude. Set `norm_type="none"` and keep the
    biases on.
*   **Use an identity output.** The default `final_act_fun=tanh` limits the
    fields to $(-1, 1)$.
*   **Match the channels for a global skip.** `use_global_skip` requires as many
    input channels as `output_nc`. A mismatch raises an error.

### Why instance normalization hides amplitude

The default discriminator is `Conv(bias) → PReLU`, followed by blocks of
`Conv(no bias) → GroupNorm(group_size=1) → PReLU`.

At initialization, the bias of the first layer is zero, so that layer is
positively homogeneous. Every later layer is normalized for each sample and
channel. Therefore, $D(cu) = D(u)$ for $c > 0$, up to
$O(\varepsilon_{GN} / \sigma^2)$, where $\sigma^2$ is the activation variance of
a channel. With the default `normal(0.02)` kernels, $\sigma^2 \sim 10^{-4}$, so
the residual is small but not negligible. For a small discriminator at
initialization, the measured $\max|D(3u) - D(u)|$ is about 0.5% of the response
to an independent input.

After training, amplitude can enter only through the bias and the PReLU kink of
the first layer. Setting `use_bias=True` in the normalized layers does not help,
because the mean subtraction cancels the biases. In `float32`, biases much
larger than the activations also degrade the fast variance estimate
$E[x^2] - E[x]^2$.

Instance normalization also fails when a feature map has a single spatial
element: its normalized value is exactly 0, so the discriminator is 0 for every
input. This happens, for example, with the default `n_layers=3` (four stride-2
convolutions) on a $16\times16$ input. The networks raise a `ValueError` in this
case. Use fewer layers or a larger input.

## Evaluation Metrics

`experiment.evaluate` compares the translated low-fidelity samples with the
held-out high-fidelity samples, in physical units:

*   `pdf_l1_error`: the $L^1$ distance between the normalized histograms.
*   `wasserstein1`: the one-dimensional Wasserstein-1 distance. It is exact when
    the smaller sample count divides the larger one, which includes equal
    counts. Otherwise, it uses a midpoint-rule approximation.
*   `spectral_log_ratio`: the energy-weighted absolute $\log_{10}$ ratio of the
    energy spectra.

The metrics with the suffix `_reference` measure the same quantities for the
untranslated samples. `experiment.evaluate` also reports the relative $L^2$
cycle-consistency error of $F(G(a))$.

## Known Limitations

*   The networks support one or two spatial dimensions. The `LONLAT` padding of
    the convolution layers supports only two.
*   The trainer does not support networks with mutable Flax collections, such as
    batch statistics.
*   The replay pool stores a fixed number of samples of a fixed shape.
*   The normalization statistics are computed per location on the training
    split.
*   `load_ks_snapshots` reads a local copy of the HDF5 file.

## Code Map

| File | Contents |
| :--- | :--- |
| `models.py` | `CycleGANModelConfig`, `CycleGAN` (the four networks and the loss terms), and `CycleGANModel` (the `BaseModel` interface). |
| `loss_functions.py` | `GanMode`, `GanLoss`, `l1_loss`, and `gradient_penalty`. |
| `trainers.py` | `CycleGANTrainState`, `CycleGANTrainer`, `DistributedCycleGANTrainer`, and the replay pool. |
| `dataloaders.py` | The in-memory data source, `UnpairedDataLoader`, and the KS loading helpers. |
| `evaluation_metrics.py` | `pdf_l1_error`, `wasserstein1_1d`, `energy_spectrum_1d`, `spectral_log_ratio`, and `cycle_consistency_error`. |
| `experiment.py` | Builders from a configuration, `train_experiment`, and `evaluate_experiment`. |
| `configs/config_ks_1d.py` | Configuration of the KS experiment. |
| `main_train.py`, `evaluation_main.py` | Command-line entry points. |
| `colab/demo_cycle_gan.ipynb` | The KS demo notebook. |
| [`lib/networks/cycle_gan.py`](https://github.com/google-research/swirl-dynamics/blob/main/swirl_dynamics/lib/networks/cycle_gan.py) | The generator, the discriminator, and the filtered interpolation. |

## References

1.  Jun-Yan Zhu, Taesung Park, Phillip Isola, and Alexei A. Efros. *Unpaired
    Image-to-Image Translation using Cycle-Consistent Adversarial Networks*.
    ICCV 2017 ([arXiv:1703.10593](https://arxiv.org/abs/1703.10593)).
2.  Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, and Alexei A. Efros.
    *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR
    2017 ([arXiv:1611.07004](https://arxiv.org/abs/1611.07004)).
3.  Xudong Mao et al. *Least Squares Generative Adversarial Networks*. ICCV 2017
    ([arXiv:1611.04076](https://arxiv.org/abs/1611.04076)).
4.  Martin Arjovsky, Soumith Chintala, and Léon Bottou. *Wasserstein GAN*. ICML
    2017 ([arXiv:1701.07875](https://arxiv.org/abs/1701.07875)); Ishaan
    Gulrajani et al. *Improved Training of Wasserstein GANs*. NeurIPS 2017
    ([arXiv:1704.00028](https://arxiv.org/abs/1704.00028)).
5.  Ashish Shrivastava et al. *Learning from Simulated and Unsupervised Images
    through Adversarial Training*. CVPR 2017
    ([arXiv:1612.07828](https://arxiv.org/abs/1612.07828)).
6.  Zhong Yi Wan et al. *Debias Coarsely, Sample Conditionally: Statistical
    Downscaling through Optimal Transport and Probabilistic Diffusion Models*.
    NeurIPS 2023 ([arXiv:2305.15618](https://arxiv.org/abs/2305.15618)).
7.  [`junyanz/pytorch-CycleGAN-and-pix2pix`](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix),
    the PyTorch reference implementation.
