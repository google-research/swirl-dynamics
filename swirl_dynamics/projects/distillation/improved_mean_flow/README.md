# Improved Mean Flows (iMF)

JAX/Flax implementation of **Improved Mean Flows (iMF)** [1], a method for
training a network that generates a sample in one network evaluation (1 NFE) or
a few. The network can be trained from scratch or distilled from a frozen
flow-matching teacher.

Use this package for one-step generation with classifier-free guidance (CFG)
whose strength you can change at sampling time without retraining. Related
packages:

| Package | Contents |
| :--- | :--- |
| [`mean_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/mean_flow) | The original MeanFlow objective [2], which iMF builds on. |
| [`flow_map_matching`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/flow_map_matching) | Lagrangian flow-map distillation and self-distillation [3, 4]. |
| [`lib/flow_map`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/flow_map) | The samplers, losses, and integrators that all three packages share. |

## Quick Start

This example trains a small class-conditional model on 1-D sine waves and then
samples from it in one step:

```python
import jax
import jax.numpy as jnp
import optax
from swirl_dynamics.lib import flow_map
from swirl_dynamics.projects.distillation.improved_mean_flow import backbones
from swirl_dynamics.projects.distillation.improved_mean_flow import models
from swirl_dynamics.projects.distillation.improved_mean_flow import trainers


def batches(rng, batch_size=32):
  """Yields toy batches: class k is a sine wave with frequency k + 1."""
  grid = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False)
  while True:
    rng, label_rng, noise_rng = jax.random.split(rng, 3)
    label = jax.random.randint(label_rng, (batch_size,), 0, 3)
    x_0 = jnp.sin((label[:, None] + 1) * grid)[..., None]
    x_1 = jax.random.normal(noise_rng, x_0.shape)
    yield {"x_0": x_0, "x_1": x_1, "label": label}


net = backbones.InContextMeanFlowTransformer(
    out_channels=1,
    hidden_size=32,
    depth=3,
    num_heads=4,
    patch_size=4,
    aux_head_depth=1,
    num_classes=3,
    use_cfg_conditioning=True,
    use_interval_conditioning=True,
)
model = models.ConditionalImprovedMeanFlowModel(
    input_shape=(32, 1),
    mean_flow_model=net,
    cond_shape={"label": ()},
    num_classes=3,
    cfg_mode="interval",
    use_aux_v_head=True,
)
trainer = trainers.ImprovedMeanFlowTrainer(
    ema_decay=0.99,
    model=model,
    rng=jax.random.PRNGKey(0),
    optimizer=optax.adam(1e-3),
)
trainer.train(batches(jax.random.PRNGKey(1)), num_steps=100)

infer_fn = trainers.ImprovedMeanFlowTrainer.inference_fn_from_state_dict(
    trainer.train_state,
    net,
    use_ema=True,
    cfg_mode="interval",
    use_aux_v_head=True,
)
x_1 = jax.random.normal(jax.random.PRNGKey(2), (8, 32, 1))
cond = {"label": jnp.zeros((8,), dtype=jnp.int32)}
x_0_hat = flow_map.sample_backward_mean_flow(
    lambda x, t, s, c: infer_fn(
        x, t, s, c, cfg_scale=2.0, cfg_interval=(0.2, 0.8)
    ),
    x_1,
    num_steps=1,
    cond=cond,
)
```

One hundred steps are enough to check the setup but not to produce good samples.
The exponential moving average (EMA) of the weights starts at zero, so pass
`use_ema=False` to evaluate a model that has not been trained.

For a longer walkthrough that runs on a CPU, open
[`colab/demo_improved_mean_flow.ipynb`](colab/demo_improved_mean_flow.ipynb). It
compares the variance of the derivative terms in MeanFlow and iMF, trains a
model with an auxiliary head, and samples in one step over a range of guidance
scales and intervals.

## Notation

| Symbol | Meaning | In the code | In [1] |
| :--- | :--- | :--- | :--- |
| $x_0$ | Data sample | `batch["x_0"]`, shape `(B, *spatial, C)` | $x$ |
| $x_1$ | Prior (noise) sample | `batch["x_1"]`, same shape | $e$ |
| $t$, $s$ | Upper and lower times, $0 \le s \le t \le 1$ | `time_t`, `time_s` | $t$, $r$ |
| $x_t$ | Interpolant $(1 - t) x_0 + t x_1$ | `flow_matching.RectifiedFlow` | $z_t$ |
| $u_\theta(x_t, t, s)$ | Predicted average velocity between $s$ and $t$ | `head="u"` | $u_\theta(z_t, r, t)$ |
| $v_\theta(x_t, t)$ | Predicted instantaneous velocity | `head="v"`, or $u_\theta(x_t, t, t)$ | $v_\theta(z_t, t)$ |
| $V_\theta(x_t, t, s)$ | Compound velocity, defined in [step 3](#3-compound-velocity-and-the-v-loss) | `flow_map.compute_compound_velocity` | $V_\theta$ |
| $c$, $\varnothing$ | Class label and null class | `label`; index `num_classes` is the null class | $c$, $\varnothing$ |
| $\omega$, $[t_{\min}, t_{\max}]$ | Guidance scale and the times at which it applies | `cfg_scale`, `cfg_interval` | $\omega$, $[t_{\min}, t_{\max}]$ |
| $\mathrm{sg}(\cdot)$ | Stop-gradient: returns its argument unchanged, with zero derivative | `jax.lax.stop_gradient` | $\mathrm{sg}$ |

Two conventions differ from other code and from the paper:

* **Generation runs backward in time**, from noise at $t = 1$ to data at
  $t = 0$. In `flow_map_matching`, sampling runs forward from $x_0$ to $x_1$.
* **Networks take the upper time first**, as `(x, t, s, cond)`. The paper puts
  the lower time first. The Flax argument that holds $x_t$ is named `x_s`.

## Method

### 1. Average velocity

Flow matching learns the instantaneous velocity $v(x_t, t)$, so sampling has to
integrate the ODE $\frac{d x_\tau}{d\tau} = v(x_\tau, \tau)$ in many small
steps. MeanFlow [2] learns the average velocity over the interval $[s, t]$
instead:

$$
u(x_t, t, s) = \frac{1}{t - s} \int_s^t v(x_\tau, \tau)\thinspace d\tau.
$$

One evaluation of $u$ then crosses the whole interval, because
$x_s = x_t - (t - s)\thinspace u(x_t, t, s)$. Multiplying the definition by
$t - s$ and differentiating with respect to $t$ along the trajectory gives the
MeanFlow identity:

$$
v(x_t, t) = u(x_t, t, s) + (t - s)\frac{d}{dt} u(x_t, t, s), \qquad
\frac{d}{dt} u(x_t, t, s) = \partial_x u(x_t, t, s)\thinspace v(x_t, t) +
\partial_t u(x_t, t, s).
$$

### 2. Regression target

The training signal is a base velocity $v_{\mathrm{base}}$. It equals
$x_1 - x_0$ when training from scratch with the default interpolant, or the
output $v_\phi(x_t, t, c)$ of a frozen teacher when `flow_model` is set. Without
guidance, the regression target is $v_{\mathrm{tgt}} = v_{\mathrm{base}}$.
[Step 5](#5-classifier-free-guidance) adds guidance to it.

### 3. Compound velocity and the v-loss

The original MeanFlow regresses $u_\theta$ onto
$v_{\mathrm{base}} - (t - s)\thinspace\mathrm{sg}(\frac{d}{dt} u_\theta)$, with
the derivative taken along $v_{\mathrm{base}}$. This has two drawbacks. The
target depends on the network being trained, and when training from scratch
$v_{\mathrm{base}}$ is a noisy single-sample estimate, whose variance enters the
derivative.

iMF moves the derivative to the prediction side and takes it along the
network's own velocity estimate $v_\theta(x_t, t)$. The prediction becomes the
**compound velocity**

$$
V_\theta(x_t, t, s) = u_\theta(x_t, t, s) +
(t - s)\thinspace\mathrm{sg}\Big(
  \partial_x u_\theta(x_t, t, s)\thinspace\mathrm{sg}\big(v_\theta(x_t, t)\big) +
  \partial_t u_\theta(x_t, t, s)
\Big).
$$

A single `jax.jvp` call along the tangent
$(\mathrm{sg}(v_\theta(x_t, t)), 1, 0)$ evaluates the derivative. Because
$v_\theta(x_t, t)$ depends only on $(x_t, t)$, the tangent adds no sampling
variance once $(x_t, t)$ is given.

The **v-loss** regresses $V_\theta$ onto $v_{\mathrm{tgt}}$ with an adaptive
weight for each sample. For a residual $\delta$ whose mean square over the
non-batch axes of sample $b$ is $m_b$, the weighted loss is

$$
\mathcal{L}_{\mathrm{adapt}}(\delta) = \mathbb{E}_b\left[
  \frac{m_b}{\mathrm{sg}\big((m_b + \epsilon)^p\big)}
\right], \qquad
m_b = \mathrm{mean}(\delta_b^2).
$$

`flow_map.adaptive_weighted_loss` implements it, with $p$ set by `norm_power`
and the stabilizer $\epsilon$ by `norm_regularization`.

### 4. Source of the velocity estimate

`use_aux_v_head` selects one of two ways to compute $v_\theta(x_t, t)$:

* **Boundary (`False`, the default)** sets
  $v_\theta(x_t, t) = u_\theta(x_t, t, t)$, since the average velocity over an
  empty interval is the instantaneous velocity. This adds no parameters and
  works with any two-time backbone, such as `flow_map.RescaledMeanFlowUNet`. The
  samples with $s = t$, for which $V_\theta = u_\theta$, supervise it.
* **Auxiliary head (`True`)** predicts $v_\theta$ with a separate output branch,
  `head="v"`. The backbone must provide that branch. Both heads are trained
  together:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{adapt}}\big(V_\theta - v_{\mathrm{tgt}}\big) +
\lambda_v\thinspace\mathcal{L}_{\mathrm{adapt}}\big(v_\theta - v_{\mathrm{tgt}}\big),
$$

where $\lambda_v$ is `aux_v_loss_weight`. Sampling evaluates only `head="u"`, so
the auxiliary head adds no cost at inference.

### 5. Classifier-free guidance

`ConditionalImprovedMeanFlowModel` passes the guidance settings to the network
as inputs. `cfg_mode` selects which settings vary during training, and therefore
which ones you can change at sampling time:

| `cfg_mode` | Scale $\omega$ in training | Interval in training | Extra network inputs $\Omega$ |
| :--- | :--- | :--- | :--- |
| `"none"` | No guidance | No guidance | None |
| `"fixed"` | Constant `cfg_scale` | Constant `cfg_interval` | $\omega$ |
| `"scale"` | Sampled | Constant `cfg_interval` | $\omega$ |
| `"interval"` | Sampled | Sampled | $\omega$, $t_{\min}$, $t_{\max}$ |

In every mode except `"none"`, the model builds the target for each training
sample as follows:

1. **Choose the guidance settings.** A sampled scale follows
   $p(\omega) \propto \omega^{-\beta}$ on `[cfg_scale_min, cfg_scale_max]`,
   where $\beta$ is `cfg_scale_beta` and `cfg_scale_min` is at least 1. The
   endpoints of a sampled interval are uniform on `cfg_t_min_range` and
   `cfg_t_max_range`.
2. **Drop some labels.** With probability `class_dropout_rate`, replace $c$ by
   the null class $\varnothing$. Call the result $\tilde{c}$.
3. **Compute the effective scale.** Set $\omega_{\mathrm{eff}} = \omega$ if the
   label was kept and $t_{\min} \le t \le t_{\max}$. Otherwise, set
   $\omega_{\mathrm{eff}} = 1$.
4. **Form the guided target** (Eq. 17 in Appendix A of [1]) with
   `flow_map.compute_guided_velocity_target`:

$$
v_{\mathrm{tgt}} = \mathrm{sg}\left(
  v_{\mathrm{base}} +
  \left(1 - \frac{1}{\omega_{\mathrm{eff}}}\right)
    \big(v_\theta(x_t, t \mid \tilde{c}, \Omega) -
         v_\theta(x_t, t \mid \varnothing, \Omega)\big)
\right).
$$

The target contains the network's own predictions, so training seeks a fixed
point. Let $v^{\ast}$ be the unguided velocity. At the fixed point, the
null-class prediction equals $v^{\ast}(x_t, t \mid \varnothing)$, and the
prediction for a label is the usual CFG combination

$$
v_\theta(x_t, t \mid c, \Omega) =
\omega_{\mathrm{eff}}\thinspace v^{\ast}(x_t, t \mid c) +
(1 - \omega_{\mathrm{eff}})\thinspace v^{\ast}(x_t, t \mid \varnothing).
$$

Because $\omega_{\mathrm{eff}} \ge 1$, the factor $1 - 1/\omega_{\mathrm{eff}}$
lies in $[0, 1)$ and the fixed-point iteration is a contraction. In the
`"scale"` and `"interval"` modes, the default training range includes
$\omega = 1$, so sampling with that value gives unguided samples from the same
checkpoint.

### 6. Sampling

`flow_map.sample_backward_mean_flow` starts from noise $x_1$ and applies $K$
steps over the times $1 = \tau_0 > \tau_1 > \dots > \tau_K = 0$. With $K = 1$,
this is a single evaluation:

$$
x_0 = x_1 - u_\theta(x_1, 1, 0 \mid c, \Omega).
$$

### 7. Backbones

* `InContextMeanFlowTransformer` replaces adaLN-zero modulation with
  conditioning tokens prepended to the sequence. They encode $t$, $t - s$, $c$,
  $\omega$, $t_{\min}$, and $t_{\max}$. By default, it uses 8 tokens for an
  unconditional model and 28 when every input is enabled. The blocks use
  RMSNorm before each layer and on queries and keys, SwiGLU feed-forward
  layers, rotary embeddings on the spatial tokens (1-D or 2-D), and residual
  scales initialized to zero. Attention runs in `float32` to keep the `jax.jvp`
  derivative accurate.
* `DualHeadMeanFlowUNet` is a convolutional alternative for 1-D and 2-D fields.
  Pass `flow_map.MergeGuidanceEmbCond` as its `cond_embed_fn` to add class and
  guidance inputs.

## Configuration

### Training options

| Option | Default | Effect |
| :--- | :--- | :--- |
| `diagonal_sampling_rate` | `0.5` | Fraction of training samples with $s = t$. |
| `norm_power`, `norm_regularization` | `1.0`, `1e-2` | $p$ and $\epsilon$ in the adaptive loss. |
| `use_aux_v_head` | `False` | Predict $v_\theta$ with a separate head. |
| `aux_v_loss_weight` | `1.0` | Weight $\lambda_v$ of the auxiliary loss. |
| `cfg_mode` | `"none"` | Guidance settings that vary in training. |
| `class_dropout_rate` | `0.1` | Probability of dropping a label. |
| `cfg_scale`, `cfg_interval` | `1.0`, `(0.0, 1.0)` | Constant guidance settings. |
| `cfg_scale_min`, `cfg_scale_max` | `1.0`, `8.0` | Range of the sampled scale. |
| `cfg_scale_beta` | `1.0` | Exponent $\beta$ of the sampled scale. |
| `cfg_t_min_range`, `cfg_t_max_range` | `(0.0, 0.5)`, `(0.5, 1.0)` | Ranges of the sampled interval endpoints. |

The class and guidance options belong to `ConditionalImprovedMeanFlowModel`. The
others also apply to the unconditional `ImprovedMeanFlowModel`.

### Transformer presets

`backbones.imf_transformer_config` returns the architecture of the models in
Tables 2 and 4 of [1]:

| Preset | `hidden_size` | `depth` | `num_heads` | `aux_head_depth` | `cfg_scale_beta` in [1] |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `"B"` | 768 | 12 | 12 | 8 | 1.0 |
| `"M"` | 768 | 24 | 12 | 8 | 2.0 |
| `"L"` | 1024 | 32 | 16 | 8 | 2.0 |
| `"XL"` | 1024 | 48 | 16 | 8 | 2.0 |

The presets do not set `cfg_scale_beta`, because it belongs to the model rather
than the network. For `"M"`, `"L"`, and `"XL"`, set it yourself:

```python
net = backbones.InContextMeanFlowTransformer(
    out_channels=4,
    **backbones.imf_transformer_config(
        "XL",
        num_classes=1000,
        use_cfg_conditioning=True,
        use_interval_conditioning=True,
    ),
)
model = models.ConditionalImprovedMeanFlowModel(
    input_shape=(32, 32, 4),
    mean_flow_model=net,
    cond_shape={"label": ()},
    num_classes=1000,
    cfg_mode="interval",
    cfg_scale_beta=2.0,
    use_aux_v_head=True,
)
```

## Code Map

| File | Contents |
| :--- | :--- |
| `models.py` | `ImprovedMeanFlowModel` and `ConditionalImprovedMeanFlowModel`. |
| `backbones.py` | `InContextMeanFlowTransformer`, `imf_transformer_config`, and `DualHeadMeanFlowUNet`. |
| `trainers.py` | `ImprovedMeanFlowTrainer`, `DistributedImprovedMeanFlowTrainer`, and `TrainState`. |
| `plot_figures.py` | `PlotSamples`, a TensorBoard callback for 1-D and 2-D samples. |
| `configs/config_1d.py` | Configuration of the 1-D class-conditional demo. |
| `colab/demo_improved_mean_flow.ipynb` | The demo notebook. |

## References

1. Zhengyang Geng, Yiyang Lu, Zongze Wu, Eli Shechtman, J. Zico Kolter, and
   Kaiming He. *Improved Mean Flows: On the Challenges of Fastforward
   Generative Models*. CVPR 2026
   ([arXiv:2512.02012](https://arxiv.org/abs/2512.02012)).
2. Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, and Kaiming He.
   *Mean Flows for One-step Generative Modeling*. NeurIPS 2025
   ([arXiv:2505.13447](https://arxiv.org/abs/2505.13447)).
3. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *Flow Map
   Matching with Stochastic Interpolants: A Mathematical Framework for
   Consistency Models*. 2024
   ([arXiv:2406.07507](https://arxiv.org/abs/2406.07507)).
4. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *How to
   Build a Consistency Model: Learning Flow Maps via Self-Distillation*. 2025
   ([arXiv:2505.18825](https://arxiv.org/abs/2505.18825)).
