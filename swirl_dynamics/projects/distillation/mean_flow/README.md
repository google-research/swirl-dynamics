# Mean Flows

JAX/Flax implementation of **Mean Flows** [1], a method for training a network
that generates a sample in one network evaluation (1 NFE) or a few. The network
can be trained from scratch or distilled from a frozen flow-matching teacher.

The models, samplers, backbones, and trainers live in
[`lib/flow_map`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/flow_map),
and new code should import them from there. The Python modules in this folder
re-export them so that older imports keep working. Related packages:

| Package | Contents |
| :--- | :--- |
| [`improved_mean_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/improved_mean_flow) | A lower-variance objective [2] with guidance that can be changed at sampling time. |
| [`flow_map_matching`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/flow_map_matching) | Lagrangian flow-map distillation and self-distillation [3, 4]. |

## Quick Start

This example trains a small class-conditional model on 1-D sine waves and then
samples from it in one step:

```python
import jax
import jax.numpy as jnp
import optax
from swirl_dynamics.lib import flow_map
from swirl_dynamics.lib import flow_matching


def batches(rng, batch_size=32):
  """Yields toy batches: class k is a sine wave with frequency k + 1."""
  grid = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False)
  while True:
    rng, label_rng, noise_rng = jax.random.split(rng, 3)
    label = jax.random.randint(label_rng, (batch_size,), 0, 3)
    x_0 = jnp.sin((label[:, None] + 1) * grid)[..., None]
    x_1 = jax.random.normal(noise_rng, x_0.shape)
    yield {"x_0": x_0, "x_1": x_1, "emb:label": label}


net = flow_map.RescaledMeanFlowUNet(
    out_channels=1,
    num_channels=(16, 32),
    downsample_ratio=(2, 2),
    num_blocks=1,
    min_freq=1.0,
    max_freq=16.0,
    use_attention=False,
    cond_embed_fn=flow_map.MergeCategoricalEmbCond,
    cond_embed_kwargs={
        "cond_key": "emb:label",
        "num_classes": 3,
        "features_embedding": 16,
    },
)
model = flow_map.ConditionalMeanFlowModel(
    input_shape=(32, 1),
    cond_shape={"emb:label": ()},
    mean_flow_model=net,
    interpolant=flow_matching.RectifiedFlow(),
)
trainer = flow_map.MeanFlowTrainer(
    ema_decay=0.99,
    model=model,
    rng=jax.random.PRNGKey(0),
    optimizer=optax.adam(1e-3),
)
trainer.train(batches(jax.random.PRNGKey(1)), num_steps=100)

infer_fn = flow_map.MeanFlowTrainer.inference_fn_from_state_dict(
    trainer.train_state, net, use_ema=True
)
x_1 = jax.random.normal(jax.random.PRNGKey(2), (8, 32, 1))
cond = {"emb:label": jnp.zeros((8,), dtype=jnp.int32)}
x_0_hat = flow_map.sample_backward_mean_flow(
    infer_fn, x_1, num_steps=1, cond=cond
)
```

One hundred steps are enough to check the setup but not to produce good samples.
The exponential moving average (EMA) of the weights starts at zero, so pass
`use_ema=False` to evaluate a model that has not been trained.

Two notebooks go further:

* [`colab/demo_mean_flow.ipynb`](colab/demo_mean_flow.ipynb) runs on a CPU. It
  trains a class-conditional generator of 1-D bimodal waveforms and compares
  sampling with 1, 2, and 4 steps.
* [`colabs/mean_flow_demo_mnist.ipynb`](colabs/mean_flow_demo_mnist.ipynb) is a
  longer tutorial on conditional MNIST generation.

## Notation

| Symbol | Meaning | In the code |
| :--- | :--- | :--- |
| $x_0$ | Data sample | `batch["x_0"]` |
| $x_1$ | Prior (noise) sample | `batch["x_1"]` |
| $t$, $s$ | Upper and lower times, $0 \le s \le t \le 1$ | `time_t`, `time_s` |
| $x_t$ | Interpolant $(1 - t) x_0 + t x_1$ | `flow_matching.RectifiedFlow` |
| $v(x_t, t)$ | Instantaneous velocity $\mathbb{E}[x_1 - x_0 \mid x_t]$ | |
| $v_t$ | Training signal for $v(x_t, t)$ | $x_1 - x_0$, or the teacher `flow_model` if set |
| $u_\theta(x_t, t, s)$ | Predicted average velocity between $s$ and $t$ | `mean_flow_model` |
| $\mathrm{sg}(\cdot)$ | Stop-gradient: returns its argument unchanged, with zero derivative | `jax.lax.stop_gradient` |

The lower time $s$ is called $r$ in [1].

**Direction of transport.** This package generates backward in time, from noise
at $t = 1$ to data at $t = 0$. The `flow_map_matching` package runs forward:

| Package | Direction | One-step formula | Multi-step sampler |
| :--- | :--- | :--- | :--- |
| `mean_flow` | $x_1 \to x_0$ | $x_0 = x_1 - u_\theta(x_1, 1, 0)$ | `flow_map.sample_backward_mean_flow` |
| `flow_map_matching` | $x_0 \to x_1$ | $x_1 = X_{0, 1}(x_0)$ or $x_0 + u_\theta(x_0, 1, 0)$ | `flow_map.sample_forward_flow_map` |

## Method

### 1. Average velocity

Flow matching learns the instantaneous velocity $v(x_t, t)$, so sampling has to
integrate the ODE $\frac{d x_\tau}{d\tau} = v(x_\tau, \tau)$ in many small
steps. MeanFlow learns the average velocity over the interval $[s, t]$ instead:

$$
u(x_t, t, s) = \frac{1}{t - s} \int_s^t v(x_\tau, \tau)\thinspace d\tau.
$$

One evaluation of $u$ then crosses the whole interval, because
$x_s = x_t - (t - s)\thinspace u(x_t, t, s)$. Multiplying the definition by
$t - s$ and differentiating with respect to $t$ along the trajectory gives the
**MeanFlow identity**:

$$
u(x_t, t, s) = v(x_t, t) - (t - s)\frac{d}{dt} u(x_t, t, s), \qquad
\frac{d}{dt} u(x_t, t, s) = \partial_x u(x_t, t, s)\thinspace v(x_t, t) +
\partial_t u(x_t, t, s).
$$

### 2. Training objective

`MeanFlowModel` and `ConditionalMeanFlowModel` turn the identity into a
regression problem. A single `jax.jvp` call along the tangent $(v_t, 1, 0)$
evaluates $\frac{d}{dt} u_\theta$, which gives the target

$$
u_{\mathrm{tgt}} = \mathrm{sg}\Big(v_t - (t - s)\frac{d}{dt} u_\theta(x_t, t, s)\Big).
$$

The loss weights the squared error of each sample adaptively. With $m_b$ the
mean squared error of sample $b$ over its non-batch axes,

$$
\mathcal{L}_{\mathrm{MF}}(\theta) = \mathbb{E}_b\left[
  \frac{m_b}{\mathrm{sg}\big((m_b + \epsilon)^p\big)}
\right], \qquad
m_b = \mathrm{mean}\big((u_\theta - u_{\mathrm{tgt}})_b^2\big).
$$

`flow_map.adaptive_weighted_loss` implements it, with $p$ set by `norm_power`
(default `1.0`) and the stabilizer $\epsilon$ by `norm_regularization` (default
`1e-2`).

### 3. Time sampling

`flow_map.time_sampler_mean_flow` draws pairs $(t, s)$ with $t \ge s$. A
fraction `diagonal_sampling_rate` of them (default `0.25`) has $s = t$, which
trains the boundary condition $u_\theta(x_t, t, t) = v(x_t, t)$. Times are
uniform by default. To use logit-normal times, pass
`flow_map.logit_normal_dist` as the `time_sampling` argument of the sampler.

### 4. Symmetric variant

`ConditionalSymmetricMeanFlowModel` adds a second target. Differentiating with
respect to the lower time $s$ gives the complementary identity

$$
u(x_t, t, s) = v(x_s, s) + (t - s)\thinspace \partial_s u(x_t, t, s).
$$

The model computes both derivatives from one `jax.linearize` pass, averages the
two squared errors of each sample, and applies the same adaptive weight.

The second target evaluates the velocity at the interpolant state $x_s$. This is
exact only if interpolant paths do not cross. When they do, the exact identity
needs the state on the ODE trajectory, $x_t - (t - s)\thinspace u(x_t, t, s)$.

### 5. Sampling

`flow_map.sample_backward_mean_flow` starts from noise $x_1$ and steps through
the times $1 = \tau_0 > \tau_1 > \dots > \tau_K = 0$:

$$
x^{(k + 1)} = x^{(k)} - (\tau_k - \tau_{k + 1})\thinspace
u_\theta\big(x^{(k)}, \tau_k, \tau_{k + 1} \mid c\big), \qquad
x^{(0)} = x_1,
$$

where $c$ is the optional conditioning. With $K = 1$, this reduces to
$x_0 = x_1 - u_\theta(x_1, 1, 0 \mid c)$.

## Code Map

| File | Contents |
| :--- | :--- |
| `models.py` | Re-exports the MeanFlow models, `RescaledMeanFlowUNet`, and the time samplers. |
| `trainers.py` | Re-exports `MeanFlowTrainer`, `DistributedMeanFlowTrainer`, and `MeanFlowTrainState`. |
| `plot_figures.py` | `PlotSamples`, a TensorBoard callback for 2-D samples. |
| `configs/config_1d.py` | Configuration of the 1-D class-conditional demo. |
| `colab/demo_mean_flow.ipynb` | The 1-D demo notebook. |
| `colabs/mean_flow_demo_mnist.ipynb` | The MNIST tutorial notebook. |

## References

1. Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, and Kaiming He.
   *Mean Flows for One-step Generative Modeling*. NeurIPS 2025
   ([arXiv:2505.13447](https://arxiv.org/abs/2505.13447)).
2. Zhengyang Geng, Yiyang Lu, Zongze Wu, Eli Shechtman, J. Zico Kolter, and
   Kaiming He. *Improved Mean Flows: On the Challenges of Fastforward
   Generative Models*. CVPR 2026
   ([arXiv:2512.02012](https://arxiv.org/abs/2512.02012)).
3. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *Flow Map
   Matching with Stochastic Interpolants: A Mathematical Framework for
   Consistency Models*. 2024
   ([arXiv:2406.07507](https://arxiv.org/abs/2406.07507)).
4. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *How to
   Build a Consistency Model: Learning Flow Maps via Self-Distillation*. 2025
   ([arXiv:2505.18825](https://arxiv.org/abs/2505.18825)).
