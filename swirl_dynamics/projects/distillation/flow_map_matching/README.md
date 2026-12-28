# Flow Map Matching and Lagrangian Self-Distillation

JAX/Flax implementation of two methods for transporting samples in one or a few
network evaluations (NFE):

* **Flow Map Matching (FMM)** [1] distills a pre-trained flow-matching teacher.
* **Lagrangian Self-Distillation (LSD)** [2] trains from scratch, without a
  teacher.

The models, samplers, backbones, and trainers live in
[`lib/flow_map`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/flow_map),
and new code should import them from there. The Python modules in this folder
re-export them so that older imports keep working. Related packages:

| Package | Contents |
| :--- | :--- |
| [`mean_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/mean_flow) | One-step generation by learning the average velocity [3]. |
| [`improved_mean_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/distillation/improved_mean_flow) | A lower-variance MeanFlow objective with adjustable guidance. |

## Quick Start

This example trains a small LSD model that maps noise to 1-D sine waves, and
then samples from it in one step:

```python
import jax
import jax.numpy as jnp
import optax
from swirl_dynamics.lib import flow_map
from swirl_dynamics.lib import flow_matching


def batches(rng, batch_size=32):
  """Yields toy batches: `x_0` is noise and `x_1` is a shifted sine wave."""
  grid = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False)
  while True:
    rng, phase_rng, noise_rng = jax.random.split(rng, 3)
    phase = jax.random.uniform(phase_rng, (batch_size, 1), maxval=2.0 * jnp.pi)
    x_1 = jnp.sin(grid + phase)[..., None]
    x_0 = jax.random.normal(noise_rng, x_1.shape)
    yield {"x_0": x_0, "x_1": x_1}


net = flow_map.RescaledMeanFlowUNet(
    out_channels=1,
    num_channels=(16, 32),
    downsample_ratio=(2, 2),
    num_blocks=1,
    min_freq=1.0,
    max_freq=16.0,
    use_attention=False,
)
model = flow_map.LagrangianSelfDistilledFlowMapModel(
    input_shape=(32, 1),
    mean_flow_model=net,
    interpolant=flow_matching.RectifiedFlow(),
    weight_v=0.5,
)
trainer = flow_map.LagrangianSelfDistilledFlowMapTrainer(
    ema_decay=0.99,
    model=model,
    rng=jax.random.PRNGKey(0),
    optimizer=optax.adam(1e-3),
)
trainer.train(batches(jax.random.PRNGKey(1)), num_steps=100)

flow_map_fn = (
    flow_map.LagrangianSelfDistilledFlowMapTrainer.inference_fn_from_state_dict(
        trainer.train_state, net, use_ema=True
    )
)
x_0 = jax.random.normal(jax.random.PRNGKey(2), (8, 32, 1))
x_1_hat = flow_map.sample_forward_flow_map(flow_map_fn, x_0, num_steps=1)
```

One hundred steps are enough to check the setup but not to produce good samples.
The exponential moving average (EMA) of the weights starts at zero, so pass
`use_ema=False` to evaluate a model that has not been trained.

Two notebooks go further:

* [`colab/demo_flow_map_matching.ipynb`](colab/demo_flow_map_matching.ipynb)
  runs on a CPU. It trains a teacher on 1-D periodic fields, distills it with
  `LagrangianFlowMapModel`, and compares the result with a teacher-free LSD
  model. Both use 1, 2, and 4 NFE, and the baseline is a 32-step Euler solver.
* [`colabs/flow_map_distillation_demo.ipynb`](colabs/flow_map_distillation_demo.ipynb)
  is a longer tutorial that distills a conditional MNIST model.

## Notation

| Symbol | Meaning | In the code |
| :--- | :--- | :--- |
| $x_0$, $x_1$ | Source and target samples | `batch["x_0"]`, `batch["x_1"]` |
| $s$, $t$ | Start and end times, $0 \le s \le t \le 1$ | `time_s`, `time_t` |
| $x_t$ | Interpolant $\alpha(t) x_0 + \beta(t) x_1 + \gamma(t) z$, with Gaussian noise $z$ | `interpolant` |
| $v(x, t)$ | Velocity of the probability-flow ODE $\frac{d x_t}{dt} = v(x_t, t)$ | |
| $X_{s, t}(x)$ | Flow map: the ODE solution at time $t$ when it starts from $x$ at time $s$ | `flow_map_model` |
| $u_\theta(x_s, t, s)$ | Predicted average velocity between $s$ and $t$ | `mean_flow_model` |

**Direction of transport.** Sampling runs forward in time, from $x_0$ at $t = 0$
to $x_1$ at $t = 1$. The `mean_flow` and `improved_mean_flow` packages run
backward and store the data in `x_0`.

**Argument order.** Networks and flow maps take the end time first, as
`(x, t, s)`.

## Method

### 1. Flow maps

A flow map jumps along an ODE trajectory from any time $s$ to any later time
$t$. It satisfies

$$
X_{s, t}(x_s) = x_t, \qquad X_{s, s}(x) = x, \qquad
\partial_t X_{s, t}(x_s) = v\big(X_{s, t}(x_s), t\big).
$$

The third equation is the Lagrangian equation. Both training objectives below
penalize its residual, and both networks satisfy $X_{s, s}(x) = x$ exactly by
construction.

### 2. Distillation from a teacher

`LagrangianFlowMapModel` and `ConditionalLagrangianFlowMapModel` learn the flow
map of a frozen teacher velocity $v_\phi(x, t)$, given by `flow_model` and
`params_flow`. The backbone `flow_map.RescaledFlowMapUNet` parameterizes the map
as

$$
X_{s, t}^\theta(x_s) = \big(1 - (t - s)\big)\thinspace x_s +
(t - s)\thinspace g_\theta(x_s, t, s),
$$

where $g_\theta$ is a `flow_map.FlowMapUNet`. A `jax.jvp` call along the tangent
$(0, 1, 0)$ evaluates the time derivative, and the loss [1] is

$$
\mathcal{L}_{\mathrm{FMM}}(\theta) = \mathbb{E}_{s \le t, x_s}\Big[
  \big\lvert \partial_t X_{s, t}^\theta(x_s) -
  v_\phi\big(X_{s, t}^\theta(x_s), t\big) \big\rvert
\Big],
$$

where $\lvert \cdot \rvert$ is the absolute error averaged over all entries. Set
`stop_gradient_target=True` to block gradients through the teacher term. The
default is `False`.

### 3. Self-distillation without a teacher

`LagrangianSelfDistilledFlowMapModel` and its conditional subclass replace the
teacher by the network itself. The network predicts the average velocity
$u_\theta$, which defines both the map and the instantaneous velocity [2]:

$$
X_{s, t}^\theta(x_s) = x_s + (t - s)\thinspace u_\theta(x_s, t, s), \qquad
\partial_t X_{s, t}^\theta(x_s)\big|_{s = t} = u_\theta(x_t, t, t).
$$

The loss combines velocity matching at $s = t$ with the Lagrangian residual:

$$
\mathcal{L}_{\mathrm{LSD}}(\theta) =
w_v\thinspace \mathbb{E}\big[\lVert u_\theta(x_t, t, t) - \dot{x}_t \rVert^2\big] +
(1 - w_v)\thinspace \mathbb{E}\big[
  \lVert \partial_t X_{s, t}^\theta(x_s) - u_\theta(X_{s, t}^\theta(x_s), t, t) \rVert^2
\big],
$$

where $`\dot{x}_t`$ is the time derivative of the interpolant and
$\lVert \cdot \rVert^2$ is the squared error averaged over all entries. The
weight $w_v$ is `weight_v`, a number in $[0, 1]$ that defaults to `0.5`.

Three further options are off by default:

* `stop_gradient_target` blocks gradients through the second velocity term.
* `use_adaptive_norm` divides each loss by a power of its own magnitude.
* `per_sample_adaptive_norm` applies that weight to each sample instead of the
  whole batch. It requires `use_adaptive_norm=True`.

### 4. Sampling

Flow maps compose: $X_{s, t} = X_{r, t} \circ X_{s, r}$ for $s \le r \le t$. Any
increasing sequence of times $0 = \tau_0 < \tau_1 < \dots < \tau_K = 1$
therefore gives a sampler with $K$ network evaluations, implemented by
`flow_map.sample_forward_flow_map`:

$$
x^{(k + 1)} = X_{\tau_k, \tau_{k + 1}}^\theta\big(x^{(k)}\big), \qquad
k = 0, \dots, K - 1.
$$

## Code Map

| File | Contents |
| :--- | :--- |
| `models.py` | Re-exports the FMM and LSD models and the rescaled UNets. |
| `backbones.py` | Re-exports `FlowMapUNet`, `FourierEmbedding`, and the time samplers. |
| `trainers.py` | Re-exports `FlowMapTrainState` and the single-device and distributed trainers. |
| `plot_figures.py` | `PlotSamples`, a TensorBoard callback for multi-step samples. |
| `configs/config_1d.py` | Configuration of the 1-D demo. |
| `colab/demo_flow_map_matching.ipynb` | The 1-D demo notebook. |
| `colabs/flow_map_distillation_demo.ipynb` | The MNIST tutorial notebook. |

## References

1. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *Flow Map
   Matching with Stochastic Interpolants: A Mathematical Framework for
   Consistency Models*. 2024
   ([arXiv:2406.07507](https://arxiv.org/abs/2406.07507)).
2. Nicholas M. Boffi, Michael S. Albergo, and Eric Vanden-Eijnden. *How to
   Build a Consistency Model: Learning Flow Maps via Self-Distillation*. 2025
   ([arXiv:2505.18825](https://arxiv.org/abs/2505.18825)).
3. Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, and Kaiming He.
   *Mean Flows for One-step Generative Modeling*. NeurIPS 2025
   ([arXiv:2505.13447](https://arxiv.org/abs/2505.13447)).
