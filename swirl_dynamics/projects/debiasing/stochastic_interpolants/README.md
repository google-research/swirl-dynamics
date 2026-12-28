# Stochastic Interpolants Debiasing

JAX/Flax implementation of **Stochastic Interpolants** [1] for generative
modeling and for debiasing without paired samples.

A stochastic interpolant connects a source distribution $\mu_0$ to a target
distribution $\mu_1$ through a path indexed by time. The same framework covers
deterministic transport by an ODE, which includes flow matching [3] and
rectified flow [2], and stochastic transport by an SDE.

The interpolants, losses, and models live in
[`lib/flow_matching`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/lib/flow_matching),
and new code should import them from there. This package adds the trainers and a
UNet with categorical conditioning. Related packages:

| Package | Contents |
| :--- | :--- |
| [`rectified_flow`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/rectified_flow) | The deterministic linear case, with climate data pipelines. |
| [`optimal_transport`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/optimal_transport) | A non-parametric baseline based on entropic optimal transport. |
| [`cycle_gan`](https://github.com/google-research/swirl-dynamics/tree/main/swirl_dynamics/projects/debiasing/cycle_gan) | An adversarial baseline. |

## Quick Start

```python
import jax
import optax
from swirl_dynamics.lib import flow_matching
from swirl_dynamics.projects.debiasing.stochastic_interpolants import trainers

net = flow_matching.RescaledUnet(
    out_channels=1,
    num_channels=(16, 32),
    downsample_ratio=(2, 2),
    num_blocks=1,
    use_attention=False,
)
model = flow_matching.StochasticInterpolantModel(
    input_shape=(32, 1),
    flow_model=net,
    interpolant=flow_matching.LinearInterpolantSinusoidalNoise(sigma=0.25),
    loss_stochastic_interpolant=flow_matching.velocity_loss,
)
trainer = trainers.StochasticInterpolantTrainer(
    ema_decay=0.99,
    model=model,
    rng=jax.random.PRNGKey(0),
    optimizer=optax.adam(1e-3),
)
```

To train, call `trainer.train(batch_iterator, num_steps=...)`. Each batch is a
dictionary with the keys `x_0` and `x_1`, whose arrays have the shape
`(batch, *input_shape)`.

Four notebooks go further. The first one runs on a CPU:

* [`colab/demo_stochastic_interpolants_simple.ipynb`](colab/demo_stochastic_interpolants_simple.ipynb)
  debiases a 1-D bimodal field, first with the ODE and then with the SDE.
* [`colabs/demo_stochastic_interpolants.ipynb`](colabs/demo_stochastic_interpolants.ipynb)
  generates MNIST digits.
* [`colabs/demo_stochastic_interpolants_denoising.ipynb`](colabs/demo_stochastic_interpolants_denoising.ipynb)
  restores blurred MNIST digits.
* [`colabs/demo_stochastic_interpolants_two_sided.ipynb`](colabs/demo_stochastic_interpolants_two_sided.ipynb)
  recovers MNIST digits that were flipped horizontally and vertically.

## Method

### Interpolants

For independent samples $x_0 \sim \mu_0$ and $x_1 \sim \mu_1$, and Gaussian
noise $z \sim \mathcal{N}(0, I)$, the interpolant at time $t \in [0, 1]$ is

$$
x_t = \alpha(t)\thinspace x_0 + \beta(t)\thinspace x_1 + \gamma(t)\thinspace z.
$$

The schedules satisfy $\alpha(0) = \beta(1) = 1$ and
$\alpha(1) = \beta(0) = \gamma(0) = \gamma(1) = 0$, so the path starts at $x_0$
and ends at $x_1$. The library provides four of them:

| Class | $\alpha(t)$ | $\beta(t)$ | $\gamma(t)$ | Path |
| :--- | :--- | :--- | :--- | :--- |
| `RectifiedFlow` | $1 - t$ | $t$ | $0$ | Deterministic |
| `TrigonometricInterpolant` | $\cos(\pi t / 2)$ | $\sin(\pi t / 2)$ | $0$ | Deterministic |
| `LinearInterpolant(sigma)` | $1 - t$ | $t$ | $\sigma\sqrt{2t(1 - t)}$ | Stochastic |
| `LinearInterpolantSinusoidalNoise(sigma)` | $1 - t$ | $t$ | $\sigma\sin^2(\pi t)$ | Stochastic, with a smooth noise schedule |

### Training objectives

The velocity network $v_\theta(x_t, t)$ is trained to predict the time
derivative of the interpolant:

$$
\dot{x}_t = \dot{\alpha}(t) x_0 + \dot{\beta}(t) x_1 + \dot{\gamma}(t) z,
\qquad
\mathcal{L}_v(\theta) = \mathbb{E}_{t, x_0, x_1, z}\Big[
  \mathrm{mean}\big((v_\theta(x_t, t) - \dot{x}_t)^2\big)
\Big].
$$

The mean runs over all entries of the field. SDE sampling also needs the score,
which a second output can learn directly or through a denoiser. The three losses
share the same form:

| Loss | Network output | Regression target |
| :--- | :--- | :--- |
| `velocity_loss` | $v_\theta(x_t, t)$ | $`\dot{x}_t`$ |
| `score_loss` | $s_\theta(x_t, t)$ | $-z / \gamma(t)$, for $\gamma(t) > 0$ |
| `denoising_loss` | $\eta_\theta(x_t, t)$ | $z$ |

The denoiser gives the score as
$s_\theta(x_t, t) = -\eta_\theta(x_t, t) / \gamma(t)$. Its training target stays
bounded where $\gamma(t)$ vanishes, unlike the target of `score_loss`.

`StochasticInterpolantModel` trains the velocity alone.
`StochasticInterpolantFlowScoreModel` trains the velocity together with the
score or the denoiser. `StochasticInterpolantCRPSModel` trains a stochastic
velocity network with a fair Continuous Ranked Probability Score (CRPS) computed
from two ensemble members.

### Sampling with an ODE or an SDE

The probability-flow ODE and a family of forward SDEs all reproduce the density
of $x_t$ at every time. There is one SDE for each non-negative diffusion
schedule $\epsilon(t)$ [1]:

$$
\frac{d x_t}{dt} = v_\theta(x_t, t), \qquad
d x_t = \Big(v_\theta(x_t, t) + \epsilon(t)\thinspace s_\theta(x_t, t)\Big)\thinspace dt +
\sqrt{2\epsilon(t)}\thinspace dW_t.
$$

With a denoiser, choose $\epsilon(t) = a\thinspace \gamma(t)$ for a constant
$a > 0$. The factor $1 / \gamma(t)$ in the score then cancels, which leaves the
drift $v_\theta(x_t, t) - a\thinspace \eta_\theta(x_t, t)$ and the diffusion
term $\sqrt{2 a\thinspace \gamma(t)}\thinspace dW_t$.

## Code Map

| File | Contents |
| :--- | :--- |
| `trainers.py` | `StochasticInterpolantTrainer`, `StochasticInterpolantFlowScoreTrainer`, and their distributed versions. |
| `models.py` | Re-exports the library models and defines a `RescaledUnet` with categorical conditioning. |
| `backbones.py` | The `UNet` with categorical conditioning. Re-exports `MergeCategoricalEmbCond` from `lib/flow_map`. |
| `interpolants.py` | Re-exports the interpolants from `lib/flow_matching`. |
| `losses.py` | Re-exports the losses from `lib/flow_matching`. |
| `colab/` | The CPU demo notebook. |
| `colabs/` | The three longer notebooks. |

## References

1. Michael S. Albergo, Nicholas M. Boffi, and Eric Vanden-Eijnden. *Stochastic
   Interpolants: A Unifying Framework for Flows and Diffusions*. 2023
   ([arXiv:2303.08797](https://arxiv.org/abs/2303.08797)).
2. Xingchao Liu, Chengyue Gong, and Qiang Liu. *Flow Straight and Fast:
   Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023
   ([arXiv:2209.03003](https://arxiv.org/abs/2209.03003)).
3. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt
   Le. *Flow Matching for Generative Modeling*. ICLR 2023
   ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747)).
