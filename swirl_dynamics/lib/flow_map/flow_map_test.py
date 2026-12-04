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

"""Unit tests for `swirl_dynamics.lib.flow_map.flow_map`."""

from absl.testing import absltest
from absl.testing import parameterized
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from swirl_dynamics.lib import flow_map
from swirl_dynamics.lib import flow_matching


class _ConstantTeacherFlow(nn.Module):
  """Exact constant-velocity teacher `v(x, t) = drift` (optionally stateful)."""

  drift: float = 2.0
  stateful: bool = False

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      sigma: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    del sigma
    scale = self.param("scale", nn.initializers.ones, ())
    h = x
    if self.stateful:
      h = nn.BatchNorm(use_running_average=not is_training)(h)
    bias = self.drift * scale
    if cond is not None and "offset" in cond:
      bias = bias + cond["offset"].reshape((x.shape[0],) + (1,) * (x.ndim - 1))
    return jnp.zeros_like(h) + bias


class _ExactLinearFlowMap(nn.Module):
  """Exact flow map `X_{s, t}(x_s) = x_s + (t - s) * drift`."""

  drift: float = 2.0

  @nn.compact
  def __call__(
      self,
      x_s: jax.Array,
      t: jax.Array,
      s: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    del is_training
    scale = self.param("scale", nn.initializers.ones, ())
    dt = (t - s).reshape((x_s.shape[0],) + (1,) * (x_s.ndim - 1))
    bias = self.drift * scale
    if cond is not None and "offset" in cond:
      bias = bias + cond["offset"].reshape(
          (x_s.shape[0],) + (1,) * (x_s.ndim - 1)
      )
    return x_s + dt * bias


class _ExactMeanVelocityNet(nn.Module):
  """Exact average velocity `u(x_s, t, s) = drift` with optional scale param."""

  drift: float = 2.0
  stateful: bool = False

  @nn.compact
  def __call__(
      self,
      x_s: jax.Array,
      t: jax.Array,
      s: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    scale = self.param("scale", nn.initializers.ones, ())
    slope = self.param("slope", nn.initializers.zeros, ())
    h = x_s
    if self.stateful:
      h = nn.BatchNorm(use_running_average=not is_training)(h)
    dt = (t - s).reshape((x_s.shape[0],) + (1,) * (x_s.ndim - 1))
    out = jnp.zeros_like(h) + self.drift * scale + slope * (h + dt)
    if cond is not None and "offset" in cond:
      out = out + cond["offset"].reshape(
          (x_s.shape[0],) + (1,) * (x_s.ndim - 1)
      )
    return out


class _StatefulFlowMapNet(nn.Module):
  """Minimal BatchNorm two-time module for B3 mutables regression tests."""

  @nn.compact
  def __call__(
      self,
      x_s: jax.Array,
      t: jax.Array,
      s: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    h = nn.BatchNorm(use_running_average=not is_training)(x_s)
    dt = (t - s).reshape((x_s.shape[0],) + (1,) * (x_s.ndim - 1))
    w = self.param("w", nn.initializers.ones, ())
    out = x_s + dt * (w * h)
    if cond is not None and "offset" in cond:
      out = out + cond["offset"].reshape(
          (x_s.shape[0],) + (1,) * (x_s.ndim - 1)
      )
    return out


class _LinearOdeTeacher(nn.Module):
  """State-dependent linear teacher `v(x, t) = rate * x`."""

  rate: float = 0.5

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      sigma: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    del sigma, cond, is_training
    scale = self.param("scale", nn.initializers.ones, ())
    return (self.rate * scale) * x


class _ExponentialFlowMap(nn.Module):
  """Exact exponential map `exp(rate * scale * (t - s)) * x_s`."""

  rate: float = 0.5

  @nn.compact
  def __call__(
      self,
      x_s: jax.Array,
      t: jax.Array,
      s: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    del cond, is_training
    scale = self.param("scale", nn.initializers.ones, ())
    dt = (t - s).reshape((x_s.shape[0],) + (1,) * (x_s.ndim - 1))
    return jnp.exp((self.rate * scale) * dt) * x_s


class _QuadraticMeanVelocityNet(nn.Module):
  """Exact average velocity `u(x_s, t, s) = drift * (t + s)`."""

  drift: float = 1.5
  dropout_rate: float = 0.0

  @nn.compact
  def __call__(
      self,
      x_s: jax.Array,
      t: jax.Array,
      s: jax.Array,
      cond: flow_map.CondDict | None = None,
      *,
      is_training: bool,
  ) -> jax.Array:
    del cond
    scale = self.param("scale", nn.initializers.ones, ())
    ts_sum = (t + s).reshape((x_s.shape[0],) + (1,) * (x_s.ndim - 1))
    out = jnp.zeros_like(x_s) + (self.drift * scale) * ts_sum
    if self.dropout_rate > 0.0:
      out = nn.Dropout(rate=self.dropout_rate, deterministic=not is_training)(
          out
      )
    return out


class FlowMapModelsTest(parameterized.TestCase):

  def test_lagrangian_flow_map_closed_form_zero_loss_oracle(self):
    """Exact linear drift `x_1 = x_0 + 2` yields zero Lagrangian loss."""
    teacher = _ConstantTeacherFlow(drift=2.0)
    x_dummy = jnp.ones((1, 4, 1))
    teacher_vars = teacher.init(
        jax.random.PRNGKey(0),
        x=x_dummy,
        sigma=jnp.ones((1,)),
        is_training=False,
    )

    model = flow_map.LagrangianFlowMapModel(
        input_shape=(4, 1),
        flow_map_model=_ExactLinearFlowMap(drift=2.0),
        flow_model=teacher,
        params_flow=teacher_vars["params"],
        interpolant=flow_matching.RectifiedFlow(),
        number_of_eval_steps=(1, 2),
    )
    variables = model.initialize(jax.random.PRNGKey(1))
    x_0 = jnp.ones((3, 4, 1))
    batch = {"x_0": x_0, "x_1": x_0 + 2.0}
    loss, (metrics, mutables) = model.loss_fn(
        variables["params"], batch, jax.random.PRNGKey(2), {}
    )
    self.assertAlmostEqual(float(loss), 0.0, places=6)
    self.assertAlmostEqual(float(metrics["loss"]), 0.0, places=6)
    self.assertEqual(mutables, {})

    eval_out = model.eval_fn(variables, batch, jax.random.PRNGKey(3))
    self.assertAlmostEqual(float(eval_out["eval_loss"]), 0.0, places=6)
    np.testing.assert_allclose(eval_out["1"], x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(eval_out["2"], x_0 + 2.0, atol=1e-5)

    infer = model.inference_fn(variables, model.flow_map_model)
    np.testing.assert_allclose(infer(x_0, 1.0, 0.0), x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(infer(x_0, 1, 0), x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(
        infer(x_0, 1.0, 0.0, cond={"offset": jnp.zeros((3,))}),
        x_0 + 2.0,
        atol=1e-5,
    )

  def test_b3_batchnorm_mutables_and_stateful_teacher_lagrangian(self):
    """Regression test for B3: BatchNorm student & stateful teacher vars."""
    teacher = _ConstantTeacherFlow(drift=1.5, stateful=True)
    x_dummy = jnp.ones((1, 4, 2))
    cond_dummy = {"offset": jnp.zeros((1,))}
    teacher_vars = teacher.init(
        jax.random.PRNGKey(0),
        x=x_dummy,
        sigma=jnp.ones((1,)),
        cond=cond_dummy,
        is_training=False,
    )

    model = flow_map.ConditionalLagrangianFlowMapModel(
        input_shape=(4, 2),
        flow_map_model=_StatefulFlowMapNet(),
        flow_model=teacher,
        params_flow=teacher_vars,  # Full variable dict containing batch_stats.
        interpolant=flow_matching.RectifiedFlow(),
        cond_shape={"offset": ()},
        number_of_eval_steps=(1, 2),
    )
    variables = model.initialize(jax.random.PRNGKey(1))
    params = variables["params"]
    mutables = {"batch_stats": variables["batch_stats"]}
    batch = {
        "x_0": jnp.full((3, 4, 2), 4.0),
        "x_1": jnp.full((3, 4, 2), 6.0),
        "offset": jnp.asarray([0.5, -0.5, 1.0]),
    }

    (loss, (_, updated_mut)), grads = jax.value_and_grad(
        model.loss_fn, has_aux=True
    )(params, batch, jax.random.PRNGKey(2), mutables)
    self.assertTrue(bool(jnp.isfinite(loss)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads["w"]))))
    # Running mean must advance from initial 0 toward batch mean (~5).
    old_mean = mutables["batch_stats"]["BatchNorm_0"]["mean"]
    new_mean = updated_mut["batch_stats"]["BatchNorm_0"]["mean"]
    self.assertGreater(float(jnp.max(jnp.abs(new_mean - old_mean))), 1e-3)

    eval_out = model.eval_fn(
        {"params": params, **updated_mut}, batch, jax.random.PRNGKey(3)
    )
    self.assertIn("eval_loss", eval_out)
    self.assertEqual(eval_out["1"].shape, (3, 4, 2))

    infer = model.inference_fn(
        {"params": params, **updated_mut}, model.flow_map_model
    )
    out = infer(batch["x_0"], 1.0, 0.0, cond={"offset": batch["offset"]})
    self.assertEqual(out.shape, (3, 4, 2))

  def test_conditional_lagrangian_cond_shape_none(self):
    teacher = _ConstantTeacherFlow(drift=1.0)
    teacher_vars = teacher.init(
        jax.random.PRNGKey(0),
        x=jnp.ones((1, 4, 1)),
        sigma=jnp.ones((1,)),
        cond=None,
        is_training=False,
    )
    model = flow_map.ConditionalLagrangianFlowMapModel(
        input_shape=(4, 1),
        flow_map_model=_ExactLinearFlowMap(drift=1.0),
        flow_model=teacher,
        params_flow=teacher_vars["params"],
        interpolant=flow_matching.RectifiedFlow(),
        cond_shape=None,
    )
    variables = model.initialize(jax.random.PRNGKey(1))
    batch = {"x_0": jnp.zeros((2, 4, 1)), "x_1": jnp.ones((2, 4, 1))}
    loss, _ = model.loss_fn(
        variables["params"], batch, jax.random.PRNGKey(2), {}
    )
    self.assertAlmostEqual(float(loss), 0.0, places=6)

  def test_lsd_closed_form_zero_loss_oracle_and_validation(self):
    """Exact constant-drift RectifiedFlow gives zero `loss_v` and `loss_x`."""
    model = flow_map.LagrangianSelfDistilledFlowMapModel(
        input_shape=(4, 1),
        mean_flow_model=_ExactMeanVelocityNet(drift=2.0),
        interpolant=flow_matching.RectifiedFlow(),
        number_of_eval_steps=(1, 2),
        weight_v=0.5,
    )
    variables = model.initialize(jax.random.PRNGKey(0))
    x_0 = jnp.ones((3, 4, 1))
    batch = {"x_0": x_0, "x_1": x_0 + 2.0}
    loss, (metrics, _) = model.loss_fn(
        variables["params"], batch, jax.random.PRNGKey(1), {}
    )
    self.assertAlmostEqual(float(loss), 0.0, places=6)
    self.assertAlmostEqual(float(metrics["loss_v"]), 0.0, places=6)
    self.assertAlmostEqual(float(metrics["loss_x"]), 0.0, places=6)

    eval_out = model.eval_fn(variables, batch, jax.random.PRNGKey(2))
    self.assertAlmostEqual(float(eval_out["eval_loss"]), 0.0, places=6)
    np.testing.assert_allclose(eval_out["1"], x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(eval_out["2"], x_0 + 2.0, atol=1e-5)

    infer = model.inference_fn(variables, model.mean_flow_model)
    np.testing.assert_allclose(infer(x_0, 1.0, 0.0), x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(infer(x_0, 1, 0), x_0 + 2.0, atol=1e-5)
    np.testing.assert_allclose(
        infer(x_0, 1.0, 0.0, cond={"offset": jnp.zeros((3,))}),
        x_0 + 2.0,
        atol=1e-5,
    )

    with self.assertRaisesRegex(ValueError, "between 0 and 1"):
      flow_map.LagrangianSelfDistilledFlowMapModel(
          input_shape=(4, 1),
          mean_flow_model=_ExactMeanVelocityNet(),
          interpolant=flow_matching.RectifiedFlow(),
          weight_v=1.5,
      )

  @parameterized.named_parameters(
      dict(testcase_name="weight_v_0", weight_v=0.0, per_sample=False),
      dict(
          testcase_name="weight_v_half_scalar", weight_v=0.5, per_sample=False
      ),
      dict(
          testcase_name="weight_v_half_persample", weight_v=0.5, per_sample=True
      ),
      dict(testcase_name="weight_v_1", weight_v=1.0, per_sample=True),
  )
  def test_b3_lsd_batchnorm_mutables_and_adaptive_norm_all_regimes(
      self, weight_v: float, per_sample: bool
  ):
    """Regression test for B3: LSD BatchNorm mutables across all `weight_v`."""
    model = flow_map.ConditionalLagrangianSelfDistilledFlowMapModel(
        input_shape=(4, 2),
        mean_flow_model=_ExactMeanVelocityNet(drift=1.0, stateful=True),
        interpolant=flow_matching.RectifiedFlow(),
        cond_shape={"offset": ()},
        weight_v=weight_v,
        use_adaptive_norm=True,
        per_sample_adaptive_norm=per_sample,
    )
    variables = model.initialize(jax.random.PRNGKey(0))
    params = variables["params"]
    mutables = {"batch_stats": variables["batch_stats"]}
    batch = {
        "x_0": jnp.full((3, 4, 2), 3.0),
        "x_1": jnp.full((3, 4, 2), 5.0),
        "offset": jnp.asarray([0.2, -0.1, 0.4]),
    }

    (loss, (metrics, updated_mut)), grads = jax.value_and_grad(
        model.loss_fn, has_aux=True
    )(params, batch, jax.random.PRNGKey(1), mutables)
    self.assertTrue(bool(jnp.isfinite(loss)))
    self.assertIn("loss_v", metrics)
    self.assertIn("loss_x", metrics)
    self.assertTrue(bool(jnp.isfinite(grads["scale"])))

    old_mean = mutables["batch_stats"]["BatchNorm_0"]["mean"]
    new_mean = updated_mut["batch_stats"]["BatchNorm_0"]["mean"]
    self.assertGreater(float(jnp.max(jnp.abs(new_mean - old_mean))), 1e-3)

    infer = model.inference_fn(
        {"params": params, **updated_mut}, model.mean_flow_model
    )
    out = infer(batch["x_0"], 1.0, 0.0, cond={"offset": batch["offset"]})
    self.assertEqual(out.shape, (3, 4, 2))

  def test_lsd_stop_gradient_target_changes_gradient(self):
    """Verifies opt-in `stop_gradient_target` blocks gradient into target."""
    net = _ExactMeanVelocityNet(drift=1.0)
    common = dict(
        input_shape=(4, 1),
        mean_flow_model=net,
        interpolant=flow_matching.RectifiedFlow(),
        weight_v=0.0,
    )
    model_nosg = flow_map.ConditionalLagrangianSelfDistilledFlowMapModel(
        **common, cond_shape=None, stop_gradient_target=False
    )
    model_sg = flow_map.ConditionalLagrangianSelfDistilledFlowMapModel(
        **common, cond_shape=None, stop_gradient_target=True
    )
    variables = model_sg.initialize(jax.random.PRNGKey(0))
    params = {"scale": jnp.asarray(1.5), "slope": jnp.asarray(0.4)}
    batch = {
        "x_0": jnp.ones((3, 4, 1)),
        "x_1": jnp.full((3, 4, 1), 3.0),
    }

    grad_nosg = jax.grad(model_nosg.loss_fn, has_aux=True)(
        params, batch, jax.random.PRNGKey(4), {}
    )[0]
    grad_sg = jax.grad(model_sg.loss_fn, has_aux=True)(
        params, batch, jax.random.PRNGKey(4), {}
    )[0]
    self.assertFalse(
        bool(jnp.allclose(grad_nosg["slope"], grad_sg["slope"], atol=1e-4))
    )
    self.assertIsNotNone(variables)

  def test_non_constant_oracles_and_lagrangian_stop_gradient_target(self):
    """Verifies non-constant ODE oracles and opt-in `stop_gradient_target`."""
    rate = 0.5
    teacher = _LinearOdeTeacher(rate=rate)
    teacher_vars = teacher.init(
        jax.random.PRNGKey(0),
        x=jnp.ones((1, 4, 1)),
        sigma=jnp.ones((1,)),
        is_training=False,
    )
    exp_interp = flow_matching.StochasticInterpolant(
        alpha=lambda t: jnp.exp(rate * t),
        alpha_dot=lambda t: rate * jnp.exp(rate * t),
        beta=jnp.zeros_like,
        beta_dot=jnp.zeros_like,
        gamma=jnp.zeros_like,
        gamma_dot=jnp.zeros_like,
    )
    x_0 = jnp.asarray([[[1.0], [-2.0], [0.5], [1.5]]] * 3, dtype=jnp.float32)
    batch_exp = {"x_0": x_0, "x_1": x_0 * jnp.exp(rate)}

    model_default = flow_map.LagrangianFlowMapModel(
        input_shape=(4, 1),
        flow_map_model=_ExponentialFlowMap(rate=rate),
        flow_model=teacher,
        params_flow=teacher_vars["params"],
        interpolant=exp_interp,
        number_of_eval_steps=(1, 2),
    )
    model_sg = flow_map.LagrangianFlowMapModel(
        input_shape=(4, 1),
        flow_map_model=_ExponentialFlowMap(rate=rate),
        flow_model=teacher,
        params_flow=teacher_vars["params"],
        interpolant=exp_interp,
        number_of_eval_steps=(1, 2),
        stop_gradient_target=True,
    )
    vars_exp = model_default.initialize(jax.random.PRNGKey(1))
    loss_exact, _ = model_default.loss_fn(
        vars_exp["params"], batch_exp, jax.random.PRNGKey(2), {}
    )
    self.assertAlmostEqual(float(loss_exact), 0.0, places=5)
    eval_exp = model_default.eval_fn(vars_exp, batch_exp, jax.random.PRNGKey(3))
    self.assertAlmostEqual(float(eval_exp["eval_loss"]), 0.0, places=5)
    np.testing.assert_allclose(eval_exp["2"], x_0 * jnp.exp(rate), atol=1e-4)

    # Off-optimum scale: gradient flows through teacher `v(x_st, t)` by default
    # (`stop_gradient_target=False`) and differs when enabled.
    off_params = {"scale": jnp.asarray(1.4, dtype=jnp.float32)}
    grad_nosg = jax.grad(model_default.loss_fn, has_aux=True)(
        off_params, batch_exp, jax.random.PRNGKey(4), {}
    )[0]["scale"]
    grad_sg = jax.grad(model_sg.loss_fn, has_aux=True)(
        off_params, batch_exp, jax.random.PRNGKey(4), {}
    )[0]["scale"]
    self.assertFalse(bool(jnp.allclose(grad_nosg, grad_sg, atol=1e-3)))

    # Quadratic time-dependent LSD oracle: x_t = x_0 + t^2 * (x_1 - x_0),
    # v(x, t) = 2 * t * drift, u(x_s, t, s) = (t + s) * drift (du/dt != 0).
    drift = 1.5
    quad_interp = flow_matching.StochasticInterpolant(
        alpha=lambda t: 1.0 - t * t,
        alpha_dot=lambda t: -2.0 * t,
        beta=lambda t: t * t,
        beta_dot=lambda t: 2.0 * t,
        gamma=jnp.zeros_like,
        gamma_dot=jnp.zeros_like,
    )
    lsd_quad = flow_map.LagrangianSelfDistilledFlowMapModel(
        input_shape=(4, 1),
        mean_flow_model=_QuadraticMeanVelocityNet(drift=drift),
        interpolant=quad_interp,
        number_of_eval_steps=(1, 3),
        weight_v=0.5,
    )
    quad_vars = lsd_quad.initialize(jax.random.PRNGKey(5))
    batch_quad = {"x_0": x_0, "x_1": x_0 + drift}
    q_loss, (q_metrics, _) = lsd_quad.loss_fn(
        quad_vars["params"], batch_quad, jax.random.PRNGKey(6), {}
    )
    self.assertAlmostEqual(float(q_loss), 0.0, places=5)
    self.assertAlmostEqual(float(q_metrics["loss_v"]), 0.0, places=5)
    self.assertAlmostEqual(float(q_metrics["loss_x"]), 0.0, places=5)
    q_eval = lsd_quad.eval_fn(quad_vars, batch_quad, jax.random.PRNGKey(7))
    self.assertAlmostEqual(float(q_eval["eval_loss"]), 0.0, places=5)
    np.testing.assert_allclose(q_eval["3"], x_0 + drift, atol=1e-4)

  def test_lsd_single_pass_batchnorm_dropout_and_norm_reg_validation(self):
    """Checks 1x BatchNorm update, shared dropout key at s=t, and validation."""
    for bad_reg in (0.0, -1e-2, float("nan")):
      with self.assertRaisesRegex(ValueError, "norm_regularization"):
        flow_map.LagrangianSelfDistilledFlowMapModel(
            input_shape=(4, 1),
            mean_flow_model=_ExactMeanVelocityNet(),
            interpolant=flow_matching.RectifiedFlow(),
            norm_regularization=bad_reg,
        )

    # Constant x_0 = x_1 = 4.0 -> x_t = x_s = 4.0 while student drift = 10.0
    # shifts x_st away from 4.0; single-pass BatchNorm (momentum=0.99) must
    # yield exact mean = 0.01 * 4.0 = 0.04 across all weight_v values.
    batch_const = {
        "x_0": jnp.full((3, 4, 2), 4.0),
        "x_1": jnp.full((3, 4, 2), 4.0),
    }
    for weight_v in (0.0, 0.5, 1.0):
      model = flow_map.LagrangianSelfDistilledFlowMapModel(
          input_shape=(4, 2),
          mean_flow_model=_ExactMeanVelocityNet(drift=10.0, stateful=True),
          interpolant=flow_matching.RectifiedFlow(),
          weight_v=weight_v,
      )
      variables = model.initialize(jax.random.PRNGKey(0))
      _, (_, updated_mut) = model.loss_fn(
          variables["params"],
          batch_const,
          jax.random.PRNGKey(1),
          {"batch_stats": variables["batch_stats"]},
      )
      new_mean = updated_mut["batch_stats"]["BatchNorm_0"]["mean"]
      np.testing.assert_allclose(new_mean, np.full((2,), 0.04), atol=1e-5)

    # Shared dropout_x_rng gives exact zero loss_x when s == t under dropout.
    def _diag_sampler(rng, batch_size, min_t, max_t):
      t = jax.random.uniform(
          rng, (batch_size,), minval=min_t, maxval=max_t, dtype=jnp.float32
      )
      return t, t

    lsd_drop = flow_map.LagrangianSelfDistilledFlowMapModel(
        input_shape=(4, 1),
        mean_flow_model=_QuadraticMeanVelocityNet(drift=1.5, dropout_rate=0.5),
        interpolant=flow_matching.RectifiedFlow(),
        time_sampling=_diag_sampler,
        weight_v=0.0,
    )
    drop_vars = lsd_drop.initialize(jax.random.PRNGKey(2))
    drop_loss, (drop_metrics, _) = lsd_drop.loss_fn(
        drop_vars["params"],
        {"x_0": jnp.ones((3, 4, 1)), "x_1": jnp.full((3, 4, 1), 2.0)},
        jax.random.PRNGKey(3),
        {},
    )
    self.assertAlmostEqual(float(drop_loss), 0.0, places=6)
    self.assertAlmostEqual(float(drop_metrics["loss_x"]), 0.0, places=6)

  def test_unet_backbones_with_categorical_cond_smoke(self):
    """Verifies RescaledFlowMapUNet / RescaledMeanFlowUNet categorical cond."""
    unet_kwargs = dict(
        out_channels=2,
        num_channels=(4,),
        downsample_ratio=(2,),
        num_blocks=1,
        noise_embed_dim=8,
        max_freq=16.0,
        use_attention=False,
        use_position_encoding=False,
        cond_embed_fn=flow_map.MergeCategoricalEmbCond,
        cond_embed_kwargs={
            "cond_key": "emb:label",
            "num_classes": 3,
            "features_embedding": 8,
        },
    )
    batch = {
        "x_0": jnp.zeros((2, 8, 2), dtype=jnp.float32),
        "x_1": jnp.ones((2, 8, 2), dtype=jnp.float32),
        "emb:label": jnp.asarray([0, 2], dtype=jnp.int32),
    }

    lsd_unet = flow_map.ConditionalLagrangianSelfDistilledFlowMapModel(
        input_shape=(8, 2),
        mean_flow_model=flow_map.RescaledMeanFlowUNet(**unet_kwargs),
        interpolant=flow_matching.RectifiedFlow(),
        cond_shape={"emb:label": ()},
    )
    lsd_vars = lsd_unet.initialize(jax.random.PRNGKey(10))
    lsd_loss, _ = lsd_unet.loss_fn(
        lsd_vars["params"], batch, jax.random.PRNGKey(11), {}
    )
    self.assertTrue(bool(jnp.isfinite(lsd_loss)))

    teacher = _ConstantTeacherFlow(drift=1.0)
    teacher_vars = teacher.init(
        jax.random.PRNGKey(12),
        x=jnp.ones((1, 8, 2)),
        sigma=jnp.ones((1,)),
        cond={"emb:label": jnp.zeros((1,), dtype=jnp.int32)},
        is_training=False,
    )
    lfm_unet = flow_map.ConditionalLagrangianFlowMapModel(
        input_shape=(8, 2),
        flow_map_model=flow_map.RescaledFlowMapUNet(**unet_kwargs),
        flow_model=teacher,
        params_flow=teacher_vars["params"],
        interpolant=flow_matching.RectifiedFlow(),
        cond_shape={"emb:label": ()},
    )
    lfm_vars = lfm_unet.initialize(jax.random.PRNGKey(13))
    lfm_loss, _ = lfm_unet.loss_fn(
        lfm_vars["params"], batch, jax.random.PRNGKey(14), {}
    )
    self.assertTrue(bool(jnp.isfinite(lfm_loss)))


if __name__ == "__main__":
  absltest.main()
