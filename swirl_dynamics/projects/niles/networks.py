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

"""Multiscale Transformer + Latent SDE closure network for NiLES.

Architecture overview:
  1. Element-wise embedding + learned positional embeddings.
  2. Hierarchical Multiscale Encoder (MViT-style avg-pooled Q/K/V downsampling
     with max-pooled residual skip connections).
  3. Optional Transformer Latent SDE bottleneck (`num_samples >= 1`) integrated
     with pure-JAX Stratonovich `reversible_heun_solve` (or `euler_heun_solve`)
     and analytical diagonal-Gaussian KL divergence. Setting `num_samples = 0`
     cleanly yields a deterministic MViT closure ablation.
  4. Hierarchical Multiscale Decoder using block-preserving `jnp.repeat`
     upsampling (exact spatial inverse of stride-4 multiscale pooling) and
     optional U-Net skip residuals.
  5. Zero-initialized output projection so closure forcing starts near zero
     (warm-starting at implicit LES).
"""

from collections.abc import Callable, Mapping, Sequence
import itertools
from typing import Any, Literal

import flax.linen as nn
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from swirl_dynamics.projects.niles import sde_solvers

Array = jax.Array
ClosureMode = Literal["sde", "ode", "deterministic"]


def make_multiscale_perm(
    grid_size: int,
    num_pooling_levels: int = 2,
) -> np.ndarray:
  """Computes a hierarchical 2D quadtree permutation of a structured grid.

  Orders a `grid_size x grid_size` structured 2D element grid into
  `num_pooling_levels` nested 2x2 spatial hierarchies so that non-overlapping
  1D stride-4 pooling (`pool_window == stride == 4`) corresponds to exact 2D
  2x2 spatial coarsening (and `jnp.repeat(..., 4, axis=-2)` is its exact spatial
  inverse). With the default `pooling_kernel=5` and `padding="SAME"` (retained
  for reference-model parity), each window overlaps 1 token into the next block.

  For `grid_size=12, num_pooling_levels=2`, this reproduces the 3x3 macro-blocks
  of 4x4 elements subdivided into 2x2 sub-blocks (144 -> 36 -> 9 tokens).

  Args:
    grid_size: Number of elements along each spatial axis of the 2D grid.
    num_pooling_levels: Number of nested 2x2 coarsening levels.

  Returns:
    Integer permutation array of shape `(grid_size * grid_size,)`.

  Raises:
    ValueError: If `grid_size` is not positive or not divisible by
      `2 ** num_pooling_levels`.
  """
  if grid_size <= 0:
    raise ValueError(f"grid_size must be positive, got {grid_size}.")
  if num_pooling_levels < 0:
    raise ValueError(
        f"num_pooling_levels must be non-negative, got {num_pooling_levels}."
    )
  block_size = 2**num_pooling_levels
  if grid_size % block_size != 0:
    raise ValueError(
        f"grid_size={grid_size} must be divisible by"
        f" 2**num_pooling_levels={block_size}."
    )

  def _lex_2d(n: int) -> np.ndarray:
    return np.array(list(itertools.product(range(n), repeat=2)), dtype=np.int32)

  def _shift_block(coords: np.ndarray, n: int, stride: int) -> np.ndarray:
    shifts = _lex_2d(n)
    return np.concatenate([coords + stride * s for s in shifts], axis=0)

  coords = np.zeros((1, 2), dtype=np.int32)
  stride = 1
  for _ in range(num_pooling_levels):
    coords = _shift_block(coords, n=2, stride=stride)
    stride *= 2

  macro_grid = grid_size // stride
  if macro_grid > 1:
    coords = _shift_block(coords, n=macro_grid, stride=stride)

  return (coords[:, 0] * grid_size + coords[:, 1]).astype(np.int32)


def attention_pooling_1d(
    x: Array,
    pool_window: int,
    stride: int,
    pool_mode: str,
    num_heads: int,
) -> Array:
  """Applies 1D pooling along the sequence axis before splitting heads.

  Uses non-periodic `padding="SAME"` (and `count_include_pad=True` for `'avg'`).
  With the default `pooling_kernel=5` and `stride=4` (retained for
  reference-model parity), this introduces asymmetric `(0, 1)` zero-padding and
  a 1-token overlap across adjacent 2x2 blocks.

  Args:
    x: Array of shape `(batch, seq_len, features)`.
    pool_window: 1D pooling window length. `<= 1` disables pooling.
    stride: 1D pooling stride.
    pool_mode: One of `'avg'`, `'max'`, or `'none'`.
    num_heads: Number of attention heads dividing `features`.

  Returns:
    Array of shape `(batch, out_seq_len, num_heads, head_dim)`.
  """
  features = x.shape[-1]
  if features % num_heads != 0:
    raise ValueError(
        f"features={features} must be divisible by num_heads={num_heads}."
    )
  head_dim = features // num_heads
  if pool_mode == "none" or (pool_window <= 1 and stride <= 1):
    return x.reshape(x.shape[:-1] + (num_heads, head_dim))

  if pool_mode == "avg":
    x = nn.avg_pool(
        x, window_shape=(pool_window,), strides=(stride,), padding="SAME"
    )
  elif pool_mode == "max":
    x = nn.max_pool(
        x, window_shape=(pool_window,), strides=(stride,), padding="SAME"
    )
  else:
    raise ValueError(f"Unknown pool_mode: {pool_mode!r}.")
  return x.reshape(x.shape[:-1] + (num_heads, head_dim))


class MlpBlock(nn.Module):
  """Two-layer Transformer feed-forward MLP block."""

  mlp_dim: int
  out_dim: int | None = None
  use_bias: bool = True
  kernel_init: Callable[..., Any] = nn.initializers.xavier_uniform()
  bias_init: Callable[..., Any] = nn.initializers.normal(stddev=1e-6)
  activation_fn: Callable[[Array], Array] = nn.gelu
  dropout_rate: float = 0.0
  precision: lax.Precision | None = None
  dtype: Any = jnp.float32

  @nn.compact
  def __call__(self, inputs: Array, *, train: bool = False) -> Array:
    actual_out_dim = inputs.shape[-1] if self.out_dim is None else self.out_dim
    x = nn.Dense(
        self.mlp_dim,
        dtype=self.dtype,
        use_bias=self.use_bias,
        kernel_init=self.kernel_init,
        bias_init=self.bias_init,
        precision=self.precision,
    )(inputs)
    x = self.activation_fn(x)
    if self.dropout_rate > 0.0:
      x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)
    return nn.Dense(
        actual_out_dim,
        dtype=self.dtype,
        use_bias=self.use_bias,
        kernel_init=self.kernel_init,
        bias_init=self.bias_init,
        precision=self.precision,
    )(x)


class MultiScaleAttentionDownSample(nn.Module):
  """MViTv2-style pooled multi-head self-attention with residual Q pooling."""

  num_heads: int
  pool_q: int
  pool_kv: int
  stride_q: int
  stride_kv: int
  pool_mode: str = "avg"
  use_residual_q_pooling: bool = True
  use_bias: bool = False
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(self, x: Array) -> Array:
    num_features = x.shape[-1]
    q = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="query",
    )(x)
    k = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="key",
    )(x)
    v = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="value",
    )(x)

    q = attention_pooling_1d(
        q, self.pool_q, self.stride_q, self.pool_mode, self.num_heads
    )
    k = attention_pooling_1d(
        k, self.pool_kv, self.stride_kv, self.pool_mode, self.num_heads
    )
    v = attention_pooling_1d(
        v, self.pool_kv, self.stride_kv, self.pool_mode, self.num_heads
    )

    attn_out = nn.dot_product_attention(
        q, k, v, dtype=self.dtype, precision=self.precision
    )
    if self.use_residual_q_pooling:
      attn_out = attn_out + q

    return nn.DenseGeneral(
        features=num_features,
        axis=(-2, -1),
        use_bias=self.use_bias,
        dtype=self.dtype,
        precision=self.precision,
        name="out",
    )(attn_out)


class MultiScaleAttentionUpsample(nn.Module):
  """Block-preserving upsampling multi-head self-attention for MViT decoder.

  Uses `jnp.repeat(..., upsample_factor, axis=-2)` so each coarse token maps
  onto its own contiguous child block rather than tiling across the sequence.
  """

  num_heads: int
  upsample_factor: int
  use_residual_q_pooling: bool = True
  use_bias: bool = False
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(self, x: Array) -> Array:
    if self.upsample_factor <= 0:
      raise ValueError(
          f"upsample_factor must be positive, got {self.upsample_factor}."
      )
    num_features = x.shape[-1]
    if num_features % self.num_heads != 0:
      raise ValueError(
          f"num_features={num_features} not divisible by"
          f" num_heads={self.num_heads}."
      )
    head_dim = num_features // self.num_heads

    q = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="query",
    )(x)
    k = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="key",
    )(x)
    v = nn.Dense(
        num_features,
        dtype=self.dtype,
        use_bias=self.use_bias,
        precision=self.precision,
        name="value",
    )(x)

    q = q.reshape(q.shape[:-1] + (self.num_heads, head_dim))
    k = k.reshape(k.shape[:-1] + (self.num_heads, head_dim))
    v = v.reshape(v.shape[:-1] + (self.num_heads, head_dim))

    # Block-repeating q, k, v before softmax attention is algebraically
    # identical to attending at coarse length L (the repeat factor cancels in
    # softmax) and repeating after the token-wise output projection.
    attn_out = nn.dot_product_attention(
        q, k, v, dtype=self.dtype, precision=self.precision
    )
    if self.use_residual_q_pooling:
      attn_out = attn_out + q

    out = nn.DenseGeneral(
        features=num_features,
        axis=(-2, -1),
        use_bias=self.use_bias,
        dtype=self.dtype,
        precision=self.precision,
        name="out",
    )(attn_out)
    if self.upsample_factor > 1:
      out = jnp.repeat(out, self.upsample_factor, axis=-2)
    return out


class EncoderBlock(nn.Module):
  """Multiscale Transformer encoder block."""

  out_dim: int
  num_heads: int
  pooling_kernel_q: int
  pooling_kernel_kv: int
  pooling_stride_q: int
  pooling_stride_kv: int
  use_bias: bool = False
  dropout_rate: float = 0.0
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(self, inputs: Array, *, train: bool = False) -> Array:
    x = nn.LayerNorm(use_bias=self.use_bias, dtype=self.dtype)(inputs)
    x = MultiScaleAttentionDownSample(
        num_heads=self.num_heads,
        pool_q=self.pooling_kernel_q,
        pool_kv=self.pooling_kernel_kv,
        stride_q=self.pooling_stride_q,
        stride_kv=self.pooling_stride_kv,
        pool_mode="avg",
        use_bias=self.use_bias,
        dtype=self.dtype,
        precision=self.precision,
    )(x)

    if self.pooling_stride_q > 1:
      # Retained `stride + 1` max-pool window with `SAME` for reference-model
      # parity (overlaps by 1 token across adjacent 2x2 blocks).
      inputs_res = attention_pooling_1d(
          inputs,
          pool_window=self.pooling_stride_q + 1,
          stride=self.pooling_stride_q,
          pool_mode="max",
          num_heads=self.num_heads,
      )
      inputs_res = inputs_res.reshape(inputs_res.shape[:-2] + (-1,))
    else:
      inputs_res = inputs

    x = x + inputs_res

    x_norm = nn.LayerNorm(dtype=self.dtype, use_bias=self.use_bias)(x)
    y = MlpBlock(
        mlp_dim=inputs.shape[-1] * 4,
        out_dim=self.out_dim,
        use_bias=self.use_bias,
        dropout_rate=self.dropout_rate,
        dtype=self.dtype,
        precision=self.precision,
    )(x_norm, train=train)

    if self.out_dim == inputs.shape[-1]:
      x_res = x
    else:
      x_res = nn.Dense(
          self.out_dim,
          name="project_skip",
          dtype=self.dtype,
          precision=self.precision,
          use_bias=self.use_bias,
      )(x_norm)
    return y + x_res


class DecoderBlock(nn.Module):
  """Multiscale Transformer decoder block with block-preserving upsampling."""

  out_dim: int
  num_heads: int
  upsample_factor: int
  use_bias: bool = False
  dropout_rate: float = 0.0
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(self, inputs: Array, *, train: bool = False) -> Array:
    x = nn.LayerNorm(use_bias=self.use_bias, dtype=self.dtype)(inputs)
    x = MultiScaleAttentionUpsample(
        num_heads=self.num_heads,
        upsample_factor=self.upsample_factor,
        use_bias=self.use_bias,
        dtype=self.dtype,
        precision=self.precision,
    )(x)

    if self.upsample_factor > 1:
      input_res = jnp.repeat(inputs, self.upsample_factor, axis=-2)
    else:
      input_res = inputs
    x = x + input_res

    x_norm = nn.LayerNorm(dtype=self.dtype, use_bias=self.use_bias)(x)
    y = MlpBlock(
        mlp_dim=inputs.shape[-1] * 4,
        out_dim=self.out_dim,
        use_bias=self.use_bias,
        dropout_rate=self.dropout_rate,
        dtype=self.dtype,
        precision=self.precision,
    )(x_norm, train=train)

    if self.out_dim == inputs.shape[-1]:
      x_res = x
    else:
      x_res = nn.Dense(
          self.out_dim,
          name="project_skip",
          dtype=self.dtype,
          precision=self.precision,
          use_bias=self.use_bias,
      )(x_norm)
    return y + x_res


class MultiscaleEncoder(nn.Module):
  """Hierarchical multiscale Transformer encoder."""

  depth: int
  width: int
  pooling_layers: Sequence[int]
  pooling_kernel: int = 5
  pooling_stride_q: int = 4
  initial_kv_pooling_stride: int = 4
  num_initial_heads: int = 1
  use_bias: bool = False
  pool_q_every_layer: bool = True
  dropout_rate: float = 0.0
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(
      self, x: Array, *, train: bool = False
  ) -> tuple[Array, dict[int, Array]]:
    if x.ndim != 3:
      raise ValueError(f"Expected 3D tensor (batch, seq, dim), got {x.shape}.")
    if self.depth <= 0:
      raise ValueError(f"depth must be positive, got {self.depth}.")
    if self.width <= 0:
      raise ValueError(f"width must be positive, got {self.width}.")
    if self.pooling_stride_q <= 0:
      raise ValueError(
          f"pooling_stride_q must be positive, got {self.pooling_stride_q}."
      )
    if len(set(self.pooling_layers)) != len(self.pooling_layers):
      raise ValueError(
          "pooling_layers must not contain duplicates, got"
          f" {self.pooling_layers}."
      )
    seq_len = x.shape[1]
    total_stride = self.pooling_stride_q ** len(self.pooling_layers)
    if seq_len % total_stride != 0:
      raise ValueError(
          f"Sequence length {seq_len} must be divisible by"
          f" pooling_stride_q**len(pooling_layers) = {total_stride}."
      )
    for layer_idx in self.pooling_layers:
      if layer_idx <= 0 or layer_idx >= self.depth:
        raise ValueError(
            f"Each pooling layer must lie in [1, {self.depth - 1}], got"
            f" {self.pooling_layers}."
        )

    skip_outs: dict[int, Array] = {}
    num_heads = self.num_initial_heads
    stride_kv = self.initial_kv_pooling_stride
    for layer_idx in range(self.depth):
      out_dim = x.shape[-1]
      pool_q = self.pooling_kernel
      if layer_idx in self.pooling_layers:
        num_heads *= 2
        stride_kv = max(1, stride_kv // 2)
        stride_q = self.pooling_stride_q
        skip_outs[layer_idx] = x
      else:
        stride_q = 1
        if not self.pool_q_every_layer:
          pool_q = 1

      if layer_idx + 1 in self.pooling_layers:
        out_dim = x.shape[-1] * 2

      x = EncoderBlock(
          num_heads=num_heads,
          out_dim=out_dim,
          pooling_kernel_q=pool_q,
          pooling_kernel_kv=self.pooling_kernel,
          pooling_stride_q=stride_q,
          pooling_stride_kv=stride_kv,
          use_bias=self.use_bias,
          dropout_rate=self.dropout_rate,
          dtype=self.dtype,
          precision=self.precision,
          name=f"block_{layer_idx}",
      )(x, train=train)

    x_norm = nn.LayerNorm(
        use_bias=self.use_bias, dtype=self.dtype, name="encoder_norm"
    )(x)
    return x_norm, skip_outs


class MultiscaleDecoder(nn.Module):
  """Hierarchical multiscale Transformer decoder.

  When `use_residuals=False` (with `train=False` or `dropout_rate=0.0`),
  upsampling relies solely on `jnp.repeat` without decoder positional
  embeddings, so permutation-equivariant `DecoderBlock`s yield piecewise-
  constant outputs across each `upsample_factor ** len(pooling_layers)` block.
  """

  depth: int
  width: int
  pooling_layers: Sequence[int]
  upsample_factor: int = 4
  num_initial_heads: int = 1
  use_bias: bool = False
  use_residuals: bool = True
  dropout_rate: float = 0.0
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(
      self, x: Array, skips: Mapping[int, Array], *, train: bool = False
  ) -> Array:
    if x.ndim != 3:
      raise ValueError(f"Expected 3D tensor (batch, seq, dim), got {x.shape}.")

    for layer_idx in reversed(range(self.depth)):
      out_dim = x.shape[-1]
      upsample = self.upsample_factor if layer_idx in self.pooling_layers else 1
      if layer_idx + 1 in self.pooling_layers:
        out_dim = x.shape[-1] // 2

      scale_factor = x.shape[-1] // self.width
      num_heads = max(1, self.num_initial_heads * scale_factor)

      x = DecoderBlock(
          num_heads=num_heads,
          out_dim=out_dim,
          upsample_factor=upsample,
          use_bias=self.use_bias,
          dropout_rate=self.dropout_rate,
          dtype=self.dtype,
          precision=self.precision,
          name=f"decoder_block_{layer_idx}",
      )(x, train=train)

      if layer_idx in self.pooling_layers and self.use_residuals:
        skip = skips[layer_idx]
        if x.shape != skip.shape:
          raise ValueError(
              f"Decoder skip mismatch at layer {layer_idx}: {x.shape} vs"
              f" {skip.shape}."
          )
        x = x + skip

    return nn.LayerNorm(
        use_bias=self.use_bias, dtype=self.dtype, name="decoder_norm"
    )(x)


class AddPosEmbs(nn.Module):
  """Adds learned positional embeddings to a 3D token sequence."""

  posemb_init: Callable[..., Any] = nn.initializers.normal(stddev=0.02)
  dtype: Any = jnp.float32

  @nn.compact
  def __call__(self, inputs: Array) -> Array:
    if inputs.ndim != 3:
      raise ValueError(f"Expected 3D inputs, got shape {inputs.shape}.")
    posemb_shape = (1, inputs.shape[1], inputs.shape[2])
    posemb = self.param(
        "pos_embedding", self.posemb_init, posemb_shape, jnp.float32
    )
    return inputs + jnp.asarray(posemb, dtype=inputs.dtype)


class Encoder1DBlock(nn.Module):
  """Standard pre-norm Transformer encoder layer used inside Latent SDE."""

  mlp_dim: int
  num_heads: int
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None
  activation_fn: Callable[[Array], Array] = nn.gelu

  @nn.compact
  def __call__(self, inputs: Array) -> Array:
    if inputs.ndim != 3:
      raise ValueError(f"Expected 3D inputs, got {inputs.shape}.")
    x = nn.LayerNorm(dtype=self.dtype)(inputs)
    x = nn.MultiHeadDotProductAttention(
        num_heads=self.num_heads,
        dtype=self.dtype,
        precision=self.precision,
        kernel_init=nn.initializers.xavier_uniform(),
    )(x, x)
    x = x + inputs
    y = nn.LayerNorm(dtype=self.dtype)(x)
    y = MlpBlock(
        mlp_dim=self.mlp_dim,
        activation_fn=self.activation_fn,
        dtype=self.dtype,
        precision=self.precision,
    )(y)
    return y + x


class CoordinateDiffusionMLP(nn.Module):
  """Scalar-to-scalar MLP for strongly diagonal positive SDE diffusion.

  Uses Xavier initialization on hidden layers (avoiding zero-gradient dead
  hidden layers) and a smooth softplus floor `>= min_diffusion` so the Girsanov
  KL integrand `((mu_q - mu_p) / sigma)^2` is always well-conditioned.
  """

  hidden_size: int = 32
  num_hidden_layers: int = 2
  min_diffusion: float = 1e-2
  init_diffusion: float = 0.1
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(self, x: Array) -> Array:
    if self.hidden_size <= 0:
      raise ValueError(f"hidden_size must be positive, got {self.hidden_size}.")
    if self.min_diffusion <= 0.0:
      raise ValueError(
          f"min_diffusion must be positive, got {self.min_diffusion}."
      )
    if self.init_diffusion <= 0.0:
      raise ValueError(
          f"init_diffusion must be positive, got {self.init_diffusion}."
      )
    # x has shape (..., expanded_latent_size, 1).
    h = x
    for _ in range(self.num_hidden_layers):
      h = nn.Dense(
          self.hidden_size,
          kernel_init=nn.initializers.xavier_uniform(),
          bias_init=nn.initializers.zeros,
          dtype=self.dtype,
          precision=self.precision,
      )(h)
      h = nn.tanh(h)

    target = max(self.init_diffusion - self.min_diffusion, 1e-4)
    init_bias = float(target + np.log(-np.expm1(-target)))
    out = nn.Dense(
        1,
        kernel_init=nn.initializers.normal(stddev=1e-2),
        bias_init=nn.initializers.constant(init_bias),
        dtype=self.dtype,
        precision=self.precision,
    )(h)
    return jax.nn.softplus(out).squeeze(axis=-1) + self.min_diffusion


class LatentSDEDynamics(nn.Module):
  """Time-dependent Transformer drift + diagonal diffusion with Girsanov KL.

  Matches Paper Appendix G parameter count (`4,615,155` total for `width=48`,
  `depth=6`, `pooling_layers=(2, 4)`, `num_sde_layers=4`) when `mlp_dim=None`
  (defaults to `latent_dim`) and `use_time_embed=False`. With
  `use_time_embed=False`, `t` is encoded via a fixed zero-parameter log-spaced
  sinusoidal vector (avoiding `LayerNorm` cancellation of a constant token);
  with `use_time_embed=True`, `[t, sin(2*pi*t), cos(2*pi*t)]` is projected via
  a learned linear layer. When `enable_diffusion=False`, operates as a
  deterministic Latent Neural ODE ablation (zero diffusion and zero pathwise
  KL).
  """

  num_layers: int
  num_heads: int = 2
  mlp_dim: int | None = None
  diffusion_hidden_size: int = 32
  min_diffusion: float = 1e-2
  init_diffusion: float = 0.1
  enable_diffusion: bool = True
  use_time_embed: bool = False
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  def _drift_transformer(self, x: Array, latent_dim: int, name: str) -> Array:
    resolved_mlp_dim = latent_dim if self.mlp_dim is None else self.mlp_dim
    for lyr in range(self.num_layers):
      x = Encoder1DBlock(
          mlp_dim=resolved_mlp_dim,
          num_heads=self.num_heads,
          dtype=self.dtype,
          precision=self.precision,
          name=f"{name}_block_{lyr}",
      )(x)
    x = nn.LayerNorm(dtype=self.dtype, name=f"{name}_norm")(x)
    return nn.Dense(
        latent_dim,
        kernel_init=nn.initializers.zeros,
        bias_init=nn.initializers.normal(stddev=1e-6),
        dtype=self.dtype,
        precision=self.precision,
        name=f"{name}_out",
    )(x)

  @nn.compact
  def __call__(
      self,
      t: Array,
      aug_state: Array,
      context: Array,
      *,
      seq_len: int,
      latent_dim: int,
  ) -> tuple[Array, Array]:
    expanded_dim = seq_len * latent_dim
    if aug_state.ndim != 2 or aug_state.shape[-1] != expanded_dim + 1:
      raise ValueError(
          f"Expected aug_state shape (batch, {expanded_dim + 1}), got"
          f" {aug_state.shape}."
      )

    batch_size = aug_state.shape[0]
    z_flat = aug_state[:, :expanded_dim]
    z = z_flat.reshape((batch_size, seq_len, latent_dim))
    ctx = context.reshape((batch_size, seq_len, latent_dim))

    t_arr = jnp.asarray(t, dtype=self.dtype)
    if self.use_time_embed:
      t_feats = jnp.array(
          [t_arr, jnp.sin(2.0 * jnp.pi * t_arr), jnp.cos(2.0 * jnp.pi * t_arr)],
          dtype=self.dtype,
      ).reshape((1, 1, 3))
      t_token = nn.Dense(
          latent_dim,
          kernel_init=nn.initializers.xavier_uniform(),
          dtype=self.dtype,
          precision=self.precision,
          name="time_embed",
      )(t_feats)
      t_token = jnp.broadcast_to(t_token, (batch_size, 1, latent_dim))
    else:
      half = latent_dim // 2
      if half > 0:
        emb_dtype = jnp.promote_types(self.dtype, jnp.float32)
        t_emb = jnp.asarray(t, dtype=emb_dtype)
        # Cap at 16.0 rad/unit-time (below Nyquist 8*pi ~= 25.13 for
        # num_sde_steps >= 8) and evaluate trig in float32+ to avoid bfloat16
        # phase precision loss.
        freqs = jnp.exp(jnp.linspace(0.0, np.log(16.0), half, dtype=emb_dtype))
        angles = t_emb * freqs
        t_vec = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)
        if latent_dim % 2 == 1:
          t_vec = jnp.concatenate([t_vec, t_emb.reshape((1,))], axis=-1)
        t_vec = t_vec.astype(self.dtype)
      else:
        t_vec = t_arr.reshape((1,))
      t_token = jnp.broadcast_to(
          t_vec.reshape((1, 1, latent_dim)), (batch_size, 1, latent_dim)
      )

    x_post = jnp.concatenate([z, t_token, ctx], axis=-2)
    post_drift = self._drift_transformer(
        x_post, latent_dim=latent_dim, name="posterior_drift"
    )[:, :seq_len, :].reshape((batch_size, expanded_dim))

    if not self.enable_diffusion:
      zero_kl = jnp.zeros((batch_size, 1), dtype=self.dtype)
      return (
          jnp.concatenate([post_drift, zero_kl], axis=-1),
          jnp.zeros_like(aug_state),
      )

    x_prior = jnp.concatenate([z, t_token], axis=-2)
    prior_drift = self._drift_transformer(
        x_prior, latent_dim=latent_dim, name="prior_drift"
    )[:, :seq_len, :].reshape((batch_size, expanded_dim))

    diffusion = CoordinateDiffusionMLP(
        hidden_size=self.diffusion_hidden_size,
        num_hidden_layers=max(1, self.num_layers),
        min_diffusion=self.min_diffusion,
        init_diffusion=self.init_diffusion,
        dtype=self.dtype,
        precision=self.precision,
        name="diffusion_mlp",
    )(z_flat[..., None])

    # Pathwise Girsanov KL integrand: 0.5 * ||(mu_q - mu_p) / sigma||^2.
    kl_drift = 0.5 * jnp.sum(
        jnp.square((post_drift - prior_drift) / diffusion),
        axis=-1,
        keepdims=True,
    )

    aug_drift = jnp.concatenate([post_drift, kl_drift], axis=-1)
    aug_diffusion = jnp.concatenate(
        [diffusion, jnp.zeros((batch_size, 1), dtype=self.dtype)], axis=-1
    )
    return aug_drift, aug_diffusion


class _LearnedQ0Scale(nn.Module):
  """Learnable per-coordinate initial posterior std (Paper Eq. 29)."""

  init_scale: float

  @nn.compact
  def __call__(self, expanded_dim: int) -> Array:
    init_log_std = float(np.log(self.init_scale))
    log_std = self.param(
        "log_std_q0",
        nn.initializers.constant(init_log_std),
        (expanded_dim,),
        jnp.float32,
    )
    return jnp.exp(jnp.clip(log_std, -8.0, 2.0))


class LatentSDEProcessor(nn.Module):
  """Transformer Latent SDE/ODE bottleneck using pure-JAX Stratonovich solvers.

  Works cleanly for any `num_samples >= 1` without `distrax` or
  `flax.core.lift`, and returns `(z1_samples, aux)` with analytical diagonal
  Gaussian `kl_q0` and integrated Girsanov `kl_path`. Supports both stochastic
  Latent SDE (`enable_diffusion=True`) and deterministic Latent Neural ODE
  (`enable_diffusion=False`) ablations, plus optional learned initial posterior
  scale (`learn_q0_scale=True`, Paper Eq. 29).
  """

  num_samples: int
  num_sde_steps: int = 8
  num_layers: int = 2
  num_heads: int = 2
  mlp_dim: int | None = None
  diffusion_hidden_size: int = 32
  prior_scale: float = 0.1
  min_diffusion: float = 1e-2
  init_diffusion: float = 0.1
  sde_solver: str = "reversible_heun"
  enable_diffusion: bool = True
  learn_q0_scale: bool = False
  use_time_embed: bool = False
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  def setup(self) -> None:
    self.dynamics = LatentSDEDynamics(
        num_layers=self.num_layers,
        num_heads=self.num_heads,
        mlp_dim=self.mlp_dim,
        diffusion_hidden_size=self.diffusion_hidden_size,
        min_diffusion=self.min_diffusion,
        init_diffusion=self.init_diffusion,
        enable_diffusion=self.enable_diffusion,
        use_time_embed=self.use_time_embed,
        dtype=self.dtype,
        precision=self.precision,
    )
    if self.learn_q0_scale and self.enable_diffusion:
      self.q0_scale_module = _LearnedQ0Scale(init_scale=self.prior_scale)
    else:
      self.q0_scale_module = None

  def __call__(
      self, inputs: Array, rng: Array
  ) -> tuple[Array, dict[str, Array]]:
    if inputs.ndim != 3:
      raise ValueError(f"Expected 3D inputs, got {inputs.shape}.")
    if self.num_samples < 1:
      raise ValueError(
          "LatentSDEProcessor requires num_samples >= 1, got"
          f" {self.num_samples}."
      )
    if self.num_sde_steps <= 0:
      raise ValueError(
          f"num_sde_steps must be positive, got {self.num_sde_steps}."
      )
    if self.prior_scale <= 0.0:
      raise ValueError(f"prior_scale must be positive, got {self.prior_scale}.")
    if self.sde_solver not in ("reversible_heun", "euler_heun"):
      raise ValueError(
          f"Unsupported sde_solver: {self.sde_solver!r}. Expected"
          " 'reversible_heun' or 'euler_heun'."
      )

    batch_size, seq_len, latent_dim = inputs.shape
    expanded_dim = seq_len * latent_dim
    z_enc = inputs.reshape((batch_size, expanded_dim))

    z0_rng, dw_rng = jax.random.split(rng)

    kl_dtype = jnp.promote_types(self.dtype, jnp.float32)
    z_enc_kl = z_enc.astype(kl_dtype)
    if self.enable_diffusion:
      eps = jax.random.normal(
          z0_rng,
          (batch_size, self.num_samples, expanded_dim),
          dtype=self.dtype,
      )
      prior_scale_kl = jnp.asarray(self.prior_scale, dtype=kl_dtype)
      if self.q0_scale_module is not None:
        std_q0_raw = self.q0_scale_module(expanded_dim)[None, :]
        std_q0 = std_q0_raw.astype(self.dtype)
        z0_samples = z_enc[:, None, :] + std_q0[:, None, :] * eps
        std_q0_kl = std_q0_raw.astype(kl_dtype)
        prior_var = jnp.square(prior_scale_kl)
        q0_var = jnp.square(std_q0_kl)
        kl_q0 = 0.5 * jnp.sum(
            (q0_var + jnp.square(z_enc_kl)) / prior_var
            - 1.0
            + 2.0 * (jnp.log(prior_scale_kl) - jnp.log(std_q0_kl)),
            axis=-1,
        )
      else:
        z0_samples = z_enc[:, None, :] + self.prior_scale * eps
        kl_q0 = 0.5 * jnp.sum(jnp.square(z_enc_kl / prior_scale_kl), axis=-1)
    else:
      # Deterministic Latent Neural ODE: start at z_enc with zero KL.
      z0_samples = jnp.broadcast_to(
          z_enc[:, None, :], (batch_size, self.num_samples, expanded_dim)
      )
      kl_q0 = jnp.zeros((batch_size,), dtype=kl_dtype)

    expanded_batch = batch_size * self.num_samples
    z0_flat = z0_samples.reshape((expanded_batch, expanded_dim))
    ctx_flat = jnp.broadcast_to(
        z_enc[:, None, :], (batch_size, self.num_samples, expanded_dim)
    ).reshape((expanded_batch, expanded_dim))
    aug_z0 = jnp.concatenate(
        [z0_flat, jnp.zeros((expanded_batch, 1), dtype=self.dtype)], axis=-1
    )

    if self.is_initializing():
      _ = self.dynamics(
          jnp.array(0.0, dtype=self.dtype),
          aug_z0[:1],
          ctx_flat[:1],
          seq_len=seq_len,
          latent_dim=latent_dim,
      )
      zeros = jnp.zeros((batch_size,), dtype=jnp.float32)
      init_aux = {
          "kl_q0": zeros,
          "kl_path": zeros,
          "z0_mean": zeros,
          "z1_mean": zeros,
          "z1_std": zeros,
      }
      return (
          z0_samples.reshape(
              (batch_size, self.num_samples, seq_len, latent_dim)
          ),
          init_aux,
      )
    dynamics_vars = self.dynamics.variables

    if self.enable_diffusion:
      dw_z = sde_solvers.brownian_increments(
          dw_rng,
          self.num_sde_steps,
          (expanded_batch, expanded_dim),
          dtype=self.dtype,
      )
    else:
      dw_z = jnp.zeros(
          (self.num_sde_steps, expanded_batch, expanded_dim), dtype=self.dtype
      )
    dw_aug = jnp.concatenate(
        [
            dw_z,
            jnp.zeros(
                (self.num_sde_steps, expanded_batch, 1), dtype=self.dtype
            ),
        ],
        axis=-1,
    )

    def vector_field(t, state, dyn_vars, ctx):
      return self.dynamics.apply(
          dyn_vars, t, state, ctx, seq_len=seq_len, latent_dim=latent_dim
      )

    solver_fn = (
        sde_solvers.reversible_heun_solve
        if self.sde_solver == "reversible_heun"
        else sde_solvers.euler_heun_solve
    )

    aug_z1 = solver_fn(
        vector_field, aug_z0, 0.0, 1.0, dw_aug, dynamics_vars, ctx_flat
    )

    z1 = aug_z1[:, :expanded_dim].reshape(
        (batch_size, self.num_samples, seq_len, latent_dim)
    )
    kl_path = (
        aug_z1[:, -1].reshape((batch_size, self.num_samples)).mean(axis=-1)
    )

    z0_mean = jnp.abs(z_enc).mean(axis=-1)
    z1_mean = jnp.abs(z1).mean(axis=(1, 2, 3))
    if self.num_samples > 1 and self.enable_diffusion:
      z1_std = jnp.std(z1, axis=1).mean(axis=(1, 2))
    else:
      z1_std = jnp.zeros((batch_size,), dtype=self.dtype)

    aux = {
        "kl_q0": kl_q0.astype(jnp.float32),
        "kl_path": kl_path.astype(jnp.float32),
        "z0_mean": z0_mean.astype(jnp.float32),
        "z1_mean": z1_mean.astype(jnp.float32),
        "z1_std": z1_std.astype(jnp.float32),
    }
    return z1, aux


class NiLESClosure(nn.Module):
  """Multiscale Transformer + Latent SDE/ODE/Deterministic closure network.

  Maps per-element velocity representations `(batch, num_elements,
  num_channels)` to predicted per-element subgrid closure forcing of the same
  shape, along with auxiliary Latent SDE KL and diagnostic statistics.
  """

  width: int = 48
  depth: int = 6
  pooling_layers: tuple[int, ...] = (2, 4)
  pooling_kernel: int = 5
  pooling_stride_q: int = 4
  initial_kv_pooling_stride: int = 4
  num_initial_heads: int = 1
  # With `use_residuals=False` (and `train=False` or `dropout_rate=0.0`), the
  # permutation-equivariant decoder emits piecewise-constant outputs across
  # each `pooling_stride_q ** len(pooling_layers)` block.
  use_residuals: bool = True
  use_bias: bool = False
  pool_q_every_layer: bool = True
  dropout_rate: float = 0.0
  # Closure mode: `"sde"` (NiLES), `"ode"` (ODE), `"deterministic"` (MViT).
  mode: ClosureMode = "sde"
  # Latent SDE bottleneck configuration (`num_samples=0` forces deterministic).
  num_samples: int = 4
  mean_after_decoder: bool = True
  num_sde_steps: int = 8
  num_sde_layers: int = 2
  sde_num_heads: int = 2
  sde_mlp_dim: int | None = None
  diffusion_hidden_size: int = 32
  prior_scale: float = 0.1
  min_diffusion: float = 1e-2
  init_diffusion: float = 0.1
  sde_solver: str = "reversible_heun"
  learn_q0_scale: bool = False
  # `False`: fixed zero-parameter log-spaced sinusoidal encoding; `True`:
  # learned linear projection of `[t, sin(2*pi*t), cos(2*pi*t)]`.
  use_time_embed: bool = False
  return_samples: bool = False
  dtype: Any = jnp.float32
  precision: lax.Precision | None = None

  @nn.compact
  def __call__(
      self,
      inputs: Array,
      z_rng: Array,
      *,
      train: bool = False,
  ) -> tuple[Array, dict[str, Array]]:
    """Computes per-element subgrid closure forcing and auxiliary metrics."""
    if inputs.ndim != 3:
      raise ValueError(
          "Expected 3D inputs (batch, num_elements, num_channels), got"
          f" {inputs.shape}."
      )
    if self.width <= 0:
      raise ValueError(f"width must be positive, got {self.width}.")
    if self.depth < 0:
      raise ValueError(f"depth must be non-negative, got {self.depth}.")
    if self.num_samples < 0:
      raise ValueError(
          f"num_samples must be non-negative, got {self.num_samples}."
      )
    if self.mode not in ("sde", "ode", "deterministic"):
      raise ValueError(
          f"Unsupported mode {self.mode!r}; expected 'sde', 'ode', or"
          " 'deterministic'."
      )
    if not (0.0 <= self.dropout_rate < 1.0):
      raise ValueError(
          f"dropout_rate must lie in [0, 1), got {self.dropout_rate}."
      )
    dtype = jax.dtypes.canonicalize_dtype(self.dtype)
    x = jnp.asarray(inputs, dtype=dtype)
    batch_size = x.shape[0]
    out_channels = x.shape[-1]

    x = nn.Dense(
        self.width, dtype=dtype, precision=self.precision, name="embedding"
    )(x)
    encoded = AddPosEmbs(dtype=dtype, name="encoder_posembed")(x)

    aux: dict[str, Array] = {}
    effective_mode: ClosureMode = (
        "deterministic" if self.num_samples == 0 else self.mode
    )
    if self.return_samples and (
        self.depth == 0
        or effective_mode == "deterministic"
        or not self.mean_after_decoder
    ):
      raise ValueError(
          "return_samples=True requires depth > 0, mode in ('sde', 'ode') with"
          " num_samples > 0, and mean_after_decoder=True; got"
          f" depth={self.depth}, effective_mode={effective_mode!r},"
          f" mean_after_decoder={self.mean_after_decoder}."
      )
    decoded_samples: Array | None = None
    if self.depth > 0:
      x_enc, skips = MultiscaleEncoder(
          depth=self.depth,
          width=self.width,
          pooling_layers=self.pooling_layers,
          pooling_kernel=self.pooling_kernel,
          pooling_stride_q=self.pooling_stride_q,
          initial_kv_pooling_stride=self.initial_kv_pooling_stride,
          num_initial_heads=self.num_initial_heads,
          use_bias=self.use_bias,
          pool_q_every_layer=self.pool_q_every_layer,
          dropout_rate=self.dropout_rate,
          dtype=dtype,
          precision=self.precision,
          name="multiscale_encoder",
      )(encoded, train=train)

      decoder = MultiscaleDecoder(
          depth=self.depth,
          width=self.width,
          pooling_layers=self.pooling_layers,
          upsample_factor=self.pooling_stride_q,
          num_initial_heads=self.num_initial_heads,
          use_bias=self.use_bias,
          use_residuals=self.use_residuals,
          dropout_rate=self.dropout_rate,
          dtype=dtype,
          precision=self.precision,
          name="multiscale_decoder",
      )

      if effective_mode in ("sde", "ode"):
        eff_samples = self.num_samples if effective_mode == "sde" else 1
        z_samples, aux = LatentSDEProcessor(
            num_samples=eff_samples,
            num_sde_steps=self.num_sde_steps,
            num_layers=self.num_sde_layers,
            num_heads=self.sde_num_heads,
            mlp_dim=self.sde_mlp_dim,
            diffusion_hidden_size=self.diffusion_hidden_size,
            prior_scale=self.prior_scale,
            min_diffusion=self.min_diffusion,
            init_diffusion=self.init_diffusion,
            sde_solver=self.sde_solver,
            enable_diffusion=(effective_mode == "sde"),
            learn_q0_scale=self.learn_q0_scale,
            use_time_embed=self.use_time_embed,
            dtype=dtype,
            precision=self.precision,
            name="sde_processor",
        )(x_enc, z_rng)

        if self.mean_after_decoder:
          s_batch, s_num, s_len, s_dim = z_samples.shape
          z_batched = z_samples.reshape((s_batch * s_num, s_len, s_dim))
          skips_batched = {
              k: jnp.repeat(v, s_num, axis=0) for k, v in skips.items()
          }
          decoded_batched = decoder(z_batched, skips_batched, train=train)
          decoded_samples = decoded_batched.reshape((
              s_batch,
              s_num,
              decoded_batched.shape[1],
              decoded_batched.shape[2],
          ))
          x_dec = decoded_samples.mean(axis=1)
        else:
          x_dec = decoder(z_samples.mean(axis=1), skips, train=train)
      else:
        x_dec = decoder(x_enc, skips, train=train)

      decoder_out = x_dec
    else:
      decoder_out = encoded

    out_proj = nn.Dense(
        out_channels,
        dtype=dtype,
        precision=self.precision,
        kernel_init=nn.initializers.zeros,
        bias_init=nn.initializers.normal(stddev=1e-6),
        name="decoded_patches",
    )
    forcing = out_proj(decoder_out)

    if self.return_samples and decoded_samples is not None:
      aux["forcing_samples"] = out_proj(decoded_samples)

    zeros = jnp.zeros((batch_size,), dtype=jnp.float32)
    for key in ("kl_q0", "kl_path", "z0_mean", "z1_mean", "z1_std"):
      aux.setdefault(key, zeros)

    return forcing, aux
