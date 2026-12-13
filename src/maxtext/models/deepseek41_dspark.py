# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek-V4.1 DSpark speculative-decoding draft head (`mtp.*`).

DSpark is a 3-stage block-diffusion draft head attached to DeepSeek-V4.1-Flash:
  * Backbone layers listed in `ds41_dspark_target_layer_ids` (`[37, 38, 39]`) tap their
    post-engram, pre-attention hyper-connection stream mean (`[B, S, K * D]`).
  * Stage 0 projects that concatenated hidden state (`main_proj` -> `main_norm`) and builds a
    `block_size` draft canvas `[seed_token, NOISE, ..., NOISE]` using the tied backbone embedder.
  * Each stage runs sliding-window-only attention (`compress_ratio=0`, base RoPE without YaRN)
    with a per-stage KV ring buffer seeded from projected backbone hiddens and full bidirectional
    (non-causal) attention over all `block_size` draft tokens, plus mHC hyper-connections and
    a routed+shared MoE block (128 routed experts / top-3 in release, text-only `image_mask=None`).
  * The final stage applies `norm`, the tied backbone LM head in FP32, an unrolled `block_size`
    low-rank Markov head (`vocab -> markov_rank -> vocab`), and a confidence head consuming the
    pre-norm hidden state concatenated with the Markov embeddings.
"""

from typing import NamedTuple, Optional

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from maxtext.common.common_types import Array, Config, ShardMode
from maxtext.layers import attention_deepseek41
from maxtext.layers import deepseek41_quant
from maxtext.layers import moe
from maxtext.layers.initializers import NdInitializer, nd_dense_init
from maxtext.layers.linears import DenseGeneral
from maxtext.layers.normalizations import RMSNorm
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.models import deepseek41
from maxtext.utils import sharding


class DSparkCache(NamedTuple):
  """Per-stage sliding-window KV ring buffers for DSpark speculative drafting.

  Attributes:
    window_kv: `[num_stages, batch, sliding_window_size, head_dim]` cached RoPE'd KV latents.
  """

  window_kv: Array


class DSparkOutput(NamedTuple):
  """Outputs of one DSpark speculative draft step (`start_pos > 0`).

  Attributes:
    output_ids: `[batch, block_size + 1]` int32 token IDs (`[:, 0]` is the seed token).
    logits: `[batch, block_size, vocab_size]` float32 post-Markov draft logits.
    confidence: `[batch, block_size]` float32 per-draft-token confidence scores.
  """

  output_ids: Array
  logits: Array
  confidence: Array


def _explicit_axis_spec(arr: Array, axis: int, config: Config):
  """Returns the mesh axis spec of `arr` on `axis` under `ShardMode.EXPLICIT`, else `None`."""
  if config.shard_mode != ShardMode.EXPLICIT:
    return None
  spec = jax.typeof(arr).sharding.spec
  return spec[axis] if axis < len(spec) else None


def _explicit_sharding(mesh: Mesh, pspec: P, config: Config) -> NamedSharding | None:
  """Builds a `NamedSharding` under `ShardMode.EXPLICIT`, else returns `None`."""
  return NamedSharding(mesh, pspec) if config.shard_mode == ShardMode.EXPLICIT else None


def _disjoint_axis_spec(candidate_spec, used_spec):
  """Returns `candidate_spec` if non-None and disjoint from `used_spec`, else `None`."""
  if candidate_spec is None:
    return None
  cand = set(candidate_spec) if isinstance(candidate_spec, tuple) else {candidate_spec}
  used = set(used_spec) if isinstance(used_spec, tuple) else ({used_spec} if used_spec is not None else set())
  return candidate_spec if cand.isdisjoint(used) else None


def _reshard_if_explicit(arr: Array, mesh: Mesh, pspec: P, config: Config) -> Array:
  """Reshards `arr` to `pspec` only when `ShardMode.EXPLICIT` is active."""
  if config.shard_mode != ShardMode.EXPLICIT:
    return arr
  return jax.sharding.reshard(arr, NamedSharding(mesh, pspec))


def _sample_draft_token(
    step_logits: Array,
    temperature: float | Array,
    rng_key: Array | None,
) -> Array:
  """Samples one draft token per batch item: greedy when `temperature <= 0`, else Gumbel-max."""
  if rng_key is None:
    if isinstance(temperature, jax.core.Tracer):
      raise ValueError(
          "forward_dspark requires `rng_key` (or `static_argnames=('temperature',)` under jit) "
          "when `temperature` is traced."
      )
    if temperature <= 0.0:
      return jnp.argmax(step_logits, axis=-1).astype(jnp.int32)
    raise ValueError("rng_key must be provided to forward_dspark when temperature > 0.0.")
  temp_arr = jnp.asarray(temperature, dtype=jnp.float32)
  return jax.lax.cond(
      temp_arr <= 0.0,
      lambda _: jnp.argmax(step_logits, axis=-1).astype(jnp.int32),
      lambda _: jax.random.categorical(
          rng_key,
          step_logits.astype(jnp.float32) / jnp.where(temp_arr > 0.0, temp_arr, jnp.float32(1.0)),
          axis=-1,
      ).astype(jnp.int32),
      operand=None,
  )


class DeepSeek41DSparkAttention(attention_deepseek41.DeepSeek41Attention):
  """DSpark sliding-window-only attention with ring-buffer KV cache and bidirectional draft mask."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      quant: Optional[Quant] = None,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "normal"),
      *,
      rngs: nnx.Rngs,
  ):
    super().__init__(
        config=config,
        compress_ratio=0,
        is_kv_source=False,
        is_index_source=False,
        is_candidate_source=False,
        uses_candidates=False,
        quant=quant,
        kernel_init=kernel_init,
        rngs=rngs,
    )
    self.mesh = mesh
    self.q_norm.shard_mode = config.shard_mode
    self.kv_norm.shard_mode = config.shard_mode

  def _window_draft_attention(
      self,
      qf: Array,
      kf: Array,
      mask_sharded: Array,
      b_spec: str | None,
      h_spec: str | None,
  ) -> Array:
    """Computes bounded sliding-window draft attention (`block_size x (window_size + block_size)`)."""
    b, block_size = qf.shape[0], qf.shape[1]
    if block_size > self.window_size:
      raise ValueError(f"DSpark draft block_size ({block_size}) must not exceed window_size ({self.window_size}).")
    # qf/kf/probs are float32; HIGHEST prevents TPU MXU BF16 rounding under default precision.
    precision = jax.lax.Precision.HIGHEST if qf.dtype == jnp.float32 else jax.lax.Precision(self.config.matmul_precision)
    logits_sharding = _explicit_sharding(self.mesh, P(b_spec, h_spec, None, None), self.config)
    out_sharding = _explicit_sharding(self.mesh, P(b_spec, None, h_spec, None), self.config)
    logits = jnp.einsum("bshd,btd->bhst", qf, kf, precision=precision, out_sharding=logits_sharding) * self.softmax_scale
    logits = jnp.where(mask_sharded[:, None, None, :], logits, -jnp.inf)
    sink = jnp.broadcast_to(self.sinks[...].astype(jnp.float32)[None, :, None, None], (b, self.num_heads, block_size, 1))
    sink = _reshard_if_explicit(sink, self.mesh, P(b_spec, h_spec, None, None), self.config)
    probs = jax.nn.softmax(jnp.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
    return jnp.einsum("bhst,btd->bshd", probs, kf, precision=precision, out_sharding=out_sharding).astype(
        self.config.dtype
    )

  def __call__(
      self,
      x: Array,
      start_pos: int | Array,
      main_x: Array,
      window_kv_cache: Array,
      valid_cache_len: Array | None = None,
      decoder_segment_ids: Array | None = None,
      *,
      is_prefill: bool | None = None,
  ) -> tuple[Array, Array]:
    """Seeds the ring buffer (`start_pos == 0`) or runs one bidirectional draft attention step.

    Args:
      x: `[B, block_size, D]` normalized draft hidden states (unused during prefill seed).
      start_pos: Token position of `main_x[:, 0]`. `0` runs the prefill seed phase; `> 0` runs draft decode.
      main_x: `[B, S_main, D]` projected backbone hidden states (`S_main == 1` when `start_pos > 0`).
      window_kv_cache: `[B, win, head_dim]` ring-buffer cache for this stage.
      valid_cache_len: Optional `[B]` int32 per-batch contiguous cache-slot mask lengths
        (enables slots `[0, min(win, valid_cache_len[i]))` before ring-buffer wrap).
      is_prefill: Optional explicit phase override so `start_pos` may be traced during decode steps.

    Returns:
      `(out, new_window_kv_cache)`: `x` unchanged during prefill seed, else `[B, block_size, D]` output.
    """
    qd = deepseek41_quant.fp8_qdq if self.act_quant else (lambda t: t)
    if decoder_segment_ids is not None:
      raise ValueError(
          "DeepSeek41DSparkAttention operates on single-sequence speculative draft blocks; "
          "packed multi-segment decoder_segment_ids are not supported."
      )
    b, s_main, _ = main_x.shape
    win = self.window_size
    prefill = (start_pos == 0) if is_prefill is None else is_prefill
    pos_scalar = jnp.asarray(start_pos, dtype=jnp.int32)

    main_b_spec = _explicit_axis_spec(main_x, 0, self.config)
    cache_b_spec = _explicit_axis_spec(window_kv_cache, 0, self.config)
    main_x_r = _reshard_if_explicit(main_x, self.mesh, P(main_b_spec, None, None), self.config)
    main_positions = jnp.broadcast_to(
        (pos_scalar + jnp.arange(s_main, dtype=jnp.int32))[None, :],
        (b, s_main),
    )
    main_positions = _reshard_if_explicit(main_positions, self.mesh, P(main_b_spec, None), self.config)
    main_kv = qd(
        self.rotary_embedding(
            self.kv_norm(
                self.wkv(
                    qd(main_x_r), out_sharding=_explicit_sharding(self.mesh, P(main_b_spec, None, None), self.config)
                )
            ),
            main_positions,
            unsqueeze_dim=None,
        )
    )

    if prefill:
      try:
        concrete_start_pos = int(start_pos)
      except (jax.errors.ConcretizationTypeError, jax.errors.TracerIntegerConversionError):
        concrete_start_pos = 0
      if concrete_start_pos != 0:
        raise ValueError(
            f"DSpark prefill only supports start_pos == 0 (no chunked prefill), got start_pos={concrete_start_pos}."
        )
      main_kv_cached = _reshard_if_explicit(
          main_kv.astype(window_kv_cache.dtype), self.mesh, P(cache_b_spec, None, None), self.config
      )
      if s_main <= win:
        new_cache = window_kv_cache.at[:, :s_main].set(main_kv_cached)
      else:
        # Branch-free ring-buffer fill: places position p in [s_main - win, s_main) at slot (p % win),
        # including cutoff == 0 where jnp.roll(..., shift=0) is an exact no-op.
        cutoff = s_main % win
        new_cache = jnp.roll(main_kv_cached[:, -win:], shift=cutoff, axis=1)
      return x, new_cache

    if s_main != 1:
      raise ValueError(
          f"DSpark decode step (start_pos > 0) requires main_x.shape[1] == 1, got main_x.shape={main_x.shape}."
      )

    _, block_size, _ = x.shape
    main_kv_step = _reshard_if_explicit(
        main_kv[:, 0].astype(window_kv_cache.dtype), self.mesh, P(cache_b_spec, None), self.config
    )
    new_cache = window_kv_cache.at[:, pos_scalar % win].set(main_kv_step)
    x_b_spec = _explicit_axis_spec(x, 0, self.config)
    draft_positions = jnp.broadcast_to(
        (pos_scalar + 1 + jnp.arange(block_size, dtype=jnp.int32))[None, :],
        (b, block_size),
    )
    draft_positions = _reshard_if_explicit(draft_positions, self.mesh, P(x_b_spec, None), self.config)

    qr = self.q_norm(self.wq_a(qd(x), out_sharding=_explicit_sharding(self.mesh, P(x_b_spec, None, None), self.config)))
    q_h_spec = _disjoint_axis_spec(_explicit_axis_spec(self.wq_b.kernel[...], 1, self.config), x_b_spec)
    q_raw = self.wq_b(
        qd(qr),
        out_sharding=_explicit_sharding(self.mesh, P(x_b_spec, None, q_h_spec, None), self.config),
    )
    q = self.rotary_embedding(q_raw, draft_positions, unsqueeze_dim=-2)  # [B, block_size, H, D]
    draft_kv = qd(
        self.rotary_embedding(
            self.kv_norm(
                self.wkv(qd(x), out_sharding=_explicit_sharding(self.mesh, P(x_b_spec, None, None), self.config))
            ),
            draft_positions,
            unsqueeze_dim=None,
        )
    )  # [B, block_size, D]
    cache_for_kv = _reshard_if_explicit(new_cache.astype(draft_kv.dtype), self.mesh, P(x_b_spec, None, None), self.config)
    kv = jnp.concatenate([cache_for_kv, draft_kv], axis=1)  # [B, win + block_size, D]

    if valid_cache_len is None:
      cache_valid = jnp.broadcast_to(
          (jnp.arange(win, dtype=jnp.int32) < jnp.minimum(win, pos_scalar + 1))[None, :],
          (b, win),
      )
    else:
      if valid_cache_len.shape != (b,):
        raise ValueError(f"valid_cache_len must have shape ({b},), got {valid_cache_len.shape}.")
      cache_valid = jnp.arange(win, dtype=jnp.int32)[None, :] < jnp.minimum(
          win, valid_cache_len.astype(jnp.int32)[:, None]
      )
    cache_b_spec = _explicit_axis_spec(cache_valid, 0, self.config)
    draft_valid = _reshard_if_explicit(
        jnp.ones((b, block_size), dtype=jnp.bool_), self.mesh, P(cache_b_spec, None), self.config
    )
    mask = jnp.concatenate([cache_valid, draft_valid], axis=1)  # [B, win + block_size]

    qf = q.astype(jnp.float32)
    b_spec = _explicit_axis_spec(qf, 0, self.config)
    h_spec = _explicit_axis_spec(qf, 2, self.config)
    kf = _reshard_if_explicit(kv.astype(jnp.float32), self.mesh, P(b_spec, None, None), self.config)
    mask_sharded = _reshard_if_explicit(mask, self.mesh, P(b_spec, None), self.config)
    out = self._window_draft_attention(qf, kf, mask_sharded, b_spec, h_spec)

    out = self.rotary_embedding(out, draft_positions, unsqueeze_dim=-2, reverse=True)
    grouped_shape = (b, block_size, self.o_groups, (self.num_heads * self.head_dim) // self.o_groups)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      grouped_raw = jax.lax.reshape(
          out, grouped_shape, out_sharding=NamedSharding(self.mesh, P(b_spec, None, None, None))
      )
    else:
      grouped_raw = out.reshape(grouped_shape)
    grouped = qd(grouped_raw)
    flat_shape = (b, block_size, self.o_groups * self.o_lora_rank)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      oa_kernel = _reshard_if_explicit(
          self.o_a_proj.kernel[...].astype(grouped.dtype), self.mesh, P(None, None, None), self.config
      )
      o_a_out = jnp.einsum(
          "...gi,gio->...go",
          grouped,
          oa_kernel,
          precision=jax.lax.Precision(self.config.matmul_precision),
          out_sharding=NamedSharding(self.mesh, P(b_spec, None, None, None)),
      )
      o_a_flat = jax.lax.reshape(o_a_out, flat_shape, out_sharding=NamedSharding(self.mesh, P(b_spec, None, None)))
    else:
      o_a_out = self.o_a_proj(grouped)
      o_a_flat = o_a_out.reshape(flat_shape)
    out = self.o_b_proj(qd(o_a_flat), out_sharding=_explicit_sharding(self.mesh, P(b_spec, None, None), self.config))
    return out, new_cache


class DeepSeek41DSparkMarkovHead(nnx.Module):
  """Low-rank bigram/Markov logit bias head on the final DSpark stage."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "normal"),
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.vocab_size = config.vocab_size
    self.markov_rank = config.ds41_dspark_markov_rank
    # Direct nnx.Param (following DeepSeek41Engram) avoids Embed's hardcoded 3D output_axis_names
    # and sharding over small markov_rank.
    self.embed = nnx.Param(
        jax.nn.initializers.normal(stddev=0.02)(rngs.params(), (self.vocab_size, self.markov_rank), config.weight_dtype),
        out_sharding=("vocab_fsdp", None),
    )
    self.head = DenseGeneral(
        in_features_shape=self.markov_rank,
        out_features_shape=self.vocab_size,
        axis=-1,
        kernel_axes=(None, "vocab_fsdp"),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        quant=None,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        kernel_init=kernel_init,
        rngs=rngs,
    )

  def __call__(self, token_ids: Array) -> tuple[Array, Array]:
    """Computes `(logits_bias [B, V] fp32, markov_embed [B, R] dtype)` for 1D `token_ids [B]`."""
    b_spec = _explicit_axis_spec(token_ids, 0, self.config)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      embed_sharding = NamedSharding(self.mesh, P(b_spec, None))
      embed = self.embed[...].at[token_ids].get(out_sharding=embed_sharding)
    else:
      embed = jnp.take(self.embed[...], token_ids, axis=0)
    embed = embed.astype(self.config.dtype)

    head_kernel = _reshard_if_explicit(self.head.kernel[...], self.mesh, P(None, None), self.config)
    logits_sharding = _explicit_sharding(self.mesh, P(b_spec, None), self.config)
    logits_bias = jnp.einsum(
        "br,rv->bv",
        embed.astype(jnp.float32),
        head_kernel.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=logits_sharding,
    )
    return logits_bias, embed


class DeepSeek41DSparkConfidenceHead(nnx.Module):
  """FP32 confidence projection consuming pre-norm hidden states + Markov embeddings."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      kernel_init: NdInitializer = nd_dense_init(1.0, "fan_in", "normal"),
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.proj = DenseGeneral(
        in_features_shape=config.emb_dim + config.ds41_dspark_markov_rank,
        out_features_shape=1,
        axis=-1,
        kernel_axes=(None, None),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        quant=None,
        matmul_precision=config.matmul_precision,
        shard_mode=config.shard_mode,
        kernel_init=kernel_init,
        rngs=rngs,
    )

  def __call__(self, hidden: Array, markov_embed: Array) -> Array:
    """Projects `concat([hidden, markov_embed])` in FP32 to `[B, block_size]` confidence scores."""
    b_spec = _explicit_axis_spec(hidden, 0, self.config)
    hidden_r = _reshard_if_explicit(hidden, self.mesh, P(b_spec, None, None), self.config)
    markov_r = _reshard_if_explicit(markov_embed, self.mesh, P(b_spec, None, None), self.config)
    combined = jnp.concatenate([hidden_r, markov_r], axis=-1).astype(jnp.float32)
    proj_kernel = _reshard_if_explicit(self.proj.kernel[...].astype(jnp.float32), self.mesh, P(None, None), self.config)
    out_sharding = _explicit_sharding(self.mesh, P(b_spec, None, None), self.config)
    return jnp.einsum(
        "bsk,ko->bso",
        combined,
        proj_kernel,
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=out_sharding,
    ).squeeze(-1)


class DeepSeek41DSparkStage(nnx.Module):
  """One asymmetric stage (`stages_0`, `stages_1`, or `stages_2`) of `DeepSeek41DSparkBlock`."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      stage_id: int,
      num_stages: int,
      quant: Optional[Quant] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.stage_id = stage_id
    self.num_stages = num_stages
    self.hc_mult = config.mhc_expansion_rate
    self.norm_eps = config.normalization_layer_epsilon
    self.act_quant = deepseek41_quant.enabled(config)
    kernel_init = nd_dense_init(1.0, "fan_in", "normal")
    norm_kwargs = {
        "num_features": config.emb_dim,
        "dtype": config.dtype,
        "weight_dtype": config.weight_dtype,
        "epsilon": self.norm_eps,
        "shard_mode": config.shard_mode,
        "kernel_axes": ("norm",),
        "rngs": rngs,
    }

    if stage_id == 0:
      n_targets = len(config.ds41_dspark_target_layer_ids)
      self.main_proj = DenseGeneral(
          in_features_shape=n_targets * config.emb_dim,
          out_features_shape=config.emb_dim,
          axis=-1,
          kernel_axes=("embed_attn", None),
          dtype=config.dtype,
          weight_dtype=config.weight_dtype,
          quant=quant,
          matmul_precision=config.matmul_precision,
          shard_mode=config.shard_mode,
          kernel_init=kernel_init,
          rngs=rngs,
      )
      self.main_norm = RMSNorm(**norm_kwargs)

    self.pre_self_attention_layer_norm = RMSNorm(**norm_kwargs)
    self.post_self_attention_layer_norm = RMSNorm(**norm_kwargs)
    self.self_attention = DeepSeek41DSparkAttention(
        config=config, mesh=mesh, quant=quant, kernel_init=kernel_init, rngs=rngs
    )
    dspark_experts = config.ds41_dspark_n_routed_experts or config.num_experts
    dspark_topk = config.ds41_dspark_num_experts_per_tok or config.num_experts_per_tok
    self.mlp = moe.RoutedAndSharedMoE(
        config=config,
        mesh=mesh,
        kernel_init=kernel_init,
        kernel_axes=("embed", None),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        quant=quant,
        is_hash_routing=False,
        use_bias_vl=config.use_multimodal,
        num_experts=dspark_experts,
        num_experts_per_tok=dspark_topk,
        rngs=rngs,
    )
    deepseek41.init_hc_params(self, config.emb_dim, self.hc_mult, rngs)

    if stage_id == num_stages - 1:
      self.norm = RMSNorm(**norm_kwargs)
      self.markov_head = DeepSeek41DSparkMarkovHead(config=config, mesh=mesh, kernel_init=kernel_init, rngs=rngs)
      self.confidence_head = DeepSeek41DSparkConfidenceHead(config=config, mesh=mesh, kernel_init=kernel_init, rngs=rngs)

  def __call__(
      self,
      h: Array,
      pre_mix: Array,
      main_x: Array,
      start_pos: int | Array,
      window_kv_cache: Array,
      valid_cache_len: Array | None = None,
      forced_routed_experts: Array | None = None,
      *,
      is_prefill: bool | None = None,
  ) -> tuple[Array, Array, Array]:
    """Runs one DSpark stage; returns `(h, next_pre_mix, updated_window_kv_cache)`."""
    prefill = (start_pos == 0) if is_prefill is None else is_prefill
    if prefill:
      _, new_cache = self.self_attention(
          h,
          start_pos,
          main_x,
          window_kv_cache,
          valid_cache_len=valid_cache_len,
          is_prefill=True,
      )
      return h, pre_mix, new_cache

    residual = h
    attn_pre, attn_post, attn_comb = deepseek41.compute_hc_mixes(
        self,
        h,
        "hc_attn",
        hc_mult=self.hc_mult,
        norm_eps=self.norm_eps,
        sinkhorn_iters=self.config.ds41_hc_sinkhorn_iters,
        hc_eps=self.config.ds41_hc_eps,
    )
    x = self.pre_self_attention_layer_norm(deepseek41.DeepSeek41DecoderLayer.hc_pre(h, pre_mix))
    x, new_cache = self.self_attention(
        x,
        start_pos,
        main_x,
        window_kv_cache,
        valid_cache_len=valid_cache_len,
        is_prefill=False,
    )
    h = deepseek41.DeepSeek41DecoderLayer.hc_post(x, residual, attn_post, attn_comb)

    residual = h
    ffn_pre, ffn_post, ffn_comb = deepseek41.compute_hc_mixes(
        self,
        h,
        "hc_ffn",
        hc_mult=self.hc_mult,
        norm_eps=self.norm_eps,
        sinkhorn_iters=self.config.ds41_hc_sinkhorn_iters,
        hc_eps=self.config.ds41_hc_eps,
    )
    x = self.post_self_attention_layer_norm(deepseek41.DeepSeek41DecoderLayer.hc_pre(h, attn_pre))
    # Drafts are always text tokens: never apply vision bias_vl.
    b_spec = _explicit_axis_spec(x, 0, self.config)
    e_spec = _explicit_axis_spec(x, 2, self.config)
    # `uses_fused_wi`, not `config.fused_mlp`: the rollout may fuse wi_0/wi_1 in place (`rollout_fused_mlp`).
    fused_wi = self.mlp.shared_experts.uses_fused_wi
    wi = self.mlp.shared_experts.wi if fused_wi else self.mlp.shared_experts.wi_0
    mlp_spec = _disjoint_axis_spec(_explicit_axis_spec(wi.kernel[...], -1, self.config), b_spec)
    intermediate_pspec = P(b_spec, None, None, mlp_spec) if fused_wi else P(b_spec, None, mlp_spec)
    intermediate_sharding = _explicit_sharding(self.mesh, intermediate_pspec, self.config)
    out_sharding = _explicit_sharding(self.mesh, P(b_spec, None, e_spec), self.config)
    x, _, _ = self.mlp(
        x,
        intermediate_sharding=intermediate_sharding,
        out_sharding=out_sharding,
        forced_routed_experts=forced_routed_experts,
        image_mask=None,
    )
    x = _reshard_if_explicit(x, self.mesh, P(b_spec, None, e_spec), self.config)
    h = deepseek41.DeepSeek41DecoderLayer.hc_post(x, residual, ffn_post, ffn_comb)
    return h, ffn_pre, new_cache


class DeepSeek41DSparkBlock(nnx.Module):
  """Unscanned multi-stage DeepSeek-V4.1 DSpark speculative draft block (`mtp.0..{n-1}`)."""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      quant: Optional[Quant] = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.num_stages = config.ds41_dspark_num_layers
    self.block_size = config.ds41_dspark_block_size
    self.noise_token_id = config.ds41_dspark_noise_token_id
    self.hc_mult = config.mhc_expansion_rate
    self.act_quant = deepseek41_quant.enabled(config)
    for s in range(self.num_stages):
      setattr(
          self,
          f"stages_{s}",
          DeepSeek41DSparkStage(
              config=config,
              mesh=mesh,
              stage_id=s,
              num_stages=self.num_stages,
              quant=quant,
              rngs=rngs,
          ),
      )

  def init_cache(self, batch_size: int, dtype=None) -> DSparkCache:
    """Allocates zeroed per-stage KV ring buffers `[n_stages, B, win, head_dim]`."""
    cache_dtype = self.config.dtype if dtype is None else dtype
    shape = (self.num_stages, batch_size, self.config.sliding_window_size, self.config.head_dim)
    rules = sharding.get_logical_axis_rules() or self.config.logical_axis_rules
    batch_axes = sharding.batch_mesh_axes(self.mesh, rules=rules)
    batch_mesh_size = sharding.mesh_axes_size(self.mesh, batch_axes, label="DSparkCache.window_kv")
    if batch_axes and batch_size % batch_mesh_size == 0:
      raw_spec = sharding.logical_to_mesh_axes(("activation_batch",), self.mesh, rules=rules)
      batch_dim_spec = raw_spec.partitions[0] if (raw_spec and raw_spec.partitions) else None
      pspec = P(None, batch_dim_spec, None, None)
    else:
      pspec = P(None, None, None, None)
    cache_sharding = NamedSharding(self.mesh, pspec)
    window_kv = jnp.zeros(shape, dtype=cache_dtype)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      window_kv = jax.sharding.reshard(window_kv, cache_sharding)
    else:
      window_kv = jax.lax.with_sharding_constraint(window_kv, cache_sharding)
    return DSparkCache(window_kv=window_kv)

  def forward_embed(
      self,
      main_hidden: Array,
      input_ids: Array,
      token_embedder,
  ) -> tuple[Array, Array]:
    """Projects backbone `main_hidden` through stage 0 and constructs the `[B, block_size, hc, D]` draft canvas."""
    stage0 = getattr(self, "stages_0")
    qd = deepseek41_quant.fp8_qdq if self.act_quant else (lambda t: t)
    main_b_spec = _explicit_axis_spec(main_hidden, 0, self.config)
    main_hidden_r = _reshard_if_explicit(main_hidden, self.mesh, P(main_b_spec, None, None), self.config)
    main_x = stage0.main_norm(
        stage0.main_proj(
            qd(main_hidden_r),
            out_sharding=_explicit_sharding(self.mesh, P(main_b_spec, None, None), self.config),
        )
    )

    b = input_ids.shape[0]
    draft_input_ids = jnp.full((b, self.block_size), self.noise_token_id, dtype=jnp.int32)
    b_spec = _explicit_axis_spec(input_ids, 0, self.config)
    draft_input_ids = _reshard_if_explicit(draft_input_ids, self.mesh, P(b_spec, None), self.config)
    draft_input_ids = draft_input_ids.at[:, 0].set(input_ids.astype(jnp.int32))
    if self.config.shard_mode == ShardMode.EXPLICIT:
      embed_sharding = NamedSharding(self.mesh, P(b_spec, None, None))
      x = token_embedder.embedding[...].at[draft_input_ids].get(out_sharding=embed_sharding).astype(self.config.dtype)
    else:
      x = token_embedder(draft_input_ids)
    h = jnp.repeat(x[:, :, None, :], self.hc_mult, axis=2)
    return h, main_x

  def forward_head(
      self,
      h: Array,
      pre_mix: Array,
      input_ids: Array,
      lm_head_weight: Array,
      *,
      temperature: float = 0.0,
      rng_key: Array | None = None,
      forced_draft_ids: Array | None = None,
  ) -> DSparkOutput:
    """Applies tied LM head (FP32), sequential Markov head, and pre-norm confidence head."""
    last_stage = getattr(self, f"stages_{self.num_stages - 1}")
    # Confidence head consumes pre-norm hidden state `x`, while LM head consumes `last_stage.norm(x)`.
    x = deepseek41.DeepSeek41DecoderLayer.hc_pre(h, pre_mix)  # [B, block_size, D]
    x_norm = last_stage.norm(x)

    b_spec = _explicit_axis_spec(x_norm, 0, self.config)
    v_spec = _explicit_axis_spec(lm_head_weight, 1, self.config)
    keep_v_spec = _disjoint_axis_spec(v_spec, b_spec)
    # Reshard in native dtype before FP32 upcast and preserve disjoint vocab sharding.
    x_norm_r = _reshard_if_explicit(x_norm, self.mesh, P(b_spec, None, None), self.config).astype(jnp.float32)
    lm_w = _reshard_if_explicit(lm_head_weight, self.mesh, P(None, keep_v_spec), self.config).astype(jnp.float32)
    logits_sharding = _explicit_sharding(self.mesh, P(b_spec, None, keep_v_spec), self.config)
    logits = jnp.einsum(
        "bsd,dv->bsv",
        x_norm_r,
        lm_w,
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=logits_sharding,
    )
    logits = _reshard_if_explicit(logits, self.mesh, P(b_spec, None, None), self.config)

    if forced_draft_ids is not None and forced_draft_ids.shape != (input_ids.shape[0], self.block_size):
      raise ValueError(
          f"forced_draft_ids must have shape ({input_ids.shape[0]}, {self.block_size}), got {forced_draft_ids.shape}."
      )

    prev_token = _reshard_if_explicit(input_ids.astype(jnp.int32), self.mesh, P(b_spec), self.config)
    forced_ids = (
        None
        if forced_draft_ids is None
        else _reshard_if_explicit(forced_draft_ids.astype(jnp.int32), self.mesh, P(b_spec, None), self.config)
    )
    output_ids_list = [prev_token]
    updated_logits_list = []
    markov_embeds = []
    step_keys = jax.random.split(rng_key, self.block_size) if rng_key is not None else None
    for i in range(self.block_size):
      logits_bias, markov_embed = last_stage.markov_head(prev_token)
      step_logits = logits[:, i] + logits_bias
      updated_logits_list.append(step_logits)
      markov_embeds.append(markov_embed)
      if forced_ids is not None:
        next_token = forced_ids[:, i]
      else:
        next_token = _sample_draft_token(
            step_logits,
            temperature,
            None if step_keys is None else step_keys[i],
        )
      output_ids_list.append(next_token)
      prev_token = next_token

    output_ids = jnp.stack(output_ids_list, axis=1)
    logits_out = jnp.stack(updated_logits_list, axis=1)
    markov_embed_all = jnp.stack(markov_embeds, axis=1)
    confidence = last_stage.confidence_head(x, markov_embed_all)
    return DSparkOutput(output_ids=output_ids, logits=logits_out, confidence=confidence)

  def __call__(
      self,
      input_ids: Array,
      main_hidden: Array,
      start_pos: int | Array,
      dspark_cache: DSparkCache,
      *,
      token_embedder,
      lm_head_weight: Array,
      temperature: float = 0.0,
      rng_key: Array | None = None,
      forced_draft_ids: Array | None = None,
      valid_cache_len: Array | None = None,
      forced_routed_experts: Array | None = None,
      is_prefill: bool | None = None,
  ) -> tuple[DSparkOutput | None, DSparkCache]:
    """Mirrors reference `forward_spec`: returns `(None, cache)` on prefill, `(DSparkOutput, cache)` on decode."""
    if input_ids.ndim != 1:
      raise ValueError(f"DSpark input_ids must be 1D [batch], got shape {input_ids.shape}.")
    if dspark_cache.window_kv.shape[0] != self.num_stages:
      raise ValueError(
          f"dspark_cache.window_kv must have leading axis {self.num_stages}, got {dspark_cache.window_kv.shape}."
      )
    if forced_routed_experts is not None and forced_routed_experts.shape[0] != self.num_stages:
      raise ValueError(
          f"forced_routed_experts must have leading axis {self.num_stages}, got {forced_routed_experts.shape}."
      )

    h, main_x = self.forward_embed(main_hidden, input_ids, token_embedder)
    pre_mix = jnp.zeros(h.shape[:3], dtype=jnp.float32).at[..., 0].set(1.0)
    b_spec = _explicit_axis_spec(h, 0, self.config)
    pre_mix = _reshard_if_explicit(pre_mix, self.mesh, P(b_spec, None, None), self.config)

    prefill = (start_pos == 0) if is_prefill is None else is_prefill
    new_caches = []
    for s in range(self.num_stages):
      stage = getattr(self, f"stages_{s}")
      stage_fre = None if forced_routed_experts is None else forced_routed_experts[s]
      h, pre_mix, new_cache_s = stage(
          h,
          pre_mix,
          main_x,
          start_pos,
          dspark_cache.window_kv[s],
          valid_cache_len=valid_cache_len,
          forced_routed_experts=stage_fre,
          is_prefill=prefill,
      )
      new_caches.append(new_cache_s)

    updated_cache = DSparkCache(window_kv=jnp.stack(new_caches, axis=0))
    if prefill:
      return None, updated_cache
    output = self.forward_head(
        h,
        pre_mix,
        input_ids,
        lm_head_weight,
        temperature=temperature,
        rng_key=rng_key,
        forced_draft_ids=forced_draft_ids,
    )
    return output, updated_cache
