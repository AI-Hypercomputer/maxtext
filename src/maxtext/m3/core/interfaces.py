# Copyright 2023–2027 Google LLC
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

"""Shared model output and forward-pass contract for `m3` causal language models.

Every `m3` language model family remains self-contained in its own directory,
but conforms to this contract so shared drivers (`M3Trainer`,
`m3/train/loop.py`,
offline CPU AOT compilation) can run any model without per-family adapters:

* Forward pass:
  `(inputs, positions=None, segment_ids=None, *, targets=None, weights=None,
  extras=None, return_logits=True, deterministic=True) -> CausalLMOutput`
* Output-head projection for vocabulary-tiled cross-entropy:
  `apply_output_head(hidden_states) -> logits`
* Optional parameter-freeze mask:
  `trainable_mask(params) -> bool PyTree` (defaults to all-`True`)
"""

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any

from flax import nnx
import jax


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CausalLMOutput:
  """Standard output PyTree returned by `m3` causal language models.

  All fields are registered as JAX PyTree data children so `CausalLMOutput`
  passes cleanly through `jax.jit`, `jax.value_and_grad`, `jax.vmap`,
  `jax.eval_shape`, and `NamedSharding` / `PartitionSpec` tree transforms.

  Attributes:
    logits: Vocabulary logits of shape `[batch, seq_len, vocab_size]`, or `None`
      when `return_logits=False` (e.g., vocabulary-tiled cross-entropy).
    hidden_states: Final pre-head hidden states of shape `[batch, seq_len,
      hidden_size]` (for vocabulary-tiled cross-entropy or multi-token
      prediction), or `None`.
    aux_loss: Scalar `float32` weighted auxiliary loss (e.g., MoE load-balancing
      and/or multi-token prediction loss) folded into the primary training loss,
      or `None`.
    aux_metrics: Auxiliary scalar metrics (e.g., unweighted MoE LB loss, router
      entropy, MTP loss) logged alongside the primary loss.
  """

  logits: jax.Array | None = None
  hidden_states: jax.Array | None = None
  aux_loss: jax.Array | None = None
  aux_metrics: dict[str, jax.Array] = dataclasses.field(default_factory=dict)


class CausalLM(nnx.Module, abc.ABC):
  """Abstract base contract for `m3` causal language models.

  Subclasses implement `__call__` (returning `CausalLMOutput`) and
  `apply_output_head` (used by vocabulary-tiled cross-entropy when
  `return_logits=False`). Models with frozen parameters override
  `trainable_mask`; models whose parameters are all trainable inherit the
  default all-`True` mask.
  """

  @abc.abstractmethod
  def __call__(
      self,
      inputs: jax.Array,
      positions: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
      *,
      targets: jax.Array | None = None,
      weights: jax.Array | None = None,
      extras: Mapping[str, jax.Array] | None = None,
      return_logits: bool = True,
      deterministic: bool = True,
  ) -> CausalLMOutput:
    """Runs the causal language model forward pass.

    Args:
      inputs: Input token IDs of shape `[batch, seq_len]`.
      positions: Optional token positions of shape `[batch, seq_len]` (or
        `[batch, seq_len, 3]` for multimodal M-RoPE).
      segment_ids: Optional packed-sequence document IDs of shape `[batch,
        seq_len]` (`0` = padding, `1+` = document ID).
      targets: Optional next-token target IDs of shape `[batch, seq_len]`, used
        by architectures with internal MTP heads when computing `aux_loss`.
      weights: Optional `float32` per-token loss mask of shape `[batch,
        seq_len]` (`0.0` = ignore, `1.0` = include), used alongside `targets`
        for internal MTP objectives.
      extras: Optional auxiliary input mapping (e.g., multimodal image/video
        tensors and grid metadata).
      return_logits: When `True`, populates `CausalLMOutput.logits`. When
        `False`, skips the full vocabulary projection and returns
        `hidden_states` for vocabulary-tiled cross-entropy via
        `apply_output_head`.
      deterministic: When `True`, disables stochastic layers such as dropout.

    Returns:
      A `CausalLMOutput` PyTree.
    """

  @abc.abstractmethod
  def apply_output_head(
      self,
      hidden_states: jax.Array,
  ) -> jax.Array:
    """Projects pre-head `hidden_states` to vocabulary logits.

    Encapsulates final normalization (when not already applied in the decoder),
    tied `token_embedder` vs. untied `lm_head` projection, logit soft-capping,
    and logit scaling so vocabulary-tiled cross-entropy can project one chunk
    at a time without family-specific logic and match `self(...).logits`.

    Note: Models that opt into Tokamax fused linear cross-entropy via
    `SUPPORTS_DEFER_LM_HEAD_TO_LOSS = True` must return post-norm
    `hidden_states` and use a plain, bias-free `self.lm_head` projection with
    no logit soft-capping or scaling, because fused CE passes `hidden_states`
    and `model.lm_head.kernel[...]` directly to `linear_cross_entropy`
    (bypassing `apply_output_head`).

    Args:
      hidden_states: Pre-head hidden states of shape `[..., hidden_size]`.

    Returns:
      Vocabulary logits of shape `[..., vocab_size]`.
    """

  def logits_from_hidden_states_for_vocab_tiling(
      self,
      hidden_states: jax.Array,
      deterministic: bool = True,
      model_mode: Any = None,
      **kwargs: Any,
  ) -> jax.Array:
    """Legacy MaxText vocabulary-tiling entry point delegating to `apply_output_head`."""
    del deterministic, model_mode, kwargs
    return self.apply_output_head(hidden_states)

  def trainable_mask(self, params: Any) -> Any:
    """Returns a boolean PyTree matching `params` (`True` = trainable, `False` = frozen).

    Defaults to all-`True`. Override in models that contain frozen parameters
    (e.g., auxiliary indexers or `RouterBias` states updated outside the
    optimizer) so `BaseTrainingEngine` can exclude them from optimizer updates
    and weight decay while keeping flat `opt_state` when all parameters are
    trainable.
    """
    return jax.tree.map(lambda _: True, params)
