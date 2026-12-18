# Copyright 2026 Ant Group. All Rights Reserved.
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

"""Tokamax KDA dispatch and sequence-CP metadata shared with Gated DeltaNet."""

from __future__ import annotations

from collections.abc import Callable
import importlib

import jax.numpy as jnp


def disable_tokamax_kda_input_checks() -> None:
  """Turns tokamax KDA's `checkify.debug_check` on `beta` into a no-op (process-wide, idempotent).

  Why: the check binds an effectful `check` primitive (an `ErrorEffect`) inside the op, and JAX
  partial eval never rematerializes effectful equations. Inside `jax.checkpoint` (per-layer
  remat) that makes the op's whole forward "always run, always saved": its `remat_opt`
  residuals (the f32 head-first q/k/v/gate, beta, output, ...) and its output become saved
  activations regardless of the remat policy, and under `lax.scan` they are stacked over
  iterations. Without the effect, `remat_opt` behaves as intended (nothing saved under
  save-nothing remat). The check is debug-only (it does nothing unless the computation is
  `checkify`-ed), and MaxText always feeds a sigmoid `beta`, which is in [0, 1].
  """
  # The public op has no option to suppress this check during rematerialization.
  tokamax_kda_base = importlib.import_module("tokamax._src.ops.kda.base")

  if not hasattr(tokamax_kda_base, "_validate_beta"):
    # Fail loudly: silently attaching an unused attribute would leave the effect in place and defeat remat.
    raise RuntimeError(
        "tokamax KDA no longer defines `_src.ops.kda.base._validate_beta`; update "
        "`disable_tokamax_kda_input_checks` or set kda_tokamax_remat_safe=False."
    )
  if not getattr(tokamax_kda_base, "_maxtext_input_checks_disabled", False):
    tokamax_kda_base._validate_beta = lambda beta: None  # pylint: disable=protected-access
    tokamax_kda_base._maxtext_input_checks_disabled = True  # pylint: disable=protected-access


def get_kda_op() -> Callable[..., tuple[jnp.ndarray, jnp.ndarray | None]]:
  """Returns the public `tokamax.ops.kimi_delta_attention`, or raises."""
  try:
    return importlib.import_module("tokamax.ops").kimi_delta_attention
  except (ImportError, AttributeError) as e:
    raise ImportError("KDA needs a tokamax build with `tokamax.ops.kimi_delta_attention` (tokamax>=0.0.17).") from e


def get_cp_metadata_class() -> type:
  """Returns Tokamax KDA `ContextParallelMetadata`, or raises a clear `ImportError`."""
  # The public ops expose the compute kernels but no CP metadata constructor.
  # Resolve it only when sequence CP is requested, including in decoupled installs.
  for module_path in ("tokamax._src.ops.kda", "tokamax._src.ops.kda.cp_utils"):
    try:
      mod = importlib.import_module(module_path)
      return mod.ContextParallelMetadata
    except (ImportError, AttributeError):
      continue
  raise ImportError(
      "Sequence-parallel KDA/GDN requires a tokamax build providing "
      "`ContextParallelMetadata` (`tokamax._src.ops.kda.ContextParallelMetadata`)."
  )


def tokamax_chunk_kda(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    g: jnp.ndarray,
    beta: jnp.ndarray,
    scale: float | None = None,
    initial_state: jnp.ndarray | None = None,
    output_final_state: bool = False,
    a_log: jnp.ndarray | None = None,
    delta_time_bias: jnp.ndarray | None = None,
    use_gate_in_kernel: bool = False,
    use_qk_l2norm: bool = False,
    lower_bound: float | None = None,
    segment_ids: jnp.ndarray | None = None,
    max_num_segments: int | None = None,
    context_parallel_metadata: object | None = None,
    implementation: str = "mosaic",
    disable_input_checks: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray | None]:
  """KDA via tokamax, batch-first interface matching ``kernels.kda.chunk_kda``.

  Tokamax accepts ``[B, T]`` segment_ids natively so no B*T flatten
  or per-batch offset computation is needed.

  Args:
      q: [B, T, H, K] queries.
      k: [B, T, H, K] keys.
      v: [B, T, H, V] values.
      g: [B, T, H, K] raw gate values (activated in-kernel when
          ``use_gate_in_kernel=True``; otherwise already in log space).
      beta: [B, T, H] delta-rule mixing coefficient in [0, 1].
      scale: attention scale (default ``K ** -0.5``).
      initial_state: must be None for generic KDA.
      output_final_state: must be False for generic KDA.
      a_log: [H] per-head log decay-rate parameter. Required when
          ``use_gate_in_kernel=True``.
      delta_time_bias: [H*K] optional per-head, per-key-channel gate bias.
          Used only when ``use_gate_in_kernel=True``.
      use_gate_in_kernel: whether ``g`` is raw delta-time input that should
          be activated with ``a_log`` / ``delta_time_bias`` inside the kernel.
      use_qk_l2norm: whether to L2-normalize q/k on the last dim in-kernel.
      lower_bound: sigmoid lower bound in ``[-5, 0)`` for fused Mosaic gates.
          Pass pre-activated log decay with use_gate_in_kernel=False for softplus.
      segment_ids: [B, T] 1-based, 0=padding. Passed directly to tokamax.
      max_num_segments: static upper bound on varlen segments. Required when
          ``segment_ids`` is provided without ``initial_state``.
      context_parallel_metadata: optional ``tokamax ... ContextParallelMetadata``
          for context parallelism.
      implementation: Explicit Tokamax backend. Production uses Mosaic; tests
          can request the XLA recurrence without an automatic fallback.
      disable_input_checks: Disable the effectful beta check for rematerialization.

  Returns:
      (o, None) where o is [B, T, H, V].
  """
  # Input validation before the lazy import so the guards fire even on
  # installs without tokamax.
  if initial_state is not None:
    raise NotImplementedError("initial_state is not supported with tokamax backend")
  if output_final_state:
    raise NotImplementedError("output_final_state is not supported with tokamax backend")

  kimi_delta_attention = get_kda_op()
  if disable_input_checks:
    disable_tokamax_kda_input_checks()
  q_h, k_h, v_h, g_h, beta_h = (jnp.moveaxis(x, 2, 0) for x in (q, k, v, g, beta))

  o_h, _ = kimi_delta_attention(
      query=q_h,
      key=k_h,
      value=v_h,
      gate=g_h,
      beta=beta_h,
      a_log=a_log,
      delta_time_bias=delta_time_bias,
      scale=scale,
      segment_ids=segment_ids,
      use_gate_in_kernel=use_gate_in_kernel,
      use_qk_l2norm=use_qk_l2norm,
      lower_bound=lower_bound,
      max_num_segments=max_num_segments,
      implementation=implementation,  # "mosaic" resolves to the mosaic_tpu Pallas kernel
      context_parallel_metadata=context_parallel_metadata,
  )

  return jnp.moveaxis(o_h, 0, 2), None
