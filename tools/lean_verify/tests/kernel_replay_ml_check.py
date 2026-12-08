"""ML-environment half of tests/test_kernel_replay.py (run with the replay Python; imports jax).

Runs jax's own Pallas TPU splash-attention kernel on CPU through `kernel_replay.interpret` for every case of a
small switch matrix (mask kind x number of segments), compares each against a float64 NumPy reference with the
same mask semantics, and checks that the harness notices (a) a reference that ignores an argument and (b) a call
that runs no kernel. Prints one JSON line with the results.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import kernel_replay as kr  # noqa: E402

S, H, D, BLOCK, WINDOW = 256, 2, 32, 128, 48


def reference(q, k, v, seg, mask_kind, use_segments=True):
  """float64 attention with the mask predicate: causal (k <= q) or local (q - WINDOW < k <= q), same segment."""
  qi = np.arange(S)[:, None]
  ki = np.arange(S)[None, :]
  allowed = ki <= qi
  if mask_kind == "local":
    allowed &= ki > qi - WINDOW
  if use_segments:
    allowed &= seg[:, None] == seg[None, :]
  s = np.einsum("hqd,hkd->hqk", q, k)
  s = np.where(allowed, s, -np.inf)
  p = np.exp(s - np.max(s, axis=-1, keepdims=True))
  p /= np.sum(p, axis=-1, keepdims=True)
  return np.einsum("hqk,hkd->hqd", p, v)


def kernel(q, k, v, seg, mask_kind):
  """Run JAX Pallas TPU splash-attention kernel."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk  # pylint: disable=import-outside-toplevel
  from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm  # pylint: disable=import-outside-toplevel

  one = sm.CausalMask((S, S)) if mask_kind == "causal" else sm.LocalMask((S, S), (WINDOW - 1, 0), offset=0)
  bs = sk.BlockSizes(
      block_q=BLOCK,
      block_kv=BLOCK,
      block_kv_compute=BLOCK,
      block_q_dkv=BLOCK,
      block_kv_dkv=BLOCK,
      block_kv_dkv_compute=BLOCK,
      block_q_dq=BLOCK,
      block_kv_dq=BLOCK,
  )
  f = sk.make_splash_mha(mask=sm.MultiHeadMask([one] * H), head_shards=1, q_seq_shards=1, block_sizes=bs)
  segj = jnp.asarray(seg, jnp.int32)
  return f(*(jnp.asarray(x, jnp.float32) for x in (q, k, v)), segment_ids=sk.SegmentIds(segj, segj))


def main():
  rng = np.random.default_rng(0)
  results = []
  for case in kr.cases({"mask": ["causal", "local"], "segments": [1, 3]}):
    q, k, v = (rng.standard_normal((H, S, D)) for _ in range(3))
    seg = np.repeat(np.arange(case["segments"]), -(-S // case["segments"]))[:S]
    with kr.interpret() as run:
      out = np.asarray(kernel(q, k, v, seg, case["mask"]), dtype=np.float64)
    run.require_kernel()
    rows = kr.boundary_rows(S, edges=[WINDOW] + [int(i) for i in np.flatnonzero(np.diff(seg)) + 1], blocks=[BLOCK])
    got = np.asarray(kr.rows2d(out.transpose(1, 0, 2), rows))  # (rows, H*D), rows = query positions
    ref = np.asarray(kr.rows2d(reference(q, k, v, seg, case["mask"]).transpose(1, 0, 2), rows))
    blind = np.asarray(kr.rows2d(reference(q, k, v, seg, case["mask"], use_segments=False).transpose(1, 0, 2), rows))
    results.append(
        {
            "case": kr.case_name(case),
            "grid_points": run.grid_points,
            "rows": len(rows),
            "max_abs": float(np.max(np.abs(got - ref))),
            "max_abs_vs_reference_ignoring_segments": float(np.max(np.abs(got - blind))),
        }
    )
  with kr.interpret() as run:  # no kernel inside: require_kernel must refuse
    np.asarray(reference(*(rng.standard_normal((H, S, D)) for _ in range(3)), np.zeros(S), "causal"))
  try:
    run.require_kernel()
    fallback_detected = False
  except RuntimeError:
    fallback_detected = True
  print(json.dumps({"cases": results, "fallback_detected": fallback_detected}))


if __name__ == "__main__":
  main()
