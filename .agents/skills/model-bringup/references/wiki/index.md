# Model Bring-up Wiki

Reusable troubleshooting playbooks distilled from legacy Flax MaxText model bring-ups (`src/maxtext/layers/`). Load only the page matching your active blocker to keep context lean; for `src/maxtext/m3/` pitfalls, see [model-bringup-m3/SKILL.md](../../../model-bringup-m3/SKILL.md).

---

## Topic Index

| Blocker / Symptom | Playbook | Summary | Verified |
| :--- | :--- | :--- | :--- |
| Compile-time or runtime TPU HBM OOM when running verification / training smoke tests (single TPU VMs or multi-host TPU clusters) | [hbm_verification.md](hbm_verification.md) | 3-stage escalation ladder ("unoptimizing" throughput for minimal chips/HBM: config/sharding flags $\to$ sub-layer remat $\to$ host-RAM expert streaming) | 2026-12 |
| Model missing from installed `transformers`, full-model FP32 weights exceed HBM, or BF16-vs-FP32 KL suspiciously high | [reference_parity.md](reference_parity.md) | Run the official upstream modeling file via an import overlay, gate FP32 parity with `forward_pass_logit_checker` on the CPU backend, and calibrate BF16 KL against the reference's own BF16 drift | 2026-12 |

## Wiki Protocol ("Read on Blocker, Distill on Wrap-up")

1. **Read on Blocker**: Consult the Topic Index above before inventing custom workarounds when hitting OOM, compilation, or storage bottlenecks.
2. **One Page = One Atomic Topic**: Each `.md` file covers a single problem class (target **40–80 lines**, hard cap **<= 100 lines**, **<= 5** non-baseline Reference Impact rows/page, **<= 15** topic pages total) using three sections:
   - **Symptom / When to Use**
   - **Action Ladder** (ordered from zero-code flags to code-level workarounds, with measured impact)
   - **Guardrails & Cleanup** (host DRAM/disk bounds and what must be gated or reverted before PR upload)
3. **Accumulate, Prune & Replace**: Merge new reusable workarounds into the matching page before creating a new file; replace, scope-qualify, or delete stale or conflicting entries and bump `Verified` (`YYYY-MM`).
4. **Distill on Wrap-up**: Follow [wiki_distillation.md](../wiki_distillation.md) after bring-up wrap-up (or in batch across `*_handover.md` files) to enforce the 4-gate filter, OSS sanitization, **propose-first human approval**, and **separate PR/commit** packaging (stage new files with `git add -f` in OSS git).
