# Handover-to-Wiki Distillation Protocol

Distill verified, reusable troubleshooting playbooks from model bring-up handover documents (`{model_name}_handover.md`) into `.agents/skills/model-bringup/references/wiki/`. Follow this protocol at **Step 13** after bring-up wrap-up or on demand in standalone batch mode.

---

## 1. Trigger Modes

- **Mode A — Post-Bringup Wrap-up (Step 13)**: Run after Step 12 (`Handover Wrap-up` in [roadmap.md](roadmap.md), which follows Step 11 FLOPs, benchmarking, and roofline analysis if run) and before any optional [pr_cleanup.md](pr_cleanup.md). Inspect `{model_name}_handover.md` in the MaxText root directory.
- **Mode B — Standalone Batch Digest**: Run on demand when asked to distill one or more handover docs. Accept explicit file paths or a directory; default to scanning `*_handover.md` in the MaxText root directory.
  - **Idempotency**: Skip any handover whose Section 4 `Wiki Distillation` status is `DISTILLED` or `SKIPPED` unless the user explicitly asks to force re-distillation.
  - **Cross-Handover Consolidation**: Cluster duplicate or overlapping fixes across multiple handovers and emit a single consolidated diff against `references/wiki/`.

---

## 2. Inputs to Inspect

1. **Section 4 (`Bugs & Model-Specific Pitfalls`)**: Parse either the structured table (`Phase | Symptom / Blocker | Root Cause | Verified Fix & Impact | Reusable?`) or legacy unstructured bullet lists. Treat `Existing: <page.md>`, `New Topic`, `TBD`, and untagged legacy bullets as candidates; skip `One-off` entries unless cross-model applicability is clear.
2. **Sections 3.1–3.6 (`Working Log & Verification Evidence`)**: Scan CLI commands, environment variables (e.g., `LIBTPU_INIT_ARGS`), sharding/remat/offload recipes, and workarounds that resolved blockers during conversion, parity, training, or benchmarking even if omitted from Section 4.

---

## 3. Four-Gate Admission Filter

An item enters `references/wiki/` only when **all four gates** pass:

1. **Observable Trigger**: Concrete, reproducible symptom, error message, OOM failure, or numerical divergence that a future bring-up can match.
2. **Verified Evidence**: Before/after proof recorded in handover Section 3 or Section 4 (HBM delta, passing parity metric, resolved error, or verified command outcome). Reject speculative guesses or unverified workarounds.
3. **Current-Repo Symbol Check**: Verify every cited config flag, CLI option, and file path exists in the current MaxText checkout (`src/maxtext/configs/types.py`, `src/maxtext/configs/base.yml`, or actual modules under `src/maxtext/` and `tests/`). Update or drop renamed/removed symbols.
4. **Cross-Model Reusability**: Useful across multiple models or model families rather than tied to a single checkpoint.

**Always SKIP (do not distill into `references/wiki/`):**
- Typos, transient infrastructure/network flakes, or unverified hypotheses.
- Single-model architecture constants (e.g., one model's `rms_norm_eps`, `rope_theta`, or `vocab_size`); keep those in model configs (`src/maxtext/configs/models/{model_name}.yml`) and `{model_name}_handover.md` Section 1 (using [roadmap.md](roadmap.md) Section 3 as the config source registry).
- MaxText `m3`-only pitfalls (`src/maxtext/m3/`, `use_m3_model=True`); handle those in manual PRs to [model-bringup-m3/SKILL.md](../../model-bringup-m3/SKILL.md).
- **Never auto-edit [SKILL.md](../SKILL.md) "Critical Gotchas"**: Critical Gotchas hold universal bring-up invariants and require deliberate manual updates.

---

## 4. Merge-vs-Create & Lifecycle Governance

1. **Check [wiki/index.md](wiki/index.md) First (Merge Before Create)**: If an existing topic playbook covers the problem class, merge into its `Action Ladder` (ordered zero-code config/CLI flags -> code-level workarounds) or `Reference Impact` table instead of creating a new file.
2. **Create an Atomic Playbook**: Only when no existing page matches, create `references/wiki/<snake_case>.md` matching the exact 3-section structure of [wiki/hbm_verification.md](wiki/hbm_verification.md):
   - `## Symptom / When to Use`
   - `## Action Ladder` (ordered zero-code flags -> code-level workarounds, with optional `### Reference Impact` table)
   - `## Guardrails & Cleanup` (host DRAM/disk bounds; gate any verification-only code changes behind default-off flags so `tests/integration/hlo_diff_test.py` and default MFU remain unaffected, or revert them during cleanup)
   Register the new page in [wiki/index.md](wiki/index.md) with `Verified` set to the current `YYYY-MM`.
3. **Hard Anti-Bloat Caps**:
   - **Page length**: Target **40–80 lines**; hard cap **<= 100 lines**. Compress redundant prose or split into two focused atomic topics before exceeding 100 lines.
   - **Impact tables**: Cap `Reference Impact` tables at **<= 5 non-baseline rows** per page; keep representative/frontier entries and prune superseded rows.
   - **Total wiki size**: Cap `references/wiki/` at **<= 15 topic pages**; consolidate overlapping topics before adding beyond 15.
4. **Conflict, Drift & Staleness Resolution**:
   - When a verified finding contradicts an existing page, inspect current repository code and **replace** obsolete steps in-place, **scope-qualify** version/hardware/architecture differences, or **delete** dead flags/workarounds.
   - Bump the page's `Verified` (`YYYY-MM`) column in [wiki/index.md](wiki/index.md) whenever a page is updated or re-verified.

---

## 5. Public / OSS Sanitization Checklist

Every file under `.agents/skills/model-bringup/` is published openly. Before proposing any diff, verify:
- **Model anonymization**: Only publicly released model names may appear. Anonymize unreleased, confidential, or partner models to a generic architecture class (e.g., "a dense 70B model" or "a 256-expert sparse MoE").
- **Zero private metadata**: Strip internal or private URLs, issue/ticket/review/job IDs, private cloud buckets or project names, personal usernames, local machine paths, credentials/tokens, and non-public internal-only tools or flags.
- **Public reproducibility**: Every cited flag, command, and file path must be valid in a standard public MaxText checkout.

---

## 6. Propose-First Approval Gate & Separate PR Packaging

1. **Propose First (Default)**: Never silently edit `references/wiki/` during a model bring-up run. Output:
   - **Triage Table**: `Item | Action (MERGE / CREATE / SKIP) | Target | Evidence & Gate Result`
   - **Sanitization Check**: Confirm every rule in Section 5 passed (and list any redactions applied).
   - **Proposed Diff**: Exact unified diff against `references/wiki/`.
   Wait for explicit human confirmation before writing any file. Write directly without a second prompt only if the user explicitly pre-approved direct edits in standalone Mode B batch mode.
2. **Separate PR / Commit Rule**: Land approved `references/wiki/` updates in a **separate standalone PR/commit**, never mixed into a model bring-up PR — even when `pr_cleanup=false` (the default).
3. **OSS `.gitignore` Staging Reminder**: Because `.agents/` is listed in `.gitignore`, standard `git status` and `git add` silently drop newly created files. Stage every new wiki page explicitly:
   ```bash
   git add -f .agents/skills/model-bringup/references/wiki/<topic>.md
   ```
   Verify all relative Markdown links across `references/wiki/` resolve before pushing.
4. **Stamp Handover Status**: Update `- **Wiki Distillation**:` in `{model_name}_handover.md` Section 4:
   - `PROPOSED (<YYYY-MM-DD>)` when the diff is proposed awaiting approval or separate PR creation.
   - `DISTILLED (<page.md>, <YYYY-MM-DD>)` (comma-separated pages if multiple) once approved and applied.
   - `SKIPPED (no reusable pitfalls)` when no item passes Section 3 (no wiki diff needed).

### Expected Proposal Format

```markdown
### Wiki Distillation Triage
| Item | Action | Target | Evidence & Gate Result |
| :--- | :--- | :--- | :--- |
| <short pitfall title> | MERGE / CREATE / SKIP | <page.md or N/A> | <Sec 3/4 proof + verified symbols, or skip reason> |

### OSS Sanitization Check
- Model anonymization: PASS (list anonymized names, or none)
- Private metadata & non-public tools stripped: PASS (list redactions, or none)
- Public reproducibility verified: PASS

### Proposed Diff
<unified diff against references/wiki/ — awaiting human approval before writing>
```
