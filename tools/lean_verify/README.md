# MaxText Lean 4 Translation Verification

Verifies whether a MaxText (JAX) port of a HuggingFace (PyTorch) model computes the same mathematical function as the reference, backed by execution replay against the real Python implementations.

- **Formal equivalence / refutation:** Where the two sides match, Lean 4 produces a machine-checked equivalence proof (`standard axioms only`). Where they differ, Lean produces a machine-checked counterexample pinpointing the exact diverging line and a candidate fix.
- **Execution replay:** Runs the frozen Lean models alongside real PyTorch (HF) and JAX (MaxText) code—including Pallas TPU kernels in CPU interpret mode—on fresh inputs seeded from the freeze hash, grounding formal proofs against actual executable code.
- **Anti-cheating gates & mutation checks:** Enforces side-by-side blindness, pinned source citations, axiom hygiene, and broken-copy mutation checks so a vacuous proof cannot pass.

## Pipeline Overview

```text
Pinned HF (PyTorch) & MaxText (JAX) sources
        │
        ▼
  [1] Lean Model Generation ──► HF.<Mod>.lean  +  MaxText.<Mod>.lean
        │                       (blind side-by-side transcription today;
        │                        pluggable deterministic JAX → Lean lowering next)
        ▼
  [2] Programmatic Gates    ──► blindness, pinned citations, schema, coverage
        │
        ▼
  [3] Execution Replay      ──► frozen Lean vs. real PyTorch/JAX & Pallas CPU-interpret
        │                       on fresh inputs seeded from the freeze hash
        ▼
  [4] Proof / Refutation    ──► Joint.<Mod>.lean (standard axioms only)
        │                       + broken-copy mutation check (checkers/mutants.py)
        ▼
   Machine-checked equivalence proof OR counterexample + candidate fix
```

Each stage is driven by `workflow/driver.py` (`workflow/stages.json`) and checked mechanically before the next stage unlocks. See `docs/METHOD.md` for the full methodology.

## Extensibility: Deterministic JAX → Lean Generation

The pipeline deliberately decouples **model generation** (Stage 1) from **verification** (Stages 2–4) at a narrow Lean 4 IR boundary (`Verify/Basic.lean`, `Verify/Prims.lean`, `Verify/ReplayCore.lean`):

- **Today (PR 1a):** `HF.<Mod>.lean` and `MaxText.<Mod>.lean` are produced via blind, citation-pinned transcription and validated against real PyTorch/JAX execution via `tools/replay.py`.
- **Future expansion:** A deterministic JAX-to-Lean generator (for example, lowering JAX `jaxpr` / StableHLO directly into `Verify.Prims` Lean terms) can plug directly into Stage 1 as a drop-in producer for `MaxText.<Mod>.lean`—eliminating transcription drift while reusing the same gates, execution replay, axiom hygiene, and equivalence proof engine unchanged.

## Prerequisites

- **Python >= 3.10** (standard library only for the driver, gates, and offline self-tests).
- **Lean 4.35.0** (optional; `lean` binary only—no Mathlib or `lake` needed). Download a release from `https://github.com/leanprover/lean4/releases` and set `export LEAN=/path/to/lean-4.35.0/bin/lean` (or put `lean` on `PATH`).
- **JAX (CPU)** (optional; for `make test-kernel` Pallas TPU interpret-mode replay).

## Quick Start

### 1. Offline Self-Tests (no Lean, no GPU/TPU)

```bash
make -C tools/lean_verify selftest
```

### 2. Offline Lean PASS + Broken-Copy Demo (~30s, needs `lean` 4.35.0)

```bash
LEAN=/path/to/lean-4.35.0/bin/lean make -C tools/lean_verify demo
```

Compiles the Lean foundations and verifies `Verify.Joint.Mlp`:

- `mlp_equiv`: machine-checked proof that MaxText `MlpBlock` equals HF SwiGLU MLP under `CfgMatch` (`standard axioms only`).
- `broken_gate_up_swap`: machine-checked refutation showing a swapped gate/up projection breaks equivalence.

### 3. Bit-Exact Lean Replay Round-Trip (~30s, needs `lean` 4.35.0)

```bash
LEAN=/path/to/lean-4.35.0/bin/lean make -C tools/lean_verify test-lean
```

Verifies bit-exact `Float` and `Rat` transfer between Lean and Python (`ReplayIO.dump2` and `Replay.jf`).

### 4. Pallas TPU Kernel Interpret-Mode Replay (CPU, needs JAX)

```bash
JAX_PLATFORMS=cpu LTV_REPLAY_PYTHON=$(which python3) make -C tools/lean_verify test-kernel
```

Runs JAX's Pallas TPU splash-attention kernel on CPU in interpret mode across a 4-case mask/segment switch matrix against a float64 reference, and confirms silent fallback detection.

### 5. Verify One Local MaxText Module (Auto-Discover HF Counterpart)

Works directly on your local MaxText working tree (including uncommitted modules):

```bash
python3 tools/lean_verify/auto_config.py \
  --mt src/maxtext/models/qwen3.py:Qwen3DecoderLayer \
  --run-dir /tmp/lean_run_qwen3_layer \
  --lean /path/to/lean-4.35.0/bin/lean
```

From there, drive the stages with an AI coding agent using `.agents/skills/lean-translation-verify/SKILL.md`, or manually via `workflow/driver.py next/prepare/submit`.

### 6. Full-Model Call-Graph Inventory

Mechanically closes the import/call graph from a model's entry points to produce `UNITS.tsv`, `ITEMS.tsv`, `MATRIX.tsv`, and a pinned `run_config.json`:

```bash
make -C tools/lean_verify inventory \
  CONFIG=<model>/inventory_config.json \
  OUT=<model>/inventory \
  RUN_CONFIG=<model>/run_config.json
```

## Layout

- `auto_config.py` — single-module HF counterpart auto-discovery and local-tree run initializer.
- `workflow/driver.py`, `workflow/stages.json`, `workflow/roles/*.md` — stage machine and role prompts.
- `gates/` — programmatic anti-cheating gates (blindness, citations, hygiene, schema, premise audit, coverage, matrix).
- `checkers/mutants.py` — broken-copy mutation checker.
- `tools/replay.py`, `tools/kernel_replay.py` — frozen Lean vs. real PyTorch/JAX and Pallas CPU-interpret execution replay.
- `tools/inventory.py`, `tools/translation_catalog.json` — full-model call-graph inventory and property matrix generator.
- `tools/compare_harness.py`, `tools/fetch_weights.py`, `tools/catching_test_template.py`, `tools/make_report.py`, `tools/permalinks.py` — numeric impact measurement, catching-test template, and `REPORT.md` generation.
- `lib/` — core helpers and pinned git source loader.
- `skill/templates/lean/` — Lean 4 math/tensor foundations, `ReplayCore.lean`, and MLP demo.
- `docs/METHOD.md` — full verification methodology read by every agent role.

