---
name: lean-translation-verify
description: Run Lean 4 formal translation verification between a MaxText (JAX) module or full model and its HuggingFace (PyTorch) counterpart using tools/lean_verify.
---

# Lean 4 Translation Verification for MaxText

Use this skill when verifying that a MaxText (JAX) model module computes the same mathematical function as its HuggingFace (PyTorch) reference.

> **Important:** Do **not** stop just because existing parity unit tests pass. Existing MaxText tests often use loose tolerances (e.g., `atol=2e-2`) or omit input paths (multi-frame video, packed rows) and can miss real mathematical bugs. Always complete the Lean stage loop through `prove` / `report`.

## Prerequisites & Live Replay Environment

- `lean` 4.35.0 on `PATH` (or pass `--lean /path/to/lean-4.35.0/bin/lean` / set `LEAN`).
- For live PyTorch/JAX execution replay (`replay`, `replay_fixed`), export:

```bash
export LTV_REPLAY_PYTHON="$(which python3)"
export LTV_REPLAY_PYTHONPATH="$PWD/src:$PWD"
export LTV_MAXTEXT_ROOT="$PWD"
```

## 1. Initialize a Run

### Option A: Single Module (local or uncommitted)

Point `tools/lean_verify/auto_config.py` at any local (even uncommitted) MaxText `file.py:ClassName`:

```bash
python3 tools/lean_verify/auto_config.py \
  --mt src/maxtext/models/<file>.py:<ClassName> \
  --run-dir /tmp/lean_run_<name> \
  --lean "${LEAN:-lean}"
```

`auto_config.py` automatically locates the matching HuggingFace `transformers` counterpart (pass `--hf <rel_path>:<Symbol>` or `--hf-root <dir>` to override), hashes the local working-tree files, and runs `workflow/driver.py init`.


### Option B: Full Model (call-graph inventory)

Create an inventory config pointing at the MaxText model YAML and HuggingFace model directory, then run `inventory.py` and `driver.py init`:

```bash
make -C tools/lean_verify inventory \
  CONFIG=/tmp/<model>_inv_cfg.json \
  OUT=/tmp/<model>_inv \
  RUN_CONFIG=/tmp/<model>_inv/run_config.json

python3 tools/lean_verify/workflow/driver.py init \
  --config /tmp/<model>_inv/run_config.json \
  --run /tmp/lean_run_<model> \
  --lean "${LEAN:-lean}"
```

`inventory.py` statically closes the import/call graph across both repositories and writes `UNITS.tsv`, `ITEMS.tsv`, `MATRIX.tsv`, `SOURCES.json`, and the pinned `run_config.json`.

## 2. Drive the Stage Machine to Completion

Inspect what stage is next:

```bash
python3 tools/lean_verify/workflow/driver.py next --run /tmp/lean_run_<name>
```

Loop until `driver.py status --run /tmp/lean_run_<name>` reports `NEXT done`:

1. **For mechanical stages** (`freeze`, `replay_fixed`, `mutants`, `report`, `done`):

   ```bash
   python3 tools/lean_verify/workflow/driver.py auto --run /tmp/lean_run_<name>
   ```

2. **For agent stages** (`scope`, `hf`, `mt`, `statement`, `replay`, `prove`, `triage`, `fix`, `prove_fixed`, `numeric`, `testgap`, `coverage_feedback`):
   - **Prepare** the isolated workspace and `TASK.md`:

     ```bash
     python3 tools/lean_verify/workflow/driver.py prepare --run /tmp/lean_run_<name> --stage <stage>
     ```

   - **Execute `<workspace>/TASK.md`** and write every required hand-in file into `<workspace>/out/`:
     - *If you can spawn subagents (preferred for strict blindness):* spawn a fresh subagent per stage with only `<workspace>/TASK.md` and `<workspace>` as context, and pass its tool log to `submit`.
     - *If you are running as a single agent (no subagent tool):* execute `<workspace>/TASK.md` directly yourself! Read **only** the files inside `<workspace>/` allowed by `TASK.md` (for `hf`, only `<workspace>/sources/hf/`; for `mt`, only `<workspace>/sources/mt/`; for `statement`/`prove`, only Lean/JSON files in `<workspace>/`), write all required outputs into `<workspace>/out/`, and write a tool log **outside** `<workspace>` (e.g., `/tmp/ltv_logs/<stage>_r<round>.jsonl`) with one JSON line per file read:
       ```json
       {"tool":"read","path":"<workspace>/sources/hf/path/to/file.py"}
       ```
       Never place the tool log inside `<workspace>/` (the blindness gate rejects untracked files in `<workspace>/`).
   - **Submit** so all programmatic gates run:

     ```bash
     python3 tools/lean_verify/workflow/driver.py submit \
       --run /tmp/lean_run_<name> --stage <stage> --tool-log /tmp/ltv_logs/<stage>_r<round>.jsonl
     ```

   - If `submit` prints `REVISE` with gate findings, run `prepare` again for the next round, fix every listed finding in the new `<workspace>/out/`, and re-run `submit` until it prints `PASS`.

## 3. Reading Results

- Check overall progress: `python3 tools/lean_verify/workflow/driver.py status --run /tmp/lean_run_<name>`
- **Equivalence proved:** `stages/prove/r*/out/Proofs.lean` compiles with `standard axioms only` and `mutants` passes.
- **Bug found:** `stages/prove/r*/out/Proofs.lean` contains a machine-checked refutation counterexample, `stages/triage/r*/out/` contains `TRIAGE.json` plus `F*.patch`, and `stages/report/r*/out/REPORT.md` summarizes findings, numeric impact, and patches.
