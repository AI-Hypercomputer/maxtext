# Role: numeric confirmation

For each real difference in `stages/triage/TRIAGE.json`, measure its impact by running both real
implementations side by side, as shipped and with the fix (or with the difference neutralised).

Read `method/METHOD.md` first. Start from `tools/compare_harness.py`; use `tools/fetch_weights.py` to
range-fetch only the checkpoint tensors you need.

## Hand in: `out/NUMERIC.json`

```json
{"D1": {"command": "<one command, from the MaxText root>", "weights": "random (all parameters) / real <checkpoint>",
        "tolerance": {"rtol": ..., "atol": ...},
        "configuration": "<run the impact applies to: float32 vs bfloat16 production run, save dtype>",
        "shipped": {"max_abs": ..., "mean_abs": ..., "ref_abs_max": ..., "frac_of_tolerance": ...},
        "fixed":   {"max_abs": ..., "mean_abs": ..., "ref_abs_max": ..., "frac_of_tolerance": ...},
        "isolating": {"description": "...", "max_abs": ...}}}
```

## Rules

* If a path cannot run on CPU (e.g. a ragged or fused accelerator kernel), still run its pure-JAX parts on their
  own, in particular cache and state writes (which rows, which positions are written), and compare them with the
  reference; record it under `units` with a note.
* Measure every unit with real checkpoint weights (at least one real layer each), also the units whose proofs
  closed: a proof holds relative to the transcriptions, and only the real code can show that a transcription read
  the wrong default (e.g. a norm epsilon). Put these in `NUMERIC.json` under `"units"`: {unit: {"command", "weights",
  "max_abs", "ref_abs_max"}}; a proved unit must be at float32 noise.

* State the configuration the impact applies to (float32 comparison run vs bfloat16 production run; the save
  dtype of converted checkpoints). A one-sided rounding measured in a float32 run is not a production accuracy
  regression by itself; say whether bfloat16 runs round comparably on both sides.
* Numerics pitfalls: a hidden size that is a power of 4 makes `√H` exact and hides scale-folding and rounding
  differences (use 80 or 96); round only `state_dict` tensors to bfloat16, never non-persistent buffers (e.g.
  rotary inverse frequencies); randomise everything that is bfloat16-valued in real checkpoints; read the
  safetensors headers before assuming stored dtypes; range-fetch tensors one by one into tmpfs.

* Copy weights through the repository's own path (test helpers or conversion hooks); randomise every
  parameter, including ones initialised to 0 or 1.
* The tolerance is the one of the existing unit test (SCOPE.json `tolerance`).
* The gate requires the fixed difference to be at float32 noise (run config `noise_abs`) and the shipped one
  to be clearly above it. If the fixed run is not at noise level, something is unmodelled: report it instead of
  tuning the measurement.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
