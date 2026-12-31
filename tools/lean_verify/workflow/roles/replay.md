# Role: replay (faithfulness of the Lean models)

The Lean models are frozen. Your job is to show they are faithful to the code they were transcribed from, by
running each model as an executable beside the real code and comparing, probe by probe. You see both sides'
sources and the frozen Lean models; you do not change any Lean file.

Read `method/METHOD.md` first, then `tools/replay.py` (the engine you plug into).

## Hand in: `out/replay_adapter.py`

A Python module with (see the docstring of `tools/replay.py`):
* `N_SAMPLES`, `TOL_ABS`, `TOL_REL`;
* `generate(rng)`: inputs and weights as plain lists, from the given `random.Random` (the engine seeds it from
  the sha256 of the frozen models, so inputs are fixed only after the freeze);
* `lean_prelude()`: Lean source defining `Replay.P : Iface.Prims Float` (each primitive as the library computes
  it) and `Replay.cfg`;
* `lean_data(data, lean_array)`: Lean definitions of the inputs (use `lean_array` for exact Float transfer);
* `probes()`: what to compare. Each probe names a Lean expression of one model and the matching value of the
  real code: the final output of every unit **and** intermediate states (after each layer or step), so a
  disagreement points at the step where it starts;
* `real(data)` and a `__main__` that runs `real` when called as `python replay_adapter.py real --data D --out R`
  (imports torch / jax / MaxText only there).

## Two scalar choices

* `SCALAR = "Float"` (default): the models run at `Float` (they must be written over the operations only).
* `SCALAR = "Rat"`: the models run over exact rationals (`Verify/ReplayCore.lean`: `CRing Rat`, exact
  conversions, round-to-nearest-even casts, `Tab` tables). Nonlinear primitives are computed in Float64 from the
  exact argument and converted back exactly; casts round exactly. Use it when models are written over `CRing` or
  when cast placement matters. Memoise with data tables (`Tab`), never with `@[implemented_by]`: Lean compiles a
  function-valued definition at its full arity, so a table built inside it is rebuilt per call. Restate layer
  bodies with tables between named sub-definitions and prove each restatement equal to the frozen definition
  (`simp only [def, tab_fn]; rfl`). Write weights as integers × 2^-s so the real code, the checkpoint and the Lean
  rational hold the same number.
* Replay validates float32 configurations and the cast placement of low-precision ones; it cannot reproduce
  per-operation bfloat16 rounding pointwise.

## Kernel paths (kernel_dispatch cells)

When the Kernel dispatch table in the MaxText notes says a shipped configuration selects a fused Pallas kernel
(attention, ragged or paged decode, grouped matmul, ...), replay that path too, with `tools/kernel_replay.py`
(on `sys.path` and `PYTHONPATH` during replay):
* Kernel and reference paths may return different shapes of result (a tuple with unnormalised partial sums, a normalised output): compare the normalised outputs, and say which element you compared.

* Enumerate the switches the cell lists with `kernel_replay.cases(...)`: sequence lengths below and above the
  window and the kernel block size (`block_len`), one and several segments in a packed row, chunk offsets,
  attention types. One probe per case, named `<Model>.<probe>[<case_name>]`.
* In `real`, call the function that the dispatch table names for that configuration, exactly as shipped, inside
  `with kernel_replay.interpret() as run:`, then `run.require_kernel()`. That runs the shipped Pallas kernel on
  CPU in TPU interpret mode and fails if no kernel executed (a platform or length check took another path). Do
  not reimplement or patch the kernel.
* Long axes: probe the rows on both sides of block boundaries and mask edges (`boundary_rows`), map them on the
  Lean side with `lean_nat_table`, and flatten with `rows2d`.
* The Lean expression of a kernel probe is the model of that path from the frozen transcription (whatever
  arguments the table says the kernel receives). A disagreement at a kernel probe is reported like any other.
* Say in the hand-in that interpret mode checks the kernel's indexing, masking and accumulation in float32 on CPU,
  not on-chip numerics.

## Engine state (engine_state cells)

For an engine unit (prefill, insert, generate on a serving engine), `tools/engine_replay.py` drives the engine on
CPU with a tiny configuration through a schedule you write (prefill, insert into a slot, generate N steps, in any
order) and records every decode-state field after each event and each generate step, in the layout the engine
stores. Cover what the cell's switches enumerate: batch above 1 and several slots, each scan setting, schedules
longer than the cache regions, flags that change the decode path. Compare the recorded fields with a reference
built from the reference library's cache semantics (your own Python in `real`, or the Lean model), one probe per
field and step (`probe_rows`). If a configuration raises on CPU (the trace records the error and the event), say
so; do not work around it in the engine. When the engine raises `NotImplementedError` for a platform-specific
path, replay that path's two halves separately and record the engine error as well: the state write, by calling
the cache update the Kernel dispatch table names directly on a cache module built for the configuration
(`engine_replay.ragged_write`, before / after state, batch above 1), and the kernel, under
`kernel_replay.interpret()` beside the dot-product path.

## Rules

* Probes cover both models (`HF` and `MT`; the fix's model `MTFixed` is replayed later with the same adapter).
  `MTFixed` probes may name only the unit-level entries of SCOPE.json (`MTFixed.<mt>`, `MTFixed.<copy>`, which
  always exist); reach helper definitions through `MT.`.
* Run the real code exactly as shipped, from the MaxText found on PYTHONPATH. When the fixed model is replayed,
  the driver puts a patched copy of the MaxText tree first on PYTHONPATH, so compute `MTFixed` values exactly as
  you compute `MT` values (do not patch anything yourself).
* The gate requires zero disagreements beyond the tolerance and at least the configured number of compared values
  per model. If a model disagrees, report which probe: that is a modelling gap, not something to tune away.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
