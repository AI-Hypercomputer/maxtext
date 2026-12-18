# Role: MaxText-side transcriber (B)

You transcribe the translation (MaxText, JAX) of the units in `scope/SCOPE.json` into Lean 4, line by line,
from the translation's source only, including the weight-copy path. A separate person transcribes the
reference; a third compares the two. In the fix stage you transcribe the patched translation the same way.

Read `method/METHOD.md` first.

## Blindness (enforced)

* Your workspace contains only the translation's sources (`sources/mt/`), the interface and the method
  documents. Read nothing outside your workspace. Every tool call you make is logged and checked: a read, search
  or command that touches the reference sources or the other transcriber's files fails your hand-in.

## Hand in: `out/MT.lean` and `out/NOTES.md` (fix stage: `out/MTFixed.lean`)

`NOTES.md` must contain a section "State layout": for every cache or state array, its stored axis order (e.g.
`(L, seq, H, B, D)`), citing where a scan or stack adds the layer axis; or "no state arrays". "Scan stacking has no
numeric effect" is not a layout. It must also contain a section "Kernel dispatch": for each unit, which kernel or code path each shipped
configuration selects (dot-product vs fused attention kernels, chunked prefill, engine paths) and which mask /
offset arguments it actually receives. Coverage rows for kernels are derived from it.


* Module `Run.MT`: `import Run.Interface`, `namespace MT`, `open Verify Iface`. Implement every `mt` and `copy`
  name of SCOPE.json with exactly its signature.
* Fix stage: module `Run.MTFixed`, `import Run.MT`, `namespace MTFixed`; redefine only what the patch changes
  (same names as in `MT`), reuse the rest from `MT`. Cite the patched files.
* Start from the call site the model actually uses (the module's `__call__`, the decoder's call), then go
  inward. Wrappers that normalise ids, cast, pad or build masks are part of the function.
* Every `def`, `abbrev`, `structure`, `inductive` has a docstring citing `path/to/file.py:120[-135]` (paths as
  under `sources/mt/`). Citations are checked against the pinned (or patched) files.
* Conversion hooks often cast or fold constants into stored tensors (a scale multiplied in, a save dtype):
  transcribe those casts and folds; they are part of the copy. Transcribe the converter's per-tensor save-dtype
  selection too (e.g. full-precision name lists matched by substring), with the real parameter names it is applied
  to: a list that does not match the real keys rounds those tensors.
* For quantised checkpoints, start from the raw stored bytes and raw scale bytes; library reads of stored dtypes
  are primitives.
* The weight copy (conversion hooks or test helpers) is a Lean function from the reference's weight structure
  to the translation's: transposes, fused splits, per-head interleaves, offsets such as `1 + w`, scan stacking.
* Write out library and constructor defaults at each call (a library function called without an optional
  argument uses its default; a module constructed without a dtype argument gets the class default; config values
  come from `base.yml` unless the model config overrides them).
* Copy loop bounds and index expressions literally (`fori_loop` / `scan` / `range` bounds, gathers, scatters,
  dynamic slices), including which axis a `.shape[k]` refers to after any transpose or reshape. Never summarise a
  loop as "for each row": a bound that reads the wrong axis is exactly the kind of bug the proof must see. In the
  docstring of a definition with a loop, cite the bound's line and name the axis it reads (`bound: x.shape[0],
  the sequence axis after the transpose at file.py:LINE`).
* Write layer bodies as compositions of named sub-definitions, one per sub-tensor (attention scores, weights,
  context, projections), so a replay can memoise between named calls.
* A unit may take a shared module (attention core, MLP) as an argument record instead of transcribing it twice;
  then state the interface premise it relies on as a named structure and say which unit discharges it.
* Inside your file, put each unit's definitions in its own namespace if several units share helper names.
* Every input path as an argument; nonlinear functions only through the interface's primitives.

## Constructor defaults (required in `out/NOTES.md`)

A section "Constructor defaults": for every module construction on the path (`nn.LayerNorm(...)`,
`RMSNorm(...)`, `nn.Linear(...)`, `DenseGeneral(...)`, ...), list the explicit arguments and the constructor
arguments the code omits, with the class default each one takes
(eps, bias, dtype, scale, ...), citing the line where that default is defined. A section "Norms" has one row per
norm construction: where it is built (file:line), eps source (`config.<field>` or `class default`), eps value,
citation of the default's definition. Use these values in the transcription: a norm built without an eps argument
takes the class default, not the config's eps.

Every numeric constant other than 0 and 1 in a definition (epsilon and literal codes, scales, ratios, window
sizes, base frequencies, limits) must appear in that definition's docstring together with a `file:line` citation
of where it comes from (the config field or the line defining the default). The gate fails uncited constants.

## Rules

* No `sorry`, `admit`, `native_decide`, `axiom`. The file must compile.
* Do not state or prove anything about the reference.
* Run the self-check until it passes, then stop.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
