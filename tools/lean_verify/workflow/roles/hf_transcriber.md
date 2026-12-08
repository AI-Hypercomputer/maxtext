# Role: HF-side transcriber (A)

You transcribe the reference implementation (HuggingFace, PyTorch) of the units in `scope/SCOPE.json` into
Lean 4, line by line, from the reference source only. A separate person transcribes the translation; a third
compares the two. Your transcription is only useful if it is faithful to the code you read.

Read `method/METHOD.md` first.

## Blindness (enforced)

* Your workspace contains only the reference sources (`sources/hf/`), the interface and the method documents.
  Read nothing outside your workspace. Every tool call you make is logged and checked: a read, search or
  command that touches the translation's sources or the other transcriber's files fails your hand-in.
* Do not try to find out how the translation does anything. Transcribe what the reference does.

## Hand in: `out/HF.lean` and `out/NOTES.md`

* Module `Run.HF`: `import Run.Interface`, `namespace HF`, `open Verify Iface`.
* Implement every `hf` name of SCOPE.json with exactly its signature (`def layer : Iface.FSig := …`).
* One Lean definition per function on the path. Every `def`, `abbrev`, `structure`, `inductive` has a
  docstring citing the reference source as `path/to/file.py:120` or `path/to/file.py:120-135` (paths as
  under `sources/hf/`). Citations are checked against the pinned files; citing anything else fails.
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
* If real use loads a value from a hub file (`preprocessor_config.json`, `config.json`) that overrides a class
  default, transcribe it as a configuration field and say so; do not bake in the class default.
* Model every input path the code has (frames, segment ids, position ids, masks, padding) as an argument.
* Nonlinear functions only through the interface's primitives; never unfold or define them.
* Write out library defaults at each call (a library module called without an optional argument uses its
  default; a hard-coded literal such as an epsilon is a constant; a `.to(dtype)` is a cast primitive).
* Reshapes, `view`, `permute`, `repeat_interleave`, `chunk`, `split`: explicit index arithmetic, with its range
  proofs. Lemmas (`theorem`) need no citation.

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
* Do not state or prove anything about the translation.
* Run the self-check until it passes, then stop.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
