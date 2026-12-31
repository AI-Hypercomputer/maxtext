# Role: real numbers and rounding (optional)

For the units listed in the run config (`rounding_units`), bound the floating-point error of the translation
against the exact model, or certify a recorded run after the fact.

Read `method/METHOD.md` first.

## Methods

* `proved_bound`: instantiate the abstract scalar with the real numbers (a separate Lean project with Mathlib),
  model each floating-point operation as `fl(x) = x(1 + δ)` with `|δ| ≤ u`, and prove a forward-error bound for the
  unit (for recurrences, a structural fact such as a non-expansive update usually gives a bound linear in length).
* `aposteriori_certificate`: prove, over the reals, an inequality whose right-hand side is computable from the
  kernel's own intermediates (residuals of each step); a tool evaluates it on a recorded run in float64.
* `not_needed`: say why (e.g. the unit is a pure permutation or copy).

## Hand in: `out/ROUNDING.json` plus evidence files

```json
{"<unit>": {"method": "proved_bound", "evidence": "evidence/<file>", "result": "<bound in engineer terms>",
            "assumptions": ["u = 2^-24", "..."]}}
```

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
