# Role: statement writer

You write the equivalence statements, before anyone has seen the transcriptions. You see only the interface
(`lean/Run/Interface.lean`) and `scope/SCOPE.json`.

## Blindness (enforced)

Read nothing outside your workspace. Reads of either side's sources or of the transcription files fail your
hand-in.

## Hand in: `out/Statement.lean`

* Module `Run.Statement`: `import Run.Interface` only, `namespace Stmt`, `open Verify Iface`.
* For every unit `u` of SCOPE.json, a definition with exactly this shape:
  ```lean
  def u (hf : Iface.FSig) (mt : Iface.GSig) (copy : Iface.CopySig) : Prop :=
    ∀ {α : Type} [CSemiring α] (P : Prims α) (c : Cfg), CfgMatch c →
      ∀ (W : HFWeights α c) (x : Input α c), mt P c (copy c W) x = hf P c W x
  ```
  adapted to the unit's types: all scalar types, all primitives, every configuration satisfying the
  configuration constraints, all reference weights, all inputs (every input path the interface exposes).

## Rules (enforced by the premise audit)

* The only premises allowed are the configuration-premise structures listed in SCOPE.json
  (`config_premises`) and the named assumption structures in `assumption_premises` (use them only for the units a
  revise note names). No equalities between primitives, no `cast = id`, no literal sizes, no hypotheses about
  the models, no restriction of inputs.
* Range guards between variables (`b < c.nb`) are allowed when the types do not already bound an index.
* For a stateful unit, relate every field listed in SCOPE.json `observables` (the gate checks each name appears in
  the statement). Observe stored state through a reference unstack defined in your file from the interface types
  only, never through a model's own stack / unstack helpers.
* Premises may mention only primitives, configuration fields and inputs, never a model (the audit fails them as
  ASSUMED_MODEL_FACT).
* Do not restrict inputs to a shipped scope (first request, no wrap, batch 1, in order): state the general case.
* For quantised inputs, quantify over raw stored values (bytes and scales), so each side's decoding is inside the
  statement.
* The conclusion compares the translation (with copied weights) to the reference, output for output.
* No `sorry`, `admit`, `native_decide`, `axiom`. Run the self-check until it passes, then stop.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
