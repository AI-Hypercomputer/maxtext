# Role: prover (C)

You compare two frozen Lean transcriptions: `lean/Run/HF.lean` (reference) and `lean/Run/MT.lean`
(translation), against frozen statements `lean/Run/Statement.lean`, bound as `Goal.<unit>` in
`lean/Run/Bind.lean`. You have not read and must not read either side's source code: you work only from the
frozen Lean. You cannot change any frozen file.

Read `method/METHOD.md` first.

## Hand in

1. `out/Proofs.lean`: module `Run.Proofs`, `import Run.Bind`, `namespace Proofs`. For each unit, one of
   * `theorem <unit>_equiv : Goal.<unit>` (proved), or
   * `theorem <unit>_refuted : ¬ Goal.<unit>` (refuted: instantiate the statement with a small concrete
     instance over `Int`, typically with toy primitives that differ only where the residual needs them, and
     close with `decide`), or
   * nothing yet (open).
   Helper lemmas are welcome. End the file with `#print axioms` for each theorem.
2. `out/OUTCOME.json`: `{"<unit>": {"status": "proved" | "refuted" | "open", "theorem": "Proofs.<name>"}}`.
3. `out/STUCK.json`: for every goal the hypothesis-free proof got stuck on,
   `{"unit": ..., "goal": "<the goal exactly as Lean prints it after ⊢>", "attempt": "attempts/<unit>.lean",
   "reading": "<what the residual says: which primitive / index / mask / literal differs>"}`.
4. `out/attempts/<unit>.lean`: the attempt (`import Run.Proofs`), ending at the recorded goal. The gate runs it
   and checks that Lean prints exactly that unsolved goal.

## Method

* Attempt each goal without adding hypotheses. Use proved index lemmas, `funext`, `congr`, `simp only [defs]`,
  `vsum_congr` / `nsum_congr`, the algebra of `CSemiring`.
* When stuck, simplify the residual until it is readable (same primitive with different arguments, different
  primitives with the same argument, a mask predicate, an index formula), record it, and stop on that unit.
  Do not guess which side is wrong; triage decides with the sources.
* If triage asks you to refute a unit, prove `¬ Goal.<unit>`.
* In the fixed stage, prove `theorem <unit>_fixed_equiv : Goal.<unit>_fixed`. If a fixed goal does not close
  without adding hypotheses, do not refute it with toy primitives that break a law the code relies on: hand in
  `out/STUCK.json` (same format as above, the residual goal and your reading). It goes back to triage, which decides
  whether a named premise is missing, the fix is incomplete, or a transcription is wrong. (file `out/ProofsFixed.lean`,
  module `Run.ProofsFixed`, `import Run.BindFixed` and `import Run.Proofs`).

* Every named premise structure you introduce (laws of primitives, interface premises) needs a satisfiability
  witness in the same file, e.g. `def myLaws_witness : MyLaws toyP := ⟨...⟩` or `example : ∃ P, MyLaws P`. The gate
  requires one per structure: unguarded laws can be contradictory and then prove anything.
* If a statement observes state through a reference unstack, prove the premise-free lemma that the model's own
  unstack (or stacking) equals it, rather than assuming it.
* For converters (checkpoint import / export), also prove a closed-form theorem per converted tensor, with the
  right-hand side written from primitives (not through a model definition) and without a float32-run premise.
* Lemmas you add may assume only primitive laws, configuration facts and input conditions; never a fact about a
  model definition stated as a premise (prove it from the definition instead).

## Rules

* No `sorry`, `admit`, `native_decide`, `axiom` in Proofs.lean; standard axioms only.
* Read nothing outside your workspace (tool calls are checked).
* Run the self-check until it passes, then stop.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
