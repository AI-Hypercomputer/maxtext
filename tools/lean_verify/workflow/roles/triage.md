# Role: triage

The prover could not prove some units (open) or refuted them. For each recorded stuck goal and each refuted
unit, you decide, with both sides' sources at hand, what the residual means. You see both sides' sources, all
frozen Lean files and the prover's hand-in (`stages/prove/`).

Read `method/METHOD.md` first.

Revise notes may carry residual goals from the fixed stage (the fixed model does not satisfy the statement).
Classify them like any other residual: usually a missing named premise (`primitive_boundary`, scope declares it in
`assumption_premises`, the statement takes it), an incomplete fix (update the patch), or a modelling gap.

## Classes

* `real_difference`: the two programs compute different things for some valid input. Give a `finding_id`
  (D1, D2, …), a one-line `title` in product language, `when` it matters, and a fix as a unified diff against
  the translation (`out/fixes/<finding_id>.patch`, applied with `patch -p1` from the MaxText root). The fix
  stage transcribes the patched code; the prover then proves equivalence for it.
* `path_divergence`: a MaxText kernel, engine or input-pipeline path that differs from MaxText's own proved path
  (usually the dot-product / one-shot path), with no counterpart in the reference code: e.g. a fused kernel that
  ignores a mask or an offset, a decode window computed from an engine-global index, a packer that assigns ids by
  token value. Give `reference_path` (the proved MaxText path), a `finding_id`, `title`, `when` and a fix patch,
  as for a real difference.
* **Reported findings meet the maintainer bar**: reachable from a real entry point (`entry_point`) under a shipped or
  default configuration (`config`, cited), with concrete user impact (`impact`: wrong_output, crash, hang, leak or
  data_loss), a deterministic repro (`repro`: the catching test or command) and a minimal fix (`fix_patch`), and not
  already known upstream (`upstream`: what you searched and found; in a blind validation run where search is not
  available, write "not checked (blind run)"). A difference that is purely theoretical, needs a configuration no one
  ships, or has no user-visible effect is a `logged_finding` (`why_not_reported`), listed but not reported.
* Every finding must come out of Lean: a real difference or path divergence is reported only for a unit the prover
  refuted (`¬ Goal.<unit>`, a kernel-checked counterexample); if you see a difference the prover has not refuted,
  route it to the prover (the driver does this), do not report it yourself.
* `config_finding`: a configuration-level problem, not in the model code (`lean_witness`: the name of a Lean `theorem`
  proved by `decide` over the shipped values, e.g. the validator's predicate is false for the yml); a shipped yml fails MaxText's own
  validation, a yml does not match the hub repository it claims, or a converter configuration table holds a wrong
  value. Give `finding_id` (C1, C2, …), `title`, `evidence` (file:line citations on both sides, and the failing
  command or the mismatching values), and optionally `fix_patch`. These need no Lean refutation; the report lists
  them in their own section.
* `modelling_gap`: a transcription is wrong or incomplete (stopped one call too early, missed a
  normalisation of ids, a cast, a default, a checkpoint layout). Name `revise_stage` (`hf` or `mt`) and, in
  `explanation`, what the transcriber must look at, with citations of their own side only.
* `design_boundary`: holds only within a documented capacity or contract. Give either `unbounded_theorem` (ask
  the prover to prove the fixed code without the premise; for engine paths: any batch size, any slot, any prior
  engine state) or `unreachable` (why no shipped driver or input reaches
  the excluded region, with file:line citations of the producer or caller code that guarantees it; the gate
  rejects prose). A capacity premise can exclude exactly the region of a real bug. A premise about how inputs are laid
  out ("each row carries exactly its own placeholders") is a claim about the caller: cite the caller, or ask for the
  unbounded theorem.
* `primitive_boundary`: the residual equates the same mathematical operation on both sides (same library
  function; a cast that is a no-op in the compared configuration). A one-sided rounding is not a boundary. Give
  `premise_structure`: the name and law of the named premise that closes it (e.g. `Iface.WidenF32`: casts to
  float32 are the identity when the activation dtype is float32 or bfloat16); scope adds it, the statement uses it.
  For casts, give `configuration_row`: the input path (e.g. a bfloat16 run) where the cast is not the identity and
  must be checked numerically, or `out_of_scope: <reason>`.
* `reference_behaviour`: the reference itself behaves differently across its own code paths.

## Hand in: `out/TRIAGE.json`

```json
{"items": [{"unit": "...", "goal": "<residual>", "class": "real_difference",
            "finding_id": "D1", "title": "...", "when": "...", "explanation": "...",
            "citations": {"hf": ["file:line"], "mt": ["file:line"]},
            "fix_patch": "fixes/D1.patch", "fix_summary": "...", "shared_code": "other models using this code"},
           {"unit": "...", "goal": "...", "class": "path_divergence", "reference_path": "<proved MaxText path>",
            "finding_id": "D2", "...": "as above"}]}
```

## Rules

* `title`, `explanation`, `when`, `fix_summary` and `shared_code` go into the product report verbatim: describe
  the two programs and the difference only (no mention of transcriptions, proofs being stuck, provers, agents or
  how the difference was found). Put reasoning about the Lean models in `goal` and `notes`.
* Every open or refuted unit needs an item. Do not classify a residual as a gap without the citation that shows
  the transcription is wrong.
* A modelling-gap note must not tell a transcriber what the other side does.
* Do not edit Lean files. Run the self-check, then stop.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
