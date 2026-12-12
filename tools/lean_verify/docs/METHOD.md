# Method: blind translation into Lean, then a proof that the two sides agree

This document is what every role reads. It is model-agnostic on purpose: it contains no findings from earlier
runs.

## The question

A model exists twice: a **reference** (HuggingFace, PyTorch) and a **translation** (MaxText, JAX). Unit tests
compare outputs on a few inputs within a tolerance. This method asks a stronger question: do the two programs
compute the same function for all weights, inputs and sizes, and if not, exactly where do they differ?

## How

1. **Scope.** Choose the units to compare, the input paths each has, and the configuration constraints. Write a
   shared interface: primitives, configuration, weight and tensor types, signatures.
2. **Two blind transcriptions.** One person transcribes the reference into Lean from the reference source only;
   another transcribes the translation (and its weight copy) from the translation source only. Every
   definition cites `file:line`.
3. **A statement written blind.** A third person writes, from the interface only, the equivalence statement for
   each unit: for all scalar types, primitives, configurations satisfying the constraints, weights and inputs,
   translation(copy(W), x) = reference(W, x). Its only premises are configuration constraints.
4. **Freeze.** Interface, both transcriptions and the statements are frozen by sha256.
5. **Proof.** A prover who has read neither source attempts each statement on the frozen Lean. Every goal the
   proof cannot close is recorded verbatim, with an attempt file that reproduces it.
6. **Triage.** With both sources, each residual is classified: real difference, MaxText path divergence (a
   kernel, engine or input-pipeline path of the translation that differs from its own proved path), modelling gap
   (a transcription is wrong: back to its transcriber), design boundary, primitive boundary, or reference
   behaviour. A design boundary (a capacity or contract premise) needs the fixed code proved without the premise,
   or an argument that the excluded region is unreachable: such a premise can exclude exactly a bug region. For
   engine paths "without the premise" means any batch size, any slot and any prior engine state. If the reference
   checkpoint is quantised, dequantisation is its own unit and statements start from raw stored values. A real
   difference gets a refutation theorem (`¬ statement`, on a concrete instance), a fix, a transcription of the
   fixed code, and a proof that the fixed translation satisfies the statement.
7. **Numbers.** Only now is code run: both implementations side by side, as shipped and fixed, to measure the
   impact of each difference and confirm that, with all fixes, the remaining difference is float32 noise.
8. **Test gap.** For each difference: why the existing tests passed (fraction of their tolerance, or the path is
   never exercised), and a new test that fails before the fix and passes after.
9. **Report.** Per difference: both definitions side by side, the refutation, the equivalence after the fix,
   measured impact, a one-command repro, the fix, and the catching test. The report states differences and
   their proofs; it does not describe how they were found.

## Inventory: the scope is computed, not chosen

`tools/inventory.py` (config: `examples/<model>/inventory_config.json`) reads both pinned trees (blobless git fetch
of the two commits; files read by blob sha on demand) and closes the Python import / reference graph (ast) from
mechanical entry points: the yml's dispatch values (`decoder_block`, `vision_encoder_block`, audio blocks and the
model name) matched against dict entries and if / elif branches anywhere in the package (enum members, derived
predicates such as `self.is_x = cfg.decoder_block == X`, model-name lists), the configured engine entry points
(MaxEngine prefill / insert / generate / init state / load, KV cache) with their class constructors, and on the
reference side every class and function of the model's modules plus the auto mappings of its `model_type`s.
Dispatch on other models is pruned; branches whose condition the ymls decide (yml values over base.yml over the
typed config defaults; never the `variable_fields` a user selects per run) are resolved. Code reached only under a
branch that cannot be evaluated is `reach=dynamic`, with the branch site (`DYNAMIC.tsv`, UNITS.tsv `dynamic_files`);
it is pinned (a runtime condition can be true) unless `pin_dynamic` says otherwise.

Items are clustered by fixed rules into units (category x modality: layer, attention, rope, mask_packing,
processor; plus cache_engine, converter, config). Outputs: ITEMS.tsv, UNITS.tsv, MATRIX.tsv, DYNAMIC.tsv,
SOURCES.json (every pinned file with its blob sha; `--write-config` writes the run config's `sources`), INVENTORY.json.

The matrix (`tools/translation_catalog.json`): per unit, functional equivalence, weight-copy completeness, config
fit, kernel-dispatch equivalence, engine state relations, one cell per input path found in the unit's code (images,
video, several media, packed rows, decode, chunked prefill, scan settings, dtype), and one cell per behaviour switch
parsed from the unit's unresolved branch conditions: a run-selectable config field (`cfg:scan_layers`,
`cfg:attention`, `cfg:packing`, `cfg:quantize_kvcache`, ...) or an argument of an interface method tested for
presence (`arg:video_grid_thw`, `arg:cache`, ...). Scope maps its units to inventory units and gives every cell a
coverage row (`gates/matrix_gate.py`, checked at scope and, with TODO rejected, at report).

Loops whose trip count is an argument or a run-selectable config field (`for _ in range(num_samples)`) give switch
cells too, and arguments of an interface method's private implementation (`_prefill_jit`) count as the method's.
Family sweep (`family: true` in the inventory config): every sibling yml with one of the run's decoder blocks and
every converter checkpoint-table entry of the same family (`config_table_module`) becomes a `config_fit:<name>` cell,
so one model's run also checks its siblings' configurations. Reference-side entry points outside the model's own
modules (e.g. the quantised-checkpoint loading path) go in `hf.entries`.

## Modelling rules

- **Abstract scalars.** Work over a type `α` with the commutative-semiring laws (`Verify.CSemiring`). Exact
  arithmetic is an assumption; rounding is measured, not modelled.
- **Primitives are parameters.** Every nonlinear library function is a field of the interface's primitives
  structure and is never unfolded. One field per distinct library function, named by what it computes. Two
  expressions are then equal only if both sides apply the same field to the same arguments. Casts are
  primitives too (`P.round x`), never the identity.
- **Index arithmetic is proved.** Reshapes, transposes, views, permutations, repeats, splits and stacking are
  explicit index formulas with proofs of their range facts. `Fin`-indexed tensors make round trips equal by
  `funext`.
- **Every input path is an argument.** If the code behaves differently for some inputs (several frames or
  images, packed rows and segment ids, position ids, padding and masks, decode state, dtype settings,
  configuration variants), the transcription takes that input explicitly; otherwise the proof cannot see a
  difference there. For models with sliding windows or local and global layers, also: the exact window
  inequality in training and in decode; the window after a ring-buffer index wraps or when an engine-global index
  is used; remainder layers when the layer count is not a multiple of the period; which tensor is shared when keys
  and values are shared; the exponent denominator and pairing of partial rotary embeddings; soft caps; per-layer
  embeddings and which embedding feeds them; cross-layer cache sharing; the order of extra masks relative to the
  window; preprocessing that changes token counts; offsets passed to kernels.
- **Kernel dispatch is part of the model.** Record which kernel or code path each shipped configuration selects
  and which mask and offset arguments it receives; a fused kernel that drops an argument is a difference.
- **Named sub-definitions.** Write layer bodies as compositions of named sub-definitions (one per sub-tensor);
  a shared module may be taken as an argument record, with its interface stated as a named premise.
- **Transcribe from the call site.** Start from what the model actually calls and go inward. A wrapper that
  normalises ids, casts, pads or builds a mask is part of the function; transcribing only the inner kernel
  produces false differences.
- **Write out defaults.** A library function or module constructor called without an argument uses its
  default; transcribe the default value at that call.
- **Weight copies are code.** The path that moves reference weights into the translation (conversion hooks or
  test helpers) is a Lean function and part of the statement.
- **Same layout of the checkpoint and the same output boundary.** Transcribe the parameter layout of the class
  that actually loads the checkpoint, and make both models end at the same output before comparing.

## Replay

Each frozen model is executed beside the real code on inputs generated after the freeze, comparing final outputs
and intermediate states. Models written over the operations only run at `Float`; models over `CRing` run over
exact rationals, with library functions computed in Float64 and converted back exactly and casts as exact
rounding. Replay validates float32 configurations and where low-precision casts are placed; it cannot reproduce
per-operation bfloat16 rounding pointwise.

## Numbers

A one-sided rounding measured in a float32 comparison is not by itself a production regression: state the
configuration each impact applies to. Use a hidden size that is not a power of 4 (so `√H` is not exact), round
only stored tensors to bfloat16 (never buffers computed at load time), randomise everything that is
bfloat16-valued in real checkpoints, and read the stored dtypes from the checkpoint headers.

## Premise audit

A statement may assume only configuration constraints. Any other premise hides a potential difference and fails
the gate, for example:

| premise                                                                             | what it would hide                                                                                |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `∀ z, P.f z = P.g z` for two different primitives                                   | two different library functions                                                                   |
| `P.f x = x` (also on part of the domain), `cast = id`                               | a rounding step or a primitive assumed away                                                       |
| `c = someNamedConfig`                                                               | everything except one fixed configuration                                                         |
| `n = 3`, `x < 5`                                                                    | everything outside a small instance                                                               |
| a hypothesis about the models, or a premise stated through a transcribed definition | the property to be proved (premises may mention only primitives, configuration fields and inputs) |

Assumptions that remain (exact arithmetic, the same library function behaving the same on both sides, laws of
`exp`) are listed with an owner in the final assumption table.

## Reading stuck goals

Typical residual shapes after simplification:

- the same primitive applied to different arguments: the difference is in the argument (an index, a scaling, a
  mask, a missing term);
- different primitives applied to the same argument: two different library functions or a one-sided cast;
- an equation between Boolean mask predicates: which positions may see which;
- an equation between index formulas: positions, offsets, layouts;
- a bound that is needed (`n + 1 ≤ capacity`): a design boundary.

## Hygiene

No `sorry`, `admit`, `native_decide` or `axiom` in built files; `#print axioms` lists only `propext`,
`Classical.choice`, `Quot.sound`. Attempt files live outside the build. All of this is checked by the gates.

## Files you may find in your workspace

- `method/Basic.lean`: the foundation (semiring, sums, layer stacks, index lemmas, linear and norm helpers).
- `method/Component.lean`: a complete small example of the file layout (reference side, translation side,
  weight copy, statement, refutation pattern).
- `lean/`: the Lean root to compile in (`Verify/Basic.lean`, `Run/*.lean`).
