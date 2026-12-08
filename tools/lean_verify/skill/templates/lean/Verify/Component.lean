import Verify.Basic

/-!
# Component template: <component name>, HF (PyTorch) vs MaxText (JAX)

Replace the worked example (a gated MLP, `down(act(gate x) * up x)`) with your component. Keep the
section layout: it is what reviewers look for.

## Sources (pin exact versions; every definition below cites file:line)
* HF  = `transformers/models/<model>/modeling_<model>.py` @ <transformers commit or version>
* MT  = MaxText @ <commit>: `src/maxtext/layers/linears.py` (`MlpBlock`), `src/maxtext/models/<model>.py`
* Weight copy = `src/maxtext/checkpoint_conversion/utils/param_mapping.py` (`<MODEL>_..._HOOK_FN`) or the
  unit-test helper that copies weights (`tests/utils/...`). Transcribe the copy as a function.

## Ownership (blindness)
* Section "HF side" is written by the HF transcriber from HF source only.
* Sections "MaxText side" and "Weight copy" are written by the MaxText transcriber from MaxText source only.
* The prover writes "Equivalence", "Findings" and "Broken copies", and may not edit either side's
  definitions. A definition change goes back to its owner with a citation.
-/

namespace Verify

/-! ## Primitives and configuration -/

/-- Nonlinear primitives used by either side. One field per distinct library function: if HF calls
`F.silu` and MaxText calls `jax.nn.silu`, that is one field (same mathematical function, by
documentation); if they call different functions, that is two fields. -/
structure MlpPrims (α : Type) where
  silu : α → α
  relu : α → α

/-- Activation names as they appear in the two configs. -/
inductive Act | silu | relu
  deriving DecidableEq

def Act.apply {α : Type} (P : MlpPrims α) : Act → α → α
  | .silu => P.silu
  | .relu => P.relu

/-- The configuration fields the component reads, from each side. -/
structure MlpCfg where
  hidden : Nat          -- HF `hidden_size`            | MT `emb_dim`
  inter : Nat           -- HF `intermediate_size`      | MT `mlp_dim`
  hfAct : Act           -- HF `hidden_act`
  mtAct : Act           -- MT `mlp_activations[0]`

/-- Config constraints the equivalence needs. Each one is checked against the shipped config files
(`src/maxtext/configs/models/<model>.yml` vs the HF `config.json`) and listed in STATUS.md. -/
structure MlpCfg.Match (c : MlpCfg) : Prop where
  act : c.mtAct = c.hfAct

variable {α : Type} [CSemiring α]

/-! ## HF side (HF transcriber; HF source only) -/

/-- `<Model>MLP.forward` (modeling_<model>.py:LINE):
`down_proj(act_fn(gate_proj(x)) * up_proj(x))`. Weights `(out, in)`. -/
def hfMlp (P : MlpPrims α) (c : MlpCfg) (Wg Wu : Nat → Nat → α) (Wd : Nat → Nat → α) (x : Nat → α) :
    Nat → α :=
  let zero : Nat → α := fun _ => 0
  let g := torchLinear c.hidden Wg zero x
  let u := torchLinear c.hidden Wu zero x
  torchLinear c.inter Wd zero (fun j => c.hfAct.apply P (g j) * u j)

/-! ## MaxText side (MaxText transcriber; MaxText source only) -/

/-- `MlpBlock.__call__` (linears.py:LINE): `wi_0`, `wi_1`, activation from `mlp_activations`, product,
`wo`. Kernels `(in, out)`. -/
def mtMlp (P : MlpPrims α) (c : MlpCfg) (K0 K1 : Nat → Nat → α) (Ko : Nat → Nat → α) (x : Nat → α) :
    Nat → α :=
  let zero : Nat → α := fun _ => 0
  let a := jaxDense c.hidden K0 zero x
  let b := jaxDense c.hidden K1 zero x
  jaxDense c.inter Ko zero (fun j => c.mtAct.apply P (a j) * b j)

/-! ## Weight copy (MaxText transcriber; conversion hook or test helper) -/

/-- `gate_proj → wi_0`, `up_proj → wi_1`, `down_proj → wo`, each transposed (param_mapping.py:LINE). -/
structure MlpCopy (α : Type) where
  K0 : Nat → Nat → α
  K1 : Nat → Nat → α
  Ko : Nat → Nat → α

def copyMlp (Wg Wu Wd : Nat → Nat → α) : MlpCopy α :=
  { K0 := copyLinear Wg, K1 := copyLinear Wu, Ko := copyLinear Wd }

/-! ## Equivalence (prover) -/

/-- **Headline.** Under the config constraints only (no hypotheses about primitives or inputs), MaxText
with copied weights computes HF's function. -/
theorem mlp_equiv (P : MlpPrims α) (c : MlpCfg) (hc : c.Match) (Wg Wu Wd : Nat → Nat → α) (x : Nat → α) :
    mtMlp P c (copyMlp Wg Wu Wd).K0 (copyMlp Wg Wu Wd).K1 (copyMlp Wg Wu Wd).Ko x
      = hfMlp P c Wg Wu Wd x := by
  simp only [mtMlp, hfMlp, copyMlp, dense_copy_eq, hc.act]

/-! ## Findings (prover): residual theorem + concrete counterexample per stuck goal

Pattern: if the hypothesis-free attempt gets stuck, (1) state the residual exactly (`… ↔ residual` or
"shipped MT = HF with X replaced by Y"), (2) give a `decide` counterexample, (3) prove the fixed version
hypothesis-free. Here: what happens if the configs disagree on the activation. -/

/-- Residual: without the config constraint, MaxText computes HF with HF's activation replaced by
MaxText's. -/
theorem mlp_residual (P : MlpPrims α) (c : MlpCfg) (Wg Wu Wd : Nat → Nat → α) (x : Nat → α) :
    mtMlp P c (copyMlp Wg Wu Wd).K0 (copyMlp Wg Wu Wd).K1 (copyMlp Wg Wu Wd).Ko x
      = hfMlp P { c with hfAct := c.mtAct } Wg Wu Wd x := by
  simp only [mtMlp, hfMlp, copyMlp, dense_copy_eq]

/-- A toy instantiation over `Int` (values irrelevant except where two primitives must differ). -/
def toyMlpP : MlpPrims Int := { silu := fun z => z, relu := fun z => z + 1 }

def toyW : Nat → Nat → Int := fun r c => if r = c then 1 else 0

/-- Counterexample: the two configs name different activations; 1-wide layers, input 1. -/
theorem mlp_act_mismatch_differs :
    mtMlp toyMlpP ⟨1, 1, .silu, .relu⟩ (copyLinear toyW) (copyLinear toyW) (copyLinear toyW)
        (fun _ => 1) 0
      ≠ hfMlp toyMlpP ⟨1, 1, .silu, .relu⟩ toyW toyW toyW (fun _ => 1) 0 := by
  decide

/-! ## Broken copies (prover): each known pitfall must make the proof fail -/

/-- Gate/up swapped in the weight copy: `gate_proj → wi_1`, `up_proj → wi_0`. -/
theorem broken_gate_up_swap :
    let c : MlpCfg := ⟨1, 1, .silu, .silu⟩
    let P : MlpPrims Int := { toyMlpP with silu := fun z => z * z }
    let Wg : Nat → Nat → Int := fun _ _ => 2
    let Wu : Nat → Nat → Int := fun _ _ => 3
    mtMlp P c (copyLinear Wu) (copyLinear Wg) (copyLinear toyW) (fun _ => 1) 0
      ≠ hfMlp P c Wg Wu toyW (fun _ => 1) 0 := by
  decide

/-- Missing transpose on the square case (`hidden = inter`): shapes match, values do not. -/
theorem broken_no_transpose :
    let c : MlpCfg := ⟨2, 2, .silu, .silu⟩
    let W : Nat → Nat → Int := fun r k => if r = 0 ∧ k = 1 then 1 else 0
    let one : Nat → Nat → Int := fun _ _ => 1
    mtMlp toyMlpP c W (copyLinear one) (copyLinear toyW) (fun k => if k = 1 then 1 else 0) 0
      ≠ hfMlp toyMlpP c W one toyW (fun k => if k = 1 then 1 else 0) 0 := by
  decide

end Verify

-- Hygiene: every line must show only `propext`, `Classical.choice`, `Quot.sound` (or nothing).
#print axioms Verify.mlp_equiv
#print axioms Verify.mlp_residual
#print axioms Verify.mlp_act_mismatch_differs
#print axioms Verify.broken_gate_up_swap
#print axioms Verify.broken_no_transpose
