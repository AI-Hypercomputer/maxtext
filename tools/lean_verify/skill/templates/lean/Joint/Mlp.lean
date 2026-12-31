import HF.Mlp
import MaxText.Mlp

/-!
# Joint, unit `Mlp` (template): configuration constraints, equivalence, a broken copy

Written by the prover after both sides are frozen; it must not change either side.
-/

namespace Verify.Joint.Mlp
open Verify

/-- Configuration constraints relating the two config structures (checked against the shipped files). -/
structure CfgMatch (h : HF.Mlp.Cfg) (m : MT.Mlp.Cfg) : Prop where
  hidden : m.emb_dim = h.hidden_size
  inter : m.mlp_dim = h.intermediate_size

/-- **Equivalence** under the configuration constraints only. -/
theorem mlp_equiv {α : Type} [CSemiring α] (P : Prims α) (h : HF.Mlp.Cfg) (m : MT.Mlp.Cfg) (hc : CfgMatch h m)
    (Wg Wu Wd : Nat → Nat → α) (x : Nat → α) :
    MT.Mlp.mlp P m (MT.Mlp.copyKernel Wg) (MT.Mlp.copyKernel Wu) (MT.Mlp.copyKernel Wd) x
      = HF.Mlp.mlp P h Wg Wu Wd x := by
  simp only [MT.Mlp.mlp, HF.Mlp.mlp, hc.hidden, hc.inter]
  rfl

/-- A toy instantiation of the primitives over `Int` (values irrelevant except `silu`). -/
def toyP : Prims Int where
  cast := fun _ z => z
  rmsInv := fun _ _ _ => 1
  mean := fun _ _ => 0
  rstd := fun _ _ _ => 1
  act1 := id
  act2 := id
  silu := fun z => z * z
  sigmoid := id
  tanh := id
  exp := id
  inv := id
  softmax := fun _ l => l
  rowMax := fun _ _ => 0
  negBig := fun _ => 0
  cos := id
  sin := id
  ofNat := fun n => (n : Int)
  sqrtN := fun _ => 1
  rsqrtN := fun _ => 1
  powNeg := fun _ _ _ => 1
  powPos := fun _ _ _ => 1
  lit := fun _ => 0
  topk := fun _ _ _ j => j

/-- Broken copy: gate and up swapped in the conversion hook. -/
theorem broken_gate_up_swap :
    let Wg : Nat → Nat → Int := fun _ _ => 2
    let Wu : Nat → Nat → Int := fun _ _ => 3
    let Wd : Nat → Nat → Int := fun r c => if r = c then 1 else 0
    MT.Mlp.mlp toyP ⟨1, 1⟩ (MT.Mlp.copyKernel Wu) (MT.Mlp.copyKernel Wg) (MT.Mlp.copyKernel Wd) (fun _ => 1) 0
      ≠ HF.Mlp.mlp toyP ⟨1, 1⟩ Wg Wu Wd (fun _ => 1) 0 := by
  decide

end Verify.Joint.Mlp

#print axioms Verify.Joint.Mlp.mlp_equiv
#print axioms Verify.Joint.Mlp.broken_gate_up_swap
