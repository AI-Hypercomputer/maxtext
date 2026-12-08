import Verify.Prims

/-!
# MaxText side, unit `Mlp` (template): `wo(act(wi_0 x) * wi_1 x)` and the weight copy

Written by the MaxText transcriber from the MaxText source only. One namespace per unit file. The config
structure uses the MaxText field names.
-/

namespace Verify.MT.Mlp

/-- The MaxText config fields this unit reads (yml names). -/
structure Cfg where
  emb_dim : Nat
  mlp_dim : Nat

/-- `DenseGeneral(use_bias=False)`: kernel `(in, out)` (linears.py:LINE). -/
def dense {α : Type} [SemiringOps α] (nIn : Nat) (K : Nat → Nat → α) (x : Nat → α) : Nat → α :=
  fun r => nsum nIn (fun c => x c * K c r)

/-- `MlpBlock.__call__` with `mlp_activations: ["silu", "linear"]` (linears.py:LINE). -/
def mlp {α : Type} [SemiringOps α] (P : Prims α) (c : Cfg) (K0 K1 Ko : Nat → Nat → α) (x : Nat → α) : Nat → α :=
  let a := dense c.emb_dim K0 x
  let b := dense c.emb_dim K1 x
  dense c.mlp_dim Ko (fun j => P.silu (a j) * b j)

/-- Conversion hook: `gate_proj → wi_0`, `up_proj → wi_1`, `down_proj → wo`, each transposed (param_mapping.py:LINE). -/
def copyKernel {α : Type} (W : Nat → Nat → α) : Nat → Nat → α := fun c r => W r c

end Verify.MT.Mlp
