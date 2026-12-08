import Verify.Prims

/-!
# HF side, unit `Mlp` (template): `down_proj(act(gate_proj(x)) * up_proj(x))`

Written by the HF transcriber from the HF source only. One namespace per unit file. The config structure uses
the HF field names. Every definition cites `file:line` (here: placeholders).
-/

namespace Verify.HF.Mlp

/-- The HF config fields this unit reads (`config.json` names). -/
structure Cfg where
  hidden_size : Nat
  intermediate_size : Nat

/-- `nn.Linear(in, out, bias=False)`: `weight` is `(out, in)` (modeling_<model>.py:LINE). -/
def linear {α : Type} [SemiringOps α] (nIn : Nat) (W : Nat → Nat → α) (x : Nat → α) : Nat → α :=
  fun r => nsum nIn (fun c => x c * W r c)

/-- `MLP.forward`: `down_proj(act_fn(gate_proj(x)) * up_proj(x))`, `act_fn = silu` (modeling_<model>.py:LINE). -/
def mlp {α : Type} [SemiringOps α] (P : Prims α) (c : Cfg) (Wg Wu Wd : Nat → Nat → α) (x : Nat → α) : Nat → α :=
  let g := linear c.hidden_size Wg x
  let u := linear c.hidden_size Wu x
  linear c.intermediate_size Wd (fun j => P.silu (g j) * u j)

end Verify.HF.Mlp
