import Verify.Basic
import Verify.Prims
import Lean.Data.Json

/-!
# ReplayCore.lean: executing frozen Lean models over exact rationals (template)

Not part of the proof build. Replay files import it, restate the frozen layer bodies with tables, prove each
restatement equal to the frozen definition, and print the values the real code is compared against.

* Scalars: Lean core `Rat` with `instance : CRing Rat` (all ring laws are core lemmas). Ring arithmetic in the
  models (`+`, `*`, `-`, `nsum`) is therefore exact.
* `Prims Rat` (`ratPrims`): every nonlinear field is computed in `Float` (float64) from the exact argument and
  converted back to `Rat` exactly (`ofFloat`: mantissa · 2^exp). Casts are exact rounding functions on `Rat`:
  `bf16` = round-to-nearest-even to 8 significant bits, `f32` = 24 bits (no subnormals / overflow handling:
  the replayed values stay in the normal range). `act` / `weight` follow the run's dtypes (f32 here).
  `inv` is float64-accurate (not exact), which keeps every value dyadic; no other intermediate rounding is
  applied (denominators stay small because every cast in the models re-rounds).
* Memoisation: the models are written with tensors as functions, so a direct evaluation recomputes shared
  sub-tensors exponentially often. The replay files restate the frozen layer bodies with tabulation (`tab`,
  data, see below) inserted at sub-tensor boundaries and prove each restatement equal to the frozen definition
  (`(tab n f).fn = f`), so the executed function is provably the frozen model. No `implemented_by`.
-/

namespace Replay
open Verify

/-! ## `CRing Rat` -/

instance : CSemiring Rat where
  zero := 0
  one := 1
  add_assoc := Rat.add_assoc
  add_comm := Rat.add_comm
  zero_add := Rat.zero_add
  mul_assoc := Rat.mul_assoc
  mul_comm := Rat.mul_comm
  one_mul := Rat.one_mul
  zero_mul := Rat.zero_mul
  add_mul := Rat.add_mul

instance : CRing Rat where
  add_neg := Rat.add_neg_cancel
  neg_mul := Rat.neg_mul

/-! ## Tables (memoisation as data)

Lean compiles a definition whose result type is a function to its full arity, so any `let` inside it is
re-evaluated on every saturated call: a tensor-as-function cannot be shared by returning a closure. Tabulation
boundaries are therefore *data*: `Tab β` holds the values on `[0, n)` and the original function as fallback, and
`(tab n f).fn = f` is a theorem (`tab_fn`), so every restated model is provably equal to the frozen one. -/

section Tab
variable {β : Type}

structure Tab (β : Type) where
  arr : Array β
  dflt : Nat → β

def Tab.fn (T : Tab β) (i : Nat) : β := if h : i < T.arr.size then T.arr[i] else T.dflt i
def Tab.fn2 (T : Tab (Tab β)) (i j : Nat) : β := (T.fn i).fn j
def Tab.fn3 (T : Tab (Tab (Tab β))) (i j k : Nat) : β := ((T.fn i).fn j).fn k

/-- Values of `f` on `[0, n)`, computed once. -/
def tab (n : Nat) (f : Nat → β) : Tab β := ⟨Array.ofFn (n := n) (fun i => f i.val), f⟩
def tab2 (n m : Nat) (f : Nat → Nat → β) : Tab (Tab β) := tab n (fun i => tab m (f i))
def tab3 (n m k : Nat) (f : Nat → Nat → Nat → β) : Tab (Tab (Tab β)) := tab n (fun i => tab2 m k (f i))

@[simp] theorem tab_fn (n : Nat) (f : Nat → β) : (tab n f).fn = f := by
  funext i
  unfold Tab.fn
  split
  · simp [tab]
  · rfl

@[simp] theorem tab2_fn2 (n m : Nat) (f : Nat → Nat → β) : (tab2 n m f).fn2 = f := by
  funext i j; simp [Tab.fn2, tab2]

@[simp] theorem tab3_fn3 (n m k : Nat) (f : Nat → Nat → Nat → β) : (tab3 n m k f).fn3 = f := by
  funext i j l; simp [Tab.fn3, tab3, tab2]

@[simp] theorem Tab.fn2_tab (n : Nat) (F : Nat → Tab β) : (tab n F).fn2 = fun i => (F i).fn := by
  funext i j; simp [Tab.fn2]

theorem Tab.fn_ite {c : Prop} [Decidable c] (a b : Tab β) : (if c then a else b).fn = if c then a.fn else b.fn := by
  split <;> rfl

end Tab

/-! ## Layer stacks: all intermediate states -/

/-- Reversed list of the states of `foldLayers`: head = `foldLayers n f x`. -/
def foldStates {β : Type} (f : Nat → β → β) (x : β) : Nat → List β
  | 0 => [x]
  | n + 1 =>
    match foldStates f x n with
    | [] => []
    | y :: ys => f n y :: y :: ys

theorem foldStates_head {β : Type} (f : Nat → β → β) (x : β) :
    ∀ n, ∃ ys, foldStates f x n = foldLayers n f x :: ys
  | 0 => ⟨[], rfl⟩
  | n + 1 => by
    obtain ⟨ys, h⟩ := foldStates_head f x n
    exact ⟨foldLayers n f x :: ys, by simp only [foldStates, h]; rfl⟩

/-! ## Exact conversions and roundings -/

def pow2 (z : Int) : Rat :=
  if z ≥ 0 then ((2 ^ z.toNat : Nat) : Rat) else 1 / ((2 ^ (-z).toNat : Nat) : Rat)

/-- Exact value of a finite float (`0` for NaN / inf). -/
def ofFloat (x : Float) : Rat :=
  if x == 0 || x.isNaN || x.isInf then 0
  else
    let (m, e) := x.abs.frExp
    let mi : Nat := (m.scaleB 53).toUInt64.toNat
    let r : Rat := (mi : Rat) * pow2 (e - 53)
    if x < 0 then -r else r

/-- `⌊log2 a⌋` for `a > 0` rational. -/
def flog2 (a : Rat) : Int :=
  let n := a.num.natAbs
  let d := a.den
  let k : Int := (Nat.log2 n : Int) - (Nat.log2 d : Int)
  if a ≥ pow2 k then k else k - 1

/-- Nearest float64 (via a 63-bit integer quotient; for output only). -/
def toFloat (q : Rat) : Float :=
  if q == 0 then 0
  else
    let n := q.num.natAbs
    let d := q.den
    let k : Int := (Nat.log2 n : Int) - (Nat.log2 d : Int)
    let sh : Int := 62 - k
    let num := if sh ≥ 0 then n * 2 ^ sh.toNat else n
    let den := if sh ≥ 0 then d else d * 2 ^ (-sh).toNat
    let f := (Float.ofNat (num / den)).scaleB (-sh)
    if q.num < 0 then -f else f

/-- Round to `p` significant bits, ties to even (no exponent range). -/
def roundBits (p : Nat) (q : Rat) : Rat :=
  if q == 0 then 0
  else
    let a := if q < 0 then -q else q
    let e := flog2 a - ((p : Int) - 1)
    let s := a * pow2 (-e)            -- in [2^(p-1), 2^p)
    let fl := s.floor
    let fr := s - fl
    let r : Int := if fr > 1/2 then fl + 1 else if fr < 1/2 then fl else (if fl % 2 == 0 then fl else fl + 1)
    let v := (r : Rat) * pow2 e
    if q < 0 then -v else v

def roundF32 : Rat → Rat := roundBits 24
def roundBF16 : Rat → Rat := roundBits 8

/-! ## Float helpers -/

/-- `erf` in float64: Taylor series for |x| < 3, continued fraction for erfc beyond (|err| < 1e-14). -/
def erfF (x : Float) : Float :=
  let ax := x.abs
  let r :=
    if ax < 3.0 then
      Id.run do
        let mut term := ax
        let mut sum := ax
        for n in [1:120] do
          let nf := n.toFloat
          term := -term * ax * ax / nf
          sum := sum + term / (2.0 * nf + 1.0)
        return 2.0 / Float.sqrt 3.141592653589793 * sum
    else
      -- erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
      Id.run do
        let mut f := ax
        for i in [0:60] do
          let k := (60 - i).toFloat
          f := ax + (k / 2.0) / f
        return 1.0 - Float.exp (-ax * ax) / Float.sqrt 3.141592653589793 / f
  if x < 0 then -r else r

def lift (g : Float → Float) (x : Rat) : Rat := ofFloat (g (toFloat x))

def epsOf (code : Nat) : Float := if code == 0 then 0 else Float.pow 10.0 (-(code.toFloat))

/-- Mask literal codes (the table in Prims.lean): 0 = `finfo(float32).min`, 1 = `-inf` (replayed as
`finfo(float32).min`, since `Rat` has no infinity), 7 = `-0.7 * finfo(float32).max` (a Python float). -/
def negBigOf (k : Nat) : Rat :=
  let f32max : Rat := ((2 ^ 24 - 1 : Nat) : Rat) * pow2 104
  if k == 7 then ofFloat (-0.7 * toFloat f32max) else -f32max

/-- Real literal codes (`P.lit k`, the table in Prims.lean): 5 = 0.5; other codes replay as the natural `k`. -/
def litOf (k : Nat) : Rat := if k == 5 then 1/2 else (k : Rat)

def softmaxF (n : Nat) (l : Nat → Rat) : Array Rat :=
  if n == 0 then #[] else
  let vals := Array.ofFn (n := n) (fun i => l i.val)
  let mx := vals.foldl (fun a b => if b > a then b else a) vals[0]!
  let es := vals.map (fun v => Float.exp (toFloat (v - mx)))
  let s := es.foldl (· + ·) 0.0
  es.map (fun e => ofFloat (e / s))

/-- Indices of the top-`k` scores over `[0, n)`, descending, ties to the lower index. -/
def topkF (k n : Nat) (score : Nat → Rat) : Array Nat :=
  let idx := (List.range n).map (fun i => (i, score i))
  let sorted := idx.mergeSort (fun a b => a.2 > b.2 || (a.2 == b.2 && a.1 ≤ b.1))
  (sorted.take k).map (·.1) |>.toArray

/-- Dtype policy of a run: bits of `act` and `weight` (24 = float32, 8 = bfloat16). -/
structure DtPolicy where
  actBits : Nat := 24
  weightBits : Nat := 24
  /-- `true`: casts to f32 / act / weight are the identity (the joint theorems' `F32Run` premise); bf16 casts
  still round. -/
  exactF32 : Bool := false

def castOf (pol : DtPolicy) : DType → Rat → Rat
  | .f32 => if pol.exactF32 then id else roundF32
  | .bf16 => roundBF16
  | .act => if pol.exactF32 then id else roundBits pol.actBits
  | .weight => if pol.exactF32 then id else roundBits pol.weightBits

/-- Hand-written `max(l[:n])` (exact). -/
def rowMaxR (n : Nat) (l : Nat → Rat) : Rat :=
  if n == 0 then 0 else (List.range n).foldl (fun a i => if l i > a then l i else a) (l 0)

def sumSq (n : Nat) (x : Nat → Rat) : Rat := nsum n (fun i => x i * x i)

def ratPrims (pol : DtPolicy := {}) : Prims Rat where
  cast := castOf pol
  rmsInv := fun e n x =>
    let ms := toFloat (sumSq n x / (n : Rat))
    ofFloat (1.0 / Float.sqrt (ms + epsOf e))
  mean := fun n x => nsum n x / (n : Rat)
  rstd := fun e n x =>
    let mu := nsum n x / (n : Rat)
    let v := toFloat (nsum n (fun i => (x i - mu) * (x i - mu)) / (n : Rat))
    ofFloat (1.0 / Float.sqrt (v + epsOf e))
  -- act1 / act2: replace with each activation exactly as its library computes it (`erfF` is available for
  -- erf-based forms)
  act1 := lift (fun x => x)
  act2 := lift (fun x => x)
  silu := lift (fun x => x / (1.0 + Float.exp (-x)))
  sigmoid := lift (fun x => 1.0 / (1.0 + Float.exp (-x)))
  tanh := lift Float.tanh
  exp := lift Float.exp
  inv := lift (fun x => 1.0 / x)
  softmax := fun n l =>
    let arr := softmaxF n l
    fun j => arr.getD j 0
  negBig := negBigOf
  cos := lift Float.cos
  sin := lift Float.sin
  ofNat := fun n => (n : Rat)
  sqrtN := fun n => ofFloat (Float.sqrt n.toFloat)
  rsqrtN := fun n => ofFloat (1.0 / Float.sqrt n.toFloat)
  powNeg := fun b num den => ofFloat (Float.pow b.toFloat (-(num.toFloat / den.toFloat)))
  powPos := fun b num den => ofFloat (Float.pow b.toFloat (num.toFloat / den.toFloat))
  rowMax := rowMaxR
  lit := litOf
  topk := fun k n score =>
    let arr := topkF k n score
    fun j => arr.getD j 0

/-! ## JSON weights -/

structure Tensor where
  shape : Array Nat
  data : Array Rat

def Tensor.get (T : Tensor) (idx : List Nat) : Rat := Id.run do
  let mut off := 0
  let mut ok := idx.length == T.shape.size
  for (i, d) in idx.zip T.shape.toList do
    if i ≥ d then ok := false
    off := off * d + i
  return if ok then T.data.getD off 0 else 0

abbrev Weights := Std.HashMap String Tensor

open Lean (Json) in
def parseWeights (j : Json) : Except String Weights := do
  let ts ← j.getObjVal? "tensors"
  let obj ← ts.getObj?
  let mut w : Weights := {}
  for ⟨name, t⟩ in obj.toArray do
    let shape ← (← t.getObjVal? "shape").getArr?
    let shape ← shape.mapM (fun x => x.getNat?)
    let e ← (← t.getObjVal? "exp").getInt?
    let ks ← (← t.getObjVal? "k").getArr?
    let sc := pow2 (-e)
    let data ← ks.mapM (fun x => do let k ← x.getInt?; pure ((k : Rat) * sc))
    w := w.insert name { shape, data }
  return w

def W0 (w : Weights) (k : String) : Rat := match w.get? k with | some T => T.get [0] | none => 0
def W1 (w : Weights) (k : String) : Nat → Rat :=
  match w.get? k with | some T => fun i => T.get [i] | none => fun _ => 0
def W2 (w : Weights) (k : String) : Nat → Nat → Rat :=
  match w.get? k with | some T => fun i j => T.get [i, j] | none => fun _ _ => 0
def W3 (w : Weights) (k : String) : Nat → Nat → Nat → Rat :=
  match w.get? k with | some T => fun i j l => T.get [i, j, l] | none => fun _ _ _ => 0

/-! ## Output -/

open Lean (Json) in
/-- Nearest float64 of `q`, written as an EXACT decimal (`m * 2^-k = (m * 5^k) * 10^-k`), so the reader recovers
the float64 bit for bit. (`JsonNumber.fromFloat?` prints only 6 decimals, which would cap every comparison at about
5e-7 absolute.) -/
def jf (q : Rat) : Json :=
  let f := toFloat q
  if f.isNaN || f.isInf then .null else
  let r := ofFloat f
  let k := Nat.log2 r.den
  .num ⟨r.num * ((5 ^ k : Nat) : Int), k⟩

open Lean (Json) in
def tensor2 (n m : Nat) (f : Nat → Nat → Rat) : Json :=
  Json.arr ((Array.range n).map (fun i => Json.arr ((Array.range m).map (fun j => jf (f i j)))))

open Lean (Json) in
def readJson (path : String) : IO Json := do
  let s ← IO.FS.readFile path
  match Json.parse s with
  | .ok j => pure j
  | .error e => throw (IO.userError s!"json parse {path}: {e}")

open Lean (Json) in
def getNat (j : Json) (k : String) : IO Nat :=
  match j.getObjValAs? Nat k with
  | .ok n => pure n
  | .error e => throw (IO.userError s!"cfg {k}: {e}")

end Replay
