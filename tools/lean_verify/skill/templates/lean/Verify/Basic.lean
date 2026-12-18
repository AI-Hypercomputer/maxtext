/-!
# Basic.lean: shared foundations for PyTorch-vs-JAX translation proofs

Copy this file into your proof directory unchanged and import it from each component file.
It needs only the Lean 4 core library (no Mathlib).

* Scalars: an abstract commutative semiring `α` (exact arithmetic). Floating-point rounding and
  reassociation are out of scope; they are measured numerically instead (list this as assumption A1).
* Tensors: functions `Nat → … → α` with row-major indices. Theorems are stated "for every in-range
  index", so out-of-range values never matter. (For a single small component, `Fin`-indexed tensors
  avoid range side conditions; see `references/modelling_style.md`.)
* Reductions: `nsum n f = ((0 + f 0) + f 1) + … + f (n-1)`. The lemmas below are the only algebra used.
* Nonlinear primitives (normalisation statistics, activations, exp, rsqrt, cos, casts, …) are parameters of a
  `…Prims` structure in each component file and are never unfolded.
-/

namespace Verify

/-- The operations a model uses: `+`, `*`, `0`, `1`. Models are written over this class only, so they can be
evaluated at `Float` (replay) as well as at any lawful instance. -/
class SemiringOps (α : Type) extends Add α, Mul α where
  zero : α
  one : α

/-- Commutative semiring laws: what "exact arithmetic" means in every theorem. -/
class CSemiring (α : Type) extends SemiringOps α where
  add_assoc : ∀ a b c : α, a + b + c = a + (b + c)
  add_comm : ∀ a b : α, a + b = b + a
  zero_add : ∀ a : α, zero + a = a
  mul_assoc : ∀ a b c : α, a * b * c = a * (b * c)
  mul_comm : ∀ a b : α, a * b = b * a
  one_mul : ∀ a : α, one * a = a
  zero_mul : ∀ a : α, zero * a = zero
  add_mul : ∀ a b c : α, (a + b) * c = a * c + b * c

instance (α : Type) [SemiringOps α] : OfNat α 0 := ⟨SemiringOps.zero⟩
instance (α : Type) [SemiringOps α] : OfNat α 1 := ⟨SemiringOps.one⟩

/-- `Float` operations, for executing models beside the real code (no laws: never used in proofs). -/
instance : SemiringOps Float where
  zero := 0
  one := 1

/-- `Int` instance, used by the concrete counterexamples (`decide`). -/
instance : CSemiring Int where
  zero := 0
  one := 1
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  zero_mul := Int.zero_mul
  add_mul := Int.add_mul

section Algebra
variable {α : Type} [CSemiring α]

theorem add_assoc' (a b c : α) : a + b + c = a + (b + c) := CSemiring.add_assoc a b c
theorem add_comm' (a b : α) : a + b = b + a := CSemiring.add_comm a b
theorem zero_add' (a : α) : (0 : α) + a = a := CSemiring.zero_add a
theorem add_zero' (a : α) : a + (0 : α) = a := by rw [add_comm']; exact zero_add' a
theorem mul_assoc' (a b c : α) : a * b * c = a * (b * c) := CSemiring.mul_assoc a b c
theorem mul_comm' (a b : α) : a * b = b * a := CSemiring.mul_comm a b
theorem one_mul' (a : α) : (1 : α) * a = a := CSemiring.one_mul a
theorem mul_one' (a : α) : a * (1 : α) = a := by rw [mul_comm']; exact one_mul' a
theorem zero_mul' (a : α) : (0 : α) * a = 0 := CSemiring.zero_mul a
theorem mul_zero' (a : α) : a * (0 : α) = 0 := by rw [mul_comm']; exact zero_mul' a
theorem add_mul' (a b c : α) : (a + b) * c = a * c + b * c := CSemiring.add_mul a b c
theorem mul_add' (a b c : α) : a * (b + c) = a * b + a * c := by
  rw [mul_comm', add_mul', mul_comm' b, mul_comm' c]

/-- Lets `ac_rfl` normalise products and sums. -/
instance instAssocMul : Std.Associative (α := α) (· * ·) := ⟨mul_assoc'⟩
instance instCommMul : Std.Commutative (α := α) (· * ·) := ⟨mul_comm'⟩
instance instAssocAdd : Std.Associative (α := α) (· + ·) := ⟨add_assoc'⟩
instance instCommAdd : Std.Commutative (α := α) (· + ·) := ⟨add_comm'⟩

example (a b x y : α) : a * x * y * (b * (x * y)) = a * b * (x * x) * (y * y) := by ac_rfl

theorem add_add_add_comm' (a b c d : α) : a + b + (c + d) = a + c + (b + d) := by
  rw [add_assoc', add_assoc', ← add_assoc' b, add_comm' b c, add_assoc' c]

theorem mul_right_comm' (a b c : α) : a * b * c = a * c * b := by
  rw [mul_assoc', mul_comm' b, ← mul_assoc']

end Algebra

theorem ite_t {β : Type} {c : Prop} [Decidable c] (h : c) (a b : β) : (if c then a else b) = a := by
  simp [h]
theorem ite_f {β : Type} {c : Prop} [Decidable c] (h : ¬ c) (a b : β) : (if c then a else b) = b := by
  simp [h]

/-! ## Finite sums -/

section Sums
variable {α : Type} [CSemiring α]

omit [CSemiring α] in
/-- `nsum n f = ((0 + f 0) + f 1) + … + f (n-1)`. Both sides of every comparison use this fold; when the
two programs reduce in different orders, the lemmas below relate them (exact arithmetic). -/
def nsum [SemiringOps α] : Nat → (Nat → α) → α
  | 0, _ => 0
  | n + 1, f => nsum n f + f n

@[simp] theorem nsum_zero (f : Nat → α) : nsum 0 f = 0 := rfl
theorem nsum_succ (n : Nat) (f : Nat → α) : nsum (n + 1) f = nsum n f + f n := rfl

/-- Sums only read in-range terms. -/
theorem nsum_congr {n : Nat} {f g : Nat → α} (h : ∀ i, i < n → f i = g i) : nsum n f = nsum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [nsum_succ, nsum_succ, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self n)]

theorem nsum_const_zero (n : Nat) : nsum n (fun _ => (0 : α)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [nsum_succ, ih, add_zero']

theorem nsum_add (n : Nat) (f g : Nat → α) : nsum n (fun i => f i + g i) = nsum n f + nsum n g := by
  induction n with
  | zero => exact (add_zero' _).symm
  | succ n ih => rw [nsum_succ, nsum_succ, nsum_succ, ih, add_add_add_comm']

theorem nsum_mul_right (n : Nat) (f : Nat → α) (c : α) : nsum n (fun i => f i * c) = nsum n f * c := by
  induction n with
  | zero => exact (zero_mul' c).symm
  | succ n ih => rw [nsum_succ, nsum_succ, ih, add_mul']

theorem nsum_mul_left (n : Nat) (f : Nat → α) (c : α) : nsum n (fun i => c * f i) = c * nsum n f := by
  rw [mul_comm' c, ← nsum_mul_right]; exact nsum_congr (fun i _ => mul_comm' _ _)

theorem nsum_append (m n : Nat) (f : Nat → α) : nsum (m + n) f = nsum m f + nsum n (fun j => f (m + j)) := by
  induction n with
  | zero => exact (add_zero' _).symm
  | succ n ih => rw [← Nat.add_assoc, nsum_succ, ih, nsum_succ, add_assoc']

/-- A sum over a flattened `(m, n)` axis is the nested sum (row-major index `i * n + j`). -/
theorem nsum_split (m n : Nat) (f : Nat → α) :
    nsum (m * n) f = nsum m (fun i => nsum n (fun j => f (i * n + j))) := by
  induction m with
  | zero => rw [Nat.zero_mul]; rfl
  | succ m ih => rw [Nat.succ_mul, nsum_append, ih, nsum_succ]

/-- Exchange of two finite sums. -/
theorem nsum_comm (m n : Nat) (f : Nat → Nat → α) :
    nsum m (fun i => nsum n (fun j => f i j)) = nsum n (fun j => nsum m (fun i => f i j)) := by
  induction m with
  | zero => exact (nsum_const_zero n).symm
  | succ m ih =>
    rw [nsum_succ, ih, ← nsum_add]
    rfl

theorem nsum_two (f : Nat → α) : nsum 2 f = f 0 + f 1 := by
  show 0 + f 0 + f 1 = _; rw [zero_add']

end Sums

/-! ## Fin-indexed sums (for components whose tensors are typed by their sizes) -/

section FinSums
variable {α : Type} [CSemiring α]

omit [CSemiring α] in
/-- `f 0 + (f 1 + (… + f (n-1)))` over `Fin n`. -/
def vsum [SemiringOps α] : (n : Nat) → (Fin n → α) → α
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.succ_pos n⟩ + vsum n (fun i => f i.succ)

theorem vsum_congr {n : Nat} {f g : Fin n → α} (h : ∀ i, f i = g i) : vsum n f = vsum n g := by
  have : f = g := funext h
  subst this; rfl

end FinSums

/-! ## Layer stacks -/

/-- Apply layers `0, 1, …, n-1` in order: `foldLayers n f x = f (n-1) (… (f 0 x))`. -/
def foldLayers {β : Type} : Nat → (Nat → β → β) → β → β
  | 0, _, x => x
  | n + 1, f, x => f n (foldLayers n f x)

/-- Simulation: if a relation `R` holds initially and every layer preserves it, it holds at the end.
Use it to lift a per-layer equivalence (`R` = "equal on valid positions") to the whole stack. -/
theorem foldLayers_rel {β γ : Type} (R : β → γ → Prop) (n : Nat) (fM : Nat → β → β) (fH : Nat → γ → γ)
    {xM : β} {xH : γ} (h0 : R xM xH) (hstep : ∀ l x y, l < n → R x y → R (fM l x) (fH l y)) :
    R (foldLayers n fM xM) (foldLayers n fH xH) := by
  induction n with
  | zero => exact h0
  | succ n ih =>
    exact hstep n _ _ (Nat.lt_succ_self n) (ih (fun l x y hl hr => hstep l x y (Nat.lt_succ_of_lt hl) hr))

theorem foldLayers_add {β : Type} (m n : Nat) (f : Nat → β → β) (x : β) :
    foldLayers (m + n) f x = foldLayers n (fun i => f (m + i)) (foldLayers m f x) := by
  induction n with
  | zero => rfl
  | succ n ih => show f (m + n) (foldLayers (m + n) f x) = _; rw [ih]; rfl

/-- **Scanned stacks.** Running `nb * c` layers in order is running `nb` blocks of `c` layers, block `b`
position `p` being layer `b * c + p` (stack index `l / c`, cycle index `l % c`). -/
theorem foldLayers_blocks {β : Type} (nb c : Nat) (f : Nat → β → β) (x : β) :
    foldLayers (nb * c) f x = foldLayers nb (fun b y => foldLayers c (fun p => f (b * c + p)) y) x := by
  induction nb with
  | zero => rw [Nat.zero_mul]; rfl
  | succ nb ih => rw [Nat.succ_mul, foldLayers_add, ih]; rfl

theorem foldLayers_congr {β : Type} (n : Nat) {f g : Nat → β → β} (h : ∀ l y, l < n → f l y = g l y)
    (x : β) : foldLayers n f x = foldLayers n g x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show f n (foldLayers n f x) = g n (foldLayers n g x)
    rw [ih (fun l y hl => h l y (Nat.lt_succ_of_lt hl)), h n _ (Nat.lt_succ_self n)]

/-! ## Index arithmetic (row-major reshapes) -/

theorem mix_div {a b n : Nat} (hb : b < n) : (a * n + b) / n = a := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hn, Nat.div_eq_of_lt hb, Nat.zero_add]

theorem mix_mod {a b n : Nat} (hb : b < n) : (a * n + b) % n = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

theorem mix_lt {a b n m : Nat} (ha : a < m) (hb : b < n) : a * n + b < m * n := by
  have : a * n + n ≤ m * n := by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right n ha
  omega

/-- `k = (k / n) * n + k % n`. -/
theorem div_mod_eq (k n : Nat) : k / n * n + k % n = k := by
  rw [Nat.mul_comm]; exact Nat.div_add_mod k n

theorem div_lt_of_lt_mul' {k m n : Nat} (h : k < m * n) : k / n < m := by
  apply Nat.div_lt_of_lt_mul; rw [Nat.mul_comm]; exact h

/-- `view` then `unview` of a `(mm * nb, E)` tensor through `(nb, mm * E)` is the identity on valid
features: `X (mm * (s / mm) + (s % mm * E + f) / E) ((s % mm * E + f) % E) = X s f`. -/
theorem view_unview {α : Type} {mm E : Nat} (X : Nat → Nat → α) (s f : Nat) (hf : f < E) :
    X (mm * (s / mm) + (s % mm * E + f) / E) ((s % mm * E + f) % E) = X s f := by
  rw [mix_div hf, mix_mod hf, Nat.div_add_mod]

/-! ## Linear layers -/

section Linear
variable {α : Type} [CSemiring α]

omit [CSemiring α] in
/-- PyTorch `nn.Linear(nIn, ·)`: `weight[r][c]`, `y[r] = bias[r] + Σ_c x[c] * weight[r][c]`. -/
def torchLinear [SemiringOps α] (nIn : Nat) (W : Nat → Nat → α) (b : Nat → α) (x : Nat → α) : Nat → α :=
  fun r => b r + nsum nIn (fun c => x c * W r c)

omit [CSemiring α] in
/-- Flax/MaxText `DenseGeneral` with one input axis: `kernel[c][r]`. -/
def jaxDense [SemiringOps α] (nIn : Nat) (K : Nat → Nat → α) (b : Nat → α) (x : Nat → α) : Nat → α :=
  fun r => b r + nsum nIn (fun c => x c * K c r)

omit [CSemiring α] in
/-- Weight copy for a linear layer: `kernel = weight.T`. -/
def copyLinear (W : Nat → Nat → α) : Nat → Nat → α := fun c r => W r c

theorem dense_copy_eq (nIn : Nat) (W : Nat → Nat → α) (b x : Nat → α) :
    jaxDense nIn (copyLinear W) b x = torchLinear nIn W b x := rfl

end Linear

/-! ## LayerNorm

PyTorch `nn.LayerNorm`: `y = (x - mean) * rstd * weight + bias`.
Flax `nnx.LayerNorm`: `y = (x - mean) * (rsqrt(var + eps) * scale) + bias`.
`mean` and `rstd` are primitives: same mathematical function on both sides (Flax's E[x²]−E[x]² variance
only changes rounding). The epsilon is passed as a code so that a literal mismatch stays visible. -/

structure NormPrims (α : Type) where
  mean : Nat → (Nat → α) → α
  /-- `rstd epsCode n x`; `epsCode` names the epsilon literal (e.g. 6 for 1e-6). -/
  rstd : Nat → Nat → (Nat → α) → α
  sub : α → α → α

/-- Statistics of a length-`n` vector read only its first `n` entries. Needed only with `Nat`-indexed
rows; record it in the assumption table. -/
structure NormPrims.Local {α : Type} (P : NormPrims α) : Prop where
  mean_congr : ∀ n (x y : Nat → α), (∀ i, i < n → x i = y i) → P.mean n x = P.mean n y
  rstd_congr : ∀ e n (x y : Nat → α), (∀ i, i < n → x i = y i) → P.rstd e n x = P.rstd e n y

section LayerNorm
variable {α : Type} [CSemiring α]

omit [CSemiring α] in
def torchLayerNorm [SemiringOps α] (P : NormPrims α) (eps n : Nat) (w b : Nat → α) (x : Nat → α) : Nat → α :=
  fun i => P.sub (x i) (P.mean n x) * P.rstd eps n x * w i + b i

omit [CSemiring α] in
def flaxLayerNorm [SemiringOps α] (P : NormPrims α) (eps n : Nat) (scale bias : Nat → α) (x : Nat → α) : Nat → α :=
  fun i => P.sub (x i) (P.mean n x) * (P.rstd eps n x * scale i) + bias i

/-- Weight copy weight→scale, bias→bias, same epsilon code: the two LayerNorms agree. -/
theorem layerNorm_eq (P : NormPrims α) (eps n : Nat) (w b x : Nat → α) :
    flaxLayerNorm P eps n w b x = torchLayerNorm P eps n w b x := by
  funext i; simp only [flaxLayerNorm, torchLayerNorm, mul_assoc']

theorem torchLayerNorm_congr {P : NormPrims α} (hP : P.Local) (eps n : Nat) (w b : Nat → α)
    {x y : Nat → α} (h : ∀ i, i < n → x i = y i) {i : Nat} (hi : i < n) :
    torchLayerNorm P eps n w b x i = torchLayerNorm P eps n w b y i := by
  simp only [torchLayerNorm, h i hi, hP.mean_congr n x y h, hP.rstd_congr eps n x y h]

end LayerNorm

end Verify

#print axioms Verify.nsum_split
#print axioms Verify.foldLayers_blocks
#print axioms Verify.layerNorm_eq
