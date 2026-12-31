import Verify.Basic

/-!
# Broken copies: one concrete witness per known translation pitfall

Phase 7 of the method. For each pitfall, a tiny instance (checked by `decide`) shows that the mistaken
translation computes something different, so a correct equivalence proof rules it out. Where useful, the
correct version is proved next to it. Reuse these as patterns: replace the toy definitions by your
component's transcribed definitions and keep the witness shape.

| # | Pitfall | Witness |
|---|---|---|
| 1 | linear weight copied without transpose (square layer, shapes match) | `no_transpose` |
| 2 | fused qkv split in the wrong order (`(S, H, 3, D)` vs `(S, 3, H, D)`) | `qkv_split_order` |
| 3 | GQA: `tile` instead of `repeat_interleave` for kv heads | `gqa_tile_vs_repeat_interleave` |
| 4 | fused gate/up split in the wrong layout | `gate_up_split` |
| 5 | scanned-layer stack index (`l / c`, `l % c`) transposed | `scan_index` |
| 6a | RoPE: split-half `rotate_half` vs interleaved pairs | `rope_half_vs_pairs` |
| 6b | M-RoPE: chunked vs interleaved frequency sections | `mrope_sections` |
| 7 | zero-centred norm: `(1 + w)` scale copied as `w` | `norm_one_plus_w` |
| 8 | activation variant (exact vs tanh GELU) | `activation_variant` |
| 9 | dtype cast inserted on one side (e.g. bf16 rounding) | `dtype_cast` |
| 10 | attention segmentation (per frame / per document) | `segmentation_per_frame`, `packed_raw_ids` |
| 11 | position ids not reset per packed document | `position_ids_per_document` |
-/

namespace Verify
namespace Broken

/-! ## 1. Forgot the transpose -/

/-- `kernel = weight` instead of `weight.T` on a 2×2 layer. -/
theorem no_transpose :
    let W : Nat → Nat → Int := fun r c => if r = 0 ∧ c = 1 then 1 else 0
    let x : Nat → Int := fun c => if c = 1 then 1 else 0
    jaxDense 2 W (fun _ => 0) x 0 ≠ torchLinear 2 W (fun _ => 0) x 0 := by
  decide

/-! ## 2. Fused qkv split order -/

/-- Row of the fused `qkv` weight holding query feature `d` of head `h` when the output is reshaped
`(S, 3, H, D)` (all queries, then all keys, then all values). -/
def qRowBlocks (H D h d : Nat) : Nat := (0 * H + h) * D + d
/-- Same, for a per-head reshape `(S, H, 3, D)`. -/
def qRowPerHead (_H D h d : Nat) : Nat := (h * 3 + 0) * D + d

/-- With `H = 2, D = 1`, head 1's query would read row 3 (a key row) instead of row 1. -/
theorem qkv_split_order :
    let W : Nat → Nat → Int := fun o _ => (o : Int)
    let x : Nat → Int := fun e => if e = 0 then 1 else 0
    torchLinear 1 W (fun _ => 0) x (qRowPerHead 2 1 1 0)
      ≠ torchLinear 1 W (fun _ => 0) x (qRowBlocks 2 1 1 0) := by
  decide

/-! ## 3. GQA head mapping -/

/-- HF `repeat_kv`: `x[:, :, None].expand(B, G, n_rep, S, D).reshape(B, G * n_rep, S, D)`;
query head `g * n_rep + r` reads kv head `g`. -/
def kvHeadRepeatInterleave (nRep h : Nat) : Nat := h / nRep
/-- `jnp.tile(k, (1, 1, n_rep, 1))`: query head `h` reads kv head `h % G`. -/
def kvHeadTile (G h : Nat) : Nat := h % G

theorem repeat_kv_index {g r nRep : Nat} (hr : r < nRep) : kvHeadRepeatInterleave nRep (g * nRep + r) = g :=
  mix_div hr

/-- 4 query heads, 2 kv heads: query head 1 reads kv head 0 in HF, kv head 1 with `tile`. -/
theorem gqa_tile_vs_repeat_interleave : kvHeadTile 2 1 ≠ kvHeadRepeatInterleave 2 1 := by decide

/-! ## 4. Fused gate/up split -/

/-- `gate, up = gate_up_proj(x).chunk(2, dim=-1)`: gate is row `j`, up is row `I + j`. -/
def gateRowHalves (_I j : Nat) : Nat := j
/-- An interleaved reading of the same tensor (`[..., 0::2]` for gate). -/
def gateRowInterleaved (j : Nat) : Nat := 2 * j

theorem gate_up_split :
    let W : Nat → Nat → Int := fun o _ => (o : Int)
    torchLinear 1 W (fun _ => 0) (fun _ => 1) (gateRowInterleaved 1)
      ≠ torchLinear 1 W (fun _ => 0) (fun _ => 1) (gateRowHalves 4 1) := by
  decide

/-! ## 5. Scanned-layer stack index -/

/-- A non-commuting toy layer: append digit `l`. -/
def layerF (l x : Nat) : Nat := 10 * x + l

/-- Correct: block `b`, position `p` is layer `b * c + p` (`foldLayers_blocks`). Broken: `p * nb + b`. -/
theorem scan_index :
    foldLayers 2 (fun b y => foldLayers 2 (fun p => layerF (p * 2 + b)) y) 0 ≠ foldLayers (2 * 2) layerF 0 := by
  decide

theorem scan_index_correct :
    foldLayers 2 (fun b y => foldLayers 2 (fun p => layerF (b * 2 + p)) y) 0 = foldLayers (2 * 2) layerF 0 :=
  (foldLayers_blocks 2 2 layerF 0).symm

/-! ## 6. RoPE layout -/

/-- Split-half: `x * cos + rotate_half(x) * sin`, `rotate_half(x) = cat(-x[q:], x[:q])`, `D = 2q`. -/
def ropeHalf (q : Nat) (cosv sinv x : Nat → Int) : Nat → Int :=
  fun d => x d * cosv d + (if d < q then -(x (d + q)) else x (d - q)) * sinv d

/-- Interleaved pairs `(2i, 2i+1)` (complex-number form). -/
def ropePairs (cosv sinv x : Nat → Int) : Nat → Int :=
  fun d => if d % 2 = 0 then x d * cosv d - x (d + 1) * sinv d else x d * cosv d + x (d - 1) * sinv d

theorem rope_half_vs_pairs :
    ropePairs (fun _ => 0) (fun _ => 1) (fun d => (d : Int) + 1) 0
      ≠ ropeHalf 2 (fun _ => 0) (fun _ => 1) (fun d => (d : Int) + 1) 0 := by
  decide

/-- M-RoPE, chunked sections `[s0, s1, s2]`: frequency `i` uses axis t, then h, then w. -/
def mropeAxisChunked (s0 s1 i : Nat) : Nat := if i < s0 then 0 else if i < s0 + s1 then 1 else 2
/-- M-RoPE, interleaved (HF `apply_interleaved_mrope`): h at `i ≡ 1 (mod 3)`, `i < 3 s1`;
w at `i ≡ 2 (mod 3)`, `i < 3 s2`; t elsewhere. -/
def mropeAxisInterleaved (s1 s2 i : Nat) : Nat :=
  if i % 3 = 1 ∧ i < 3 * s1 then 1 else if i % 3 = 2 ∧ i < 3 * s2 then 2 else 0

/-- Sections `[2, 1, 1]`: frequency 1 is temporal when chunked, height when interleaved. -/
theorem mrope_sections : mropeAxisChunked 2 1 1 ≠ mropeAxisInterleaved 1 1 1 := by decide

/-! ## 7. Zero-centred norm `(1 + w)` -/

/-- HF zero-centred RMSNorm: `x * rsqrt(mean(x²) + eps) * (1 + weight)`; `rms` is the primitive. -/
def hfRmsZC {α : Type} [CSemiring α] (rms : (Nat → α) → α) (w x : Nat → α) : Nat → α :=
  fun i => x i * rms x * (1 + w i)
/-- A plain scaled RMSNorm: `x * rsqrt(...) * scale`. -/
def mtRms {α : Type} [CSemiring α] (rms : (Nat → α) → α) (scale x : Nat → α) : Nat → α :=
  fun i => x i * rms x * scale i

/-- Copying `weight` straight into `scale` (HF initialises `weight` to 0). -/
theorem norm_one_plus_w :
    mtRms (fun _ => (1 : Int)) (fun _ => 0) (fun _ => 1) 0 ≠ hfRmsZC (fun _ => (1 : Int)) (fun _ => 0) (fun _ => 1) 0 := by
  decide

/-- Correct copy (`scale = 1 + weight`, in the norm or in the conversion hook). -/
theorem norm_one_plus_w_fixed {α : Type} [CSemiring α] (rms : (Nat → α) → α) (w x : Nat → α) :
    mtRms rms (fun i => 1 + w i) x = hfRmsZC rms w x := rfl

/-! ## 8. Activation variant -/

/-- Two GELUs are two primitives. Any instance where they differ on a reachable value separates the
models; a theorem assuming `geluTanh = geluErf` would hide exactly this. -/
theorem activation_variant :
    let geluErf : Int → Int := fun z => z + 1
    let geluTanh : Int → Int := fun z => z
    torchLinear 1 (fun _ _ => 1) (fun _ => 0) (fun _ => geluTanh 0) 0
      ≠ torchLinear 1 (fun _ _ => 1) (fun _ => 0) (fun _ => geluErf 0) 0 := by
  decide

/-! ## 9. dtype casts -/

/-- A cast is a primitive (`round_to_bf16 ∘ to_f32`), never `id`. Toy rounding: drop the last bit. -/
def toyRound (z : Int) : Int := z / 2 * 2

/-- `x + pos` (HF, float32) vs `x + cast(pos)` (one side rounds the addend). -/
theorem dtype_cast : (0 : Int) + toyRound 1 ≠ (0 : Int) + 1 := by decide

/-! ## 10. Attention segmentation -/

/-- Per-frame attention: query `s` may read key `s'` iff they are in the same frame of `hw` patches. -/
def allowedPerFrame (hw s s' : Nat) : Bool := s / hw == s' / hw
/-- Whole-clip attention (no segment ids). -/
def allowedWhole (_s _s' : Nat) : Bool := true

/-- Two frames of 4 patches: query 0 may read key 4 without segment ids, not with per-frame segments. -/
theorem segmentation_per_frame : allowedWhole 0 4 ≠ allowedPerFrame 4 0 4 := by decide

/-- Causal packed mask on segment ids: `seg[t] == seg[s] ∧ s ≤ t`. -/
def allowedSeg (seg : Nat → Nat) (t s : Nat) : Bool := seg t == seg s && decide (s ≤ t)

/-- Raw ids `[1, 2, 1]` (three documents, id 1 reused) vs canonical ids `[1, 2, 3]`: token 2 reads
token 0 only with the raw ids. -/
theorem packed_raw_ids :
    allowedSeg (fun t => [1, 2, 1].getD t 0) 2 0 ≠ allowedSeg (fun t => [1, 2, 3].getD t 0) 2 0 := by
  decide

/-! ## 11. Position ids -/

/-- Reference: each packed document is run on its own, so positions restart at the document start. -/
def posPerDoc (start : Nat → Nat) (t : Nat) : Nat := t - start t
/-- Broken: one global `arange` over the packed row. -/
def posGlobal (t : Nat) : Nat := t

/-- Documents `[0, 2)` and `[2, 4)`: token 3 has position 1 in the reference, 3 in the broken version. -/
theorem position_ids_per_document : posGlobal 3 ≠ posPerDoc (fun t => if t < 2 then 0 else 2) 3 := by
  decide

end Broken
end Verify

#print axioms Verify.Broken.no_transpose
#print axioms Verify.Broken.qkv_split_order
#print axioms Verify.Broken.repeat_kv_index
#print axioms Verify.Broken.gqa_tile_vs_repeat_interleave
#print axioms Verify.Broken.gate_up_split
#print axioms Verify.Broken.scan_index
#print axioms Verify.Broken.scan_index_correct
#print axioms Verify.Broken.rope_half_vs_pairs
#print axioms Verify.Broken.mrope_sections
#print axioms Verify.Broken.norm_one_plus_w
#print axioms Verify.Broken.norm_one_plus_w_fixed
#print axioms Verify.Broken.activation_variant
#print axioms Verify.Broken.dtype_cast
#print axioms Verify.Broken.segmentation_per_frame
#print axioms Verify.Broken.packed_raw_ids
#print axioms Verify.Broken.position_ids_per_document
