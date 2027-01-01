<!--
 Copyright 2023–2027 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# `shard_mode: explicit` vs `shard_mode: auto` — a measured performance analysis

**Status:** investigation report. Measured 2026-08-31 on a TPU v5p slice (4 JAX devices / 8 TensorCores,
95.7 GiB HBM per device), JAX 0.11.1, MaxText branch `chengnuojin-trainer-fix` @ `671cec44d`.
Revised 2026-09-02 with the shipped fix (`lm_head_weight_grad_in_kernel_order`) and two negative
results; see §8 item 1 and §8 item 2. Where a claim was superseded the original is kept and marked,
because two of the corrections reverse a conclusion that looked solid at the time.
Revised 2026-09-03: the whole matrix re-measured at above-gate geometry (§5.4), the LM-head flag
turned **on by default** where it can act, a second flag added for the dense-layer gradients (§4.8),
and a mode-independent 1.4% win found along the way (§5.5; opt-in, via `rope_direct_position_freqs`).
Revised again 2026-09-03 after a depth sweep: **every "explicit wins" row in this document sits at a
scanned-stack depth where an unrelated XLA layout pathology inflates both modes by ~25% (§4.9)**.
With those depths excluded explicit needs *both* kernel-order flags to reach parity, so
`dense_weight_grad_in_kernel_order` now also defaults on under explicit (§4.8), and both flags are
now implemented with `jax.sharding.auto_axes` rather than a hand-written `custom_vjp` (§8 item 01).
The eight-model matrix was then re-run on that build at healthy depths: **§5.6 supersedes §5.4 and
is the table to quote.**
Revised 2026-09-07 with a third flag, `lm_head_vocab_parallel` (§4.10, §8 item 03), which rotates the
untied LM head onto its vocab dimension and is the largest sharding win in this document (**qwen3
−10.94%**). With it on by default under explicit, explicit beats `auto` on **all eight** onboarded
models — median **−1.283%**, worst **−0.559%**, no row inside its rep spread: **§5.7 supersedes §5.6
and is the table to quote.** Read §5.7's Table B before quoting Table A, though — the new flag is
mode-neutral, and the like-for-like comparison is still a tie.
Three further explicit-only levers (`to="reduced"`, `psum_scatter`, `reduced=` outside `shard_map`)
were implemented and are negative; they are in §8's negative-results table.
Revised again 2026-09-07: `lm_head_vocab_parallel` is a layout fix rather than a `shard_mode`
feature, so it **now defaults on under `auto` too** — worth **−2.63%** to `auto` users, who
previously had to write it out (§5.8). That makes §5.7's **Table B**, not Table A, the
shipped-defaults comparison, and Table B is a tie: **±0.21% across fsdp 4, dp 4 and tp 4 on both
models checked**. Three more explicit-only levers were tried against that fair baseline and are also
negative (`unreduced=` GA hoisting with `data > 1`, ZeRO-1, tensor parallelism); they are in §8's
table. The standing conclusion is **parity, reliably** — choose the mode on capability, not speed.

`shard_mode` (`src/maxtext/configs/base.yml:616`) selects how MaxText expresses sharding:

- **`auto`** — `jax.lax.with_sharding_constraint`. A *hint*. GSPMD/Shardy is free to propagate it
  backwards into producers, refine it, sink it, or drop it.
- **`explicit`** — `jax.sharding.reshard` on an all-`AxisType.Explicit` mesh (JAX sharding-in-types).
  A *typed conversion*. The sharding becomes part of the value's type and the transfer is emitted at
  exactly that program point.

The entire switch is one branch, `maybe_shard_with_name` at `src/maxtext/utils/sharding.py:125-129`:

```python
if shard_mode == ShardMode.EXPLICIT:
    return reshard(inputs, named_sharding)
else:
    return jax.lax.with_sharding_constraint(inputs, named_sharding)
```

plus mesh construction at `src/maxtext/utils/maxtext_utils.py:2263-2268`, which stamps *every* mesh
axis `Explicit` or *every* axis `Auto` — there is no partial adoption.

______________________________________________________________________

## 1. Executive summary

01. **The root cause of the regression is an optimization barrier, not sharding policy.** Under
    explicit, Shardy materializes a `custom-call(custom_call_target="Sharding")` on every pinned
    intermediate. On llama2 that is **65 such calls under auto vs 1,276 under explicit** (qwen3:
    65 vs 1,494), and the pre-optimization jaxpr is otherwise near-identical (42 dots and 49
    transposes in both; every non-`Sharding` opcode delta ≤ +33). The custom-call is a semantic
    no-op, but it sits *between* the unembedding weight-gradient `dot` and its `transpose`, and XLA's
    algebraic simplifier will not fold `transpose(dot(A,B)) → dot(B,A)` across it. Census on the
    dp4 module: **auto has 17 adjacent (foldable) transpose-of-dot pairs, explicit has 0.**

02. **Two concrete costs follow from that one barrier.**

    - **A lost reduce-scatter.** Under auto the vocab weight-gradient `all-reduce` feeds a
      `dynamic-slice`, and XLA rewrites the pair into a real reduce-scatter. Under explicit the
      gradient is transposed, the FSDP shard dim becomes minor-most, the pattern no longer matches,
      and a plain full all-reduce is emitted — **2× the wire bytes for that tensor** (1.5·D vs
      0.75·D on a 4-way ring; 49.15 MB vs 24.58 MB per device on llama2).
    - **Six relayout copies per step.** `entry_computation_layout` is identical in both modes and
      the optimizer state is donated, so the `{0,1}`-pinned Adam chain must be converted in and out:
      three copies for `logits_dense.kernel` / `mu` / `nu` on the way in, three on the way out.
      196.6 MB/step on llama2, up to 1.57 GB/step at emb 4096. **Added copy bytes separate the sign
      of the effect perfectly**: the only three configs of 25 that add ~zero (gemma, gemma2, tp4) are
      exactly the three that get faster; all 22 that add ≥ 66 MB regress.

03. **Collective *bytes* are not identical — the byte counter was wrong.** A naive counter
    reads the `all-reduce` *inside* auto's `kind=kCustom, calls=%all-reduce-scatter.N` fusion at its
    full pre-slice shape, so it reports "unchanged". `after_codegen` shows the truth:
    `reduce-scatter` lines are **llama2 12 → 4, mistral 12 → 4, mixtral 12 → 6, qwen3 10 → 4**.
    The same fusion is booked as FUSION rather than COLLECTIVE by the xplane classifier, so a large
    part of the apparent "collective time doubled" is reclassification. Everywhere this document
    previously said "identical bytes", read "identical *static* byte counts, which is an artifact".

04. **The penalty does not simply amortize with scale.** Its *instruction count* is fixed (always the
    same six copies); its *cost* is not, and the ladder reads **non-monotone**: w512 +4.80% → w2048
    +0.96% → w4096 **+1.49%**. The largest absolute penalty in the whole 28-run sweep (**+1111 µs**)
    is at the *largest* width. Regressing step delta on measured copy time over 12 configs gives
    `Δ = −8.7 + 1.37·copy_µs`, **R² = 0.449** — the copies explain about half the variance.

    > *Correction (2026-09-02).* "Non-monotone" conflates two regimes. w512 is the only rung below
    > XLA's 512-byte minor-most AR→RS gate (§4.2), so it pays mechanism A **and** mechanism B; w2048
    > and w4096 pay only B. Within the above-gate regime the ladder is monotone increasing in width
    > (+0.96% → +1.49%), which is what the relayout-copy model predicts. The practical consequence is
    > sharper than the original claim: **the emb-512 numbers throughout this document overstate what
    > a production-geometry job sees**, and any fix validated only at emb 512 is validated on an
    > artifact. See §8 item 1.

05. **The 16-layer near-zero is cancellation, not amortization.** At d16 the six copies still cost a
    measured **345.2 µs/step**; they are masked by an unrelated **−242 µs** win inside the layer
    scan (and a −390 µs `concatenate` swing). Pooling all four d16 runs per mode gives **+70.7 µs =
    +0.088%, t = 4.5** — a small but statistically significant penalty, not noise.

06. **Tensor parallelism is the only win, and for a different reason entirely.** llama2-tp4's
    −0.61% headline is inflated ~3× by module-launch lead time; the true device-side effect is
    **−0.21%** (−9.3 µs, reproduced independently on TPU:1). The mechanism is not the vocab tensor
    at all — it is the RMSNorm **scale** reshard at `normalizations.py:34-51`, which lets explicit
    write the optimizer update straight into the donated parameter buffers and saves auto's 14
    buffer-aliasing copies.

07. **One headline number in the matrix is a harness artifact, not a model property.** gemma3's
    +4.49% happens because the shrink sets `base_num_decoder_layers=4`, which is *less than*
    `len(GEMMA3_ATTENTION_PATTERN) == 6`, so `scan_length = 4 // 6 = 0` (`nnx_decoders.py:801`) and the
    whole decoder is **unrolled** into `layers_remainder`. gemma3 is the only model in the sweep
    compiled with zero `while` loops, and unrolling is what makes explicit lose. Re-running the
    same config at more layers: **L4 +4.54% → L6 +1.87% → L12 −0.58%.** Nothing about local/global
    attention, the 262144 vocab, or multimodal code is involved.

08. **`reduced=` / `unreduced=` PartitionSpec tags are a real explicit-only capability but account
    for 0.0% of every number in this document.** `moe.py` contains zero occurrences; the tags live
    only in `deepseek_batchsplit.py` and `gradient_accumulation.py`, behind a gate
    (`gradient_accumulation.py:77`) that requires `data > 1`. Every measured run had `data=1` and
    `gradient_accumulation_steps=1`. Nothing in the MoE path participates in any measured delta.

09. **Explicit forfeits capabilities**: `check_vma` (which `base.yml:783` calls a performance win) is
    hard-rejected, `fused_qkv=True` is a trace-time error, context parallelism on the
    `dot_product`/GPU-flash paths is a trace-time error, and `P.UNCONSTRAINED` is illegal.

10. **There is a fix, it is measured, and it ships here off by default.** The barrier itself cannot be
    removed — it comes from JAX's `lower_with_sharding_in_types`, which annotates every
    sharding-in-types primitive on an all-Explicit mesh, not from any MaxText pin (§4.5; the earlier
    "stop pinning the logits output" recommendation was tested and produces a 0-line HLO diff, and
    so does eliding the redundant barriers — §8 item 2). What can be removed is the *need* for the
    fold: write the LM head's weight gradient by hand so it contracts straight into the kernel's
    stored axis order. `lm_head_weight_grad_in_kernel_order: true` does that. It recovers the
    reduce-scatter of item 02 — the emitted `%all-reduce-scatter` is byte-for-byte auto's — and
    drives the six relayout copies to zero, without touching the stored kernel, the checkpoint, or
    initialization. Median across seven configs: explicit alone **+4.59%**, with the flag
    **−0.57%**. At production geometry, where there was nearly nothing to recover, it is neutral
    (**+0.03%** and **−0.57%**). See §8 item 1.

    > *Revised (2026-09-03).* "Off by default" no longer holds. Re-measured across all eight models
    > at above-gate geometry the flag has **never lost to `auto`** — on any model, at any depth
    > (L12/L14/L16), at any vocab (4096 or 32000) — while explicit without it is +3.25% on qwen3.
    > It is therefore now tri-state and resolves to **on** wherever it can act: `shard_mode: explicit` and an untied head. Writing it out is only needed to reproduce a measurement.

    > *Revised again (2026-09-03).* The mechanism is unchanged; the implementation is not. The
    > hand-written `custom_vjp` has been replaced by a `jax.sharding.auto_axes` region around the
    > forward dot, which drops the barrier for the length of that one dot and lets Shardy
    > re-propagate the operands' shardings exactly as `shard_mode: auto` would — so XLA performs the
    > fold itself instead of MaxText hand-writing around it. Same step times to within 0.15 pp on all
    > five models measured both ways, 114 fewer lines, gradients now **bit-identical** to the default
    > rule rather than agreeing to rounding, and it works at all 17 call sites including MLA
    > (§8 item 01).

11. **With that default, explicit is faster than `auto` on five of eight onboarded models and inside
    the run-to-run spread on a sixth.** The one number a user needs is §5.4: at emb 2048 / mlp 8192 /
    16 layers, with nothing in the config but `shard_mode`, the median across the eight models is
    **−0.330%** and the worst case is gemma3 at **+0.803%** — down from a +3.25% worst case before
    this revision. Both remaining non-wins (gemma3, deepseek) are fixed by a second flag,
    `dense_weight_grad_in_kernel_order`, which ships default-off because its sign is model-dependent
    (§4.8): it is worth 0.90 pp on gemma3 and 0.16 pp on deepseek, and costs 0.06–0.60% on the other
    six. With those two per-model settings applied, no model regresses by more than 0.041%.

    > *Superseded (2026-09-03).* Both halves of this item are contaminated by §4.9. **Sixteen layers
    > is one of the depths where the layout pathology fires**, and that pathology is worth ~25% of
    > step time — enough that scheduling noise inside it swamps a 0.4% sharding effect and, on five
    > of eight models, flips its sign. Re-measuring llama2 at L16 with the pathology removed
    > (`param_scan_axis: 0`) turns the "explicit wins by 0.494%" of §5.4 into **explicit loses by
    > 1.482%**, and the dense flag takes it to **+0.006%**. Across 15 (model, depth) pairs at
    > *healthy* depths the LM-head flag alone leaves a median **+0.463%** penalty (worst +1.038% on
    > gemma2) while both flags together give a median **+0.005%** and a full range of
    > **−0.183% … +0.134%**. So the second flag is not a two-model carve-out at all — it is the other
    > half of the fix, it now defaults on under explicit too, and the honest summary of both is
    > *parity with `auto`, reliably*, rather than a win. The eight-model matrix re-run on that build
    > at healthy depths is **§5.6**: median **+0.000%**, worst **+0.133%**, and the only two rows
    > outside their own rep spread are `gemma-2b` (−0.685%) and `gemma3-4b` (−0.374%), both wins.

12. **The largest single win found here is not a sharding fix at all.** By default
    `YarnRotaryEmbedding` builds its whole `[max_position_embeddings, head_dim/2]` frequency table
    inside every layer of every step in order to read `max_target_length` rows out of it —
    `f32[163840, 32]` on deepseek, 0.6% of it used. Computing the needed rows directly from
    `position` is **−1.4% of step time, equally in both modes** (§5.5), and is available as the
    opt-in `rope_direct_position_freqs: true`. It is called out here because it was invisible to
    every mode-comparison in this document until a detector was pointed at ops whose output is ≥ 8×
    their input: A/B diffing two modes cannot find work that both modes do.

    > *Superseded (2026-09-02).* This item previously recommended `lm_head_kernel_transposed`, which
    > stores the kernel as `[vocab, embed]`. That flag reaches the same layout but is slower on four
    > of seven configs, has no checkpoint-conversion path, and — because `jax.random` draws a
    > different matrix from the same seed at the flipped shape — perturbs the loss ~35× more than
    > explicit's own noise. It has been removed rather than shipped alongside a strictly better flag.

13. **The biggest number found in this whole investigation is not a sharding number either: a
    scanned stack whose length is 8, 16, 24 (or 2 or 4) costs ~25% of step time, in both modes.**
    `param_scan_axis: 1` stacks each parameter as `[in, L, out]`. At those lengths XLA assigns the
    gradient stack layout `{2,0,1}` instead of `{2,1,0}`, so the per-iteration
    `dynamic-update-slice` writes a degenerate `T(1,128)`-tiled slice: **8.16 ms of a 36.5 ms step**
    on llama2 at L8. Walking depth 2→24 the ns/layer trend is flat at ~3.3 M except at exactly those
    lengths, where it jumps 25–34%. `param_scan_axis: 0` removes it (**L8 −23.6%, L16 −24.9%**) and
    costs 0.18–0.28% at healthy depths. It survives at production geometry (+14.1% at L8, +11.5% at
    L16). See §4.9 — and note that **every benchmark in this document before §4.9 used a stack length
    of 4, 8 or 16**, so it is the most consequential methodology finding here.

14. **The largest sharding number in this document is on a tensor nobody was looking at: the untied
    LM head's FSDP axes are on the wrong dimension.** `base.yml` shards the `[embed, vocab]` kernel
    along `embed` — the *contracting* dimension — so every step all-gathers the entire kernel forward
    and moves a same-shaped weight gradient back. Rotating it (`embed` replicated, FSDP on `vocab`)
    puts both collectives on the *hidden state* instead and leaves the weight gradient needing no
    collective at all. The traffic ratio is `vocab_size / (batch·length)`: at this benchmark's
    geometry that is 196.6 MB → 25.2 MB per device per step on llama2, and 1,400.2 MB → 25.2 MB on
    qwen3. Paired profiles confirm it instruction by instruction, and turn up a fact neither §4.2 nor
    §8 item 01 could have reached: **qwen3's head weight gradient is a full `all-reduce` of
    `bf16[2048,151936]` — 6.7 ms, 7.7% of step time — in `auto` and `explicit` alike** (they agree to
    0.4%), because XLA's AR→RS rewrite simply does not fire at that shape. Measured, under explicit:
    **qwen3 −10.94%, llama2 −1.72%, mistral −1.68%, deepseek
    −1.31%, mixtral −1.12%** (§4.10). `lm_head_vocab_parallel` ships tri-state and resolves to **on**
    under `shard_mode: explicit` with an untied head, no MTP and no vocab tiling. The price is that
    the logits come out vocab-sharded, so the loss builds its one-hot targets shard-locally from a
    vocab-sharded iota; cross entropy's two vocab reductions become 16 KB collectives. Checkpoints
    are unaffected — the stored shape is identical and only its sharding differs.

    > **This flag is mode-neutral, and that matters for how item 11 should be read.** `auto` reaches
    > the same layout when told to and wins by the same amount (llama2 −1.80%, qwen3 −10.96%, all
    > five models within 0.08 pp of their explicit column). So **§5.7's Table A — explicit is now
    > faster than `auto` on all eight onboarded models, median −1.283%, worst −0.559%, every row well
    > outside its rep spread — is a statement about the shipped defaults, not about sharding-in-types.**
    > Force the flag on in both modes (Table B) and the answer reverts to the tie item 11 describes:
    > median −0.033%, range −0.152% … +0.068%. Both tables are true; they answer different questions,
    > and §5.7 says which is which.

    > *Revised (2026-09-07).* **The flag now defaults on under `auto` as well**, which is the right
    > resolution of the paragraph above: a mode-neutral layout fix should not be withheld from half
    > the users, and quoting the resulting gap as a sharding result was misleading. Measured directly,
    > `auto` llama2-L12 goes 49,746 → 48,440 µs, **−2.63%**, and the resolved default lands on the
    > forced-on number. The consequence is that **Table B is now the shipped-defaults table**, and the
    > shipped-defaults answer is a tie: llama2 −0.027%, qwen3 −0.056%, dp4 −0.117%, tp4 +0.204% (§5.8).
    > Two open items close with it — pure data parallelism, flagged in the practical guidance below as
    > "+10% and not re-measured", is **−0.117%**; and tensor parallelism, §5.2's one explicit win, is
    > **+0.204%** once measured at healthy depth with the flag on in both arms.

**Practical guidance:** as of the 2026-09-07 revision, all three flags default on wherever they can
act and `lm_head_vocab_parallel` — much the largest of them — defaults on under **both** modes (with
the default rule set and no expert or context parallelism, the setting measured here), so
**nothing needs to be written out in either mode and the two are within ±0.21% of each other
everywhere they were compared** (llama2 fsdp4 −0.027%, qwen3 fsdp4 −0.056%, llama2 dp4 −0.117%,
llama2 tp4 +0.204%; §5.8). The honest one-liner is *parity, reliably* — down from a +3.25% worst case
before this work, and with a −2.63% absolute speedup that `auto` users now get for free.
**Choose the mode on capability (§6, §7), not on speed.** Two things to still verify for yourself:
the vocab-parallel head's win scales with `vocab_size / (batch·length)` and this benchmark's
`batch·length` is only 4,096, so expect less of it at production batch and sequence length; and if
your `base_num_decoder_layers` is a multiple of 8 you are paying §4.9's ~25% in both modes and should
try `param_scan_axis: 0`.

> *Revised (2026-09-08).* The first of those two caveats has now been measured, and it resolves the
> other way round: at `max_target_length=4096` on 8 TPU7x chips, explicit is faster than `auto` on
> **seven of eight** onboarded models — median **−0.435%**, best −1.147% (qwen3) — and the eighth
> (deepseek2-16b, +0.051% at fsdp 8) wins by −0.059% on the expert-parallel mesh it would actually be
> run on, which is also 6.1% faster than fsdp 8 in both modes. Every model that regressed at 1024
> tokens wins at 4096, because the whole 1024-token deficit is one fixed-size collective — the FSDP
> all-gather of the MLP kernels, identical in count, shape and bytes in both modes, with a 2.3%
> longer async window under explicit — and quadrupling the tokens amortizes it. So *parity, reliably*
> understates it at realistic sequence lengths: the honest one-liner there is **a small but
> consistent win**, still small enough that §6 and §7 remain the right basis for choosing a mode.
> Repeating the sweep under the production SparseCore libtpu set gives seven of eight again (median
> −0.118%) with the two arms swapped — deepseek2 becomes a win, qwen3 becomes the lone +0.046% — so
> no model loses under both flag sets, and none of this depends on a flag this document introduces. See §5.9.

______________________________________________________________________

## 2. Scope: which models are actually onboarded

`src/maxtext/configs/types.py:4142-4168` gates explicit mode to a whitelist:

```python
supported_decoders = {
    "simple",
    "simple_mlp",
    "llama2",
    "deepseek",
    "mistral",
    "mixtral",
    "qwen3",
    "qwen3_moe",
    "qwen3_custom_moe",
    "gemma",
    "gemma2",
    "gemma3",
}
```

plus `use_multimodal` is rejected. Every real model in that set was measured. Exactly one shipped
config defaults to explicit: `src/maxtext/configs/models/deepseek3-671b-batchsplit.yml:61`.

______________________________________________________________________

## 3. Method

### Harness

Purpose-built for this study and not checked in; §9 gives the exact command line. Four pieces:

| piece                   | what it does                                                                                                                                  |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| run driver              | runs one (model, mode) with `--xla_dump_to` + `profiler=xplane`, serialized under `flock`                                                     |
| xplane decoder          | dependency-free XSpace protobuf reader; the installed `tensorboard_plugin_profile` cannot decode xplane on this host                          |
| collective byte counter | counts collectives by kind, bytes from dtype × shape — **see the caveat below, this one under-reports**                                       |
| HLO differ              | signature-bucketed instruction diff (opcode + layout-stripped shape + `dimensions`), since instruction names are unstable across compilations |

### Timing source

MaxText does not log per-step device time, so step time is taken from the xprof `XLA Modules`
line: the median duration of the `jit_train_step` module events on `/device:TPU:0`. With
`skip_first_n_steps_for_profiler=3, profiler_steps=3` there are exactly 3 such events per run.
Device-op time and the collective / fusion / data-movement split come from the `XLA Ops` and
`Async XLA Ops` lines, summed over all 8 TensorCores and all 3 profiled steps — so device-op totals
are larger than wall step time and should be read as *ratios*, not as wall clock.

### Noise floor

Same config (llama2 decoder, emb 2048, mlp 8192, 16 layers, seq 1024, pdbs 1, fsdp 4), 3 independent
runs per mode:

|          |   run 1 |   run 2 |   run 3 |       mean |            stdev |
| -------- | ------: | ------: | ------: | ---------: | ---------------: |
| auto     | 80366.1 | 80394.8 | 80419.1 | 80393.3 µs | 26.5 µs (0.033%) |
| explicit | 80483.6 | 80477.7 | 80466.0 | 80475.8 µs |  9.0 µs (0.011%) |

Largest within-mode spread: 53 µs = **0.066%**. Treat |Δ| below ~0.15% as noise on a *single* pair;
with 4 runs per mode pooled, a +0.09% effect is resolvable (§5.3).

**Cross-validation against a second, independent metric.** On the 21 device-bound configs where the
xprof module span and MaxText's own host-side step time can both be read, the two agree with
**r = 0.96**, and **17 of 21 are slower under explicit on both**. deepseek measures +8.8% device /
+7.1% host. The direction of every headline in this document survives the metric change; only the
sub-1% magnitudes are metric-sensitive (see caveat 3 below).

### Measurement caveats — read these before trusting any number here

1. **A static collective byte total is not a measure of communication volume.** The byte counter
   used here had two independent defects:

   - It sums the *body* of auto's `kind=kCustom, calls=%all-reduce-scatter.N` fusion, so it reads
     the pre-slice `all-reduce` shape and assigns a reduce-scatter and a full all-reduce of the same
     operand the same bytes — even though they differ by exactly 2× on the wire.
   - It is **trip-count-unweighted**: every collective is counted once regardless of its enclosing
     `while`. `scale/d16` (16 layers) and `scale/w2048` (4 layers) report *byte-for-byte identical*
     totals (628,146,216 B auto) while true dynamic volume is **4.20 GB vs 1.34 GB**.

   Use `grep -c reduce-scatter *after_codegen*` instead, and weight by trip count. Once weighted,
   aggregate per-step collective volume really is nearly mode-invariant across all 25 configs
   (|Δ| ≤ 0.70%, max −0.700% at d16) — but that is *aggregate* parity, not per-class parity:
   collective-permute volume **drops 50%** under explicit in the five scale-ladder configs
   (2 → 1 `collective-permute-start(bf16[48,8192])`, `source_target_pairs={{0,1},{1,2},{2,3}}`),
   while gemma2 gains a real extra in-loop `all-gather bf16[1,8,128,512] dimensions={3}` worth
   +4 MiB/step. This also means **collective instruction *count* is an anti-signal**: explicit's
   lower count reflects auto's wins being fused away.

2. **The xplane classifier books `fusion.N` as FUSION even when `calls=%all-reduce-scatter.N`.**
   Part of every "collective % of device time" jump in §5.1 is this reclassification, not new
   communication. Quantified in §4.4.

3. **`train_step_ns_median` includes a variable module-launch lead gap.** Measured at 30–88 µs
   across the 3 profiled steps on TPU:0 — larger than some of the deltas being reported. For
   sub-1% results, cross-check against the op span (first op start → last op end) or the TPU:1
   module span. This matters for tp4 (§5.2) and nothing else in this document.

4. **Shrinking a model can change its compilation structure, not just its size.** gemma3 at
   4 layers takes a completely different code path from gemma3 at 6+ layers (§4.7). **Always check
   `while`-loop count parity between the two dumps before comparing them** — every other model in
   this sweep compiled to `while = 2` or `6/7` in both modes; gemma3 compiled to `while = 0`. A
   shrink that disables the scan is not a proxy for the real model.

5. **The persistent compilation cache silently suppresses HLO dumps.** MaxText defaults
   `jax_cache_dir: "~/jax_cache"` (`base.yml:605`). A cache hit skips compilation, so
   `--xla_dump_to` produces nothing. The harness sets `jax_cache_dir=` to force compilation. Timing
   is unaffected (the executable is identical), but a sweep that trusts `status: ok` alone will
   silently produce empty dumps.

6. **MaxText's own `dump_hlo` config crashes on a local `base_output_directory`.**
   `src/maxtext/utils/gcs_utils.py:89-116` `upload_dump()` calls `parse_gcs_bucket_and_prefix()`
   unconditionally, which raises `IndexError: string index out of range` on a non-`gs://` path — and
   it fires *after* training but *before* the xplane profile is flushed, so you lose the profile.
   The harness drives the dump through `XLA_FLAGS` instead. **This is a real robustness bug.**

### Measured HBM bandwidth

The relayout copies in §4.3 are bandwidth-bound and were used to calibrate the platform:
**2.29–2.38 TB/s** effective across the four ≥ 65 MB cases, i.e. **83–86% of the v5p 2765 GB/s
spec**. The small (16 MB) llama2 copies read back at an implied 3.64 TB/s — above spec — which means
they are partly cached or partly overlapped and their profiled durations *understate* their isolated
cost. Only the ≥ 65 MB cases give a trustworthy reading.

______________________________________________________________________

## 4. The dominant mechanism

Chain, in causal order: **Sharding custom-call barrier → blocked `transpose(dot)` fold → transposed
vocab gradient → (a) lost reduce-scatter and (b) six relayout copies.**

### 4.1 Root cause: the `Sharding` custom-call is an optimization barrier

MaxText builds the unembedding as a separate `DenseGeneral` at
`src/maxtext/layers/nnx_decoders.py:561-573`, whose `kernel_axes` come from
`sharding.lm_head_logical_axes`; in the default orientation that is `("embed_vocab", "vocab")`, so
the parameter is `[emb, V]`. `base.yml:632` maps `embed_vocab → fsdp` and `:631` maps `vocab → [tensor, ...]`; at
fsdp=4 / tensor=1 the kernel is sharded 4 ways on its **contracting** (embed) axis and replicated on
vocab. JAX's `_dot_general_transpose_rhs` computes `dW` as a dot that naturally produces `[V, emb]`
followed by an explicit transpose back to `[emb, V]`. **Both modes emit exactly that pair** in
`before_optimizations`:

```
# auto — llama2, lines 2273-2274: dot and transpose are ADJACENT
%dot_general.80 = bf16[32000,512]{1,0} dot(%convert_element_type.147, %transpose.85),
    lhs_contracting_dims={0,1}, rhs_contracting_dims={0,1}
%transpose.86  = bf16[512,32000]{0,1} transpose(%dot_general.80), dimensions={1,0}

# explicit — qwen3, lines 3446-3449: a Sharding custom-call is INTERPOSED
%dot_general.190 = bf16[151936,512]{1,0} dot(...)
%dot_general.191 = bf16[151936,512]{1,0} custom-call(%dot_general.190),
    custom_call_target="Sharding", sharding={devices=[1,4]<=[4]},
    xla.sdy.sharding=<[{}, {"fsdp"}]>
%transpose.216 = bf16[512,151936]{0,1} transpose(%dot_general.191), dimensions={1,0}
%transpose.217 = bf16[512,151936]{1,0} custom-call(%transpose.216),
    custom_call_target="Sharding", sharding={devices=[4,1]<=[4]}
```

llama2's explicit dump is byte-for-byte the same pattern at V=32000.

The custom-call is semantically a no-op. Its only effect is to stop the algebraic simplifier. The
result is visible in `after_optimizations` as an **unfolded operand order**:

```
qwen3/auto:3721     ROOT %convolution.78 = bf16[512,151936]{1,0:T(8,128)(2,1)} convolution(%fusion.270, %fusion.298), dim_labels=fb_io->bf
qwen3/explicit:3735 ROOT %convolution.78 = bf16[151936,512]{1,0:T(8,128)(2,1)} convolution(%fusion.336, %fusion.285), dim_labels=fb_io->bf
                                           ^^^^^^^^^^^^^^ operands swapped, transpose not folded back
```

Same for llama2 (`bf16[512,32000]` vs `bf16[32000,512]`), mistral, mixtral, deepseek
(`bf16[512,129280]` vs `bf16[129280,512]`) and qwen3_moe.

Scale of the barrier, module-wide:

|                   | Sharding custom-calls | non-`Sharding` instructions | adjacent foldable transpose-of-dot pairs |
| ----------------- | --------------------: | --------------------------: | ---------------------------------------: |
| auto (llama2)     |                    65 |                       1,836 | **17** (+3 already behind a custom-call) |
| explicit (llama2) |                 1,276 |                       1,950 |      **0** (all 17 behind a custom-call) |
| auto (qwen3)      |                    65 |                           — |                                        — |
| explicit (qwen3)  |                 1,494 |                           — |                                        — |

Every other opcode delta between the two pre-optimization modules is ≤ +33 (`add` +33,
`multiply` +28, `constant` +22, `broadcast` +22). The two programs are the same program plus 1,200
barriers.

**Honesty about causality:** this has *not* been proven by rebuilding XLA with the barrier removed.
The evidence is structural and statistical — the modules differ almost only by the custom-calls,
17/17 foldable pairs are adjacent under auto and 0/17 under explicit, and exactly those dots come
out folded under auto and unfolded under explicit. An alternative reading is that XLA's layout
assignment simply made a worse entry-layout choice under explicit (it chose `f32[512,32000]{1,0}`
entry while pinning the internal chain to `{0,1}`; under tp4 it chose `{0,1}` entry and paid
nothing). **Both readings point at the same fix.**

### 4.2 Consequence A — the lost reduce-scatter

Under auto, XLA:TPU pattern-matches the FSDP weight-gradient `all-reduce` feeding a
`dynamic-slice(partition-id*128, 0)` and rewrites it into a genuine reduce-scatter, packaged as a
custom fusion:

```
llama2/auto: %fusion.12 = bf16[128,32000]{1,0} fusion(%fusion.226), kind=kCustom, calls=%all-reduce-scatter.5
  body: %all-reduce.96 = bf16[512,32000] all-reduce(%input.5), replica_groups={{0,1,2,3}},
                         frontend_attributes={from-cross-replica-sharding="true"}
        ROOT %dynamic-slice.111 = bf16[128,32000] dynamic-slice(%all-reduce.96, %multiply.222, %constant.718)
```

Under explicit the gradient is `[V, emb]`, so the shard dim (512 → 128) is minor-most, the rewrite
cannot match, and a plain (combiner-tupled) all-reduce is emitted:

```
llama2/explicit:   %all-reduce.118 = (bf16[512], bf16[32000,512]) all-reduce(%copy-done.146, %fusion.242), channel_id=58
deepseek/explicit: %all-reduce.56  = bf16[129280,512] all-reduce(%fusion.440), channel_id=136
```

`after_codegen` reduce-scatter line counts (2 lines per fusion):

| model   | auto | explicit |
| ------- | ---: | -------: |
| llama2  |   12 |        4 |
| mistral |   12 |        4 |
| mixtral |   12 |        6 |
| qwen3   |   10 |        4 |

On a 4-way ring a reduce-scatter moves `(N−1)/N · D` per device and an all-reduce moves
`2(N−1)/N · D`. For llama2's 32.77 MB vocab gradient that is **24.58 MB vs 49.15 MB** — the wire
traffic for that one tensor genuinely doubles.

Three important limits on this half of the mechanism:

- **It is threshold-dependent, not universal.** At emb ≥ 2048 **both** modes form
  `%all-reduce-scatter.7`. qwen3 (V=151936, 77.79 MB/shard) has a bare all-reduce either way —
  `%all-reduce.25 bf16[512,151936]` 1700.5 µs/step auto vs `bf16[151936,512]` 1695.0 µs/step
  explicit, a 0.3% wash. So **the collective half applies to llama2 / mistral / mixtral / deepseek
  at emb 512 only** — 9 of the 25 measured configs (emb 512 × fsdp ≥ 4 × untied vocab); the relayout
  half (§4.3) is universal.

  Two successive explanations of *why* it bites there have been tested and discarded, so be careful
  with this paragraph's history. It is **not** "the FSDP axis became minor so reduce-scatter is
  impossible": the emb-2048 explicit dump contains
  `%all-reduce-scatter.7 (input.7: bf16[32000,2048]) → bf16[32000,512]` with
  `from-cross-replica-sharding="true"`, so XLA does reduce-scatter along dim 1 of the transposed
  shape. Nor is it the **all-reduce combiner** (`xla_tpu_ars_combiner_threshold_in_bytes`), which is
  what an earlier revision of this section claimed. The actual gate is in
  `tpu-all-reduce-scatter-fusion`: it refuses an AR→DS rewrite when the **per-shard extent of the
  minor-most dimension is below ~512 bytes** — one 128-lane × 32-bit vreg row — independent of
  dtype. Under `[V, emb]` at emb 512 the per-shard minor extent is 128 elements of bf16 = 256 bytes,
  under the bar; at emb 2048 it is 512 × 2 = 1024 bytes, over it. That is the whole emb-512-only
  story.

- **There is a flag, and it is a diagnostic rather than a fix.**
  `--xla_tpu_relayout_group_size_threshold_for_reduce_scatter` (default `INT64_MAX`, i.e. "never
  insert a relayout in order to enable a reduce-scatter"). Setting it to `1` recovers **every** lost
  reduce-scatter in the real MaxText module, which makes it a clean per-config isolation of
  mechanism A. Its sign is model-dependent — deepseek3-tiny 9885.2 → 9710.4 µs (−1.77%, 21.9% of the
  penalty), llama2 −0.5% — so it is an experiment, never a default.

- **It is recoverable, and that is not obvious from the paragraph above.** "The gradient is `[V, emb]`,
  so the shard dim is minor-most and the rewrite cannot match" describes the *symptom*, and an
  earlier revision treated it as terminal for explicit mode. It is not: the orientation is a
  consequence of the unfoldable transpose, so emitting the gradient dot in kernel order removes it at
  the source. With `lm_head_weight_grad_in_kernel_order: true` on llama2/shrink/fsdp4 the explicit
  dump gains a third reduce-scatter fusion, `%all-reduce-scatter.2`, which is byte-for-byte auto's
  `%all-reduce-scatter.5` — `bf16[512,32000] → bf16[128,32000]`, layout `{1,0:T(8,128)(2,1)}`,
  dim-0 dynamic-slice. `lm_head_kernel_transposed` does **not** recover it; it only fixes the
  relayout copies of §4.3. That difference is the whole reason the shipped flag is the `custom_vjp`
  one (§8 item 1).

- **The reduce-scatter is worth less than the bucket in §4.4 suggests.** It halves wire bytes but
  achieves only 91.7–99.3 GB/s versus 130.1–138.8 GB/s for the all-reduce, so the win is 0.66–0.76×
  time, not the ideal 0.50×. The causal control — `--xla_tpu_enable_all_reduce_scatter_fusion=false`
  applied to **auto**, which removes the reduce-scatter while changing nothing else — costs auto only
  **+47.2 µs** on llama2, ≤28% of that config's +168 µs penalty. §4.4's xprof bucket puts the same
  quantity at +126 µs, so **that bucket over-attributes mechanism A by ~2.7×** on llama2; the
  difference is time that overlaps with other work rather than adding to the critical path.

### 4.3 Consequence B — six relayout copies per step (universal)

`entry_computation_layout` is **identical** in both modes (llama2: 6× `f32[128,32000]{1,0:T(8,128)}`

- 6× `f32[32000,128]{1,0:T(8,128)}`) and the optimizer state is donated / input-output-aliased. But
  the `{0,1}` layout from the unfolded transpose propagates through the whole Adam update fusion. So
  explicit must convert `{1,0}→{0,1}` on the way in and `{0,1}→{1,0}` on the way out, for exactly
  three tensors — the `logits_dense` kernel and its Adam `mu` and `nu`:

```
%copy.264 = f32[128,32000]{0,1:T(8,128)} copy(%param.100)  op_name="state['optimizer']['opt_state'][0]['mu']['decoder']['logits_dense']['kernel'].value"
%copy.265 = f32[128,32000]{0,1:T(8,128)} copy(%param.101)  op_name="...['nu']['decoder']['logits_dense']['kernel'].value"
%copy.267 = f32[128,32000]{0,1:T(8,128)} copy(%param.55)   op_name="state['model']['decoder']['logits_dense']['kernel'].value"
%copy.268 = f32[128,32000]{1,0:T(8,128)} copy(%multiply_reduce_fusion.4#1)
%copy.269 = f32[128,32000]{1,0:T(8,128)} copy(%multiply_reduce_fusion.4#3)
%copy.270 = f32[128,32000]{1,0:T(8,128)} copy(%multiply_reduce_fusion.4#2)
```

Auto has **zero** of these in qwen3 / deepseek / qwen3_moe, and exactly **one** in llama2 / mistral /
mixtral. Layout census on llama2, same logical tensor:

|          | `f32[128,32000]{1,0}` | `f32[128,32000]{0,1}` |
| -------- | --------------------: | --------------------: |
| auto     |                    51 |                 **0** |
| explicit |                    18 |                **37** |

These are genuine data movement, not metadata. Both layouts are exactly tile-divisible under
`T(8,128)` (for `{1,0}` on `[128,V]`: 128/8 = 16, 32000/128 = 250; for `{0,1}`: 32000/8 = 4000,
128/128 = 1), so there is no padding component — it is a pure transposing gather at HBM speed. Cost
is **linear in `(d_model / n_fsdp_shards) × vocab_size`** and independent of depth, sequence length,
batch size and MoE-ness. Each copy touches the buffer twice (read + write):

| config                                        | bytes/step | predicted @ 2.37 TB/s |       measured |
| --------------------------------------------- | ---------: | --------------------: | -------------: |
| llama2 / mistral / mixtral (emb 512, V 32000) |   196.6 MB |                 83 µs |      60.2 µs\* |
| deepseek (emb 512, V 129280)                  |   794.3 MB |                335 µs |       336.2 µs |
| qwen3 (emb 512, V 151936)                     |   933.5 MB |                394 µs |       393.7 µs |
| w2048 / d16 / dp4 (emb 2048, V 32000)         |   786.4 MB |                332 µs | 345.1–351.5 µs |
| w4096 (emb 4096, V 32000)                     |   1.573 GB |                664 µs |       659.2 µs |

\* the 16 MB llama2 buffers are small enough to partially overlap; see the bandwidth caveat in §3.

**Added entry-copy bytes separate the sign of the effect perfectly across all 25 configs.** This is
the strongest single generalization in the study: the only three configs that add ~zero copy bytes
(gemma +2.1 MB, gemma2 +2.1 MB, tp4 −0.1 MB) are **exactly** the three non-regressions, and all 22
configs that add ≥ 66 MB regress. No exceptions in either direction.

The critical observation is that the copies do **not** slow the arithmetic — there is an internal
control in the same module. On dp4, the `token_embedder` Adam fusion (same 65.5 MB tensor, same
3 outputs) costs 177,290 ns vs 177,393 ns (0.06% apart), and the `logits_dense` Adam fusion itself
costs 165,019 ns vs 164,015 ns (0.6% apart). **The `{0,1}` layout costs nothing arithmetically; the
copies are purely additive work.**

### 4.4 xprof attribution, with the reclassification separated out

llama2, device-op time summed over 8 cores × 3 steps:

| class         |                  auto |              explicit |          Δ |  Δ per step |
| ------------- | --------------------: | --------------------: | ---------: | ----------: |
| collective    | 2,761,490 ns (13.76%) | 4,358,489 ns (21.20%) | +1,596,999 |     +532 µs |
| data-movement |    307,767 ns (1.53%) |    531,344 ns (2.58%) |   +223,577 |    +74.5 µs |
| fusion        | 6,321,712 ns (31.50%) | 5,067,125 ns (24.65%) | −1,254,587 |     −418 µs |
| other         |         10,678,565 ns |         10,602,167 ns |    −76,397 |      −25 µs |
| **total**     |         20,069,534 ns |         20,559,125 ns |   +489,591 | **+163 µs** |

Measured wall delta is +173 µs/step (4040.3 → 4213.6 µs); the device-op sum predicts +163 µs.

**But the collective row above is misleading.** Auto's reduce-scatter fusions are classified as
FUSION, which is simultaneously why "collective" rises and "fusion" falls. Re-doing the split on
leaf events and separating the two real mechanisms gives an exact 7-bucket decomposition
(each row sums to the measured window delta to the nanosecond):

| model      |   Δ step | vocab RS→AR | 6 relayout copies | all other comm | other data-mvmt | non-comm fusion | matmul/other |    idle | [RS→AR]+[copies] |
| ---------- | -------: | ----------: | ----------------: | -------------: | --------------: | --------------: | -----------: | ------: | ---------------: |
| llama2     | +173,242 |    +126,270 |           +59,776 |        −64,005 |         +28,102 |         +32,478 |         +386 |  −9,765 |       **107.4%** |
| mistral    | +213,052 |    +127,686 |           +73,665 |        −39,648 |         +25,960 |          +9,410 |       −1,629 | +17,608 |        **94.5%** |
| qwen3      | +334,399 |     −12,873 |          +394,852 |        −67,218 |         +31,761 |         −26,873 |       +6,435 |  +8,313 |       **114.2%** |
| deepseek   | +802,952 |    +347,521 |          +335,215 |        +12,135 |         +30,230 |         +61,710 |      −23,160 | +39,301 |        **85.0%** |
| mixtral    | +300,282 |    +128,674 |           +61,129 |              — |               — |               — |            — |       — |        **63.2%** |
| qwen3_moe  | +440,442 |           — |                 — |              — |               — |               — |            — |       — |        **85.4%** |
| qwen3_cmoe | +389,645 |           — |                 — |              — |               — |               — |            — |       — |       **102.0%** |

(ns, per profiled step window on `/device:TPU:0`.)

Two mechanisms account for **85–114%** of the regression in 6 of the 7 affected shrunk models
(mixtral 63%).

> **Caveat added after a causal control was run.** The `vocab RS→AR` column above is an
> *attribution*, not a measurement: it sums xprof durations for the collective that changed shape.
> Disabling the rewrite directly on **auto** (`--xla_tpu_enable_all_reduce_scatter_fusion=false`,
> which removes the reduce-scatter and touches nothing else) costs llama2 only **+47.2 µs**, against
> this table's +126,270 ns for the same quantity — the bucket over-states mechanism A by **~2.7×**,
> because much of that collective time overlaps other work instead of extending the critical path.
> The relayout-copy column does not have this problem: §4.3's independent bytes-÷-bandwidth
> prediction lands within a few percent of the measured value on 4 of 5 configs. Read the
> `[RS→AR]+[copies]` percentages as an upper bound, and the copies as the dominant term.

Of the *apparent* collective-time increase, **75–100% is reclassification** in every
model; the residual real communication delta is +62,265 (llama2), +88,039 (mistral), +359,656
(deepseek), +100,890 (mixtral) — and **negative** in 6 of 10 models (−80,090 qwen3, −142,763 gemma2,
−125,924 gemma3, −54,346 gemma, −53,401 qwen3_moe, −23,283 qwen3_cmoe).

Four alternative explanations were tested and **all four refuted**:

| hypothesis                                      | verdict                            | evidence                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| explicit overlaps less / reshards serialize     | **refuted**                        | occupancy (leaf union / window) 96.30→96.68, 97.57→97.27, 98.96→98.91, 97.35→97.16; idle delta is −5.6% to +4.9% of the step delta. The core is not idling more, it is executing more work.                                                                                                                                                                                                                                |
| tupled all-reduces hide latency worse           | **refuted, opposite sign**         | llama2 in-loop per iteration: auto = 4-operand AR (2.099 MB) 33,462 ns + five AR-scatter fusions (5.243 MB) 87,798 ns = 121,260 ns for 7.081 MB (58.4 GB/s). explicit = 7-operand AR (5.245 MB) 75,461 ns + two AR-scatter fusions (2.097 MB) 34,840 ns = 110,301 ns for 9.440 MB (85.6 GB/s). **Explicit moves +33% bytes in −9% time.** Same sign for mistral (−69,745 ns) and qwen3 (−66,514 ns). Bigger tuples *help*. |
| the transposed collective is slower on the wire | **refuted**                        | qwen3's `all-reduce.28` is the identical collective in both modes, differing only by transposition: `bf16[512,151936]` 1,702,101 ns vs `bf16[151936,512]` 1,689,229 ns = **−0.76%**, inside noise. All-gather totals: qwen3 +0.06%, deepseek +0.06%, llama2 −2.1%, mixtral −0.5%. **Transposing a collective is free on the wire**; the cost is the relayout copies it induces around it.                                  |
| MoE / `unreduced` machinery                     | **refuted — not exercised at all** | see §6.1                                                                                                                                                                                                                                                                                                                                                                                                                   |

### 4.5 Where the barrier comes from — *not* from MaxText's pin

**This section originally blamed MaxText's `out_sharding` pin. That was measured and is wrong.**
The pin is real, but removing it changes nothing: gating it on `shard_mode` the way
`norm_out_sharding` is gated produces a **0-line diff** in the explicit `after_optimizations` dump,
and all six relayout copies survive. Of the 1,276 `Sharding` custom-calls in the explicit llama2
module, **0** originate from the `out_sharding=` argument. Keep reading for what does cause them;
the description of the pin below is retained because it is what a reader will find in the code.

`src/maxtext/layers/nnx_decoders.py:1673-1677` computes an `out_sharding` for the logits
**unconditionally** (unlike `norm_out_sharding` two lines above, which *is* gated on shard_mode):

```python
head_in_axes, _, head_out_axes = self.lm_head_axes
if model_mode in {MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE}:
    out_sharding = create_sharding(self.mesh, (None, None, "activation_vocab"))
else:
    out_sharding = create_sharding(self.mesh, head_out_axes)
```

`head_out_axes` is `("activation_embed_and_logits_batch", "activation_length", "activation_vocab")`
in the default orientation. It is passed into the head at `nnx_decoders.py:1703`.
`src/maxtext/layers/linears.py:493-495` is where it becomes explicit-only:

```python
# out_sharding should be None for auto mesh axis
if self.shard_mode != ShardMode.EXPLICIT:
    out_sharding = None
```

The real source is one level down, in JAX. On an all-`AxisType.Explicit` mesh,
`lower_with_sharding_in_types` (`jax/_src/interpreters/mlir.py:3170-3190`) annotates the output of
**every** sharding-in-types primitive — ~60 of them — with a `Sharding` custom-call. It early-returns
only for an empty, all-manual or all-auto mesh; there is no "the result sharding already equals the
propagated one, skip it" short-circuit. So the barrier between the gradient `dot_general` and its
`transpose` is emitted whether or not MaxText asks for anything. (Correspondingly,
`_dot_general_lower` at `jax/_src/lax/lax.py:6266-6292` accepts `out_sharding` and never reads it —
only `_dot_general_sharding_rule` uses it, to override the output aval.)

Two independent controls pin this down:

- One redundant `jax.lax.with_sharding_constraint` inserted between the dot and the transpose on an
  **auto** mesh reproduces the explicit artifact byte for byte.
- `auto` plus `--xla_disable_hlo_passes=algsimp` reproduces explicit's structure exactly.

So the causal chain is: *any* barrier between the two ops → `algsimp` cannot fold
`transpose(dot(A,B)) → dot(B,A)` → the weight gradient materializes as `[V, emb]`. The fold window is
gone for good by the time the partitioner runs (`algsimp` sits in `simplification-1` at pass 0008-0009;
`xla-partitioner` / `shardy-xla` at 0012-0016), so nothing later can recover it.

That is why the fix in §8 attacks the **orientation** rather than the barrier: the barrier is
structural to sharding-in-types, but a kernel already stored as `[V, emb]` needs no fold in the
first place.

This is still an instance of the general pattern recorded as finding [55] in the accompanying code
review — *pinning an intermediate blocks XLA from propagating the constraint backwards into the
producer* — but here the pin is JAX's, not MaxText's, and it manifests through the **algebraic
simplifier and layout assignment** rather than through sharding propagation.

### 4.6 The natural control: tied embeddings

gemma and gemma2 are **faster** under explicit (−1.39%, −0.66%). Both set
`logits_via_embedding: true`, so `apply_output_head` takes the `attend_on_embedding` branch
(`nnx_decoders.py:1680-1689`) and **never reaches `logits_dense` at all**. There is no separate vocab
weight-gradient dot, no reduce-scatter to lose, and no `f32[emb/4, V]` optimizer chain to relayout.

This is the cleanest evidence for the mechanism: **remove the untied vocab projection and the sign
of the effect flips.** Across the 7 non-tied matrix models the mean regression is +4.5%.

**The all-gather dimension flip that replaces it is free.** All three gemmas show

```
auto:      %all-gather.30 = bf16[262144,512]{1,0:T(8,128)(2,1)} all-gather(%convert_element_type.862), dimensions={1}
explicit:  %all-gather.29 = bf16[512,262144]{0,1:T(8,128)(2,1)} all-gather(%convert_bitcast_fusion),  dimensions={0}
```

HLO layout is minor-to-major, so `{1,0}` on `[262144,512]` and `{0,1}` on `[512,262144]` both put
512 minor. Same physical `(262144, 512)` grid, same `T(8,128)(2,1)` tiling, and the gather axis is
the physical-minor 512 axis (exactly one 128-lane tile per device) either way. It is a pure logical
relabel, and it measures that way — per-step durations over 3 profiled steps:

| model  |                        auto |                    explicit |                     Δ |
| ------ | --------------------------: | --------------------------: | --------------------: |
| gemma3 | 1225.1 / 1223.3 / 1224.8 µs | 1223.7 / 1225.1 / 1224.9 µs | **+0.2 µs (+0.016%)** |
| gemma  | 1206.6 / 1206.1 / 1206.3 µs | 1204.7 / 1207.6 / 1204.9 µs |      −0.6 µs (−0.05%) |
| gemma2 |                   1205.7 µs |                   1204.0 µs |      −1.7 µs (−0.14%) |

**But the flip does cost something one instruction upstream, and this is a universal tied-embedding
tax.** `src/maxtext/layers/embeddings.py:235-240` does
`jnp.asarray(embedding_table, jnp.bfloat16).T` inside `attend_on_embedding`. Under auto XLA folds
the `.T` into the dot's dimension numbers (`dim_labels=bf_oi->bf`), so **one** convert serves both
consumers — `%convert_element_type.862 = bf16[262144,128]` feeds both the input `%gather_fusion` and
the tied-output `%all-gather.30`. Under explicit the transposed value is a distinct typed aval, so
XLA emits `dim_labels=bf_io->bf` and needs a second, differently-shaped value:

```
%convert_element_type.396 = bf16[262144,128]{1,0} convert(%param.193)        [81.8 µs] -> %gather_fusion
%convert_bitcast_fusion   = bf16[128,262144]{0,1} fusion(%param.193)         [82.3 µs] -> %all-gather.29
    fused body: convert(f32[262144,128]) -> ROOT bitcast(bf16[128,262144])
```

The transpose really is a bitcast (free); the **duplicated f32→bf16 conversion of the 128 MB shard
is not**: +82.3 µs (gemma3), +80.6 µs (gemma), +81.2 µs (gemma2) — about 0.75% of a step, in
duplicated HBM traffic, paid by every tied-embedding model including the two that win overall.

What actually carries gemma/gemma2's win is one memory-bound op: the tied-embedding logits matmul,
**−116.6 µs (gemma)** and **−93.4 µs (gemma2)**, i.e. 69% and 78% of their entire net gain. Full
device-op ledger: fusion −314.9 / −433.9 µs against all-reduce + copy penalties of +162.7 / +316.5,
netting −169.1 / −119.7 µs of device-op delta versus measured step deltas of −150.7 / −92.9 µs.

**Unexplained, and flagged rather than asserted:** that same logits matmul is **+47.1 µs in gemma3**
(auto max 772.7 µs < explicit min 788.4 µs, so it is real and not overlap). The HLO transformation
is byte-for-byte the same shape in all three gemmas — rhs `[V,E]{1,0} bf_oi->bf` becomes
`[E,V]{0,1} bf_io->bf`, same physical operand, same `bf16[1024,V]{1,0}` output, same fused epilogue.
The most likely cause is HBM contention (gemma3/explicit has 132 MB/step of extra layout-copy
traffic competing with a 750 µs memory-bound op), but that cannot be proven from a 3-step profile.
It is 10% of gemma3's delta and 69–78% of gemma/gemma2's gain, so it is not a small caveat.

### 4.7 gemma3's +4.49% is an artifact of the shrink, and it reverses at real depth

gemma3 has `logits_via_embedding: true`, identical `bf16[262144,512]` convolutions in both modes,
and **zero vocab relayout copies**. Its communication goes *down* by 125,924 ns. The unembedding
mechanism explains **0% of gemma3**. What it has instead is a structural change nothing else in the
sweep has: **+1243 HLO instructions** (11,209 → 12,452). For comparison, every other model's
instruction delta is between −64 and +71.

**Root cause: the shrunk model never gets scanned.**
`src/maxtext/models/gemma3.py:39-46` defines `GEMMA3_ATTENTION_PATTERN` with length 6, and
`src/maxtext/layers/nnx_decoders.py:801` computes `scan_length = num_layers // 6`. At
`base_num_decoder_layers=4` that is **0**, the main scan is skipped entirely, and all four layers
fall into the unscanned `layers_remainder` block (`nnx_decoders.py:817-824`). Every parameter in the
gemma3 dumps is named `state['model']['decoder']['layers_remainder']['layers_N'][...]` — 262 such
references in auto, 298 in explicit, and zero scanned-layer references. **gemma3 is the only model
in the matrix compiled with `while = 0`;** gemma and gemma2 both scan normally.

Unrolling costs two things that only bite under explicit:

1. **Remat stops being CSE'd.** `remat_policy` defaults to `'full'` (`base.yml:435`). When the block
   is unrolled, the recomputed forward and the original forward live in the *same* HLO computation,
   so XLA can CSE them — and under auto it does: only **61 of 11,209** instructions still carry
   `rematted_computation` metadata. Under explicit the interposed Sharding custom-calls prevent it:
   **1,013 of 12,452**. That is **952 of the +1243 extra instructions (76.6%)**. Directly
   observable: `splash_mha_fwd_segmented_residuals` appears 4× in auto (= 4 layers) but **7×** in
   explicit (4 forward + 3 recomputed), 91.7 → 158.3 µs; `convolution` goes 34 → 54 with 16 of the
   20 extra tagged `rematted_computation`. Device time of remat-tagged top-level ops: **auto 0.0 µs
   (n=0), explicit 212.9 µs (n=75)**.
2. **Every parameter gets its own entry/exit layout copy.** Explicit picks `{0,1}` for 1,202 tensors
   (auto: 475; auto prefers `{1,0}` 1,724× vs explicit 1,250×). Module entry/exit buffers are
   `{1,0}` and donated, so each mismatch is a real copy — and the counts match the unroll exactly:
   48× `f32[128,1024]` (4 layers × {wi_0, wi_1} × {param, mu, nu} × {in, out}), 36× `f32[128,8,128]`
   (q/k/v), 24× `f32[8,128,128]`, 24× `f32[1024,128]` (wo). ~66 MB extra copied per step
   (132 MB HBM traffic) = the observed **+132.6 µs**. Inside a `while` body the loop-carried buffers
   have one fixed layout, so this tax does not exist for gemma/gemma2 — or for gemma3 at ≥ 6 layers.

**The decisive experiment.** Same harness, same flags, only `base_num_decoder_layers` changed:

| layers | structure                  |       auto |   explicit |                      Δ | remat-tagged (auto/expl) | Δ instructions |
| -----: | -------------------------- | ---------: | ---------: | ---------------------: | -----------------------: | -------------: |
|      4 | `scan_length=0`, `while=0` | 10659.8 µs | 11144.3 µs | **+484.4 µs (+4.54%)** |                61 / 1059 |          +1243 |
|      6 | `scan_length=1`            | 12827.8 µs | 13067.8 µs |     +240.1 µs (+1.87%) |              1943 / 1952 |            −71 |
|     12 | `scan_length=2`, `while=2` | 18093.2 µs | 17987.6 µs | **−105.6 µs (−0.58%)** |              2519 / 2552 |            −18 |

L4 reproduces the original +4.49% to within 0.05 pp. The remat asymmetry that drives item 1
disappears at exactly the point the scan appears, and so does the instruction delta. Opcode ledger
across the ladder:

```
  fusion delta      +115.7 (L4)  ->  -193.3 (L6)  ->  -596.7 (L12)
  custom-call delta  +70.4 (L4)  ->    +2.7 (L6)  ->   -16.6 (L12)
  copy delta        +132.6 (L4)  ->  +146.2 (L6)  ->   +59.8 (L12)
  all-reduce delta  +112.4 (L4)  ->  +218.6 (L6)  ->  +378.7 (L12)   <- universal tax, GROWS with depth
```

Attribution of the +486.4 µs at L4 (per-opcode ledger sums to +442.5 µs = 91.0%; residual ~44 µs is
inter-op scheduling gaps): un-CSE'd remat **279.5 µs (57%)**, entry/exit layout copies
**132.6 µs (27%)**, gradient all-reduce repack **112.4 µs (23%)**, duplicated embedding convert
**82.3 µs (17%)**, logits matmul **47.1 µs (10%)**, offset by a **−192 µs** win on weight-gradient
dot relabels. Items 1 and 2 (412 µs, 85% of the delta) exist **only** because `scan_length == 0`.

Three things the +4.49% is *not*, all checked directly:

- **Not multimodal.** `use_multimodal` defaults false (`base.yml:1385`). Neither dump contains a
  single vision tensor — no 1152 or 4304 hidden dims, no 14×14 patch convolution, zero ops with
  image/vision/patch metadata.
- **Not local/global alternation.** With 4 layers, `get_attention_type(0..3)` returns
  `GEMMA3_ATTENTION_PATTERN[0..3]` = `LOCAL_SLIDING` for all four — the shrunk model has **zero**
  global layers, so the alternation never happens. Both dumps carry the same two `s32[1,512,512]`
  mask constants, and the per-layer FSDP weight all-gathers (`all-gather.60-.83`, `bf16[512,8,128]`,
  6 per layer) are 24 in auto vs 25 in explicit and *cheaper* under explicit (245.3 → 223.7 µs). It
  is the pattern **length** (6 > 4), not the alternation, that matters.
- **Not the 262144 vocab.** gemma and gemma2 have the same tied-embedding structure, the same 256 MB
  all-gather and the same 268 MB gradient all-reduce — and the vocab path is precisely where they
  *win*.

**Practical consequence: do not benchmark gemma3 below 6 layers, and always compare `while`-loop
counts before comparing dumps.** The one durable gemma3 finding is the last ledger row: the
gradient all-reduce repack is a real tax that **grows with depth** (+112 → +219 → +379 µs), even
though the total flips negative because the fusion win grows faster.

> *Correction (2026-09-03).* The all-reduce repack tax does not survive the move to above-gate
> geometry. Re-measured at emb 2048 / mlp 8192 / L18, gemma3's `all-reduce` opcode delta is
> **+41.4 µs of 2.52 s of device-op time** across the whole profile (84 ops in both modes) — three
> orders of magnitude below the emb-512 figure as a share of step. It was a small-tensor effect:
> at emb 512 the repacked tuple is latency-bound, and merging it removes the only work that was
> available to overlap it. Read the ladder above as a property of the shrink, not of gemma3.
> What *does* survive at real width is §4.8.

### 4.8 Consequence C — the dense-layer weight gradient's layout is un-pinned, and that cuts both ways

§4.2 and §4.3 are about *one* dot, the untied LM head, and they are about a transpose that XLA
declines to fold. There is a second, broader effect on every other `DenseGeneral` in the model, and
it is not a missed optimization at all — it is a **layout choice that explicit hands to XLA and
`auto` does not**.

Under `auto` the weight gradient's layout is derived from the stored parameter's, because GSPMD
propagates the constraint through. Under explicit the `Sharding` custom-calls sit between the two,
layout assignment cannot propagate across them, and XLA picks whatever layout the gradient `dot`
itself prefers — `{1,2,0}` for an `f32[1, embed_shard, mlp]` MLP kernel gradient, i.e. **embed
minor-most**, the transposed orientation. Whether that costs or pays depends entirely on what
consumes the gradient, and the sign is not the same for all models.

The evidence is a single opcode. Device-op totals for `copy`, d16 geometry (emb 2048, mlp 8192),
3 profiled steps summed over all eight core planes, one rep:

| model (d16)               |               `auto` |               `explicit` | `explicit` + dense flag |
| ------------------------- | -------------------: | -----------------------: | ----------------------: |
| llama2 (scan stack 16)    | 1128 ops / 27,694 µs | 1896 ops / **26,234 µs** |    1128 ops / 27,682 µs |
| mistral (16)              |        1116 / 27,850 |        1884 / **26,298** |           1116 / 27,849 |
| qwen3 (16)                |        1116 / 31,180 |        1884 / **29,556** |           1116 / 31,771 |
| gemma3-L18 (scan stack 3) |      792 / **2,425** |            2304 / 10,110 |             792 / 2,391 |

Two things to read off that table.

**The flag is a become-`auto` switch for this opcode, exactly.** Turning
`dense_weight_grad_in_kernel_order` on reproduces `auto`'s copy count *op for op* on all four models
— 1128 vs 1128 on llama2, 792 vs 792 on gemma3 — and its cost to within 1.4% (llama2 −0.04%,
mistral −0.01%, gemma3 −1.4%, qwen3 +1.9%). It is not "removing a redundant copy"; it is declining
XLA's alternative layout.

**On the deep-scan models XLA's alternative layout is the better one.** llama2/mistral/qwen3 relayout
the MLP kernel gradient in *both* modes — the target is the optimizer's `f32[1,512,8192]{2,0,1:T(1,128)}`
— and the only difference is the source:

```
auto      f32[1,512,8192]{2,0,1:T(1,128)} copy(f32[1,512,8192]{2,1,0:T(8,128)} %get-tuple-element)
                                                            384 ops, 10,154.5 us   (26.4 us each)
explicit  f32[1,512,8192]{2,0,1:T(1,128)} copy(f32[1,512,8192]{1,2,0:T(8,128)} %convert_bitcast_fusion)
                                                            384 ops,  7,769.8 us   (20.2 us each)
```

Same count, same destination, **24% cheaper per copy** from the transposed source. Explicit nets
−1,460 µs on llama2's `copy` opcode even after paying for two extra attention-kernel families
(+739 µs on `f32[1,512,8,128]`, +174 µs on `f32[1,8,128,512]`). Forcing kernel order gives that back.

**On the short-scan models `auto` does no relayout at all, so explicit's choice is pure cost.**
gemma3-L18 (`scan_length = 18 // 6 = 3`) and deepseek's length-1 dense-layer scan have no
`f32[1,512,8192]`-class copy under `auto` — its entire `copy` budget is 2,425 µs of unrelated
attention-mask and bf16-cast traffic. Explicit adds **1,512 copies costing +7,685 µs**, in four
families, all of them the same "gradient came out transposed" signature:

```
+4,434.6 us  432 ops  f32[1,512,8192]{2,1,0}  copy(f32[1,512,8192]{1,2,0} %convert_bitcast_fusion)   MLP wi
+2,254.7 us  216 ops  f32[1,8192,512]{2,1,0}  copy(f32[1,8192,512]{1,2,0} %get-tuple-element)        MLP wo
+  809.0 us  648 ops  f32[1,512,8,128]{3,2,0,1} copy(f32[1,512,8,128]{1,3,2,0} ...)                  q/k/v
+  215.4 us  216 ops  f32[1,8,128,512]{3,2,0,1} copy(f32[1,8,128,512]{2,3,1,0} ...)                  out proj
```

Those four families are 60% of gemma3-L18's whole explicit penalty once the aggregate `while` row
(which double-counts its own body) is excluded: +7,685 of +12,832 µs. The flag deletes all four and
the `while` row flips from +8,897 µs to −2,705 µs.

**So the discriminator is the scanned stack depth, and it is a proxy, not a mechanism.** The six
models where the flag loses all have a 16-deep gradient stack; the two where it wins have stacks of
3 and 1. The plausible reading is that a 16-deep stack forces a relayout anyway (the optimizer wants
`T(1,128)` on a tensor that the scan writes with `T(8,128)`), so the gradient's own layout is free
to be chosen for the dot; at depth 3 or 1 no relayout is needed and any choice other than the
parameter's is wasted. But that is inference from layouts, not a proven causal chain, and two points
below the threshold against six above is not enough to fit one. **That is why the flag ships
default-off and the LM-head flag does not** — the LM-head transpose is a missed fold with one sign,
this is a layout trade with two.

> *Superseded (2026-09-03) — and the paragraph above contains its own refutation.* "A 16-deep stack
> forces a relayout anyway, because the optimizer wants `T(1,128)` on a tensor the scan writes with
> `T(8,128)`" is not a property of 16-deep stacks. It is §4.9: the degenerate layout XLA picks for a
> stack whose length is a multiple of 8, in **both** sharding modes, at a cost of ~25% of step time.
> Every "the flag loses here" data point sat inside it. Read on.

#### The resolution: measure at a depth where nothing else is happening

Re-running the same comparison at depths that are *not* multiples of 8 — where the `dynamic-update-slice`
is a well-tiled `{2,1,0}` write and the step is 25% cheaper — reverses the conclusion. Fifteen
(model, depth) pairs, d16 geometry, 2 reps each, medians, both columns against that config's own
`auto`:

| model      |   L | `explicit` (LM-head flag only) | `explicit` + dense flag |
| ---------- | --: | -----------------------------: | ----------------------: |
| llama2     |  12 |                        +0.622% |                 −0.016% |
| llama2     |  14 |                        +0.391% |                 +0.002% |
| llama2     |  18 |                        +0.429% |                 +0.005% |
| llama2     |  20 |                        +0.463% |                 +0.005% |
| mistral    |  12 |                        +0.598% |                 +0.051% |
| mistral    |  14 |                        +0.919% |                 −0.007% |
| qwen3      |  12 |                        +0.354% |                 +0.044% |
| qwen3      |  14 |                        +0.397% |                 +0.052% |
| qwen3      |  18 |                        +0.534% |                 +0.008% |
| gemma2     |  12 |                        +0.950% |                 −0.095% |
| gemma2     |  14 |                        +1.038% |                 −0.183% |
| gemma3     |  18 |                        +0.803% |                 −0.101% |
| mixtral    |  12 |                        −0.115% |                 +0.134% |
| mixtral    |  14 |                        −0.053% |                 +0.052% |
| deepseek   |  12 |                        −0.348% |                 +0.061% |
| **median** |     |                    **+0.463%** |             **+0.005%** |

**Range: `explicit` alone −0.348% … +1.038%; with the dense flag −0.183% … +0.134%.** The flag is
not a two-model carve-out and it is not a coin flip — it is a *variance eliminator*. It costs at
most 0.19 pp anywhere and it removes a penalty that is otherwise present on 12 of 15 configs. The
one model where it gives something up, mixtral, gives up 0.06–0.25 pp; the six models where the
original table said it "costs 0.06–0.60%" were reading scheduling noise inside the §4.9 pathology.

The two flags are also **independent and additive**, which is the check that they are two instances
of one mechanism rather than one effect measured twice. At L18, all four combinations, against the
same `auto`:

| config                       |  llama2 L18 |   qwen3 L18 |
| ---------------------------- | ----------: | ----------: |
| `explicit`, neither flag     |     +1.098% |     +5.579% |
| dense flag only              |     +0.621% |     +4.853% |
| LM-head flag only            |     +0.429% |     +0.534% |
| **both flags** (the default) | **+0.005%** | **+0.008%** |

qwen3 is the clean case: its untied 151,936-entry head dominates, so the LM-head flag is worth 5 pp
and the dense flag 0.7 pp; on llama2 the two are the same size. Neither subsumes the other, and the
sum of the two individual gains predicts the joint one to within 0.03 pp on llama2 and 0.2 pp on
qwen3. **Both flags therefore now resolve to on under `shard_mode: explicit`.**

One disclosure that does not fit the pattern and is not being papered over: **on mixtral the
LM-head flag forfeits a reproducible ~1.4%.** Explicit with *neither* flag reads −1.436% / −1.448% /
−1.522% at L12 / L14 / L16 against `auto`, and turning the LM-head flag on lands it back on `auto`'s
schedule (−0.115% / −0.053% / −0.012%). That is an MoE-scan scheduling windfall, not an LM-head
effect — shrinking mixtral's vocab 8× leaves the spread unchanged (§8 item 01) — and deepseek, the
other MoE model, has the *opposite* sign (the LM-head flag takes it from +0.947% to +0.176% at L8).
One model in one direction is not a rule to encode in a default, so the default stands and the cost
is stated here. A mixtral user who has measured this may set `lm_head_weight_grad_in_kernel_order: false`.

______________________________________________________________________

### 4.9 Not a sharding effect at all: `param_scan_axis: 1` degenerates when the stack length is a multiple of 8

This section exists because it invalidates measurements elsewhere in this document, not because it
has anything to do with `shard_mode`. The effect is **identical in both modes** — it was found by
sweeping `auto` alone.

Walk llama2 down the depth ladder at d16 geometry (emb 2048, mlp 8192, seq 1024, pdbs 1, fsdp 4),
2 reps per point, and step time is not proportional to depth:

|      L |   `auto` ns |      ns/layer |  `explicit` | `explicit` + dense |
| -----: | ----------: | ------------: | ----------: | -----------------: |
|  **2** |  11,007,529 | **5,503,764** | **−0.902%** |            −0.050% |
|      3 |  12,494,770 |     4,164,923 |     +0.027% |            +0.002% |
|  **4** |  19,376,215 | **4,844,054** | **−0.517%** |            +0.083% |
|      5 |  18,731,819 |     3,746,364 |     +0.465% |            +0.074% |
|      6 |  21,837,597 |     3,639,600 |     +0.343% |            +0.037% |
|      7 |  24,953,852 |     3,564,836 |     +0.330% |            +0.018% |
|  **8** |  36,536,639 | **4,567,080** | **−0.444%** |            −0.034% |
|      9 |  31,091,571 |     3,454,619 |     +0.342% |            +0.004% |
|     10 |  34,169,574 |     3,416,957 |     +0.409% |            +0.004% |
|     12 |  40,345,816 |     3,362,151 |     +0.622% |            −0.016% |
|     14 |  46,583,332 |     3,327,381 |     +0.391% |            +0.002% |
| **16** |  70,094,537 | **4,380,909** | **−0.494%** |                  — |
|     18 |  58,852,896 |     3,269,605 |     +0.429% |            +0.005% |
|     20 |  65,004,700 |     3,250,235 |     +0.463% |            +0.005% |
| **24** | 104,650,808 | **4,360,450** | **−0.542%** |            −0.024% |

Two patterns, and they are the same pattern. The ns/layer column decays smoothly from 4.16 M at L3
to 3.25 M at L20 — **except** at L2, L4, L8, L16 and L24, where it is 25–34% above the trend. And
those five depths are **exactly** the five where `explicit` "beats" `auto`. Everywhere else explicit
is +0.33% to +0.62%, monotonically, with a rep spread under 0.1%.

**The HLO says what it is.** Diffing the L8 and L9 `auto` dumps (`opdiff.py`), the scanned gradient
stack changes layout:

```
L9   f32[9,512,8192]{2,1,0:T(8,128)}      <- normal, row-major, 8x128 tiles
L8   f32[8,512,8192]{2,0,1:T(8,128)}      <- middle dimension made minor
```

and with it every per-iteration write into that stack:

```
L8   dynamic-update-slice(f32[8,512,8192]{2,0,1}, f32[1,512,8192]{2,0,1:T(1,128)S(1)} %copy, ...)
                            three families, 34,480 + 31,730 + 31,676 us = 97,886 us / profile
                            = 8.16 ms of a 36.5 ms step = 22% of the step
```

`T(1,128)` is a degenerate tile — one row per tile instead of eight — so the write moves 8× the
minimum number of tiles. The same three families are present, at the same cost, in the `explicit`
and `explicit`+flags dumps: this is XLA's layout assignment reacting to the stack's leading
dimension, and sharding mode has no input to it.

**`param_scan_axis: 0` removes it.** That config stacks parameters as `[L, in, out]` instead of
`[in, L, out]`:

| llama2, d16 | `param_scan_axis: 1` | `param_scan_axis: 0` |            Δ |
| ----------- | -------------------: | -------------------: | -----------: |
| L8          |           36,535,103 |           27,917,743 | **−23.587%** |
| L9          |           31,091,571 |           31,003,302 |      −0.284% |
| L16         |           70,096,329 |           52,622,643 | **−24.928%** |
| L18         |           58,852,896 |           58,747,091 |      −0.180% |

So it is worth ~24% at the bad depths and ~0.2% at the good ones — the two are the same measurement,
because `param_scan_axis: 0`'s L8 and L16 sit on the healthy ns/layer trend that `param_scan_axis: 1`
only reaches at non-multiples of 8. It is **not** an artifact of the shrunk geometry either. At
`prod` (16 query heads, seq 4096) the same jump is there:

| llama2, prod |     step ns |  ns/layer | vs the next depth up |
| ------------ | ----------: | --------: | -------------------: |
| L8           |  79,070,204 | 9,883,776 |          **+14.07%** |
| L9           |  77,978,783 | 8,664,309 |                    — |
| L16          | 151,238,509 | 9,452,407 |          **+11.45%** |
| L18          | 152,662,296 | 8,481,239 |                    — |

**What this costs the rest of this document.** Every headline comparison before this section was run
at L4 (§5.1, §5.2), L8 (deepseek) or L16 (§5.4, §4.8) — all inside the pathology. The clearest
correction is §5.4's llama2 row. Re-run at L16 with the pathology removed:

| llama2, L16, `param_scan_axis: 0` |    step ns |   vs `auto` |
| --------------------------------- | ---------: | ----------: |
| `auto`                            | 52,622,643 |           — |
| `explicit` (LM-head flag only)    | 53,402,334 | **+1.482%** |
| `explicit` + dense flag           | 52,625,548 | **+0.006%** |

§5.4 reports the same model at the same depth as **−0.494% for explicit**. The sign is opposite. A
0.4% sharding effect measured on top of a 25% layout artifact is measuring the artifact's scheduling
noise, and this is why the flag-default conclusion changed (§4.8).

This has not been chased further. Whether `param_scan_axis: 0` should become the MaxText default is
a question about checkpoint layout, optimizer-state layout and every model config, not a question
about sharding, and it wants its own investigation (§8 item 04).

______________________________________________________________________

### 4.10 The untied LM head's FSDP collectives are on the wrong tensor — `lm_head_vocab_parallel`

Everything up to here has been about *how* the head's weight gradient is emitted. This section is
about *which tensor the FSDP axes are on in the first place*, and it is the largest sharding number
in this document.

#### The arithmetic

`base.yml` shards the untied head's `[embed, vocab]` kernel with

```yaml
['embed_vocab', ['fsdp', 'fsdp_transpose', 'context', 'context_usp_ulysses', 'expert']]
```

— the FSDP axes land on `embed`, the *contracting* dimension. The hidden state arrives sharded on
batch (`activation_embed_and_logits_batch`) and replicated on `embed`, so the contraction cannot
proceed until the kernel is whole: XLA all-gathers all of it, forward, every step, and the backward
pass reduce-scatters a weight gradient of exactly the same shape. §8 item 01 is about making that
second collective be a reduce-scatter rather than an all-reduce; it does not question the size.

Rotating the kernel — `embed` replicated, the FSDP axes on `vocab` — makes the same dot need the
*hidden state* whole instead. On a 4-way ring each collective moves `0.75·D`, and the two tensors
are not close in size:

| llama2-7b, d16, fsdp 4           | default orientation                 | vocab-parallel                      |
| -------------------------------- | ----------------------------------- | ----------------------------------- |
| gathered forward                 | kernel `bf16[2048,32000]`, 131.1 MB | hidden `bf16[4,1024,2048]`, 16.8 MB |
| scattered backward               | weight grad, same shape             | the gather's cotangent, same shape  |
| wire bytes per device per step   | **196.6 MB**                        | **25.2 MB**                         |
| weight gradient's own collective | the reduce-scatter above            | **none — it is local**              |

The ratio is `vocab_size / (batch·length)`: 32000/4096 = **7.8×** on llama2 at this geometry, and
151936/4096 = **37×** on qwen3, whose 151936-entry vocabulary makes the kernel `bf16[2048,151936]` =
622.3 MB and the pair **1,400.2 MB per device per step** — worse than the 7.8×/37× ratio alone
predicts, because on qwen3 the backward collective is not a reduce-scatter at all but a full
`all-reduce` at 1.5·D, in *both* shard modes. The profile subsection below has the instructions.

The weight gradient becoming collective-free is the part that is easy to miss. With `embed`
replicated, every device holds the full hidden state and its own slice of the logits, so
`dW[embed, vocab_shard] = yᵀ · dlogits[:, vocab_shard]` is computed entirely on-device. There is
nothing left for §8 item 01's fold to recover on the head — and indeed setting
`lm_head_weight_grad_in_kernel_order: false` on top of this flag changes llama2's step by
−0.04% (71,458,899 vs 71,487,368 ns), i.e. nothing. The two do not compose; the second makes the
first moot. (`dense_weight_grad_in_kernel_order` is *not* moot — turning it off still costs
**+1.27%**.)

#### What it costs

The logits come out sharded on `vocab` instead of on batch, and two things downstream have to
follow:

1. **The one-hot targets.** `jax.nn.one_hot` grows the class axis out of `targets`, so the matrix it
   builds inherits the targets' *batch* sharding — reconciling that with vocab-sharded logits would
   cost an all-to-all the size of the logits (524 MB fp32 on llama2 at d16), which is worse than
   what the flag saves. `sharding.vocab_parallel_one_hot` builds it shard-locally instead, by
   comparing `targets[..., None]` against a vocab-sharded `broadcasted_iota`. Each device only ever
   materializes the vocab columns it owns; the only traffic is the gather of the integer targets,
   16 KB.
2. **Cross entropy's two reductions over vocab** (the max for stability and the sum of exponentials)
   become collectives. They are `f32[batch, length]` — 16 KB each.

So the exchange is ~171 MB of ICI traffic for ~32 KB on llama2, and ~1,375 MB for the same 32 KB on
qwen3. Sanity-check the two against each other: llama2's measured saving is 1.24 ms for 171 MB
(**138 GB/s**) and qwen3's is 9.52 ms for 1,375 MB (**144 GB/s**). Two models, an 8× difference in
bytes, and the implied wire rate agrees to 5% — which is what it should look like if this is
ICI-bound collective time and nothing else.

#### Measured

Same rig, same geometry, three reps, medians; §5.7 has the full matrix. Explicit mode, with and
without the flag:

| model (untied)  | explicit, before | explicit, after |           Δ | and under `auto` |
| --------------- | ---------------: | --------------: | ----------: | ---------------: |
| `qwen3-8b`      |       88,010,827 |      78,380,405 | **−10.94%** |          −10.96% |
| `llama2-7b`     |       72,740,956 |      71,487,368 |  **−1.72%** |           −1.80% |
| `mistral-7b`    |       72,369,480 |      71,155,478 |  **−1.68%** |           −1.61% |
| `deepseek2-16b` |      402,587,396 |     397,313,711 |  **−1.31%** |           −1.28% |
| `mixtral-8x7b`  |      330,110,888 |     326,402,553 |  **−1.12%** |           −1.11% |

The three gemmas have tied heads — the kernel *is* the embedding table, already sharded on vocab —
so the flag does not apply and they are unchanged.

#### The profile confirms the arithmetic instruction by instruction

Two paired xprof captures, explicit mode, L18, flag off vs on, `XLA Ops` only, normalized to one
device-step (8 cores × 3 steps). Every op below is 24 occurrences in whichever profile it appears in
— these are once-per-step instructions, not per-layer ones.

**llama2-7b** — step 72,702,295 → 71,463,270 ns (−1.70%):

| instruction                                                                 |        without |         with |
| --------------------------------------------------------------------------- | -------------: | -----------: |
| `all-gather bf16[2048,32000] ← bf16[512,32000]` (kernel, forward)           |       600.0 µs |            — |
| `fusion bf16[512,32000] ← bf16[2048,32000]` kCustom (weight grad RS)        |       993.1 µs |            — |
| `all-gather bf16[4,1024,2048] ← bf16[1,1024,2048]` (hidden, forward)        |              — |      75.2 µs |
| `fusion bf16[2060,8,128] ← bf16[4,1024,2048]` kCustom (hidden cotangent RS) |              — |     143.3 µs |
| `all-reduce f32[4,1024]` ×2 + target gathers (cross entropy)                |              — |      17.1 µs |
| **total**                                                                   | **1,593.1 µs** | **235.6 µs** |

−1,357 µs of collectives predicted, −1,239 µs of step time measured; the ~9% shortfall is what was
already overlapped.

**qwen3-8b** — step 87,960,001 → 78,442,261 ns (−10.82%):

| instruction                                                                 |        without |         with |
| --------------------------------------------------------------------------- | -------------: | -----------: |
| `all-gather bf16[2048,151936] ← bf16[512,151936]` (kernel, forward)         |     3,068.1 µs |            — |
| `all-reduce bf16[2048,151936]` (weight grad)                                |     6,727.5 µs |            — |
| `all-gather bf16[4,1024,2048] ← bf16[1,1024,2048]` (hidden, forward)        |              — |      76.6 µs |
| `fusion bf16[2060,8,128] ← bf16[4,1024,2048]` kCustom (hidden cotangent RS) |              — |     177.5 µs |
| `all-reduce f32[4,1024]` ×2 + target gathers (cross entropy)                |              — |      40.0 µs |
| **total**                                                                   | **9,795.6 µs** | **294.1 µs** |

−9,502 µs predicted against −9,518 µs measured.

**Read qwen3's second row again: it is an `all-reduce`, not a reduce-scatter.** §4.2 is about
explicit losing auto's AR→RS rewrite on this exact tensor, and §8 item 01 is the flag that gets it
back — but on qwen3 the rewrite never fires *in either mode*: the same
`all-reduce(bf16[2048,151936])` is in the `auto` profile at 6,740 µs and the `explicit` profile at
6,714 µs, agreeing to 0.4%. So on the largest vocabulary in the onboarded set, **7.7% of step time
is a single mislaid collective that neither `shard_mode` nor either kernel-order flag was ever going
to reach**, and the only thing that removes it is not emitting it. That is the whole of qwen3's
−10.94%: 3.5% forward gather plus 7.7% backward all-reduce, minus the 0.3% the hidden state costs.

#### The honest part: this is mode-neutral

**The vocab-parallel head is not an explicit-mode optimization.** Nothing about it needs
sharding-in-types: `auto` reaches the same layout by constraining the same tensors, and it wins by
the same amount when told to (llama2 −1.81%, mistral −1.64%, qwen3 −10.91% under `auto`). §5.7 gives
both comparisons for exactly this reason — Table A is the two shipped defaults against each other,
which is the comparison a user actually makes, and Table B forces the flag on in *both* modes, which
is what isolates the sharding question. **Table B is a tie; Table A is a win for explicit only
because the flag ships default-on under explicit.**

> *Superseded (2026-09-07).* This paragraph used to argue for shipping the flag default-on under
> explicit only, on the grounds that under `auto` the layout is a request GSPMD may decline rather
> than a guarantee — the `out_sharding=` on the iota is not expressible there, so
> `vocab_parallel_one_hot` falls back to a `with_sharding_constraint` that Shardy is free to sink or
> drop. That risk is real in principle and did not materialize on any model measured: GSPMD honoured
> the request every time, and `auto` picked up the full win. Withholding a mode-neutral layout fix
> from half the users, while quoting the resulting gap as a sharding result, was the wrong trade.
> **The flag now defaults on under both modes** (§5.8), with the default rule set and no expert or
> context parallelism — the setting it was measured on; elsewhere set it explicitly. The fallback if
> GSPMD ever declines is the default orientation — i.e. today's behaviour — and the honest headline
> comparison is now §5.7 Table B, which is a tie.

#### What was tried to make it explicit-only, and did not work

The three levers below all aimed at the same target — get a real `reduce-scatter` HLO, or hoist a
collective out of the layer scan, using an API that only exists on an all-`Explicit` mesh. None
reached it; all three are in §8's negative-results table with their numbers.

- `jax.lax.all_gather(..., to="reduced")` inside `jax.shard_map`, with
  `out_specs=P(None, None, reduced={"fsdp"})`, traces and type-checks — and still lowers to
  `all-reduce`, at the *padded* `bf16[2112,8192]` shape, so it is slower than what it replaces.
- `jax.lax.psum_scatter` also lowers to `all-reduce` on this build. Forcing a real reduce-scatter
  through a `custom_vjp` produces a **4× gradient**, because JAX pre-reduces the cotangent when
  `out_specs` declares the output replicated.
- `reduced={'fsdp'}` cannot be applied outside `shard_map` at all: *"Inputs cannot be
  sharded/varying on the same axes that another input is reduced on."* Hoisting a replicated
  parameter's per-layer gradient all-reduce out of the scan with it would mean putting the whole
  layer body inside a `shard_map`.

The conclusion is the same one §6.1 reaches from the other direction: `reduced=`/`unreduced=` is a
real explicit-only capability, and on this build it is not reachable from the places in MaxText
where the bytes are.

#### A note on the loss

Turning the head sideways shifts the training loss by ~+0.013 at step 0. That is **not** a numerical
defect of the flag; it is MaxText's initialization depending on the parameter's sharding. Three
pieces of evidence:

1. Fed the *same* `y` and the *same* kernel in the same process, the two orientations produce
   bit-identical logits — `maxabs 0.0, ndiff 0` at both `float32` and `default` matmul precision.
   `tests/unit/vocab_parallel_head_test.py` pins this, along with the loss and the kernel gradient.
2. A baseline-only control across meshes reproduces the shift with no flag involved: the same model
   under `fsdp 4` initializes to `kpos=32767123`, under `data 4` to `32771443`, and under
   **`tensor 4` — where the kernel is sharded on vocab, the layout this flag produces — to
   `32767326`, which is exactly what the vocab-parallel run gives.**
3. The residual wobble moves when a debug print is added or removed, i.e. it is XLA scheduling.

The practical consequence is narrow but real: **a run resumed from a checkpoint written with the
other setting trains from the same weights** (Orbax reshards on restore, and the arithmetic is
unchanged — verified end to end: two steps of llama2 under `shard_mode: explicit` with the flag on,
checkpointed, then resumed under `shard_mode: auto` with the flag off, restores without complaint
and continues at the same loss to three decimals), but **a fresh run started with the flag flipped
is a differently-initialized model.**
That is the same caveat the withdrawn `lm_head_kernel_transposed` carried (§8 item 01), with the
important difference that the stored shape is identical here — only its sharding differs — so there
is no checkpoint-conversion path to build.

______________________________________________________________________

### 4.11 The FSDP weight gather is paid twice under remat — `save_fsdp_gathered_weights`

Nothing in this section is a sharding effect: it costs the same in both modes and the fix helps both
by the same amount. It is here because it is the largest single lever measured on this rig after
§4.10, because it is what finally puts explicit *ahead* of auto rather than level with it, and
because the reason it works is not the obvious one.

#### The mechanism

Inside a scanned decoder stack the layer kernels arrive FSDP-sharded and each one is all-gathered
where it is first read. The scan body is wrapped in `jax.checkpoint`, so the backward pass re-runs
that body — and re-runs the gather with it. Every FSDP weight collective in the model is therefore
on the wire **twice per step**, once in the forward and once in the recomputed forward, and no
remat policy shipped in `base.yml` can keep the gathered value because it has no name to keep it by.

`hoist_fsdp_weight_gather` in `nnx_decoders.py` gathers the kernels explicitly at the top of the
scan body and tags each result with `checkpoint_name(..., "gathered_fsdp_weight")`;
`save_gathered_fsdp_weights_policy` folds that name into whatever `remat_policy` is configured with
`save_from_both_policies`. The backward pass then reads the residual instead of re-gathering. Under
`shard_mode: explicit` the gather is a `jax.sharding.reshard` to the FSDP-stripped `PartitionSpec`;
under `auto` the same spec has to be reconstructed by hand, because `jax.typeof(x).sharding.spec` is
all-`None` inside a traced body there — the logical names come off the `nnx.Variable` metadata and
go through `sharding.logical_to_mesh_axes`. Two code paths, one behaviour.

#### Why the obvious version of this does not work

Written the obvious way — gather the parameter as it is, name it, save it — the flag is worth
essentially nothing:

| qwen3-8b, d16, L12, fsdp 4, `remat_policy: minimal` |   explicit |   auto |
| --------------------------------------------------- | ---------: | -----: |
| no residual                                         |     48,183 | 48,114 |
| **float32** gathered residual                       |     48,081 | 48,489 |
| bf16 cast, but *not* saved                          |     48,162 | 48,096 |
| **bf16 gathered residual**                          | **42,591** | 43,062 |

(µs, median device `jit_train_step`, one rep each except the last row; §9 has the harness.)

The parameters are stored in float32 and every consumer — `DenseGeneral.__call__`, the MoE kernels —
does `jnp.asarray(kernel, config.dtype)` before its dot. Saved as-is, the residual is a float32 copy
of a value that is about to be halved anyway, so the HBM traffic it adds cancels the wire traffic it
removes. Pulling that cast in front of the gather instead halves *both* the bytes on the wire and
the bytes the residual holds, and only then does the residual pay for itself. Row 3 is the control
that shows the cast alone does nothing: without a `checkpoint_name` pinning the value, XLA already
sinks the convert into the gather on its own. **The two changes are worth −0.04% and +0.10%
separately and −11.6% together.**

Because the cast is exactly the one the consumer was going to do, the arithmetic is unchanged. Only
kernels are touched — rank ≥ 2 float arrays — so the rank-1 norm scales keep their float32
accumulation. Twenty-step loss trajectories with the flag on and off agree to three decimals in both
shard modes on `qwen3-8b`, `mixtral-8x7b` (MoE) and `llama2-7b`; the residual ±0.001 wobble at
mid-trajectory is the same size as the pre-existing explicit-vs-auto wobble between the two
unmodified baselines.

#### What it costs

The residuals are stacked across scan iterations, so the bill is one bf16 copy of every gathered
kernel in the stack. On this geometry — 12 layers, 100.7 MB of MLP kernels plus 16.8 MB of attention
kernels per layer in bf16 — that predicts ~1.4 GB, and MaxText's compile-time estimate moves by:

| qwen3-8b, d16, L12, fsdp 4 | temp, flag off | temp, flag on |
| -------------------------- | -------------: | ------------: |
| `remat_policy: minimal`    |         2.5 GB |        3.6 GB |
| `remat_policy: full`       |         1.6 GB |        3.2 GB |

This is why the flag is **off by default**. It buys step time with HBM, the amount scales with depth
× hidden size, and on a memory-tight model it will not fit. It is rejected outright with
`quantization` (the cast is not valid on a quantized kernel) and with
`parameter_memory_host_offload` (whose whole point is *not* holding weights in HBM).

#### Measured

Three reps, medians, loss 12.415 in every arm. `LIBTPU_INIT_ARGS` as in §9:

| d16, L12, fsdp 4                    | explicit, off | explicit, on |      Δ | auto, off | auto, on |      Δ |
| ----------------------------------- | ------------: | -----------: | -----: | --------: | -------: | -----: |
| `qwen3-8b`, `remat_policy: minimal` |        48,165 |   **42,619** | −11.5% |    48,127 |   43,039 | −10.6% |
| `qwen3-8b`, `remat_policy: full`    |        50,734 |   **45,025** | −11.3% |    51,094 |   44,725 | −12.5% |
| `mixtral-8x7b`, `minimal` (1 rep)   |       261,650 |  **234,412** | −10.4% |   261,636 |  234,618 | −10.3% |

The MoE row matters as a second structure, not just a second model: the expert weights are gathered
and saved by the same code path, the win is the same size, and mixtral's loss is 10.867 in all four
arms.

With stock libtpu — no `LIBTPU_INIT_ARGS` at all — the flag is still worth −9.5% (explicit
51,866 → 46,928) and −9.8% (auto 51,997 → 46,881), so it does not depend on the compiler flags.
What *does* depend on them is the ordering: the async-all-gather set is what lets the freed schedule
slack be used, and only with both is explicit ahead —

| qwen3-8b, d16, L12, fsdp 4, `minimal` |   explicit |   auto | winner                |
| ------------------------------------- | ---------: | -----: | --------------------- |
| stock libtpu, no residual             |     51,866 | 51,997 | explicit by 0.25%     |
| stock libtpu, residual                |     46,928 | 46,881 | auto by 0.10%         |
| async-AG flags, no residual           |     48,165 | 48,127 | auto by 0.08%         |
| async-AG flags, residual              | **42,619** | 43,039 | **explicit by 0.98%** |

#### Where it does not hold: per-device batch ≥ 2

The explicit win survives `ici_tensor_parallelism: 2` (48,396 vs 49,178), `max_target_length: 2048`
(64,543 vs 65,097) and is a wash at `base_emb_dim: 4096` (80,930 vs 80,748), but it inverts as soon
as the per-device batch grows: auto is ahead by 1.4% at pdbs 2 and by 1.8% at pdbs 4. That is not
this flag's doing — it is present at pdbs 4 with *none* of it enabled (108,096 vs 106,252) and with
`remat_policy: full` too. The opcode ledger puts all of it in `fusion` (explicit 272,329 µs vs auto
265,820 µs over three steps, with *fewer* fusions), and the per-shape ledger localizes it to layout
assignment: explicit feeds the `wo` weight-gradient dot from `bf16[4,1024,2048]{2,1,0}` where auto
has already materialized the transposed `bf16[2048,4,1024]{2,0,1}`, and the resulting
`bf16[8192,2048]` gradient fusion costs 15,866 µs against auto's 12,289 µs at identical shape and
count. The `Sharding` custom-calls of §4.1 block the layout preference from propagating back into
the producing fusion. Neither dropping `out_sharding` from the dots (102,627 vs 102,502) nor either
kernel-order flag reaches it — at pdbs 4 `dense_weight_grad_in_kernel_order` is *helping* explicit
by 1.5%, not hurting it. It is an XLA layout-assignment difference with no MaxText-side lever.

#### How far it generalizes — the SparseCore flag set, eight models, eight geometries

Everything above is measured with the four-flag async-all-gather set. Production v5p/Ironwood runs
use a much larger libtpu set that offloads collectives to SparseCore (reproduced in §9 as the
*SparseCore set*). That set is worth −25.5% on its own — `qwen3-8b` d16 goes 48,165 → 35,884 µs —
so the first question is whether it simply absorbs what this flag was buying. It does not, but it
shrinks it, and re-measuring on top of it is what exposes the flag's actual operating range.
Everything below is one rep, medians, `remat_policy: minimal`, d16, L12, fsdp 4, SparseCore set.

**Across models.** The loss is identical on and off in every arm of every model, so the numerics
claim generalizes cleanly. The step time does not.

| model           | scan body | explicit off | explicit on |         Δ | auto off | auto on |     Δ |
| --------------- | --------: | -----------: | ----------: | --------: | -------: | ------: | ----: |
| `mixtral-8x7b`  |   1 layer |      180,518 | **165,517** |     −8.3% |  180,959 | 166,044 | −8.2% |
| `llama2-7b`     |   1 layer |       30,576 |  **28,987** |     −5.2% |   30,628 |  28,997 | −5.3% |
| `mistral-7b`    |   1 layer |       30,267 |  **28,752** |     −5.0% |   30,305 |  28,752 | −5.1% |
| `qwen3-8b`      |   1 layer |       35,884 |  **34,213** |     −4.7% |   35,728 |  34,398 | −3.7% |
| `gemma-2b`      |   1 layer |       49,135 |  **47,651** |     −3.0% |   49,629 |  48,306 | −2.7% |
| `gemma2-2b`     |  2 layers |       73,359 |      73,515 | **+0.2%** |   74,299 |  74,677 | +0.5% |
| `gemma3-4b`     |  6 layers |       62,104 |      63,106 | **+1.6%** |   62,742 |  63,626 | +1.4% |
| `deepseek2-16b` |   1 layer |      565,926 |         OOM |         — |  566,182 |     OOM |     — |

`qwen3-30b-a3b` is out of reach on four chips with or without the flag (218.03G of HLO temporaries
against 95.74G of HBM), so it says nothing either way. `deepseek2-16b` does say something: at L6 it
runs with the flag off and needs 103.13G with it on. That is the memory cost above, hit for real.

**Across geometries**, on `qwen3-8b`, the same flag set:

| geometry (from d16, L12, pdbs 1, seq 1024) | tokens/step | explicit off | explicit on |     Δ |
| ------------------------------------------ | ----------: | -----------: | ----------: | ----: |
| `base_emb_dim: 4096`                       |       1,024 |       66,472 |  **62,276** | −6.3% |
| baseline                                   |       1,024 |       35,884 |  **34,213** | −4.7% |
| `remat_policy: full`                       |       1,024 |       39,987 |  **38,772** | −3.0% |
| `remat_policy: save_qkv_proj`              |       1,024 |       39,266 |  **38,165** | −2.8% |
| `base_num_decoder_layers: 24`              |       1,024 |       94,228 |  **92,487** | −1.8% |
| e4k+mlp16k, pdbs 2, `full`                 |       2,048 |      152,223 | **150,352** | −1.2% |
| e4k+mlp16k, seq 2048, `full`               |       2,048 |      155,914 | **154,368** | −1.0% |
| `per_device_batch_size: 2`                 |       2,048 |       47,798 |      48,028 | +0.5% |
| `max_target_length: 2048`                  |       2,048 |       51,606 |      51,994 | +0.8% |
| `per_device_batch_size: 4`                 |       4,096 |       84,461 |      85,010 | +0.7% |
| seq 4096, `full`                           |       4,096 |      107,968 |     108,569 | +0.6% |
| e4k+mlp16k, seq 4096, `full`               |       4,096 |      280,065 |     282,890 | +1.0% |

Auto tracks explicit to within 0.5 pt on every row; this is not a mode-specific effect.

#### What actually drives the sign — it is the residual, not the hoist

Splitting the transform into its two halves settles it. **A** hoists and casts but does *not* extend
the remat policy, so the gather moves and narrows but nothing survives the backward pass. **B**
keeps the residual but skips the cast, so an f32 copy is held:

| explicit, SparseCore set |    off | **A** hoist+cast only | **B** f32 residual |  on (both) |
| ------------------------ | -----: | --------------------: | -----------------: | ---------: |
| `qwen3-8b`               | 35,884 |       35,887 (+0.01%) |    39,707 (+10.7%) | **34,213** |
| `gemma-2b`               | 49,135 |       49,149 (+0.03%) |     53,547 (+9.0%) | **47,651** |
| `gemma2-2b`              | 73,359 |       73,349 (−0.01%) |    87,389 (+19.1%) |     73,515 |
| `gemma3-4b`              | 62,104 |       62,111 (+0.01%) |    69,878 (+12.5%) |     63,106 |

Column **A** is free everywhere — including on `gemma3-4b`, whose scan body is a
`Gemma3ScannableBlock` holding six decoder layers, so all six gathers get hoisted to the top of the
block at once. That is worth stating because it is the obvious hypothesis for the gemma rows and it
is wrong: moving the gathers costs nothing even six at a time. The entire effect, in both
directions, is column **B** plus the cast. An f32 residual is a 9–19% *loss*; the same residual in
`config.dtype` is a 3–8% win. The flag is a single bet — trade HBM traffic for an all-gather — and
the cast is only what halves the price of the bet.

So the sign follows one ratio: how much of the backward pass is FSDP all-gather versus everything
else contending for HBM. Widen the weights (`base_emb_dim: 4096`, −6.3%) or add experts
(`mixtral-8x7b`, −8.3%) and the gather grows; add tokens (pdbs or sequence) and the activation
traffic the residual now competes with grows instead, and past ~2,048 tokens per device-step it
wins. gemma2/gemma3 are the same story reached from the other side: at d16 their kernels are
`qwen3-8b`'s, but their 256K-vocab tied-embedding logits and soft-caps make the step 1.7–2.0× as
long, so the gather is a correspondingly smaller share of it. `gemma-2b` sits right at the boundary
and still gains 3.0%.

#### When to turn it on

Enable it when the per-device step is small in tokens and large in parameters — 4–8% is available
at ≤ 2,048 tokens per device-step on dense and MoE models with per-layer scan bodies, and it grows
with hidden size and expert count. Leave it off above ~4,096 tokens per device-step, on the
gemma2/gemma3 family, and wherever the compile-time temp estimate has no headroom: the residuals
cost +25% to +75% of HLO temporaries (`qwen3-8b` 2.6 → 3.3 GB, `llama2-7b` 2.5 → 3.2 GB,
`gemma3-4b` 5.5 → 7.5 GB, `mixtral-8x7b` 10.8 → 18.9 GB). Measure — the sign is a property of the
geometry, not of the model, and both shard modes get the same answer.

#### The sign condition does not reproduce on TPU7x, and none of the obvious controls explains it

Read the "leave it off on the gemma2/gemma3 family" rule as a **v5p-8 result**. On the TPU7x
(Ironwood) 8-chip host §5.9 uses, the flag is a large unconditional win on exactly the models the
table above records as reversals — and it stays one under every variable that could plausibly
account for the gap. `explicit`, d16, L12, seq 1024, one rep each:

| control                                         | `gemma2-2b` | `qwen3-8b` |
| ----------------------------------------------- | ----------: | ---------: |
| fsdp 8, stock libtpu, `remat_policy: full`      |     −16.48% |    −16.96% |
| fsdp 8, SparseCore set, `full`                  |     −17.15% |    −16.35% |
| fsdp 4 × dp 2, SparseCore set, `full`           |     −19.21% |    −15.35% |
| fsdp 8, SparseCore set, `remat_policy: minimal` |     −10.03% |    −13.74% |

The libtpu flag set is not the discriminator, the FSDP group size is not (row 3 holds tokens per
*device*-step fixed at 1,024 while halving the gather's participant count), and the remat policy is
not — `minimal`, the setting the table above was measured at, still gives −10% to −14%. `gemma3-4b`
behaves the same way (−15.34% at row 1). What is left is the hardware, which was not varied. The
practical reading: the flag is worth measuring on your own accelerator before believing either sign,
and on TPU7x it is worth ~15% and the family exclusion does not apply. `auto` tracks `explicit` to
within 0.5 pt in every one of these arms, so this is still not a mode-specific effect.

______________________________________________________________________

## 5. Results

### 5.1 Onboarded-model matrix

Shrunk to fit a v5p-8 while preserving the structural features that drive sharding (MoE, GQA, MLA,
local/global attention): emb 512, mlp 1024, 4 layers, 8 heads, head_dim 128, seq 1024, pdbs 1,
fsdp 4. These are *deliberately small* — see §5.3 before drawing conclusions from the magnitudes.

| model                  | tied emb | auto µs | explicit µs |     Δ step |                 mechanism coverage |
| ---------------------- | :------: | ------: | ----------: | ---------: | ---------------------------------: |
| `deepseek3-tiny`       |    no    |    9088 |        9890 | **+8.84%** |                                85% |
| `mistral-7b`           |    no    |    3890 |        4103 | **+5.48%** |                                95% |
| `gemma3-4b` ⚠          | **yes**  |   10831 |       11317 | **+4.49%** | 0% — **shrink artifact, see §4.7** |
| `llama2-7b`            |    no    |    4040 |        4214 | **+4.29%** |                               107% |
| `qwen3-8b`             |    no    |    8264 |        8598 | **+4.05%** |                               114% |
| `qwen3-30b-a3b`        |    no    |   14484 |       14924 | **+3.04%** |                                85% |
| `mixtral-8x7b`         |    no    |   10105 |       10405 | **+2.97%** |                                63% |
| `qwen3-custom-30b-a3b` |    no    |   14488 |       14878 | **+2.69%** |                               102% |
| `gemma2-2b`            | **yes**  |   14160 |       14067 | **−0.66%** |                          n/a (win) |
| `gemma-2b`             | **yes**  |   10839 |       10688 | **−1.39%** |                          n/a (win) |

"Mechanism coverage" = fraction of the step delta attributed to [lost reduce-scatter] + \[six relayout
copies\] by the per-op decomposition in §4.4.

⚠ **gemma3's row does not belong in this table.** At 4 layers gemma3 compiles with `while = 0`
(§4.7) — a different code path from the model at any realistic depth. Re-run at 12 layers it is
**−0.58%**. Read the matrix as 9 models plus one methodology finding.

> **This table is superseded by §5.6** and is kept only because §4 refers to its dumps. Every row is
> below XLA's minor-most AR→RS gate (§4.2) and none has the LM-head fix, so it measures the worst
> case of a mode that no longer exists. Quote §5.6 instead.

> **Removed from this table:** the "Δ collective bytes" and "collective count" columns that appeared
> in the first revision of this document. Both are artifacts — see §3 caveats 1 and 2. Explicit's
> *lower* collective count reflects auto's reduce-scatters being counted as all-reduces inside their
> fusions, and the "≈ 0% byte delta" is the byte counter reading pre-slice shapes.

### 5.2 Parallelism strategy (llama2 / mixtral, same shrunk model, 4 chips cut different ways)

| config                     | auto µs | explicit µs |                   Δ step | note                                 |
| -------------------------- | ------: | ----------: | -----------------------: | ------------------------------------ |
| `ici_data_parallelism=4`   |    4442 |        4892 |              **+10.12%** | worst case                           |
| `ici_fsdp_parallelism=4`   |    4059 |        4220 |                   +3.96% | the default                          |
| `fsdp=2 × tensor=2`        |    4335 |        4463 |                   +2.95% | same six copies, as `f32[256,16000]` |
| `mixtral fsdp=4`           |   10112 |       10405 |                   +2.89% | 72% attributed                       |
| `mixtral expert=4`         |   10732 |       10987 |                   +2.38% | 98% attributed                       |
| `fsdp=4, seq 4096`         |   12058 |       12134 |                   +0.63% |                                      |
| `ici_tensor_parallelism=4` |    4563 |        4535 | **−0.61%** (true −0.21%) | only win; different mechanism        |

**Pure DP is the worst case and it is almost pure copy overhead.** With no FSDP the vocab parameter
is *fully replicated*, so the transposing copies operate on `f32[512,32000]` = 65.5 MB each. The six
copies measure **350,463 ns of the +449,471 ns delta = 78.0%**. Widening to the whole optimizer
tail: **+380,640 ns = 84.7%** of the delta occurs *after* the gradient all-reduce finishes, and
92.1% of that tail delta is the six copies. The remaining 15.3% is pre-tail and is *not* relayout:
+35,861 ns is a single **4-byte `s32[]` all-reduce** (`all-reduce.9`) whose duration is pure
inter-core wait, and +27,378 ns is the splash-attention forward Pallas kernel (identical shapes,
identical bytes, most plausibly scheduling skew).

Note the counter-intuitive detail: explicit's *non-vocab* copies are **cheaper** — per-layer
`copy.283-291` = 73,501 ns vs auto's `copy.199-203` + `copy_dynamic-update-slice_fusion.6-8` =
107,610 ns. The instruction-count delta ("copy 27 → 35") overstates the story; only 6 of the 8 matter
(441.5 MB vs 44.1 MB of copy output bytes — a 10× byte increase behind a 1.3× count increase).

**Pure TP is the only win, and it has nothing to do with the vocab tensor.** Two corrections to the
obvious reading:

- **Magnitude.** The −0.61% headline is inflated ~3× by the module-launch lead gap (§3 caveat 3).
  Measured on the op span, or on TPU:1's module span, the delta is **−9.2 to −9.3 µs = −0.21%**.
  TPU:1 medians: auto 4,475,492 ns vs explicit 4,466,266 ns. Still a genuine win, still the only one,
  but not 0.6%.

- **Mechanism.** It is the RMSNorm **scale** parameter and its AdamW state. Under TP=4 the scale is
  a scanned parameter (`param_scan_axis=1`) whose *entry* layout is replicated in both modes
  (`f32[512,4]{1,0} parameter(23), sharding={replicated}` — byte-identical). But the activation fed
  to the norm is `tensor`-sharded on its last axis, so the VJP w.r.t. `scale` produces a
  `tensor`-sharded `[128]` cotangent that must become replicated. Somebody has to all-gather it; the
  modes differ only in **where**.

  *Explicit* gathers inside the scan. `src/maxtext/layers/normalizations.py:34-51`
  `_align_scale_with_normalized_axis`, gated at `:116-117` on `ShardMode.EXPLICIT`, fires because
  `scale_spec[-1] is None != activation_spec[-1] == 'tensor'`:

  ```python
  return jax.sharding.reshard(scale, jax.sharding.PartitionSpec(activation_spec[-1]))
  ```

  visible in the pre-opt dump as
  `%reshard.37 = bf16[512]{0} custom-call(%add.53), custom_call_target="Sharding", sharding={devices=[4]<=[4]}, metadata={op_name="reshard"}`
  (plus `%reshard.25`, `.96`, `.119` in the remat body and `.147` for `decoder_norm`). The gather is
  pinned at that program point — inside the backward scan, in bf16.

  *Auto* has **zero** resharded scales (65 `Sharding` custom-calls, none with `op_name="reshard"`).
  GSPMD keeps the cotangent `tensor`-sharded and propagates that through the *entire* elementwise
  optimizer chain, doing AdamW on `f32[128,4]` shards — then has to honour the mandated replicated
  entry/exit layout at the module boundary, so it sinks **nine f32 all-gathers into the epilogue**,
  back-to-back, with nothing to overlap them with. And because a value produced by a collective
  cannot be written in place into a donated input buffer, copy-insertion adds **5 prologue + 9
  epilogue copies** that explicit does not need.

  Phase decomposition of the median step (split at the scan `while` boundaries):

  ```
    pre-while   -5,633 ns   (auto's 5 donated-param copies measure 5,540 ns -> 98% attributed)
    while      +41,647 ns   (explicit's 8 in-loop bf16 all-gathers = 34,325 ns;
                             bitcast_convert_fusion.7/.8 +4,173; dynamic_update_slice.194/.195 10,688)
    post-while -45,300 ns   (auto's 9 epilogue all-gathers 37,654 ns + 9 epilogue copies 10,268 ns)
    ------------------------
    net         -9,286 ns
  ```

  Three honest caveats. (i) Explicit's in-scan gathers are **not** well overlapped — 34,325 of the
  +41,647 ns while-loop regression is the gathers themselves. Explicit wins by moving a serial cost
  from 100%-exposed to ~80%-exposed, which is a weaker story than "explicit enables overlap".
  (ii) Explicit does strictly **more** arithmetic — it runs AdamW on replicated `f32[512,4]` instead
  of `f32[128,4]`, 4× redundant FLOPs — and only wins because at 2 KB these fusions are
  tile-quantized anyway (2,238 ns replicated vs 4,109 ns sharded). **At a real embedding width that
  sign could flip.** (iii) "Explicit moves fewer bytes" (−52,224 B of 63.1 MB = 0.08%) is true but
  causally irrelevant: at 1–8 KB messages the ICI cost is pure per-message latency, ~4.2 µs either
  way.

  So GSPMD's choice here is a mild, real, ~0.2% mistake — defensible in isolation (sharded Adam =
  4× fewer FLOPs, sink-the-collective-to-the-boundary is standard) — not evidence that GSPMD is
  broadly worse under TP.

### 5.3 Scale — the ladder is non-monotone

llama2 decoder, fsdp 4, varying one dimension at a time:

| config                          | auto µs | explicit µs |                Δ step | measured copy cost | copy / Δ |
| ------------------------------- | ------: | ----------: | --------------------: | -----------------: | -------: |
| emb 512, 4 layers, seq 1k       |    4008 |        4200 |  **+4.80%** (+192 µs) |            60.2 µs |      32% |
| emb 2048, 4 layers, seq 1k      |   22399 |       22614 |      +0.96% (+216 µs) |           351.5 µs |     163% |
| emb 4096, 4 layers, seq 1k      |   72210 |       73283 | **+1.49%** (+1073 µs) |           659.2 µs |      61% |
| emb 2048, 4 layers, **seq 4k**  |   45492 |       46286 |      +1.74% (+794 µs) |             351 µs |      44% |
| emb 2048, 4 layers, **seq 8k**  |   86953 |       87229 |      +0.32% (+276 µs) |             340 µs |     123% |
| emb 2048, 4 layers, **pdbs 4**  |   41233 |       41599 |      +0.89% (+366 µs) |             351 µs |      96% |
| emb 2048, **16 layers**, seq 1k |   80398 |       80434 |   **+0.04%** (+36 µs) |           345.2 µs |     972% |
| mixtral emb 2048, 4 layers      |   96076 |       96620 |      +0.57% (+544 µs) |             364 µs |      67% |

Read that last column carefully. **The copies are always there and always cost roughly what
bandwidth says they should — but how much of that reaches wall clock varies from 32% to 972%.**

Three conclusions, replacing the "it amortizes" claim in the first revision of this document:

1. **The width ladder reads non-monotone — because it spans two regimes.** +4.80% → +0.96% →
   **+1.49%** along width; +0.96% → +1.74% → +0.32% along sequence. The largest *absolute* penalty
   in the entire 28-run sweep (**+1111 µs** against a 2-run auto mean of 72,171 µs) is at the
   **largest** width. A fixed-cost model calibrated at w512 (+192 µs) predicts d16 = +0.24% and
   w4096 = +0.27%; measured are +0.088% and +1.54%, i.e. **wrong by 2.7× low and 5.7× high**.

   *Correction (2026-09-02):* a single-mechanism model was never going to fit this, and the reason is
   structural rather than statistical. **w512 is the only width below XLA's 512-byte minor-most AR→RS
   gate** (§4.2: bf16 needs `emb/n_fsdp ≥ 256`, and 512/4 = 128). It therefore pays mechanism A *and*
   mechanism B; w2048 and w4096 pay only B. Split that way the ladder is monotone within each regime
   — the above-gate rungs rise +0.96% → +1.49% with width, exactly as the relayout-copy model says
   they should, and the below-gate rung is a different program. **Read every emb-512 number in this
   document as an upper bound that production geometry does not reach.**

2. **d16's near-zero is cancellation, not absence.** The copies still cost 345.2 ± 0.6 µs (4 runs).
   They are offset by an unrelated **−242 µs** win inside the layer scan and a **−390.5 µs**
   `concatenate` swing (auto 778.1 µs → explicit 387.6 µs). Had the loop been neutral, d16 would
   read +313 µs = **+0.39%**, ~4× the headline. Pooling all 4 runs per mode (rep1-3 + scale/d16,
   stdev ~22 µs each) gives **+70.7 µs = +0.088%, t = 4.5** — significant, not noise.

3. **A second, variable-sign mechanism lives inside the scan.** The out-of-loop budget is fully
   explained (copies are 110% of the d16 out-of-loop delta), but the in-loop residual is **−242 µs
   at d16, +477 µs at s4k, +409 µs at w4096** — no consistent sign. Its signature is an operand
   orientation flip in the attention/MLP backward: auto materializes 2× `bf16[528,8192]` + 1×
   `bf16[8192,512]` where explicit materializes 1× + 2× (the 528 = 512 embed shard + 16-row halo,
   which drags in `concatenate bf16[576,8192]` and `collective-permute bf16[48,8192]`).

Regressing step delta on measured copy time over 12 configs: **`Δ = −8.7 + 1.37·copy_µs`,
R² = 0.449**, per-config residual −274 to +467 µs (stdev 240 µs). Mean copy cost 330.5 µs vs mean
delta 443.0 µs — so on *average* the copies explain essentially the whole penalty, but they predict
any individual config only about half the time.

**What does amortize, in relative terms** — the copy component alone: 1.51% → 1.57% → 0.91% along
width; 1.57% → 0.43% along depth (L4→L16); 1.57% → 0.77% → 0.39% along seq (1k→4k→8k); 1.57% → 0.85%
along batch. So it amortizes over depth, sequence and batch, and only weakly over width.

Extrapolating to a real llama2-7B (emb 4096, 32 layers, seq 4096, 4-way FSDP): the copy cost stays
around 659 µs on a step that scales to roughly 2.5 s, i.e. **~0.03%**. That extrapolation is one
order of magnitude beyond anything measured here and should be treated as an estimate, not a result.

### 5.4 The table to quote: all eight models, above the gate, with nothing written out but `shard_mode`

Everything above this point measures a mode that no longer exists — emb 512 (below XLA's AR→RS
gate, §4.2/§5.3), and with `lm_head_weight_grad_in_kernel_order` off. This is the same sweep re-run
at **emb 2048 / mlp 8192 / 16 layers** (gemma3 at 18, a multiple of its 6-long attention pattern;
deepseek at 8), seq 1024, pdbs 1, fsdp 4, on one build, 54 runs, 3 reps per arm, medians. The
`explicit` column has **nothing in the config but `shard_mode: explicit`** — it is what a user gets.

| model                | tied |   `auto` ns | `explicit` ns |           Δ | rep spread A/B | + dense flag |
| -------------------- | :--: | ----------: | ------------: | ----------: | -------------: | -----------: |
| `mistral-7b`         |  no  |  69,990,530 |    69,604,164 | **−0.552%** |  0.01% / 0.04% |            — |
| `qwen3-8b`           |  no  |  83,941,679 |    83,490,576 | **−0.537%** |  0.08% / 0.13% |            — |
| `llama2-7b`          |  no  |  70,094,537 |    69,748,502 | **−0.494%** |  0.03% / 0.02% |            — |
| `gemma2-2b`          | yes  | 171,538,409 |   170,719,766 | **−0.477%** |  0.05% / 0.04% |            — |
| `gemma-2b`           | yes  |  88,434,470 |    88,272,771 | **−0.183%** |  0.01% / 0.01% |            — |
| `mixtral-8x7b`       |  no  | 353,006,821 |   353,151,437 |     +0.041% |  0.03% / 0.07% |            — |
| `deepseek3-16b` (L8) |  no  | 230,885,239 |   231,292,724 |     +0.176% |  0.02% / 0.02% |  **+0.021%** |
| `gemma3-4b` (L18)    | yes  |  88,235,432 |    88,944,184 |     +0.803% |  0.28% / 0.05% |  **−0.101%** |

**Median −0.330%. Explicit is faster on five of eight and inside the rep spread on a sixth.** The
two models where it is not — deepseek and gemma3 — are exactly the two that want
`dense_weight_grad_in_kernel_order` (§4.8), and with that flag set the worst regression across all
eight models is **mixtral's +0.041%, which is inside mixtral's own 0.07% rep spread**.

Compare against where this started. The same eight models under `explicit` before any of the fixes
in this document: qwen3 **+3.25%**, gemma3-L16 **+2.02%**, deepseek **+0.92%**. The change is
almost entirely the LM-head default (§8 item 01) plus, on deepseek, the table-free YaRN path (§5.5),
which these runs had on and a stock config only gets with `rope_direct_position_freqs: true`.

Four things to keep in mind before quoting this table:

1. **It is one geometry and one mesh.** Four chips, fsdp 4, seq 1024, pdbs 1. It is above the AR→RS
   gate, which is the point, but it is not a production model and not a production topology.
2. **Rows under ~0.2% are ties, not wins.** The rep spreads are in the table for exactly that
   reason; mixtral's +0.041% and deepseek's +0.021% are reported as parity.
3. **gemma3's depth must be a multiple of 6.** At L16 the same sweep reads **+2.020%** for
   `explicit` and +0.017% with the dense flag, because 16 // 6 = 2 leaves four layers unrolled
   alongside the scan (§4.7). L18 is the honest number.
4. **The dense flag is not a general recommendation.** On the six models not shown in its column it
   costs 0.06–0.60% (§4.8, §8 item 02).

> **Superseded (2026-09-03): read this table only for its `auto` column.** Sixteen layers is one of
> the depths where §4.9's layout pathology fires, and it is worth ~25% of step time in both modes.
> Six of these eight rows are at L16 (gemma3 is at L18 and deepseek at L8 — L8 is also inside the
> pathology, so only gemma3's row is clean). Re-running llama2 at L16 with `param_scan_axis: 0`
> gives `explicit` **+1.482%**, not the −0.494% above; the caveat 4 note about the dense flag costing
> 0.06–0.60% is the same artifact. The replacement table, at a healthy depth and with both flags
> defaulted on, is **§5.6**.

### 5.5 A mode-independent 1.4%: the YaRN frequency table was rebuilt inside every layer

Not a `shard_mode` finding — it was found while looking for one, it helps both modes equally, and it
is the largest single win in this document.

By default `YarnRotaryEmbedding.freqs_cis` is a `@property` that materializes the whole
`[max_position_embeddings, head_dim/2]` complex table, which is then indexed for the
`max_target_length` rows the step actually reads. The table is *traced*, not a constant, so XLA
cannot hoist or fold it: it is rebuilt on every call site. On deepseek that is `f32[163840, 32]` —
5.24 M rows-worth of `cos`/`sin` per build, of which 1024 rows (0.6%) are used — and the call site
is inside the scanned layer.

Per 3-step profile on `deepseek3-16b`, d16 geometry, `auto` arm:

```
  (f32[163840,32], f32[163840,32]) fusion(f32[32] %multiply_add_fusion), kind=kLoop
                                              96 ops   35,842.7 us     <- building the table
  f32[1024,32] fusion(f32[163840,32] %gte, s32[1024] %broadcast_clamp_fusion), kind=kCustom
                                             168 ops      854.8 us     <- reading 0.6% of it
```

Both drop to **zero** ops on the direct path. With the buffer traffic they pulled along the
whole-profile device-op total falls 6,386,779 → 6,250,836 µs (**−2.13%**), of which −63,315 µs is
`copy-start` and −33,664 µs is the `while` aggregate.

The fix (`embeddings.py`) is to compute the rows directly from `position` rather than build a table
to index — row `p` is `exp(1j · p · inv_freqs)`, so the direct path (`_position_angles`) is one
broadcast multiply of `position` by `inv_freqs` and a `cis`. It is opt-in, as
`rope_direct_position_freqs: true` (#5529), and that flag requires
`max_target_length <= max_position_embeddings`, since the table lookup clamps out-of-range positions
and the direct path does not. Left at its default the table is still built, so the win measured
below needs the flag set. The full table remains the default path and is what the unit test compares
the direct path against, bit for bit.

A second, smaller part of the same fix: writing `exp(1j·θ)` as `complex(cos θ, sin θ)` rather than
`jnp.exp(1j·θ)`. They are bit-identical, but the latter goes through XLA's overflow-safe complex
`exponential` expansion, which evaluates `exp(real(1j·θ)) == exp(0)` over the whole tensor — and
under explicit it evaluates it **twice**, because the `Sharding` custom-call on the broadcast `1j`
stops the simplifier commuting the constant to the right, so the reassociation that lets CSE merge
the two `exponential`s never fires. This is the one part of the finding that is mode-specific, and
the one part that needs no flag: it applies to both the table and the direct path.

Measured (deepseek d16 L8, median of 3–8 reps, per arm, same build before and after):

| arm                       |         before |          after |       Δ |
| ------------------------- | -------------: | -------------: | ------: |
| `auto`                    | 234,120,034 ns | 230,891,079 ns | −1.379% |
| `explicit`                |    236,217,057 |    233,015,668 | −1.355% |
| `explicit` + LM-head flag |    234,508,220 |    231,270,774 | −1.381% |
| `explicit` + both flags   |    234,227,659 |    230,918,121 | −1.413% |

**The win is the same size in every arm**, which is the check that it is not a sharding effect. Its
one consequence for this document is on deepseek's *margin*: `explicit` + both flags moves from
+0.046% to **+0.012%** against `auto`, because the fix removes slightly more from explicit than from
auto.

Scope: with the flag set, this reaches every model with a `YarnRotaryEmbedding` and a
`max_position_embeddings` much larger than `max_target_length` — deepseek2/3 (163,840) most of all.
`LlamaVisionRotaryEmbedding` was deliberately left alone: it consumes the whole table by design, and
`llama4` is not on the explicit whitelist anyway.

### 5.6 The table to quote — eight models, shipped defaults, at a depth where §4.9 is not firing

This replaces §5.4. Same eight models, same geometry (emb 2048 / mlp 8192 / seq 1024 / pdbs 1 /
fsdp 4, four chips), same protocol (3 reps per arm, medians), re-run on the build this document
describes. Two things changed: every model now sits at a scanned-stack length that is **not** a
multiple of 8 (§4.9), and the `explicit` column has **nothing in the config but
`shard_mode: explicit`** — both `lm_head_weight_grad_in_kernel_order` and
`dense_weight_grad_in_kernel_order` resolve to on by themselves (§8 items 01–02). Sorted by margin.
The `deepseek2-16b` rows here and in §5.7–§5.9 had the table-free YaRN path of §5.5 on in both arms,
which a stock config only gets with `rope_direct_position_freqs: true`; the explicit-vs-auto deltas
stand, only deepseek's absolute step times differ from a stock config.

| model           | layers | tied |   `auto` ns | `explicit` ns |           Δ | rep spread A/B |
| --------------- | -----: | :--: | ----------: | ------------: | ----------: | -------------: |
| `gemma-2b`      |     18 | yes  |  78,786,920 |    78,247,099 | **−0.685%** |  0.08% / 0.06% |
| `gemma3-4b`     |     18 | yes  |  88,335,850 |    88,005,221 | **−0.374%** |  0.21% / 0.31% |
| `mixtral-8x7b`  |     14 |  no  | 309,329,429 |   309,088,916 |     −0.078% |  0.08% / 0.07% |
| `llama2-7b`     |     18 |  no  |  58,858,748 |    58,857,796 |     −0.002% |  0.02% / 0.04% |
| `gemma2-2b`     |     18 | yes  | 150,702,912 |   150,706,999 |     +0.003% |  0.06% / 0.02% |
| `mistral-7b`    |     18 |  no  |  58,432,480 |    58,443,356 |     +0.019% |  0.02% / 0.01% |
| `qwen3-8b`      |     18 |  no  |  72,851,689 |    72,914,405 |     +0.086% |  0.18% / 0.24% |
| `deepseek2-16b` |     12 |  no  | 360,257,035 |   360,735,487 |     +0.133% |  0.16% / 0.05% |

**Median +0.000%. Worst case +0.133%, against a 0.16% rep spread on the same row.** Six of the eight
rows are inside their own rep spread in both directions — that is the definition of a tie. The two
that are not are `gemma-2b` and `gemma3-4b`, and `explicit` wins both.

The three models this revision set out to fix, before and after (before = §5.4, `explicit` with only
the LM-head flag defaulted on, at the depth §5.4 used):

| model           | §5.4 (LM-head flag only) | §5.6 (both flags, healthy depth) |
| --------------- | -----------------------: | -------------------------------: |
| `gemma3-4b`     |                  +0.803% |                      **−0.374%** |
| `mixtral-8x7b`  |                  +0.041% |                      **−0.078%** |
| `deepseek2-16b` |                  +0.176% |                      **+0.133%** |

gemma3 is the one where the flag does real work: 1.18 pp, and it changes the sign. mixtral and
deepseek were already inside noise in §5.4 and are still inside noise here; what the dense flag buys
on those two is not a win but the absence of a tail — across the 15 healthy (model, depth) pairs in
§4.8 the worst `explicit` row goes from +1.038% to +0.134% when it is on.

Four caveats before quoting this:

1. **mixtral is at 14 layers and deepseek at 12, not 18.** At 18 both run out of HBM at this
   geometry — deepseek asks for 43.56 G of HLO temporaries against 31.24 G available — so the sweep
   fails outright rather than producing a slow number. 14 and 12 are both healthy stack lengths
   under §4.9, which is the property that matters; §4.8 measures the same two models at the same two
   depths with all four flag combinations if you want the decomposition.
2. **gemma3's depth must be a multiple of 6** (§4.7): `scan_length = num_layers // 6`, and at any
   other depth the remainder is unrolled alongside the scan and dominates the comparison.
3. **It is one geometry and one mesh.** Four chips, fsdp 4, seq 1024, pdbs 1. Above the AR→RS gate
   (§4.2/§5.3), which is the point, but not a production model and not a production topology.
4. **Rows under ~0.15% are ties, not results.** The rep spreads are in the table for that reason.

### 5.7 The table to quote — the same eight models with `lm_head_vocab_parallel` in the defaults

This supersedes §5.6. Same eight models, same geometry, same depths, same protocol (3 reps per arm,
medians of the `jit_train_step` module event), one build later: §4.10's vocab-parallel head now
resolves to on under `shard_mode: explicit`, alongside the two kernel-order flags.

Read all three tables below. They answer different questions and only the first two agree.

#### Table 0 — the control, measured in the same session

§5.6 was measured on a different day; its absolute step times are ~20% lower than anything here, so
its deltas cannot be differenced against the tables that follow. This row set is §5.6's experiment
re-run on this session's rig with the new flag explicitly **off** in both arms, purely so that
Tables A and B have a same-session zero to be read against.

| model           | layers | tied |   `auto` ns | `explicit` ns |           Δ | rep spread A/B |
| --------------- | -----: | :--: | ----------: | ------------: | ----------: | -------------: |
| `gemma-2b`      |     18 | yes  |  94,364,090 |    93,173,703 | **−1.261%** |  0.13% / 0.08% |
| `gemma3-4b`     |     18 | yes  | 105,208,040 |   104,433,640 | **−0.736%** |  0.06% / 0.09% |
| `gemma2-2b`     |     18 | yes  | 179,496,341 |   178,474,916 | **−0.569%** |  0.04% / 0.10% |
| `qwen3-8b`      |     18 |  no  |  88,159,989 |    88,010,827 |     −0.169% |  0.06% / 0.05% |
| `mistral-7b`    |     18 |  no  |  72,390,494 |    72,369,480 |     −0.029% |  0.04% / 0.03% |
| `mixtral-8x7b`  |     14 |  no  | 330,180,506 |   330,110,888 |     −0.021% |  0.07% / 0.07% |
| `llama2-7b`     |     18 |  no  |  72,749,254 |    72,740,956 |     −0.011% |  0.01% / 0.09% |
| `deepseek2-16b` |     12 |  no  | 402,356,646 |   402,587,396 |     +0.057% |  0.03% / 0.01% |

**Median −0.099%, seven wins of eight, worst case `deepseek2-16b` at +0.057%.** That is §5.6's
finding reproduced — parity, with the three tied-head models winning outright — and `deepseek2-16b`
is the single row a further fix has to flip.

#### Table A — the two shipped defaults against each other

Nothing in either config but `shard_mode`. This is the comparison a user actually makes.

| model           | layers | tied |   `auto` ns | `explicit` ns |            Δ | rep spread A/B |
| --------------- | -----: | :--: | ----------: | ------------: | -----------: | -------------: |
| `qwen3-8b`      |     18 |  no  |  88,181,029 |    78,380,405 | **−11.114%** |  0.05% / 0.06% |
| `llama2-7b`     |     18 |  no  |  72,742,056 |    71,487,368 |  **−1.725%** |  0.08% / 0.03% |
| `mistral-7b`    |     18 |  no  |  72,371,015 |    71,155,478 |  **−1.680%** |  0.05% / 0.09% |
| `gemma-2b`      |     18 | yes  |  94,433,559 |    93,178,053 |  **−1.330%** |  0.02% / 0.09% |
| `deepseek2-16b` |     12 |  no  | 402,290,480 |   397,313,711 |  **−1.237%** |  0.04% / 0.05% |
| `mixtral-8x7b`  |     14 |  no  | 330,165,508 |   326,402,553 |  **−1.140%** |  0.06% / 0.02% |
| `gemma2-2b`     |     18 | yes  | 179,525,869 |   178,476,359 |  **−0.585%** |  0.05% / 0.08% |
| `gemma3-4b`     |     18 | yes  | 105,094,019 |   104,507,038 |  **−0.559%** |  0.20% / 0.25% |

**Median −1.283%. Eight wins of eight. Worst case −0.559%, and every row is an order of magnitude
outside its own rep spread** — there is no tie left in the table. `deepseek2-16b`, the one row that
went the wrong way in Table 0, moves 1.29 pp and lands mid-table.

The three tied-head models are unchanged from Table 0 to within their spreads, as they must be: a
tied head *is* the embedding table, already sharded on vocab, so the new flag does not apply to them
and their −0.6% … −1.3% is the §5.6 effect, not this one.

#### Table B — like-for-like, the vocab-parallel head forced on in both modes

The five untied models with `lm_head_vocab_parallel: true` written out under `auto` as well. This is
the table that isolates the *sharding-mode* question from the *layout* question.

| model           | layers |   `auto` ns | `explicit` ns |       Δ | rep spread A/B |
| --------------- | -----: | ----------: | ------------: | ------: | -------------: |
| `qwen3-8b`      |     18 |  78,499,884 |    78,380,405 | −0.152% |  0.07% / 0.06% |
| `mistral-7b`    |     18 |  71,223,726 |    71,155,478 | −0.096% |  0.03% / 0.09% |
| `mixtral-8x7b`  |     14 | 326,509,168 |   326,402,553 | −0.033% |  0.01% / 0.02% |
| `deepseek2-16b` |     12 | 397,208,240 |   397,313,711 | +0.027% |  0.04% / 0.05% |
| `llama2-7b`     |     18 |  71,438,528 |    71,487,368 | +0.068% |  0.05% / 0.03% |

**Median −0.033%, full range −0.152% … +0.068%.** Every row is within about one rep spread of zero.
This is a tie, and it is the same tie §5.6 reported — the vocab-parallel head did not change the
answer to "is explicit faster than auto", it changed the answer to "is MaxText's LM head laid out
well", and it changed that identically in both modes:

| model (untied)  | vp under `explicit` | vp under `auto` |
| --------------- | ------------------: | --------------: |
| `qwen3-8b`      |             −10.94% |         −10.96% |
| `llama2-7b`     |              −1.72% |          −1.80% |
| `mistral-7b`    |              −1.68% |          −1.61% |
| `deepseek2-16b` |              −1.31% |          −1.28% |
| `mixtral-8x7b`  |              −1.12% |          −1.11% |

The two columns agree to within 0.08 pp on every model. **`lm_head_vocab_parallel` is not an
explicit-mode optimization.** It ships default-on under explicit only, for the scoping reason in
§4.10; the case for making it the `auto` default too is §8 item 03, and this table is its evidence.

#### So which table is the answer?

Both, for different questions:

- *"If I set `shard_mode: explicit` today, what happens to my step time?"* — Table A. It gets
  faster, on all eight onboarded models, by 0.56% to 11.1%.
- *"Does sharding-in-types make XLA generate a better program?"* — Table B. Still no; still a tie.
  Three revisions of this document have now closed a gap rather than opened a lead, and §6.1's
  point stands: the explicit-only capability that could open one (`reduced=` / `unreduced=`) is
  still not reachable from where MaxText's bytes are (§4.10, §8's negative-results table).

> *Superseded (2026-09-07).* Table A's premise — that the flag ships on under explicit and off under
> `auto` — no longer holds. It now ships on under both, so **Table B is the shipped-defaults table
> as well as the like-for-like one**, and the answer to the first question is "nothing much".
> Table A is retained because it is the correct answer to a third question: *"what did the
> vocab-parallel head buy, and how much of the previous revision's headline was it?"* — all of it.
> See §5.8.

The caveats from §5.6 all carry over unchanged: mixtral is at 14 layers and deepseek at 12 because
18 does not fit in HBM at this geometry; gemma3's depth must be a multiple of 6 (§4.7); it is one
geometry (four chips, fsdp 4, seq 1024, pdbs 1) and one topology. One caveat is *new* and specific
to Table A: the vocab-parallel head's win scales with `vocab_size / (batch·length)` (§4.10), and this
benchmark's `batch·length` is 4,096 — small. **At production batch and sequence length the ratio
shrinks and so does the win.** qwen3's −11% is what a 151936-entry vocabulary looks like against
4,096 tokens; do not quote it as a production number.

______________________________________________________________________

### 5.8 The flag in both defaults, and what the fair comparison then says

Everything in this section is `base_num_decoder_layers=12` at d16 (a healthy depth, §4.9), fsdp 4
unless stated, three reps, median of the three profiled `jit_train_step` module spans on
`/device:TPU:0`. Rep spread was 0.00–0.14% throughout, so anything under ~0.15% is a tie.

**The default flip does what it should.** `auto`, llama2, with the flag off, forced on, and left to
resolve:

| `auto`, llama2-L12             | median µs | vs flag-off |
| ------------------------------ | --------: | ----------: |
| `lm_head_vocab_parallel=false` |    49,746 |           — |
| `lm_head_vocab_parallel=true`  |    48,440 |  **−2.63%** |
| resolved default (this change) |    48,411 |      −2.68% |

The resolved default lands on the forced-on number to within 0.06%, i.e. inside rep spread. `auto`
users get the win without writing anything out, which is the whole point of the change.

**With both modes on their new defaults, the mode comparison is a tie — everywhere it was checked.**

| config           | `auto` µs | `explicit` µs |   delta |
| ---------------- | --------: | ------------: | ------: |
| llama2, fsdp 4   |    48,426 |        48,413 | −0.027% |
| qwen3, fsdp 4    |    55,044 |        55,013 | −0.056% |
| llama2, **dp 4** |    54,146 |        54,083 | −0.117% |
| llama2, **tp 4** |    37,221 |        37,297 | +0.204% |

Two of these settle open items. **Pure data parallelism was the largest outstanding unknown in this
document** — §1's practical guidance flagged it as "+10% before the LM-head fix and not re-measured".
It is now **−0.117%**: the LM-head fix did not shrink that regression, it erased it, which makes
sense once you see that under dp 4 the head kernel is replicated and the old orientation's
all-gather was pure waste. And **tp 4 is no longer explicit's one win** (§5.2's −0.21% device-side);
at a healthy depth with the flag on in both arms it is a 0.2% *loss*, small but outside rep spread.

**Where the remaining ±0.2% comes from.** Op-level ledger for qwen3, `auto` vs `explicit`, summed over
three profiled steps on TPU:0 (total XLA-Ops device time 296,531 vs 296,413 µs, −0.04%):

| opcode                   | `auto` µs | `explicit` µs |    delta | n `auto` | n `explicit` |
| ------------------------ | --------: | ------------: | -------: | -------: | -----------: |
| all-gather               |    40,301 |        39,456 | **−845** |      633 |          588 |
| fusion                   |   113,614 |       114,153 |     +539 |    4,074 |        4,098 |
| copy-done                |       614 |         1,106 |     +492 |    3,954 |        3,987 |
| while                    |   131,833 |       131,682 |     −151 |        6 |            6 |
| collective-permute-start |       210 |           162 |      −48 |       75 |           75 |

That is the whole story of the tie in one table: explicit's structural advantage is real and shows up
exactly where §6.3 predicts — **45 fewer all-gathers, −845 µs** — and it is handed back in relayout
copies and fusion scheduling. The copies concentrate on `bf16[1024,2048]`, which is
`[num_query_heads·head_dim, embed]`, the attention out-projection: 36 → 108 instances, 2 per layer
per step. This is *not* an uncovered call site — all four `DenseGeneral`s in `attentions.py` already
pass `weight_grad_in_kernel_order` — and both the extra copies and `auto`'s matching
`bf16[2048,1024]{0,1}` fusion are memory-space (`S(1)`) traffic that overlaps compute, which is why
296 ms of op time nets out to a 0.04% difference. Chasing it further was not attempted.

**Numerics are unchanged by the flip, and the two modes are bit-identical to each other.** llama2-L4,
five steps, synthetic data:

| step | `auto` vp off | `explicit` vp off | `auto` vp on | `explicit` vp on |
| ---- | ------------: | ----------------: | -----------: | ---------------: |
| 0    |        10.879 |            10.879 |       10.892 |           10.892 |
| 4    |         8.871 |             8.871 |        8.885 |            8.885 |

The two modes agree to the printed precision at every step in both arms. The vp-on/vp-off offset is
the +0.013 documented in §4.10: it is constant across the five steps rather than growing, and it is
smaller than the 0.037 spread produced by relabelling the mesh axis with no code change at all
(`ici_fsdp_parallelism=4` 10.879 / `ici_fsdp_transpose_parallelism=4` 10.894 / `2×2` 10.857). It is
float reassociation from a different contraction layout, not a correctness difference.

### 5.9 At a production sequence length the tie becomes a win, on every model

§1's practical guidance closes on an open item: the vocab-parallel head's win "scales with
`vocab_size / (batch·length)` and this benchmark's `batch·length` is only 4,096, so expect less of it
at production batch and sequence length." Every number in §5.4–§5.8 is `max_target_length=1024`,
`per_device_batch_size=1`. This section re-runs the whole matrix at `max_target_length=4096` — 32,768
tokens per step instead of 8,192 — and the answer is the opposite of the worry. The gap does not
close toward zero; **it opens in explicit's favour on every model.**

Different hardware from the rest of this document: **TPU7x (Ironwood), 8 chips, 94.7 GiB HBM/device**,
JAX 0.11.1. All eight onboarded models at d16 (`base_emb_dim=2048`, `base_mlp_dim=8192`, plus
`base_moe_mlp_dim=8192` for the two MoE models, 8 query / 8 KV heads, `head_dim=128`),
`base_num_decoder_layers=12` (a healthy depth, §4.9), `ici_fsdp_parallelism=8`, synthetic data,
`enable_checkpointing=False`, **nothing written out but `shard_mode`** — both modes on their shipped
defaults, so this is the §5.8 comparison, not the §5.7 one. Median of the profiled `jit_train_step`
module spans on `/device:TPU:0`, three reps per cell. Rep spread is 0.014% at the median cell and
under 0.05% in 29 of the 32 cells; the exceptions are one cell at 0.25% and two near 0.09%, all
driven by a single slow rep that the median absorbs. Treat anything under ~0.05% as a tie.

Both tables below were re-measured end to end on a later main (2026-09-21, same TPU7x host, same
JAX 0.11.1) after this branch was rebased across ~195 commits. All 32 cells landed within 0.13% of
the absolute figures printed here, every delta kept its sign, and the two medians came back at
−0.066% and −0.435% against the −0.063% and −0.435% recorded below.

**Table A — `max_target_length=1024`, the geometry the rest of this document uses.**

| model         |     `auto` ns | `explicit` ns |       delta |
| ------------- | ------------: | ------------: | ----------: |
| gemma-2b      |    43,910,246 |    43,694,736 |     −0.491% |
| llama2-7b     |    29,056,392 |    28,922,814 |     −0.460% |
| mistral-7b    |    28,232,569 |    28,162,089 |     −0.250% |
| mixtral-8x7b  |   176,902,800 |   176,789,049 |     −0.064% |
| deepseek2-16b | 1,238,611,947 | 1,237,853,491 |     −0.061% |
| gemma3-4b     |    52,831,549 |    52,971,832 | **+0.266%** |
| qwen3-8b      |    30,853,231 |    30,966,227 | **+0.366%** |
| gemma2-2b     |    73,755,347 |    74,141,950 | **+0.524%** |
|               |               |    **median** |     −0.063% |

**Table B — `max_target_length=4096`, same everything else.**

| model         |     `auto` ns | `explicit` ns |       delta |
| ------------- | ------------: | ------------: | ----------: |
| qwen3-8b      |    76,733,270 |    75,853,184 | **−1.147%** |
| llama2-7b     |    67,042,013 |    66,662,397 |     −0.566% |
| gemma-2b      |    89,692,621 |    89,240,383 |     −0.504% |
| gemma2-2b     |   159,056,838 |   158,264,830 |     −0.498% |
| gemma3-4b     |    92,265,701 |    91,923,323 |     −0.371% |
| mistral-7b    |    66,884,694 |    66,675,081 |     −0.313% |
| mixtral-8x7b  |   225,684,289 |   225,471,856 |     −0.094% |
| deepseek2-16b | 1,367,040,531 | 1,367,731,966 |     +0.051% |
|               |               |    **median** |     −0.435% |

Every row that regressed at 1024 tokens wins at 4096, and the two largest swings are the two largest
1024-token losses: qwen3 +0.366% → −1.147%, gemma2 +0.524% → −0.498%. Median −0.063% → −0.435%.

**Why the short-sequence numbers were misleading.** At 1024 tokens most of the step is not token
work. Quadrupling the tokens costs gemma2 only 2.16× the time (73.8 → 159.1 ms), so more than half
the 1024-token step is fixed-size weight traffic. That is exactly where the 1024-token regression
lives, and the op ledger says so in one line — gemma2-2b, summed over three profiled steps and all
eight cores:

| op                                           | n `auto` | n `explicit` | `auto` µs | `explicit` µs |      delta |
| -------------------------------------------- | -------: | -----------: | --------: | ------------: | ---------: |
| `all-gather…call-done = bf16[1,2048,8192]`   |    2,880 |        2,880 |   360,911 |       369,120 | **+8,209** |
| `fusion` (all)                               |   27,360 |       27,360 |   541,899 |       544,903 |     +3,004 |
| `reduce-scatter` (all)                       |   12,120 |       12,120 |   371,252 |       369,459 |     −1,793 |
| `while` (the layer scan, contains the above) |       48 |           48 | 1,311,067 |     1,319,989 | **+8,922** |

The whole +0.524% is one collective: the FSDP all-gather of the MLP kernels. Same op count, same
shape, same layout `{2,1,0:T(16,128)(2,1)}`, same bytes — explicit's async window is 2.3% longer per
instance. It is an overlap difference, not a structural one, and it is the last thing left after
§4.8's transpose fold and §4.10's head rotation have both been applied. Two independent checks
confirm the diagnosis:

- **Take the duplicated gather away and the deficit goes with it.** `save_fsdp_gathered_weights`
  (§4.11) keeps the gathered kernel as a bf16 remat residual so the backward pass does not re-gather.
  Set in **both** arms at 1024 tokens (two reps): gemma2-2b +0.524% → **+0.040%**, qwen3-8b +0.366% →
  **+0.001%**, gemma3-4b +0.266% → **+0.172%** — and the flag is worth −15% to −17% of step time in
  both modes on its own. The flag is mode-neutral, so this is not itself a sharding result; it is
  evidence about *where* the sharding result lives.
- **Give the step more token work per unit of weight traffic and it inverts.** That is Table B.

**The one row that does not win, and what it is not.** deepseek2-16b at fsdp 8 is +0.051% — about
1.7× its rep spread, so a real but very small loss. It is not caused by any of the flags this document introduces;
turning each off individually leaves it where it was (`lm_head_weight_grad_in_kernel_order=false`
+0.051%, `dense_weight_grad_in_kernel_order=false` +0.049%, `lm_head_vocab_parallel=false` +0.036%).
The op ledger puts it in fusion scheduling spread thinly across the vocab-parallel loss
(`bf16[8,4096,12800]`, where explicit merges auto's `select_reduce` + `multiply_convert` pair into one
multi-output fusion that costs 1,078 µs more) and MLA's rope concatenation
(`bf16[1,4096,8,64]` from two `bf16[1,4096,8,32]`, explicit-only, +4,698 µs) — no collective is
involved. On the mesh a 64-expert MoE would actually be run on, it wins:

| deepseek2-16b, seq 4096                           |     `auto` ns | `explicit` ns |       delta |
| ------------------------------------------------- | ------------: | ------------: | ----------: |
| `ici_fsdp_parallelism=8`                          | 1,367,040,531 | 1,367,731,966 |     +0.051% |
| `ici_fsdp_parallelism=4 ici_expert_parallelism=2` | 1,283,780,079 | 1,283,027,133 | **−0.059%** |

Rep spread on those two EP cells is 0.004%, and the EP mesh is 6.1% faster than fsdp 8 in *both*
modes, so this is the configuration a user would pick anyway. **On the best mesh available to it,
every one of the eight onboarded models is faster under `explicit` than under `auto`.**

**Tensor parallelism moves the 1024-token rows the same way.** The three 1024-token regressions
re-run at `ici_fsdp_parallelism=4 ici_tensor_parallelism=2` (two reps, spread ≤0.03%): gemma2-2b
+0.524% → **−0.266%**, gemma3-4b +0.266% → **−0.037%**, qwen3-8b +0.366% → +0.131%. Splitting the
mesh reduces the per-device FSDP gather that the deficit lives in, which is the same mechanism as
Table B by a different route.

**The two kernel-order flags are load-bearing, not decoration.** Ablating them on the worst 1024-token
row, gemma2-2b under explicit:

| gemma2-2b, explicit, seq 1024             |  median ns | vs `auto` |
| ----------------------------------------- | ---------: | --------: |
| shipped defaults                          | 74,141,950 |   +0.524% |
| `dense_weight_grad_in_kernel_order=false` | 74,585,932 |   +1.126% |
| both kernel-order flags off               | 74,599,721 |   +1.145% |

So the flags are already worth **−0.60%** on the model that looks worst; without them the 1024-token
picture is materially worse than the one Table A shows.

**The result survives the production libtpu flag set — and that set is not the fast one here.**
Everything above is stock libtpu. §4.11's generalization study uses the 31-flag *SparseCore set*
(§9), which offloads all-gather, all-reduce and reduce-scatter to SparseCore, so it is the obvious
confound: it moves exactly the collective Table A's deficit lives in. Re-running the whole matrix on
top of it, same geometry, two reps, spread ≤ 0.02%:

**Table C — `max_target_length=4096`, `ici_fsdp_parallelism=8`, SparseCore set.**

| model         |     `auto` ns | `explicit` ns |       delta |
| ------------- | ------------: | ------------: | ----------: |
| llama2-7b     |    70,691,844 |    70,232,729 |     −0.649% |
| mistral-7b    |    70,130,822 |    69,895,777 |     −0.335% |
| gemma2-2b     |   159,857,690 |   159,531,692 |     −0.204% |
| gemma-2b      |    90,537,174 |    90,421,099 |     −0.128% |
| mixtral-8x7b  |   232,384,480 |   232,133,146 |     −0.108% |
| deepseek2-16b | 1,402,895,843 | 1,402,116,510 |     −0.056% |
| gemma3-4b     |    92,211,998 |    92,184,340 |     −0.030% |
| qwen3-8b      |    78,172,668 |    78,208,562 | **+0.046%** |
|               |               |    **median** |     −0.118% |

Seven of eight still win, and the two arms swap identities: deepseek2-16b — Table B's only positive —
becomes a win at fsdp 8 under this set, and qwen3-8b — Table B's *largest* win at −1.147% — becomes
the only positive at +0.046%. No model loses under both flag sets.

The margin shrinks from −0.435% to −0.118% because the set does to the FSDP gather what
`save_fsdp_gathered_weights` does: takes it off the critical path, and with it most of what separated
the modes. That is the same mechanism as the two checks above, reached a third way, and it is the
strongest evidence that the residual is a scheduling property of one collective rather than anything
structural.

It comes at a price this document should not hide. **At this geometry the SparseCore set is a
regression**, not the −25.5% it is worth at §4.11's (seq 1024, fsdp 4): comparing the `auto` arms of
Tables B and C, llama2-7b +5.44%, mistral-7b +4.85%, mixtral-8x7b +2.96%, deepseek2-16b +2.62%,
qwen3-8b +1.88%, gemma-2b +0.94%, gemma2-2b +0.49%, gemma3-4b −0.07%. Long sequences already overlap
these collectives with compute, so offloading them buys nothing and adds latency. A user at seq 4096
would run stock — and on stock, Table B, qwen3-8b is −1.147%. Turning the mesh instead does not
rescue it: qwen3-8b at `ici_fsdp_parallelism=4 ici_tensor_parallelism=2` under the SparseCore set is
`auto` 79,595,200 vs `explicit` 80,514,560, **+1.155%**, and both arms are slower than fsdp 8. So
qwen3's best configuration is stock/fsdp 8, where it wins by the largest margin in the document, and
deepseek2's is either the EP mesh on stock (−0.059%) or fsdp 8 under the SparseCore set (−0.056%).
The universal claim is about the best configuration available to each model, not about every cell.

**A negative result — widening the auto-axes region does not help.** `_dot_general_in_auto_axes`
opens one region per dot, so the region boundary still pins every intermediate's sharding, and with
it its layout. Tracing the whole `MlpBlock` (`wi` → activation → `wo`) inside a *single* region
instead, so only the block's input and output stay pinned, changes nothing measurable: qwen3-8b at
1024 tokens goes +0.366% → +0.359%, inside rep spread. The residual is not the number of region
boundaries.

**Numerics.** Twelve steps, synthetic data, `auto` vs `explicit` loss at every step. At 4096 tokens,
mistral-7b, gemma3-4b and mixtral-8x7b print **identical** trajectories; the other five agree to the
last printed digit (±0.001) at every step with no growth in the difference — llama2 differs at step 3
only, qwen3 at steps 2/4/7, gemma-2b at step 2, gemma2-2b at step 9, deepseek2 at steps 5/10/11. At
1024 tokens the same check gives mistral-7b, qwen3-8b and mixtral-8x7b identical and the rest within
±0.001. Re-running the whole check on 2026-09-21 reproduced every one of those per-step lists except
deepseek2-16b, which came back **identical** at both sequence lengths; which steps a given model
differs on is therefore not stable across sessions, while the ±0.001 bound and the absence of drift
are. Table C's SparseCore arms give the same answer on a different partition of the models —
deepseek2-16b, gemma3-4b, mistral-7b and mixtral-8x7b identical, the other four within ±0.001 at two
or three steps each — which is what a reassociation effect should look like and not what a
correctness bug would. This is float reassociation from a different contraction order, the same magnitude §5.8
records, and an order of magnitude below the 0.037 that relabelling a mesh axis produces with no code
change at all.

______________________________________________________________________

## 6. What explicit sharding buys you

These come from a systematic read of the sharding core, the model layers, the MoE path, and the
test suite (125 candidate findings, 20 upheld under adversarial verification).

### 6.1 `reduced=` / `unreduced=` PartitionSpec tags — a real capability, unexercised here

**First, the disclaimer, because it is easy to misread this section:** these tags account for
**0.0% of every measured number in this document.** `src/maxtext/layers/moe.py` contains **zero**
occurrences of `reduced` or `unreduced` (its only two `shard_mode` branches are an `output_sharding`
at `:391-395` and a router-weight scatter `out_sharding` at `:2717-2721`). The tags exist in exactly
two places — `src/maxtext/models/deepseek_batchsplit.py:231-254, 323-378, 436-452` (model
`deepseek3-671b-batchsplit`, never run here) and `src/maxtext/utils/gradient_accumulation.py:198-209`
— and both are gated at `gradient_accumulation.py:77`:

```python
data_parallel_active = (
    config.shard_mode == ShardMode.EXPLICIT and param_mesh.shape.get("data", 1) > 1
)
```

Every matrix / parallelism / scale run used `gradient_accumulation_steps: 1` (`base.yml:1106`) and a
pure fsdp4 or ep4 mesh (`data = 1`), so this was **never True**. There are no fewer and no smaller
gradient all-reduces under explicit anywhere in the data.

**What the capability actually is.** JAX's `_check_unreduced` (`shard_map.py:457-465`) rejects
`reduced=`/`unreduced=` tags unless *every* mesh axis is `AxisType.Explicit`, which makes them
categorically unavailable under auto. `_unmentioned2` computes
`name_set = _spec_to_vma(spec) | spec.unreduced`, and `to_ct_spec()` swaps reduced ↔ unreduced
(`partition_spec.py:238-242`). A `reduced={'data'}` in-spec removes `data` from `shard_map`'s
defensive `psum`, leaving the cotangent partial — which lets the all-reduce be **hoisted out of a
gradient-accumulation scan**. N per-microbatch all-reduces of `E × M × H` floats collapse to one.

`deepseek3-671b-batchsplit.yml:61` is `shard_mode: explicit` for exactly this reason:
`deepseek_batchsplit.gather_weights` (`deepseek_batchsplit.py:125-259`) runs
`jax.lax.pcast(w, axis_name='data', to='reduced')` and `jax.lax.all_gather(..., to='reduced')` inside
a `shard_map` whose `out_specs` carry `reduced={'data','fsdp','expert'}`, with the backward
counterpart at `:263-384` carrying `unreduced={...}`. **This config cannot trace under auto.** It is
not a preference; it is a compile-or-die requirement, and it is the fullest expression of what
explicit mode is for.

Caveat: on this branch the tag is largely dead code outside `deepseek_batchsplit`. Several helpers
still index/iterate `PartitionSpec` directly (`sharding.py:193`, `:242`, `:446-449`), which raises
once a spec carries a tag — `P.__getitem__`/`__iter__` are disabled for tagged specs
(`jax/_src/partition_spec.py:164-176`). Only `_truncate_pspec` (`sharding.py:398-406`) was made
tag-safe. This is why the optimization has been added and reverted twice.

### 6.2 Larger, merged collectives (the count reduction is *not* the win)

Explicit tuples gradient all-reduces: 11 → 7 on llama2, 11 → 8 on gemma/qwen3/mistral, 16 → 10 on
gemma2, 25 → 13 on gemma3.

**Do not read the lower count as a win.** As §3 caveat 1 explains, most of the "missing" all-reduces
are the ones auto had fused into reduce-scatters; the counter is an anti-signal. Similarly deepseek
is the one model where explicit has *more* collectives (51 → 52, all-reduce 11 → 12) and that extra
one is a **benefit**: `%all-reduce-scatter.4` producing `bf16[128,8,128]`, and the pair
auto `all-reduce.143` 27.2 µs → explicit `all-reduce.165` 18.3 µs is **8.9 µs/step faster**.

Where tupling *is* a genuine win, it is measurable: llama2's in-loop tuple moves **+33.3% wire bytes
in −9.0% time** (85.6 GB/s vs 58.4 GB/s), −43,835 ns over 4 iterations; mistral −69,745 ns; qwen3
−66,514 ns. Today that win is swamped by §4.

**But bigger tuples are not universally better, and the counter-example scales with depth.** On
gemma3 the repack is a cost: auto has 25 all-reduces totalling 297,815,400 B (one 33-element tuple
`all-reduce.195` = 8,408,064 B at 105.8 µs, plus 20 standalone 1 MB ARs); explicit has 13 totalling
297,815,516 B (one 45-element tuple `all-reduce.212` = 20,990,976 B at 249.7 µs, plus 8 standalone).
Total bytes differ by 116 B (0.00004%), but the tuple grew **2.50× in bytes and 2.36× in time
(+143.9 µs)** — more traffic pulled into a single blocking collective with nothing left to overlap
it. And unlike everything else in §4.7, this tax **grows with depth**: +112.4 µs at L4, +218.6 at
L6, +378.7 at L12. Caveat: 20 of auto's 25 and 8 of explicit's 13 all-reduces never appear in the
profile's `XLA Ops` line at all; the omission is symmetric, but the ledger only accounts for the
5 timed collectives in each run.

### 6.3 The rotated reduce-scatter: explicit's largest and most stable win

The single biggest opcode-level difference in explicit's favour at d16 geometry is one that no
earlier revision of this document noticed, because the shrink was too small to produce it.

Under `auto`, the MLP weight-gradient reduce-scatter lands on a scatter dimension that is not
shard-aligned, and XLA implements the fixup as a **ring of `collective-permute`s** — 480 instances
of

```
(bf16[24,8192], bf16[24,8192], u32[], u32[]) collective-permute-start(bf16[24,8192] %slice),
    source_target_pairs={{0,1},{1,2},{2,3}}
```

per 3-step profile. Explicit emits **zero to fifteen** of them:

| model (d16) | `auto` count / span | `explicit` count / span |
| ----------- | ------------------: | ----------------------: |
| mistral     |     495 / 29,360 µs |             15 / 753 µs |
| qwen3       |     480 / 14,571 µs |                0 / 0 µs |
| llama2      |     495 / 13,397 µs |             15 / 122 µs |
| gemma3-L18  |     540 / 15,165 µs |          270 / 8,636 µs |

Read the spans with §3 caveat 1 in mind — `collective-permute-start` is an async span and overlaps
compute, so this is not 29 ms off mistral's clock. The **count** is the hard fact: explicit deletes
480 of 495 of these ops, in every untied model measured, at every rep. It is the largest term on
explicit's side of the ledger and the most stable, and it is the reason mistral and qwen3 come out
ahead once the LM-head transpose is out of the way.

### 6.4 Errors instead of silent pessimization

A mismatched ZeRO-1 layout is a hard type error under explicit; under auto GSPMD "papers over it with
an extra collective" (`src/maxtext/configs/types.py:4548-4560`, the repo's own words). Explicit turns
a class of silent performance bugs into compile failures.

______________________________________________________________________

## 7. What explicit sharding costs you

### 7.1 Capabilities that are hard-blocked

| capability                                       | status under explicit                                                                                           | evidence                                                       |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `check_vma=True`                                 | **rejected by MaxText** (`types.py:3601-3602`) although JAX 0.11.1 accepts it on an Explicit mesh               | `base.yml:783` calls it "recommended for improved performance" |
| `fused_qkv=True`                                 | **trace-time `ShardingTypeError`** — `attentions.py:1254` is the one projection that forwards no `out_sharding` | no validator catches it; you get a raw JAX error               |
| context parallelism on `dot_product` / GPU flash | **trace-time error** — `qk_product` puts the same `context` axis on both `t` and `s` (`attention_op.py:2749`)   | TPU splash escapes via `shard_map` manual axes                 |
| `P.UNCONSTRAINED`                                | **illegal** when no axis is Auto; the pipeline keeps an array's current sharding on the dims it does not set    | `pipeline.py` `shard_dim_by_stages`                            |
| partial adoption                                 | **impossible** — mesh axis types are all-or-nothing (`maxtext_utils.py:2263-2268`)                              |                                                                |

`check_vma` is the most consequential: it gates the varying-manual-axes fast path in megablox
(`ops.py:860`, `ops.py:1008`, `backend.py:528`, `backend.py:789`) on exactly the MoE models that are
on the explicit whitelist. Note the validator is also incomplete — the pipeline's `shard_map`s
hardcode `check_vma=True` regardless of config. Pipeline parallelism itself runs under explicit: the
stage `vmap` runs with `stage` an Auto mesh axis (`pipeline_utils.pipeline_stage_mesh`), because a
`vmap` over an Explicit axis replicates the stage dimension into any `shard_map` in the layers (the
MoE's) instead of partitioning it.

### 7.2 Silent losses

- **`with_sharding_constraint` becomes a zero-HLO no-op assert** under an all-Explicit mesh. Any
  sharding hint not routed through `maybe_shard_with_name` simply vanishes. Confirmed live sites:
  `maxtext_utils_nnx.py:175` (init-time), `attention_op.py:2904-2916` and `:2956-3030`
  (decode/prefill), `diloco_sharding.py:78`. Training is unaffected (those branches are gated on
  non-train model modes), but decode and prefill under explicit are running without their sharding
  hints. Two sites this section originally listed have since been cleaned up independently:
  `qwen3.py` now reshards the `mixed_qkvz` projection through `maybe_shard_with_name`, and the
  constraints in `kvcache.py` are gone (the file also moved to `src/maxtext/inference/`).
- **Pinned intermediates can multiply matmul FLOPs.** Reproduced standalone: `x = P('fsdp',None,None) [8,256,512]`, `w` replicated `[512,2048]`, `einsum('bse,ef->bsf')`, result constrained to
  `P('fsdp','tensor',None)`. Auto emitted `f32[4,64,512] fusion(... dynamic-slice ...)` — it sliced
  the *operand* before the matmul. Explicit emitted `f32[1024,2048] ynn_fusion(...)` then sliced
  after: **4× the per-device matmul FLOPs** on that op. This is the same class of defect as §4.1.
- **`mistral`/`qwen3` pin the MLP intermediate with `activation_norm_length`** while
  `llama2`/`gemma`/`gemma2`/`gemma3` use `activation_length`. Under flax's first-come mesh-axis
  consumption these resolve differently — `activation_norm_length` ends up **replicating** the length
  axis. Under context parallelism that is an extra all-gather per `wi` projection per layer (2/layer
  for gated MLPs) plus the backward reduce-scatter. At `context=1` they coincide, which is why the
  matrix above does not show it.

### 7.3 No parity guarantee exists

The golden suites run **auto only**. Nothing under `tests/` sets `shard_mode` at all — not the case
table at `tests/utils/sharding_dump.py:39-82`, nor the generator at
`tests/utils/run_sharding_dump.py:66-88`. (The sharding-comparison test that used to consume those
goldens, `tests/unit/sharding_compare_test.py`, was emptied by the NNX-only migration and is now a
docstring with no tests in it, so the goldens currently have no consumer either.) The HLO regression test
`tests/integration/hlo_diff_test.py:105-136` parametrizes `compile_topology` and layer count only.

**Consequence:** every divergence in this document is invisible to CI. A change that doubled
collectives under explicit but left the loss curve intact would pass the entire test tree. The repo
already has the machinery (`collective_lines()` in `tests/utils/hlo_test_utils.py`) — it is simply
not pointed at explicit mode.

### 7.4 A dead validation gate

`validate_shard_mode(shard_mode, decoder_block, quantization)` rejects explicit + quantization and
whitelists only `{simple, simple_mlp, llama2}`. Its only caller is
`pyconfig_deprecated.validate_keys`, reachable only from the legacy `_HyperParameters.__init__`. The
live entry point (`pyconfig.initialize` → `_initialize_pydantic` → `types.MaxTextConfig`) never runs
it, and `types.py` says nothing about quantization + `shard_mode`. So **`shard_mode=explicit` +
`quantization=int8` now passes validation and compiles**, even though the AQT/Qwix paths were never
onboarded.

______________________________________________________________________

## 8. Recommendations

### For users choosing a mode today

- **Most models, most geometries: just set `shard_mode: explicit` and write nothing else.** All three
  flags now default on where they can act, and with them explicit is **faster than `auto` on every
  onboarded model** at every healthy depth measured: median **−1.283%**, worst case **−0.559%**, best
  case −11.114% (§5.7 Table A). Note that most of that margin is `lm_head_vocab_parallel`, which
  `auto` could take too (§5.7 Table B is a tie) — so take the speed, but choose the mode on
  capability, not on this table.
- **The longer your sequence, the better this gets.** With both modes on shipped defaults — the
  strict comparison, nothing written out but `shard_mode` — the eight-model median is −0.063% at
  `max_target_length=1024` and **−0.435% at 4,096**, and every model that regressed at 1024 wins at
  4096 (§5.9). The 1024-token deficit is one under-overlapped FSDP weight gather, and it is a fixed
  cost: more tokens per step dilutes it. Do not tune `shard_mode` on a short-sequence proxy. The
  result holds under the production SparseCore libtpu set too (7 of 8, median −0.118%, §5.9 Table C),
  though that set is itself a 1–5% regression at seq 4096 and you should not be running it there.
- **Untied head, and you want the same win under `auto`?** Write `lm_head_vocab_parallel: true`. It
  is measured under `auto` in §5.7 Table B and is worth the same −1.1% … −11.0% there. It is not the
  `auto` default only because that wants a wider validation sweep than this document ran (item 03).
- **FSDP, per-device batch 1, and ~1.5 GB of HBM headroom?** Write `save_fsdp_gathered_weights: true`
  and set `LIBTPU_INIT_ARGS` to the async-all-gather set in §9. Worth −11% in *both* modes, and it is
  the only configuration measured here where explicit finishes ahead of `auto` on its own merits
  rather than level with it (§4.11). Check the compile-time temp estimate first — it grows by roughly
  one bf16 copy of the stacked layer kernels. At per-device batch ≥ 2 take the −11% but expect `auto`
  to stay 1.4–1.8% ahead, for a layout reason unrelated to the flag. **Under the production
  SparseCore flag set the win narrows to 3–8% and acquires a sign condition** — it holds at ≤ 2,048
  tokens per device-step and reverses above ~4,096, and it reverses on gemma2/gemma3 at any size.
  §4.11 has the eight-model, twelve-geometry table and the rule. **That sign condition is a v5p-8
  result and does not reproduce on TPU7x**, where the flag is −10% to −19% including on
  gemma2/gemma3, across both libtpu sets, both remat policies and both FSDP degrees. Measure it on
  your own accelerator rather than reading either sign off this document.
- **Do not write `dense_weight_grad_in_kernel_order` out any more.** The "gemma3 and deepseek only"
  advice this line used to carry was an artifact of benchmarking at 16 layers (§4.9); the flag is
  now on by default under explicit and there is no model it should be turned off for.
- **`base_num_decoder_layers` a multiple of 8?** You are paying ~25% of step time to an XLA layout
  pathology, in *either* mode, and `param_scan_axis: 0` recovers it (§4.9). Unrelated to
  `shard_mode`, larger than everything else in this document, and not yet validated as a default —
  measure it on your config.
- **mixtral only:** explicit with **neither** kernel-order flag is ~1.4% faster than `auto` at
  L12–L16, and the shipped default gives that up to land on parity (−0.078% at L14, §5.6). If you
  run mixtral and can measure it, `lm_head_weight_grad_in_kernel_order: false` is worth trying; no
  other model behaves this way, and deepseek behaves the opposite way (§4.8).
- **gemma3 specifically:** never benchmark it below 6 layers, and prefer a multiple of 6.
  `scan_length = num_layers // 6`, so a 4-layer proxy unrolls the whole decoder and measures a
  different program (§4.7), and any remainder is unrolled alongside the scan.
- **Wide models (emb ≥ 4096):** the +1.49% at emb 4096 in §5.3 predates the LM-head flag and has not
  been re-measured with it on. Profile before committing.
- **MoE with gradient accumulation and `data > 1`:** explicit is the only mode that can express
  deferred expert-weight all-reduce. This is the case explicit exists for — though note that path
  is unexercised by anything measured here, so its benefit is a code-level claim, not a measurement.
- **Pure data parallelism:** the +10% in §5.2 predates the flag, and the flag's mechanism is exactly
  the one that dominated there (§8 item 1 measured the same fix closing the whole +9.3% gap). It
  should now be a non-issue, but it has not been re-measured; verify rather than assume.
- **If you need `check_vma`, `fused_qkv`, or context parallelism on non-TPU attention:** you must
  use `auto`. These are hard blocks, not slowdowns (§7.1).
- **Pure tensor parallelism:** explicit is mildly better (−0.2%), for the reason in §5.2. The
  advantage may not survive at a real embedding width.
- **Small models / debugging runs:** do not benchmark a 4-layer proxy and extrapolate — at emb 512
  the penalty is a benchmark artifact in both directions (§5.3).

### For MaxText, ranked by value

01. **Emit the untied LM head's weight gradient in kernel order — `lm_head_weight_grad_in_kernel_order`
    (§4.1, §4.2, §4.3, §4.5).**

    > Two earlier revisions of this item have been withdrawn. The first recommended "stop pinning the
    > logits output under explicit": **measured false**, gating the `out_sharding` produces a 0-line
    > HLO diff, because the barriers are JAX's and not MaxText's (§4.5). The second recommended
    > `lm_head_kernel_transposed`, storing the kernel as `[vocab, embed]`: that one works, but it is
    > dominated on every axis by what follows, so it has been removed rather than shipped beside it.

    Since the barrier cannot be removed globally, remove it *locally*, for the length of the one dot
    that needs the fold. Autodiff's default transpose rule builds the weight gradient as
    `transpose(dot(g, inputs))` and relies on `algsimp` folding the transpose back into the dot;
    under explicit that fold never happens because a `Sharding` custom-call sits between the two.
    Tracing the forward dot inside a `jax.sharding.auto_axes` region takes its operands' shardings
    out of the type system for that dot only — Shardy then re-propagates them exactly as
    `shard_mode: auto` does — so the barrier is never emitted there, XLA folds the transpose itself,
    and the gradient comes out in the kernel's stored order. `_dot_general_in_auto_axes` in
    `linears.py` is the whole implementation, `DenseGeneral`'s `weight_grad_in_kernel_order` gates
    it, and `lm_head_weight_grad_in_kernel_order` in `base.yml` wires it to the untied head. It
    self-disables outside an explicit mesh (where there is no barrier) and under quantization (where
    it does not own the dot).

    > *Implementation note (2026-09-03).* This shipped first as a hand-written `custom_vjp`
    > (`_dot_general_kernel_ordered_grad`) that contracted `dk` straight into the kernel's axis order,
    > so that no transpose was ever emitted. The `auto_axes` region reaches the same place by letting
    > XLA do the fold, and is better on four counts: it is **114 lines shorter**, its gradients are
    > **bit-identical** to the default rule rather than agreeing to rounding (it reassociates
    > nothing — the numerical-equivalence table below becomes vacuous for column D), it has no
    > batch-dimension restriction so it reaches all 17 call sites including MLA and the MoE shared
    > MLP, and it cannot drift from JAX's transpose rule because it *is* JAX's transpose rule. The
    > two were measured against each other on all five models at both flag settings and agree to
    > within **0.15 pp** everywhere (llama2 −0.494 vs −0.449, qwen3 −0.537 vs −0.443, mixtral +0.041
    > vs +0.083, gemma3 +0.803 vs +0.958, deepseek +0.176 vs +0.202). The `custom_vjp` has been
    > deleted.

    **Why this and not the transposed kernel.** They reach the same layout, but only the `custom_vjp`
    recovers the *collective*. On llama2/shrink/fsdp4 the kernel-order dump gains
    `%all-reduce-scatter.2`, byte-for-byte identical to auto's `%all-reduce-scatter.5`
    (`bf16[512,32000] → bf16[128,32000]`, layout `{1,0:T(8,128)(2,1)}`, dim-0 dynamic-slice); the
    transposed kernel does not. It matches the transposed kernel's copy reduction as well
    (35 → 29 data-movement ops). And it leaves the stored array untouched, so there is no checkpoint
    conversion and no change to initialization.

    **Measured**, v5p, 4 chips, xprof `train_step_ns` median on `/device:TPU:0`, 56 runs, all four
    arms back-to-back per config so within-row deltas carry no session drift
    (`A` auto, `B` explicit, `C` explicit + transposed kernel, `D` explicit + kernel-order gradient):

    | config   |     A µs |     B µs |     C µs |     D µs |   B−A |   C−A |   D−A |   D−C | rep spread |
    | -------- | -------: | -------: | -------: | -------: | ----: | ----: | ----: | ----: | ---------: |
    | deepseek |   9081.0 |   9883.5 |   9603.2 |   9216.8 | +8.84 | +5.75 | +1.50 | −4.02 |      0.56% |
    | llama2   |   4027.4 |   4223.8 |   4136.2 |   3995.3 | +4.88 | +2.70 | −0.80 | −3.41 |      0.79% |
    | mistral  |   3905.2 |   4084.6 |   4014.4 |   3853.0 | +4.59 | +2.80 | −1.34 | −4.02 |      0.97% |
    | mixtral  |  10104.5 |  10407.2 |  10320.4 |  10129.8 | +3.00 | +2.14 | +0.25 | −1.85 |      0.12% |
    | qwen3    |   8261.8 |   8608.6 |   8188.9 |   8214.8 | +4.20 | −0.88 | −0.57 | +0.32 |      0.51% |
    | *w2048*  |  14972.1 |  15215.1 |  14872.8 |  14886.3 | +1.62 | −0.66 | −0.57 | +0.09 |      0.04% |
    | *prod*   | 196039.4 | 196558.5 | 196145.3 | 196101.9 | +0.26 | +0.05 | +0.03 | −0.02 |      0.03% |

    The first five rows are the shrunk `emb 512` proxies; the two italic rows are `emb 2048`
    (`w2048` = 4 layers / seq 1k, `prod` = 16 layers / seq 4k / 16 query heads).

    **Read the two halves of that table differently — this is the part that is easy to get wrong.**

    - The five emb-512 rows go from a **+4.59% median penalty to −0.57%**, D beating auto outright on
      three of five. That is real, but it is *the artifact regime*: emb 512 / fsdp 4 puts 256 bytes
      per shard on the minor-most dimension, below XLA's 512-byte AR→RS gate (§4.2), so mechanism A
      is active only there. No production job has that geometry. **A fix validated only on these rows
      is validated on a benchmark artifact.**
    - The two above-gate rows are the actual ship criterion, and the bar there is *no regression*, not
      a win: **`prod` +0.03%** against a 0.03% rep spread, **`w2048` −0.57%**. There was almost
      nothing left to recover, and the flag does not cost anything to have recovered it. That is what
      licenses turning it on; the emb-512 column is what makes it worth having the switch at all.
    - **D vs C across all seven: median −1.85%, worst +0.32%.** D wins by 1.85–4.02% on the four
      configs where C left the most on the table, and ties C within noise on the two where C already
      won. There is no configuration measured here where C is the better choice.

    **Numerical equivalence** — 20 training steps against the `auto` baseline, same seed, max absolute
    loss deviation (relative in parentheses):

    | config  |       B (explicit) |         C (transposed) |   D (kernel-order) |
    | ------- | -----------------: | ---------------------: | -----------------: |
    | gemma2  | 6.41e-04 (4.9e-05) |                      — |                  — |
    | llama2  | 2.62e-04 (2.4e-05) | **9.42e-03 (8.7e-04)** | 2.52e-04 (2.3e-05) |
    | mixtral | 1.41e-04 (1.3e-05) | **7.93e-03 (7.3e-04)** | 9.63e-05 (8.9e-06) |

    D sits at explicit's own noise level — on mixtral slightly *below* it — because reordering a
    contraction only reassociates a floating-point sum. C is ~35× worse for a reason that is not
    rounding at all: at the flipped kernel shape `jax.random` draws a different matrix from the same
    seed, so C trains a differently-initialized model. That is survivable for a fresh run and fatal
    for resuming one.

    **Acceptance tests**, in order of how much they tell you:

    1. `%all-reduce-scatter` with post-slice shape `bf16[emb/n_fsdp, vocab]` present in the explicit
       `after_codegen` dump — the mechanism, and the one thing only this flag delivers.
    2. Zero `copy | f32[*,vocab]` instructions in the explicit `after_optimizations` dump.
    3. Step time at **production geometry** within noise of `auto`. Do not gate on an emb-512 proxy in
       either direction.

    Note that raw `reduce-scatter` *counts* are a poor acceptance test on their own — the causal
    control in §4.2 values that mechanism at ≤28% of the penalty.

    **Update (2026-09-03): the flag is now on by default where it can act.** The table above is
    seven configs at two geometries; the case for a default needed the flag to be safe on *every*
    model, and it is:

    | model (d16, above gate) | `explicit` | `explicit` + flag |
    | ----------------------- | ---------: | ----------------: |
    | qwen3-8b                |    +3.252% |       **−0.405%** |
    | deepseek3-16b (L8)      |    +0.920% |       **+0.164%** |
    | llama2-7b               |    −0.061% |       **−0.468%** |
    | mistral-7b              |    −0.186% |       **−0.548%** |
    | mixtral-8x7b            |    −1.393% |           +0.009% |

    Plus two controls on mixtral, the one model where the flag does not help: at **L12 / L14 / L16**
    it reads +0.120% / −0.151% / −0.038%, oscillating around zero rather than trending; and
    shrinking the vocab **8× (32000 → 4096)** leaves the spread unchanged (`explicit` −1.580% vs
    −1.441%, with-flag −0.081% at both). Mixtral's −1.393% is therefore an MoE-scan scheduling
    windfall that has nothing to do with the LM head's size, and the flag costs it nothing — it
    lands on `auto`'s schedule rather than losing to it. **Across every model, depth and vocab
    measured, the flag has never been worse than `auto`.** So it resolves to on for an untied model
    under `shard_mode: explicit` and off everywhere else; `base.yml` writes `None` and
    `resolve_lm_head_weight_grad_in_kernel_order` in `types.py` does the resolution, rejecting an
    explicit `true` on a tied head rather than silently ignoring it.

02. **Ship `dense_weight_grad_in_kernel_order` — on by default under explicit (§4.8).** The same
    region wired to every other `DenseGeneral`: the three `MlpBlock` projections
    (`linears.py:737,759,780`), the four attention projections (`attentions.py:693,732,775,832`) and
    the nine MLA / Indexer projections (`attention_mla.py:141,157,177,814,830,852,868,893`).

    Unlike the LM-head flag this one is **not** a missed optimization with one sign. Under explicit
    XLA is free to choose the dense weight gradient's layout, because the `Sharding` custom-calls
    decouple it from the stored parameter's; the flag declines that freedom and reproduces `auto`'s
    layout op-for-op. Measured at d16, on top of the LM-head default:

    | model      | default | + dense flag |            |
    | ---------- | ------: | -----------: | ---------- |
    | gemma3-L18 | +0.690% |  **−0.267%** | **use it** |
    | deepseek   | +0.164% |  **−0.003%** | **use it** |
    | mixtral    | +0.009% |      +0.065% | leave off  |
    | gemma2-2b  | −0.518% |      −0.327% | leave off  |
    | gemma-2b   | −0.213% |      +0.165% | leave off  |
    | llama2     | −0.468% |      +0.013% | leave off  |
    | mistral    | −0.548% |      −0.049% | leave off  |
    | qwen3      | −0.405% |      +0.192% | leave off  |

    (That is the one build carrying both arms for all eight models, so it is quoted whole rather
    than mixed with §5.4's. The later, cleaner build of §5.4 reproduces both recommendations at the
    same magnitude: gemma3 +0.803% → **−0.101%**, deepseek +0.176% → **+0.021%**.)

    The discriminator is the scanned stack depth — the two winners have gradient stacks of 3 and 1,
    the six losers all have 16 — but that is a proxy read off layouts, not a proven mechanism, and
    two points below the line against six above is not enough to fit a threshold on. Encoding it as
    a default would be fitting an XLA layout heuristic. **Leave it off, document the two models, and
    revisit if a third data point ever lands between 3 and 16.**

    > *Reversed (2026-09-03).* The "discriminator" was §4.9. Stack depth 16 is one of the lengths
    > where `param_scan_axis: 1` degenerates and the step gets 25% more expensive in **both** modes;
    > the six models that "lost" were all measured there, and what was being read as a layout trade
    > was scheduling noise on top of an artifact. Measured at depths that are not multiples of 8 —
    > 15 (model, depth) pairs across seven models — the flag never costs more than 0.19 pp and
    > removes a +0.35% to +1.04% penalty on 12 of 15 (§4.8, resolution table). It is therefore now
    > tri-state like its LM-head counterpart and resolves to **on** under `shard_mode: explicit`;
    > `resolve_dense_weight_grad_in_kernel_order` in `types.py` does the resolution. There is no
    > tied-head carve-out here — every model has these projections.
    >
    > The two flags are independent and additive: at L18, explicit costs +1.098% (llama2) / +5.579%
    > (qwen3) with neither, +0.621% / +4.853% with this one alone, +0.429% / +0.534% with the LM-head
    > flag alone, and **+0.005% / +0.008%** with both.
    >
    > One model pays for the *LM-head* default: mixtral is −1.4% against `auto` with **neither** flag
    > at L12/L14/L16 and lands on parity with both. That is an MoE-scan scheduling windfall unrelated
    > to the head (an 8× vocab shrink leaves it unchanged) and deepseek's MoE has the opposite sign,
    > so it is disclosed rather than encoded. A mixtral user who measures it can set
    > `lm_head_weight_grad_in_kernel_order: false`.

03. **Turn the untied LM head sideways — `lm_head_vocab_parallel`, on by default in *both* modes
    (§4.10, §5.8).** The two items above make the head's weight-gradient collective *cheaper*; this one
    makes it *disappear*, and shrinks the forward collective by `vocab_size/(batch·length)` at the
    same time. `embed_vocab` puts the FSDP axes on the `[embed, vocab]` kernel's `embed` dimension,
    so the whole kernel is all-gathered forward and a same-shaped gradient reduce-scattered back —
    196.6 MB per device per step on llama2 at d16, **1,400.2 MB on qwen3**. Replicating `embed` and
    putting the FSDP axes on `vocab` moves both onto the hidden state (25.2 MB) and leaves the
    weight gradient entirely local. `sharding.lm_head_logical_axes` picks the orientation,
    `sharding.vocab_parallel_one_hot` builds the loss's one-hot matrix in the layout the logits now
    have, and the flag is tri-state like the other two — but, unlike the other two, its default does
    not mention `shard_mode` at all: **on for an untied head under either mode**, off on a tied head
    (where the kernel is the embedding table and is already vocab-sharded), and a hard error rather
    than a silent no-op if asked for alongside MTP or vocab tiling, both of which own the logits'
    layout themselves.

    Measured, three reps, medians, explicit mode with and without it: **qwen3 −10.94%**, llama2
    −1.72%, mistral −1.68%, deepseek2 −1.31%, mixtral −1.12%; the three gemmas are tied and
    unaffected. It is the largest sharding win in this document.

    **Two things to be clear about before quoting it.**

    - **It is mode-neutral, and as of 2026-09-07 it ships on under `auto` too.** `auto` wins the same
      amount when the flag is written out there (llama2 −1.80%, mistral −1.61%, qwen3 −10.96%,
      deepseek2 −1.28%, mixtral −1.11% — every one within 0.08 pp of its explicit column), so
      withholding it from `auto` users bought nothing but a misleading mode comparison. §5.8 measures
      the default flip directly (`auto` llama2-L12 49,746 → 48,440 µs, **−2.63%**) and confirms the
      resolved default lands on the flag-on number. The consequence for this document is that §5.7
      Table A no longer describes the shipped defaults — **Table B does**, and Table B is a tie.
    - **It changes initialization, not arithmetic.** The stored kernel's *shape* is unchanged, so
      Orbax reshards on restore and a resumed run is unaffected; but a fresh run started with the
      flag flipped draws a different matrix from the same seed, because MaxText's init depends on
      the parameter's sharding (§4.10, and the same effect is reproducible with no flag involved by
      changing the mesh). Distillation and the Tunix adapter read the logits along the vocab axis,
      so both override the flag off / reshard back rather than inheriting it.

    **Acceptance tests:** the head's weight gradient has no collective at all in the explicit
    `after_codegen` dump; the forward all-gather's operand is `bf16[batch, length, emb]` rather than
    `bf16[emb, vocab]`; and `tests/unit/vocab_parallel_head_test.py` passes, which pins the loss and
    the kernel gradient equal across the two orientations on a 4-device mesh.

04. **Investigate `param_scan_axis: 0` as the default — it is worth ~25% at any depth that is a
    multiple of 8, in both modes (§4.9).** This is not a sharding item and it is the largest number
    in this document. `param_scan_axis: 1` stacks scanned parameters as `[in, L, out]`; when `L` is
    a multiple of 8 (also at L2 and L4) XLA lays the gradient stack out `{2,0,1}` and every
    per-iteration `dynamic-update-slice` writes a `T(1,128)`-tiled slice — one row per tile.
    Measured on llama2 at d16: **L8 −23.6%, L16 −24.9%** from flipping to `param_scan_axis: 0`,
    against −0.18…−0.28% at L9/L18 where the pathology is absent. It persists at `prod` geometry
    (+14.1% / +11.5%). The ns/layer trend across L2…L24 is flat except at exactly those depths.

    What is *not* established: whether `param_scan_axis: 0` is safe as a global default. It changes
    the on-disk parameter-stack layout, so it interacts with checkpoint compatibility and with every
    optimizer-state layout, and it has only been measured on one model family, one geometry and one
    chip count. The tractable next steps are (a) reproduce the ns/layer discontinuity on a second
    model family and a second topology, (b) check whether the degenerate layout is reachable through
    an XLA layout hint instead of a config change, and (c) work out whether a checkpoint written at
    one `param_scan_axis` can be read at the other. **Until then, the actionable advice is narrower:
    do not benchmark anything at a layer count that is a multiple of 8, and if your production depth
    is one, try the flag.**

    The one thing this item settles immediately is a measurement rule for the rest of this document:
    §5.1/§5.2 (L4), §5.4 (L16, plus deepseek at L8) and §4.8's original table (L16) are all inside
    the pathology, and a sub-1% sharding delta measured there is measuring the artifact's scheduling
    noise. §4.8 and §5.6 are the depths where that is not true.

05. **Do not build a lookup table you index once (§5.5) — and do not expect an A/B to find it.**
    By default `YarnRotaryEmbedding.freqs_cis` materializes `f32[163840, 32]` inside every layer of
    every step to read 1024 rows out of it; computing the rows straight from `position`, which
    `rope_direct_position_freqs: true` opts into, is **−1.4% of step time in both modes**. It
    survived a full mode-comparison sweep precisely because both modes paid it equally. The
    detector that found it is cheap and worth keeping: flag any op whose output element count is
    ≥ 8× its largest input's. Run over all eight models' profiles it reproduced this hit at exactly
    the reported magnitude and found **nothing else above ~0.06%** — the
    `timescale` `@property` family, the splash-attention masks (numpy at trace time),
    `generate_attention_mask`'s iota masks (`dot_product` path only, not selected on TPU),
    `PositionalEmbedding._compute_embeddings` (once per step, outside the scan), the MoE one-hots,
    `DeepSeekV4RotaryEmbedding.inv_freq` and all of `src/maxtext/utils/` are clean. The residual
    `broadcast(f32[] 0)` at 0.8–1.2% of step is JAX's `lax.scan` `ys` output buffers, not a MaxText
    bug.

06. **Do not bother eliding redundant `reshard` barriers — tested, worth exactly zero.** The obvious
    companion fix to item 1 is to stop emitting a barrier when the reshard is a no-op (the value's
    aval already carries the requested sharding), on the theory that fewer barriers means more folds.
    It was implemented and measured, and it does not work:

    | config        | barriers off → on | optimized ops | differing ops |
    | ------------- | ----------------: | ------------: | ------------- |
    | llama2 shrink |       1254 → 1201 |   2889 → 2889 | **none**      |
    | prod          |       1258 → 1205 |   2942 → 2942 | **none**      |
    | deepseek      |       3537 → 3402 |   9642 → 9642 | **none**      |

    The predicate is correct — verified on CPU, where it collapses N redundant reshards to the
    irreducible 2 — but it only reaches ~4% of the barriers in a real module, and the optimized
    executable is **op-identical** in all three cases. XLA already discards no-op `Sharding`
    custom-calls; the ones that matter are the ones on real reshards, which by definition cannot be
    elided. Recorded here so the next person does not spend the week: **the barrier count is not the
    lever, the gradient orientation is.**

07. **Add `shard_mode` to the golden suites (§7.3).** Until CI compares modes, every regression here
    can silently return. `tests/integration/hlo_diff_test.py` is the cheapest place to start; assert
    on `after_codegen` reduce-scatter counts, not on static collective byte totals.

08. **Any HLO byte-counter used to compare modes must descend into
    `kind=kCustom, calls=%all-reduce-scatter.*` fusions** and report the post-slice shape. Counting
    the `all-reduce` inside the fusion at its pre-slice shape reports auto's wins as if they were
    losses, which is how the "identical bytes" claim survived a full sweep here.

09. **Re-examine the `check_vma` ban (§7.1).** JAX 0.11.1 accepts `check_vma=True` on an all-Explicit
    mesh; the restriction appears to be MaxText-imposed. Lifting it would give the MoE models on the
    explicit whitelist back a documented optimization.

10. **Validate `fused_qkv` + explicit and context-parallel + explicit** in `types.py` so users get a
    MaxText message instead of a raw JAX trace error.

11. **Fix `gcs_utils.upload_dump()`** to no-op (or write locally) for non-`gs://` paths — today it
    crashes after training and destroys the profile.

12. **Make explicit mode not defeat remat CSE on unrolled blocks (§4.7).** With `remat_policy: full`
    and no scan, auto CSEs the recomputed forward against the original (61 remat-tagged instructions
    of 11,209); explicit cannot (1,013 of 12,452), costing 279.5 µs. This bites any config where a
    block is unrolled — gemma3 below 6 layers today, but also `scan_layers: false` runs generally.

13. **Deduplicate the tied-embedding bf16 cast (§4.6).** `embeddings.py:235-240`'s `.T` makes explicit
    materialize the 128 MB embedding shard in bf16 **twice** (+80–82 µs on every gemma). Hoisting the
    cast above the transpose, or reusing one converted value for both consumers, is a pure win and is
    independent of everything else in this document.

14. **Investigate the tuple-repack all-reduce tax (§6.2)** — the one measured explicit cost that grows
    with depth (+112 → +219 → +379 µs from 4 to 12 layers on gemma3).

15. **Delete or rewire `validate_shard_mode`** (§7.4) — as dead code it actively misinforms.

### Levers that were tried and do not work

Recorded so the next person does not spend the time. Each was implemented or measured, not merely
reasoned about, and each survived an adversarial attempt to rescue it.

| candidate                                                                                                                                                                                                                   | verdict                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Stop pinning the logits output under explicit                                                                                                                                                                               | 0-line HLO diff. The barriers are JAX's, not MaxText's (§4.5).                                                                                                                                                                                                                                                                                                                                                                                                        |
| Elide no-op `reshard` barriers                                                                                                                                                                                              | Op-identical executable on all three configs (item 06).                                                                                                                                                                                                                                                                                                                                                                                                               |
| `lm_head_kernel_transposed` (store the kernel `[vocab, embed]`)                                                                                                                                                             | Works, but slower on 4 of 7 configs, no checkpoint path, and re-initializes the model. Removed (item 01).                                                                                                                                                                                                                                                                                                                                                             |
| Reshard the RMSNorm scale under explicit outside TP                                                                                                                                                                         | Implemented and reverted — negative on every non-TP config.                                                                                                                                                                                                                                                                                                                                                                                                           |
| Sliced/prefetched MoE expert weights via MSA                                                                                                                                                                                | No measurable effect; the expert all-gathers are already overlapped.                                                                                                                                                                                                                                                                                                                                                                                                  |
| Remove the rotated-reduce-scatter `collective-permute` fixup                                                                                                                                                                | Backwards: it is an `auto`-mode op that explicit already deletes (§6.3). There was nothing on the explicit side to remove, and it is not caused by `_permuted_sharding`.                                                                                                                                                                                                                                                                                              |
| `param_scan_axis: 1` + XLA tiling as the dense-flag discriminator                                                                                                                                                           | Correct as stated — every model uses the same value, so it cannot separate models — but the conclusion drawn from it was wrong. It separates *depths*, and that is the whole discriminator: §4.9, worth ~25% of step time in both modes.                                                                                                                                                                                                                              |
| 3-D kernels / MLA low-rank / gemma3's attention pattern / contracting-axis-vs-FSDP, as the dense-flag discriminator                                                                                                         | None separate the sign. gemma3-L18's win is carried by plain 2-D `[embed, mlp]` `MlpBlock` kernels — the same sites that lose on llama2 — and deepseek's by its length-1 dense-layer scan (4,640 µs of `f32[512,1,8192]` copies) plus 500 µs on the MoE shared MLP, not by MLA (MLA's 4-D gradients move ~170 µs).                                                                                                                                                    |
| Rematerializing RoPE sin/cos in the backward pass                                                                                                                                                                           | Mode-neutral: identical to 0.1 µs in both arms.                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `LlamaVisionRotaryEmbedding`'s full-table build                                                                                                                                                                             | Consumes the whole table by design, and `llama4` is not on the explicit whitelist — unreachable.                                                                                                                                                                                                                                                                                                                                                                      |
| Deduplicating the out-projection all-gather                                                                                                                                                                                 | The "extra" all-gather is the same op scheduled differently; no bytes to remove.                                                                                                                                                                                                                                                                                                                                                                                      |
| The gemma2 padded-reduce-scatter `concatenate`                                                                                                                                                                              | Sign flips by rep; within noise.                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| deepseek's two remaining duplicated dense-layer weight all-gathers (`bf16[2048,1,8,192]` 371 µs / 12 ops, `bf16[2048,1,576]` 189 µs / 12 ops, both `%copy-done` duplicating an existing `%convert_element_type` all-gather) | Real, explicit-only, and worth **0.009%**. Not worth chasing.                                                                                                                                                                                                                                                                                                                                                                                                         |
| `jax.lax.all_gather(..., to="reduced")` inside `shard_map` to force a real reduce-scatter on the FSDP weight gradient                                                                                                       | Traces and type-checks, and still lowers to `all-reduce` — at the *padded* `bf16[2112,8192]` shape, so it is **slower**: 644.1 vs 590.5 µs/iter on the isolated `bf16[2048,8192]`/fsdp-4 kernel (§4.10).                                                                                                                                                                                                                                                              |
| `jax.lax.psum_scatter`, or a `custom_vjp` whose backward is one                                                                                                                                                             | Also lowers to `all-reduce` on this build (320.6 µs, vs 391.1 for all-reduce+slice and 138.5 for the all-gather). Forcing it through a `custom_vjp` is both slower (968.8 µs) and **wrong** — 4× the gradient, because JAX pre-reduces the cotangent when `out_specs` declares the output replicated.                                                                                                                                                                 |
| `reduced={'fsdp'}` to hoist a replicated parameter's per-layer gradient all-reduce out of the layer scan                                                                                                                    | Rejected at trace time outside `shard_map`: *"Inputs cannot be sharded/varying on the same axes that another input is reduced on."* The tag cannot coexist with fsdp-sharded activations, so the hoist would mean wrapping the whole layer body in `shard_map` (§4.10).                                                                                                                                                                                               |
| `unreduced={'data'}` gradient-accumulation hoisting, with `data > 1` so the gate at `gradient_accumulation.py:77` actually fires — the one explicit-only path in MaxText that this document had never exercised             | **Traces, fires, and buys nothing.** llama2-L12, dp2×fsdp2: GA 4 `auto` 251,972 vs `explicit` 251,952 µs (−0.008%); GA 8 493,805 vs 494,242 (+0.089%). The HLO says why: both modes emit 20 all-reduces in identically-named computations, and the loop-carried ones are already `%wide.region_0.28_spmd...**.sunk**` in *both* arms. XLA sinks the per-microbatch all-reduce out of the scan on its own, so the tag is hoisting something GSPMD had already hoisted. |
| ZeRO-1 (`shard_optimizer_over_data`) as an explicit-only win, on the strength of §6.4's "under `auto` GSPMD only papers over it with an extra collective"                                                                   | Unreachable: `types.py` makes ZeRO-1 and FSDP mutually exclusive in *both* modes, so the mismatched-layout add that would cost `auto` a collective never gets built. The quoted sentence describes why the guard exists, not a measured delta.                                                                                                                                                                                                                        |
| Tensor parallelism as explicit's standing win (§5.2)                                                                                                                                                                        | Does not survive a fair comparison at healthy depth. llama2-L12, tp 4, flag on in both arms: `auto` 37,221 vs `explicit` 37,297 µs, **+0.204%** for explicit — a small loss, not the −0.21% of §5.2 (which was measured at L4, with the flag off in both arms).                                                                                                                                                                                                       |
| Widening the `auto_axes` region from one dot to the whole `MlpBlock`                                                                                                                                                        | Implemented and reverted. `_dot_general_in_auto_axes` opens a region per dot, so every intermediate stays pinned at a boundary; tracing `wi` → activation → `wo` in one region leaves only the block's input and output pinned. qwen3-8b at seq 1024 goes +0.366% → +0.359%, inside rep spread. The residual is not the number of region boundaries (§5.9).                                                                                                           |

A related null result worth stating positively: a systematic hunt for *any* remaining explicit-only
cost on llama2 / mistral / qwen3 at d16 found **nothing above ~0.10% of step**. The largest positive
is llama2's scan gradient-stack `dynamic-update-slice` at +68 µs/step (+0.098%), and it has an
identical signature and op count (960 / 960) in both arms with a sign that flips by model — i.e. it
is scheduling around a shared op, not an explicit-mode defect.

> *Postscript (2026-09-03).* That last sentence is right about the sharding question and badly
> understated about everything else. The shared op it dismisses is §4.9's degenerate
> `dynamic-update-slice`, and at d16/L16 it is not +68 µs of *delta* but **8.2 ms of step**, ~22% of
> the whole thing, paid identically by both modes. A/B diffing two modes cannot see a cost both
> modes pay — the same blind spot that hid the YaRN table (§5.5). Both were found only by looking at
> one mode's absolute profile, which is now the second entry in a very short list of things a
> mode-comparison sweep structurally cannot find.

______________________________________________________________________

## 9. Reproducibility

The measurement harness was a set of throwaway scripts and is not checked in; it is short enough to
restate. Every run was:

```bash
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  model_name=<model> shard_mode=<auto|explicit> \
  steps=12 per_device_batch_size=1 max_target_length=1024 \
  dataset_type=synthetic enable_checkpointing=False \
  skip_first_n_steps_for_profiler=3 profiler_steps=3 profiler=xplane profile_cleanly=True \
  jax_cache_dir= \
  override_model_config=True base_emb_dim=512 base_mlp_dim=1024 base_num_decoder_layers=4 \
  base_num_query_heads=8 base_num_kv_heads=8 head_dim=128
```

with `XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_module_re=.*train_step.*"` for the HLO. Two notes
that cost time to discover:

- Drive the dump through `XLA_FLAGS`, **not** MaxText's `dump_hlo` config — that hook unconditionally
  uploads to GCS and raises on a local `base_output_directory`, aborting the run before the xplane
  profile is flushed (§8 item 7).

- Clear `jax_cache_dir`. A persistent-cache hit skips compilation and therefore suppresses the HLO
  dump, while producing an identical executable and step time.

- The geometry above is the *shrink* used by §5.1–§5.2 and by §4's dumps. Everything from §4.8
  onward — including §5.6 — uses `base_emb_dim=2048 base_mlp_dim=8192 base_num_query_heads=8 base_num_kv_heads=8 head_dim=128` (referred to as **d16**) with `base_num_decoder_layers` varied
  per row, plus `base_moe_mlp_dim=8192` on mixtral. §5.6 writes out nothing else but `shard_mode`.

- **§5.9 is the one section on different hardware:** TPU7x (Ironwood), **8 chips**, 94.7 GiB
  HBM/device, JAX 0.11.1 — everything else in this document is a 4-chip v5p-8. It uses d16 at
  `base_num_decoder_layers=12` and `ici_fsdp_parallelism=8`, adds `base_moe_mlp_dim=8192` to
  *deepseek2 as well as* mixtral, and sweeps `max_target_length` ∈ {1024, 4096} × `shard_mode` ×
  3 reps with nothing else written out, on **stock libtpu** except where Table C says otherwise.
  Timings there are the median of the profiled
  `jit_train_step` **module** spans (the `XLA Modules` line) rather than the `train_step` op span;
  the two agree to well under the 0.05% rep spread, but do not mix them within a table. Per-op
  ledgers in §5.9 are summed over all eight cores, so their microsecond totals are 8× a
  single-core figure and are only meaningful as A/B differences.

- §4.11 additionally sets the libtpu **async-all-gather set**, and says so per table where it does.
  These go in `LIBTPU_INIT_ARGS`, *not* `XLA_FLAGS` — libtpu silently ignores them in the latter, so
  a run that looks like it took them may not have:

  ```bash
  LIBTPU_INIT_ARGS="--xla_enable_async_all_gather=true \
    --xla_max_concurrent_async_all_gathers=16 \
    --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true \
    --xla_tpu_enable_async_pincer_emitter=true"
  ```

  They are mode-neutral (both modes get ~6% at d16) and were picked out of the 1,108 flags listed in
  the dump's `*.tpu_comp_env.txt`. `--xla_tpu_enable_async_collective_merger=false` crashes the
  compiler in `AllGatherEmitter::Emit()`; `--xla_all_gather_latency_bound_threshold_in_bytes` and
  `--xla_tpu_async_collective_fusion_with_start_done_only` are both large regressions.

  The generalization study at the end of §4.11 instead uses the **SparseCore set** — the flag list
  production v5p/Ironwood runs carry, which offloads all-gather, all-reduce and reduce-scatter to
  SparseCore and enables the latency-hiding layer scheduler. All 31 are recognized by this libtpu,
  and together they are worth −25.5% on `qwen3-8b` d16 (48,165 → 35,884 µs) in *both* shard modes —
  larger than anything else in this document and orthogonal to `shard_mode`:

  ```bash
  LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 \
    --xla_tpu_scoped_vmem_limit_kib=65536 \
    --xla_tpu_bf16_emission_mode=NATIVE_EMISSION \
    --xla_tpu_enable_sparse_core_reduce_scatter_v2=true \
    --xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
    --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true \
    --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true \
    --xla_tpu_enable_sparse_core_collective_offload_all_reduce=true \
    --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true \
    --xla_tpu_enable_sparse_core_collective_offload_nd_reduce_scatter=true \
    --xla_tpu_enable_all_gather_offload_tracing=true \
    --xla_tpu_use_tc_device_shape_on_sc=true \
    --xla_sc_disable_megacore_partitioning=true \
    --xla_tpu_enable_async_collective_fusion_fuse_all_gather=false \
    --xla_enable_async_all_gather=true \
    --xla_tpu_prefer_async_allgather_to_allreduce=true \
    --xla_tpu_use_single_sparse_core_for_all_gather_offload=true \
    --xla_tpu_enable_concurrent_sparse_core_offloading=true \
    --xla_tpu_aggressive_opt_barrier_removal=true \
    --xla_tpu_enable_offloading_gather_to_sparsecore=true \
    --xla_tpu_sparse_core_all_gather_latency_multiplier=1 \
    --xla_tpu_sparse_core_reduce_scatter_latency_multiplier=3 \
    --xla_tpu_enable_sparse_core_collective_aggregator=true \
    --xla_tpu_enable_latency_hiding_layer_scheduler=true \
    --xla_tpu_scheduler_percent_shared_memory_limit=150 \
    --xla_tpu_enable_layer_scheduler_for_dependent_collectives=true \
    --xla_tpu_pcie_bandwidth_multiplier=0.03 \
    --xla_tpu_enable_sparse_core_offload_queuing_in_lhs=true \
    --xla_tpu_enable_multi_compute_overlap_in_layer_scheduler=false \
    --xla_tpu_enable_3d_reduce_scatter_decomposer=false \
    --xla_tpu_aggregate_data_dependent_sc_ops=true"
  ```

  Note that this set disables `fuse_all_gather`, which the async-all-gather set above enables. That
  is not a conflict: once the all-gather is offloaded to SparseCore the fusion flag is inert
  (34,204 vs 34,213 µs with it flipped back on), so the two sets do not need reconciling.

Timings are `train_step` durations read off `/device:TPU:0` in the `.xplane.pb`, median of the 3
profiled steps; HLO facts are from `*after_optimizations.txt` and `*after_codegen*`. The TPU is a
serial resource, so runs were serialized with `flock`. 12 steps, profile steps 4-6, synthetic data,
checkpointing off, throughout.

### Limitations, stated plainly

- **The barrier→simplifier causal link is inferred, not proven.** No XLA rebuild with the
  `Sharding` custom-call suppressed was performed. See §4.1 for the alternative layout-assignment
  reading; both imply the same MaxText-side fix, but the XLA-side attribution should be confirmed
  before filing an XLA bug.
- **4 chips, single host** (8 chips, single host for §5.9). No cross-host ICI/DCN behaviour is
  exercised. The collective costs here are intra-slice. Conclusions about *relayout* cost should hold; conclusions about *collective
  latency* may not scale to multi-slice. In particular the reduce-scatter loss (§4.2) is
  combiner-threshold-dependent and its 2× wire-byte penalty is a 4-way-ring figure.
- **Shrunk models, and one of them shrank into a different program.** Real parameter counts do not
  fit a v5p-8. §5.1's magnitudes are proxies, not production numbers; §5.3 exists to bound the
  extrapolation and its answer is "partly, and non-monotonically". gemma3 (§4.7) is the cautionary
  case: its shrink disabled the scan, and its headline number reverses sign at real depth. The other
  nine models compiled to the same `while` structure in both modes, which is the check that caught it.
- **The unembedding mechanism is the well-evidenced one.** The in-scan variable-sign residual
  (§5.3 item 3), mixtral's 28% unattributed remainder, gemma3's logits-matmul divergence (§4.6,
  ±100 µs with no mechanistic explanation), and the context-parallelism MLP spec divergence (§7.2)
  are identified but not fully attributed.
- **The gemma3 layer ladder is 1 run per point**, not 3 — enough to establish the sign reversal
  (+484 µs → −106 µs dwarfs the noise floor) but not to quantify L6/L12 precisely.
- **3 profiled steps per run** for most configs (4 runs per mode only for the d16 point). Adequate
  given the 0.07% noise floor, but not a large sample — and the module-span lead gap (§3 caveat 3)
  puts a floor of a few tenths of a percent on any single-pair comparison.

Added with the 2026-09-03 revision:

- **§5.4 is one geometry.** emb 2048 / mlp 8192 / 16 layers / seq 1024 / pdbs 1 / fsdp 4 on four
  chips. It is above the AR→RS gate, which is what makes it the right table to quote, but it is not
  a production model and it is not a production mesh. Nothing here was re-measured at emb 4096,
  seq ≥ 4096, pure DP, pure TP or multi-host with the new default on — the §5.2 and §5.3 rows are
  all pre-flag and should be read as upper bounds.

- **3 reps per arm, medians compared.** Several §5.4 deltas (mixtral +0.009%, deepseek's +0.012%
  over 8 reps) are inside the noise floor and are reported as ties, not wins. Only the ≥ 0.2% rows
  should be read as directional.

- **The dense flag's discriminator is fitted to eight points**, with two on one side of the
  threshold and six on the other, and it is a layout proxy rather than a proven mechanism (§4.8).
  It is documented as a per-model recommendation for exactly the two models it was measured on.

  > *Withdrawn (2026-09-03).* There is no discriminator; all eight points were measured inside
  > §4.9's layout pathology. See §4.8's resolution table.

- **The YaRN finding was measured on deepseek only.** It is the only model in the sweep whose
  `max_position_embeddings` (163,840) dwarfs `max_target_length` by enough for the table build to
  dominate. The table-free path is opt-in (`rope_direct_position_freqs: true`, which requires
  `max_target_length <= max_position_embeddings`), so other YaRN models get whatever their ratio is
  worth once they set it, which was not measured.

- **`deepseek3-671b-batchsplit` newly resolves the LM-head flag to `true`** and was verified by
  inspection only — the flag's permutation is the identity for a 2-D `[embed_vocab, vocab]` kernel,
  and the `reduced=`/`unreduced=` tags live on decoder-layer weight gradients inside
  `deepseek_batchsplit.py`'s `shard_map`s, never on the LM head. That config does not fit on the
  hardware used here, so it has not been run.

  > *Amended (2026-09-03).* It now resolves **both** flags to `true`. The dense flag reaches the
  > decoder-layer projections, which is where `deepseek_batchsplit.py`'s `reduced=`/`unreduced=`
  > tags live. Those tags are applied to gradients inside a `shard_map`, and the `auto_axes` region
  > wraps only the forward `dot_general` in `DenseGeneral` — a different program point — so the two
  > should not interact. That reasoning has not been run on hardware either.

Added with the second 2026-09-03 revision:

- **§4.9's pathology is characterized on one model family.** llama2 at d16 and at `prod`, plus the
  consequence visible in gemma3's and deepseek's short scans. The rule "stack length a multiple of 8
  (also 2 and 4)" is read off 15 depths on one model; it has not been checked on a second topology,
  a second chip generation, or a non-Adam optimizer, and no XLA-side explanation for *why* layout
  assignment picks `{2,0,1}` at those lengths has been established.
- **The dense flag's new default rests on 15 (model, depth) pairs at one geometry.** Seven models,
  depths 12–20, d16, 2 reps each. Its worst measured cost is +0.134% (mixtral L12). It has not been
  measured at `prod`, at emb 4096, under TP or DP, or on any depth above 20.
- **The `auto_axes` and `custom_vjp` implementations were compared at L16** — inside the pathology.
  Their agreement (≤0.15 pp on five models, both flag settings) is therefore an agreement between
  two noisy measurements; the claim it supports is "the swap is not a regression", not "the swap is
  worth +0.05%". The bit-exactness claim is separate and is asserted by unit test, not by benchmark.
- **mixtral's −1.4% no-flag win is unexplained.** It reproduces at L12, L14 and L16, survives an 8×
  vocab shrink, and has the opposite sign on the other MoE model in the sweep. It is disclosed as a
  cost of the shipped default rather than attributed.
- **§5.6's two MoE rows are at different depths from the other six.** mixtral is at 14 layers and
  deepseek at 12 because at 18 both exceed HBM at this geometry (deepseek asks 43.56 G of HLO
  temporaries against 31.24 G available). Both are healthy stack lengths under §4.9, so the
  comparison is sound, but the eight rows are not all the same program size and the table should not
  be read as a cross-model ranking — only each row against its own `auto`.
- **Nothing in §5.6 is multi-host.** Every number in this document is a single 4-chip v5e host. The
  collective topology that explicit's `reduced=`/`unreduced=` tags exist to exploit (§6.1) only
  appears at scale, and so does the failure mode that would most plausibly break parity.
