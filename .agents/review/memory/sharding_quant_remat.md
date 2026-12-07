# Review Memory: Sharding, Quantization, Remat, & NNX

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `sharding`, `quantizations`, `nnx_decoders`, `src/maxtext/m3/`, and `model_creation_utils.py`.

-   **Sharding, Quantization (Qwix / AQT / MX), Remat, & NNX (utils/sharding.py, layers/quantizations.py, nnx_decoders.py) (PR #6249 (@bvandermoon))**: Keep m3/models/ strictly free of m3/infra/ imports (DESIGN.md / README rule 4; plain-JAX primitives belong in m3/core while entrypoints inject infra policies). In configs/types.py, never let explicit tensors_on_device / tensors_to_offload lists silently override per-tensor remat_policy='custom' flags without raising on conflicts, and never add train_compile topology fallbacks that silently drop chip_config_name or wrap.

-   **Strip FSDP Co-Sharded Axes Only on FSDP-Sharded Dimensions (PR #5848)**:
    When peeling FSDP axes from a `PartitionSpec` or sharding tree (e.g., for
    weight prefetching or all-gather), use
    `sharding.remove_fsdp_from_partition_spec` or
    `sharding.remove_fsdp_from_sharding` instead of
    `remove_mesh_axes_from_sharding(..., FSDP_CO_AXES)`. Unconditional removal
    strips the standalone `'expert'` axis from routed MoE weights, whereas
    `fsdp_axes_for_dim` only removes `'context'`, `'context_usp_ulysses'`, and
    `'expert'` on dimensions that already contain an FSDP axis (`'fsdp'` or
    `'fsdp_transpose'`).
-   **Gate `maybe_shard_with_logical` and `out_sharding` on `ShardMode.EXPLICIT`
    (PR #5716)**: NNX decoder layers and norms (e.g., `models/gemma4.py`,
    `models/gemma4_small.py`, `models/gpt3.py`) must set `out_sharding=None` and
    use `with_logical_constraint` when `config.shard_mode == ShardMode.AUTO`,
    reserving `maybe_shard_with_logical` and populated `NamedSharding`
    `out_sharding` for `ShardMode.EXPLICIT`.
-   **Dispatch Activation Constraints Between `reshard` and
    `with_sharding_constraint` (PR #5341)**: Never call
    `jax.lax.with_sharding_constraint` unconditionally in sharding helpers when
    explicit sharding meshes may be active. Inspect the ambient mesh's
    `axis_types` (as in `m3.core.sharding.Sharding.constrain` or
    `utils.sharding.maybe_shard_with_name`) and call `jax.sharding.reshard` on
    explicit meshes.
-   **Use `sharding.reshard_train_state` for ZeRO-1 Under Pathways & Multi-Host
    NNX**: Do not call raw `jax.device_put` on a distributed train state when
    `shard_optimizer_over_data=True` across Pathways single-controller or
    multi-host `scan_layers=True` runs. Always use
    `sharding.reshard_train_state`, which runs an on-device jitted identity
    under `enable_single_controller` (preventing controller host OOM) and
    unwraps/rewraps typed PRNG keys via `_device_put_with_raw_keys`.
-   **Sharding & Dequantization `num_shards == block_rows` Aliasing
    (PR #5802)**: In `shard_map` dequant/lookup helpers, never compare
    `scale.shape[0] != local_rows`; when `num_shards == block_rows` (e.g. 32
    chips with `32x32` block scales), `local_rows == scale.shape[0]` and the
    block-scale gather is silently skipped.
-   **Reject Unsupported Quantization Knobs & Verify Per-Projection Matmul
    Counts (PR #6005)**: In Qwix quantization wrappers
    (`m3.infra.quantization.maybe_quantize`), raise `ValueError` on unsupported
    config knobs (`weight_block_size`, `unquantized_modules`, or
    `use_qwix_quantization=False`) rather than silently ignoring them, verify
    quantized matmuls per projection path rather than total count, and skip
    entire gate subtrees when `quantize_router_proj=False`.
-   **Assert Dot Operand Dtypes & Backward Matmul Counts in Quantization Tests
    (PR #6005)**: Do not rely on HLO substring checks like `'{hlo_type}['` or
    dtype presence in a `jax.grad` trace to verify quantized training. Inspect
    compiled `dot_general`/`convolution` operand dtypes per projection and
    assert the expected number of backward matmuls carry the gradient dtype.
-   **Check MX Contracting Dimensions at Trace Time & Guard
    `get_scaled_dot_general_config` (PR #5720)**: In `JaxBlockScaledDotGeneral`
    (`layers/quantizations.py`), enforce `>= 32` and `% 32`
    contracting-dimension alignment for all three GEMMs (forward, `dx`, `dW`)
    inside `__call__` on real traced shapes rather than a static config-level
    layer list. Catch both `AttributeError` and `ValueError` from
    `jax.nn.get_scaled_dot_general_config`.
-   **Keep Qwix Weight-Gradient Tiling Disabled by Default Under FSDP
    (PR #5448)**: Do not tie Qwix's `bwd_weight_grad_tile_size` to
    `quantization_local_shard_count` (`jax.local_device_count()`). Tiling
    weight-gradient matmuls along the contraction axis
    (`qwix_bwd_weight_grad_tile_count > 1`) forces XLA to all-reduce full weight
    gradients under FSDP instead of reduce-scattering them.
-   **Exclude `_overwrite_with_gradient` State from `non_param_rest` When
    Merging NNX Updates (PR #5021)**: In NNX training steps using Flax
    `_overwrite_with_gradient` variables (FP8 scales and amax history in
    `layers/quantizations.py`), filter out `custom_param_filter` (`owg_type`)
    when extracting `non_param_rest` inside `diff_wrapper`
    (`trainers/pre_train/train.py`). Otherwise `nnx.State.merge` overwrites
    `custom_grads` with stale pre-forward values.
-   **Check `remat_policy != 'none'` Instead of `bool(remat_policy)`**: In
    `layers/nnx_decoders.py` and scannable model blocks (`models/deepseek4.py`,
    `models/gemma4.py`), check
    `remat_policy is not None and remat_policy != 'none'` (via
    `_remat_enabled()`) across both scanned blocks and unscanned
    prefix/remainder layers. Evaluating `bool(cfg.remat_policy)` treats the
    string `'none'` as truthy.
-   **Unscanned Remat (`scan_layers=False`) vs. Scanned Remat
    (`scan_layers=True`)**: Do not wrap unscanned decoder layers
    (`scan_layers=False`) in scan-specific remat helpers that emit artificial
    `trip-count-one` `while` loops or convert `offload_names` into on-device
    `save_only_these_names`. Use `self._apply_layer_with_remat`
    (`layers/nnx_decoders.py`) on the unscanned path.
-   **Match NNX Decoder via Capability Attributes Instead of Legacy Linen Class
    Names (PR #5362)**: When applying runtime module overrides across
    `nnx.iter_graph` (such as `remat_policy_override='full'` in
    `build_dropless_graphdef`), match capability attributes like
    `hasattr(module, 'get_remat_policy')` rather than stale Flax Linen class
    names like `'Decoder'`.
-   **Thread Cross-Layer NNX Activations Functionally Instead of Caching Tracers
    on `self` (PR #5998)**: Never cache dynamic activation tensors on `self`
    (e.g., an indexer mask stored as a private attribute) inside an NNX
    module's `__call__` for
    consumption by subsequent layers. Inside `nnx.merge`, `jax.checkpoint`, and
    `jax.jit`, dynamic tracers are excluded from `nnx.state` so unscanned layers
    silently fall back to `None`.
-   **Guard Against Lost `nnx.sow` Intermediates Across `nnx.split`/`nnx.merge`**:
    When training drivers (`training_engine/maxtext_engine.py` or
    Tunix GRPO loss wrappers) call `nnx.merge(*nnx.split(model))` inside jitted
    functions, any `nnx.sow` intermediates (`moe_has_overflow`) land on the
    ephemeral merged module rather than the outer model. Fail loudly if expected
    sown flags are missing.
-   **Apply `add_named_scopes` After Scan/Quantization & Validate `m3` Loop
    Constraints (PR #6089, PR #5807)**: In `utils/model_creation_utils.py`
    (`create_model`) and `m3/train/loop.py` (`setup_model`), apply
    `add_named_scopes(model)` after `maybe_apply_scan` and quantization
    (applying it before scan creates distinct per-layer classes and breaks
    scan's uniform graphdef invariant). Keep `flax.linen`, `nnx.remat`, and AQT
    injection out of `m3/models/` files (PR #4910); custom Pallas kernels may
    live there only as a sibling file under `m3/models/<family>/` behind the
    kernel/MoE dispatch descriptors (`m3.md` item 1), never hardcoded into
    model blocks.
