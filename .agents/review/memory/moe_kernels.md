# Review Memory: MoE, Grouped Matmul, & SparseCore Ragged Kernels

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to MoE layers (`src/maxtext/layers/moe*`), MoE kernels (`src/maxtext/kernels/megablox/`,
`src/maxtext/kernels/ragged/`, and the gather/reduce, combine, and sort kernels in `src/maxtext/kernels/`), and
`src/maxtext/m3/core/moe.py`.

-   **MoE, Grouped Matmul, & SparseCore Ragged Kernels (layers/moe.py, kernels/) (PR #6281 (@bvandermoon))**: When adding a new m3 MoE config knob in m3/core/moe.py:validate_moe_config, also include it in the 'if not check_executor_backend:' unwired-flag check so models not wired to the shared m3 MoE executor fail fast instead of silently ignoring it, and co-locate MoE fields and validators inside MoEGeneral in configs/types.py.

-   **Unscanned MoE Load-Balancing Bias Updates (PR #6168)**: When enabling
    loss-free load balancing (routed_bias_update_rate > 0) for a decoder that
    supports scan_layers=False (e.g., GLM-5.2 with pruned shared indexers),
    verify train.py routes not config.scan_layers to
    _apply_moe_bias_updates_by_path; _find_gate_bias(decoder) stops after
    moe_layers_0 and drops updates for moe_layers_1..N.

-   **Avoid All-Axes Collectives Inside MoE `shard_map` Bodies**:
    Inside `RoutedMoE` `jax.shard_map` blocks in `layers/moe.py`, never run
    `psum`/`pmean` over all `mesh.axis_names` because `shard_map` rejects axes
    mapped away by enclosing `vmap`s such as `stage` (pipeline parallelism) or
    `diloco`. Derive collective axes from `input_mesh_axes` (as the overflow
    reduction does) or restrict reductions to token/expert axes.
-   **Require Static Calibration When Fusing MoE Combine Backward Quantization
    (PR #5531)**: When `moe_combine_bwd_direct_qarray=True`, validate
    `quantizations.is_static_calibration(...)` across all quantized operands
    (weight, activation, and backward). Because `wo` backward applies
    `lhs`/`rhs` scales before the EP all-gather, dynamic per-shard scales cause
    each shard's GMM to consume rows scaled by another shard's scale.
-   **Preserve Routing-Weight Gradients in `ring_ragged_unsort` Custom VJP
    (PR #5042)**: In `src/maxtext/kernels/ragged/ragged_sort.py`,
    `_ring_ragged_unsort_bwd` must compute and return `grad_topk_weights` for
    the `topk_weights_flat` primal across both full-buffer (`buffer_size >= n`)
    and packed-buffer (`buffer_size < n`) branches; returning `None` silently
    drops router gradients.
-   **Clamp Out-of-Range Buffer Indices Before SparseCore Ragged Gather/Reduce**:
    In `kernels/ragged/ragged_sort.py`, route every index that can be negative
    or out of shard for masked rows (packed-buffer branches, e.g.
    `_ring_ragged_sort_bwd` and the ring unsort combine) through
    `_clamp_masked_indices(...)`, which applies
    `jnp.where(valid_rows_mask, indices, 0)`, before calling
    `ragged_gather_reduce`, so SparseCore does not OOB-halt on masked rows.
-   **Size TransformerEngine MoE EP Capacity by Microbatch & Verify No Expert
    All-Gather in HLO (PR #5335)**: In `utils/max_utils.py`, compute TE EP
    `max_tokens_per_rank` from the per-invocation microbatch
    (`max(loaded_batch_size // ga_steps, config.micro_batch_size_to_train_on)`)
    rather than the full accumulated batch; in `m3` MoE suites
    (`tests/unit/m3/conformance/checks.py`), assert lowered HLO emits no
    full-shape expert weight all-gather and no post-init parameter sharding
    constraints inside `__call__`.
-   **MoE Auxiliary Outputs (`moe_lb_loss`, `moe_bias_updates`)**: When a custom
    decoder layer calls its MoE block, ensure it unpacks the
    `(output, load_balance_loss, moe_bias_updates)` tuple returned by the MoE
    layers in `layers/moe.py` and sows `moe_lb_loss` and `moe_bias_updates` (as
    `models/deepseek.py` does) so
    load-balancing loss and auxiliary-loss-free bias updates in `train.py` are
    not silently dropped.
