# Review Memory: CI, Tests, Benchmarks, & Repo Hygiene

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `tests/`, `.github/workflows/`, and `benchmarks/`.

-   **Unit Test Global JAX Precision Mutation (PR #5802)**: In reference parity
    unit tests (*_vs_reference_test.py), never mutate global
    jax_default_matmul_precision to 'highest' in setUpModule() without restoring
    it in tearDownModule(), and test layers under MaxText's default
    matmul_precision='default' so missing Precision.HIGHEST args on float32
    einsums are caught.

-   **Keep Unit Tests `torch`-Free & Within `cpu-unit`'s 4-Device Budget
    (PR #5992)**: `.github/workflows/run_tests_coordinator.yml` installs
    `torch` for CPU flavors only on scheduled runs (`install_torch_cpu`), not on
    PR `cpu-unit` shards, and `.github/workflows/ci_pipeline.yml` sets
    `--xla_force_host_platform_device_count=4`. Any `tests/unit/*_test.py` file
    that imports `torch` or PyTorch reference modules at top level will fail
    pytest collection unless guarded by
    `try: import torch ... except ImportError: HAS_TORCH = False` and
    `@unittest.skipUnless(HAS_TORCH, "requires torch")`, and tests requiring
    `<= 4` devices should use `if len(jax.devices()) < 4: self.skipTest(...)`
    inside `with jax.set_mesh(mesh),
    nn_partitioning.axis_rules(cfg.logical_axis_rules):`.
-   **Never Silently Truncate Multimodal Prompts or Test Sliding-Window Models
    Below Window Size (PR #5794)**: In
    `tests/utils/forward_pass_logit_checker.py`, raise `ValueError` rather than
    truncating prompts longer than `max_target_length`—truncation splits
    multimodal `vision_start`/`vision_end` spans needed by `get_rope_index`—and
    verify sliding-window models on prompts longer than `sliding_window_size`.
-   **Restore Global JAX/Env/Module State in Tests & Isolate GCS Outputs
    (PR #5893, PR #5411)**: `tests/conftest.py` already saves and restores
    `jax_default_prng_impl`, `jax_use_shardy_partitioner`,
    `jax_optimization_level`, `jax_memory_fitting_level`, the compilation-cache
    flags, `jax_remove_size_one_mesh_axis_from_type`, and `LIBTPU_INIT_ARGS`
    around each test and class. Any test mutating other global `jax.config`
    flags, env vars, or module attributes must restore them itself
    (fixtures/`tearDown`/`addCleanup`); multi-host CI tests must create
    local metric directories upfront on every host (PR #5491), use unique
    per-process GCS output dirs, and scale batch sizes with
    `len(jax.devices())`.
-   **Cold HuggingFace Cache Fallbacks in Unit Tests**: If a test falls back
    from a HuggingFace repo ID (`local_files_only=True`) to an in-repo tokenizer
    (`src/maxtext/assets/tokenizers/qwen3-tokenizer`), ensure any
    tokenizer-dependent model config fields (`engram_compressed_vocab_size`) are
    updated to match the fallback tokenizer.
-   **Narrow Optional-Dependency `ImportError` Catches & Protect CI Gate
    Workflows (PR #5916, PR #5872, PR #5660)**: Catch `ModuleNotFoundError` with
    `e.name` checks instead of broad `except ImportError` when probing optional
    packages like `pathwaysutils`; in `.github/workflows/`, keep `if: always()`
    on final required gate jobs, and use paginated GitHub REST APIs instead of
    `gh pr view --json files` (100-file cap).
-   **Validate CTK Mount Specs, Registry vs. Local Docker Images, & `v5p`
    Topologies (PR #5483)**: In `benchmarks/maxtext_ctk_runner.py`, fail with
    `ValueError` when `--mount`/`--xpk_storage` lacks `';'`, pass `--image` only
    for registry paths containing `'/'` (vs. `--base-image` + `--build-context`
    for local tags), and check `status.terminalState` before
    `condition=Completed`.
-   **Check Both `pyink` AND `pylint 3.3.8` & Run the HLO Diff Test**: In
    `Pre-commit Linters`, Step 1 (`pyink`) exits early on formatting errors,
    hiding Step 2 (`pylint 3.3.8`) errors (`C0116`, `R1735`, `W0611`). Always
    run both locally and run `pytest tests/integration/hlo_diff_test.py`
    (`TestHloDiff`) when shared layers (`moe.py`, `linears.py`,
    `attentions.py`) are touched.
-   **Tracking Links in Stacked PRs**: In stacked multi-PR bringups,
    intermediate PRs should reference the tracking issue (e.g., `Related: #...`) instead of `Fixes #...` for the
    umbrella tracking issue so merging PR 1/N does not auto-close the tracking
    ticket.
