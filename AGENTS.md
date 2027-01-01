# MaxText AI Agent Guidelines

Shared engineering, JAX/sharding, and testing invariants for authoring and
reviewing MaxText changes.

## 1. Architecture, Configs, and Error Handling

* **Single Canonical Path:** Reuse established MaxText layers, sharding helpers
  (`maybe_shard_with_logical`, `sharding.constrain`), remat tags
  (`checkpoint_name`), and logging (`max_logging`) instead of adding duplicate
  utilities or hardcoded tunables. Fix issues at the owning layer (config
  validation, input pipeline, sharding rules, or shared layer) rather than
  patching callers, and update callers directly when refactoring instead of
  leaving single-use wrappers or pass-through shims. *(Exception: under
  `src/maxtext/m3/models/`, each model family intentionally defines
  self-contained attention, MLP, and decoder blocks rather than sharing
  cross-model layers; see `src/maxtext/m3/README.md`.)*
* **Typed Pydantic Configs (Fail-Fast):** Declare config keys in
  `src/maxtext/configs/` or `src/maxtext/m3/configs/` and read `config.<field>`
  directly — never use `getattr(config, "flag", default)` or `dict.get(...)`
  fallback defaults (unless indexing dynamic attribute names), redundant
  `isinstance`/`None` checks on guaranteed types, blanket `try/except Exception`
  blocks, or silent fallbacks. Release files, GCS handles, profiler sessions,
  and background threads via context managers or `try/finally`.
* **Clean Dependencies & Cross-File Contracts:** Use concrete types rather than
  `Any`, untyped `dict` bags, or lazy-import hacks that disguise upward or
  circular dependencies. When changing signatures, config keys, or parameter
  shapes/ranks/names, update all consumers: checkpoint conversion, LoRA and
  quantization rules, and optimizer metadata such as Muon dimension numbers
  (`muon_utils.get_muon_weight_dimension_numbers` and
  `maxtext_muon_utils.get_maxtext_muon_weight_dimension_numbers`). Declare new
  third-party imports in requirements files (`requirements_sync_test.py`).
* **Tokamax Public Op APIs:** Prefer public `tokamax` / `tokamax.ops` /
  `tokamax.ops.tpu` APIs (e.g., `tokamax.ops.splash_attention`,
  `tokamax.ops.tpu.SplashAttention`, `tokamax.ops.gated_delta_net`,
  `tokamax.ops.kimi_delta_attention`, `tokamax.ragged_dot`,
  `tokamax.dot_product_attention`) when supported by MaxText's pinned
  Tokamax version. Do not add new `tokamax._src.*` imports or new callers of
  vendored `maxtext.kernels.tokamax_splash_attention` unless a required
  capability is missing from the public API; if an exception is needed,
  document the missing capability in a brief comment and keep the import lazy
  with version guards when older or decoupled environments can import the
  module.
* **Focused Scope & High-Signal Comments:** Keep changes small and
  single-concern (~400-500 net logic lines max; split preparatory refactors from
  features) without unused speculative parameters. Comment non-obvious *why*
  (`stop_gradient`/custom VJPs, `with_sharding_constraint`, donated buffers,
  `remat` policies, compiler workarounds), not line-by-line code narration.

## 2. JAX, Distributed Execution, and Performance

* **JIT Purity & Multi-Host Safety:** Avoid Python branching on traced arrays,
  side effects inside `jit`, unintended recompilation from missing/wrong static
  arguments, host-device syncs in training or decode loops, materialized or
  replicated large intermediates instead of sharded ones, extra collectives,
  Python loops where `jax.lax.scan` applies, multi-host races (e.g., every host
  writing the same file), or unsynchronized state shared with async
  checkpointing or data-loading threads.

## 3. Testing Standards

* **Spec-Level, Collectible Tests:** Name test files `*_test.py` or `*_tests.py`
  (`pytest.ini` ignores `test_*.py`) with `test*` methods. Assert observable
  end-to-end outcomes and regression cases that fail if the requirement is unmet
  — never add production shims for `SimpleNamespace`/`MagicMock`, assert only
  `assert_called` / `is not None` / shapes / "runs without crashing", or test
  only disabled/single-device/prefill-only paths when sharding or decode is in
  scope.
* **Execution Environment & JAX Pitfalls:** CPU CI runs with 4 fake devices
  (`--xla_force_host_platform_device_count=4`); tests skipping below >4 devices
  or marked `tpu_only`/`gpu_only` are skipped on CPU, and CPU op emulators
  (e.g., for `jax.lax.ragged_all_to_all`) do not replace a `tpu_only` test of
  the real op. Use `assertRaisesRegex` rather than bare
  `assertRaises(ValueError)` around sharded code, compare gradients as well as
  outputs in layout/sharding/kernel parity tests, and match tuple-shaped
  collectives in HLO regexes (e.g.,
  `r"\b(all-gather|all-reduce)(?:-start)?\("`).

* **CPU & TPU Test Efficiency:** Keep unit tests fast by using minimal model
  dimensions/expert counts/topologies, jitting init and execution
  (`nnx.jit`/`jax.jit`), using `linen_wrappers.init_variables` to skip discarded
  `ToLinen.init` forwards, using `eval_shape` for HLO/jaxpr/dtype checks,
  caching shared parity references per class, setting `megablox=False` (or
  `hardware="cpu"`) in non-kernel CPU MoE tests, avoiding `tpu_only` on pure-CPU
  `dot_product` tests, splitting monolithic TPU classes and `>4`-device CPU-mesh
  subprocesses (`tests/utils/cpu_mesh_child.py`) (see `.agents/review/testing.md`).

## 4. Formatting, Domain Guides, and Workflows

* **Style & License:** Include the Apache 2.0 license header on `.py` files and
  use 2-space indentation with max line length 122 (`pyink`, `pylintrc`). When
  installing or running `pyink` or other linters locally (rather than via
  `pre-commit` / `lint.sh`), read the pinned `rev:` versions from
  `.pre-commit-config.yaml` and install those exact versions so formatting
  matches CI.
* **Domain Guides, Skills & Self-Review:** Follow matching checklists in
  `.agents/review/` (`workflows.md`, `config-checkpoint.md`, `kernels.md`,
  `m3.md`, `performance.md`, `testing.md`), check `.agents/skills/` for task workflows (see
  `.agents/README.md`), and run a read-only self-review against
  `.agents/review/protocol.md` before requesting review.
