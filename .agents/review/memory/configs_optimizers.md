# Review Memory: Model Configs, `pyconfig`, & Optimizers

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `src/maxtext/configs/`, `src/maxtext/m3/configs/`, `pyconfig`, `optimizers/`, `utils/muon_utils.py`, `utils/maxtext_muon_utils.py`, and `utils/globals.py`.

- **Muon Optimizer Exclusion Substrings (PR #5802)**: When introducing new
  embedding tables (e.g., `self.embed` in Engram) or hyper-connection base
  biases (e.g., `hc_attn_base`, `hc_ffn_base`, which become 2D under
  `scan_layers=True`), verify their attribute names match
  `muon_utils.py:EXCLUDED_SUBSTRINGS` so `opt_type="muon"` routes them to AdamW
  instead of Newton-Schulz orthogonalization.

- **Model YAML Overrides Blocking CLI Overrides
  (`validate_no_keys_overridden_twice`)**: Setting keys like
  `sparse_matmul: false` inside a `configs/models/<model>.yml` file causes
  `pyconfig` (`configs/pyconfig.py`) to raise `ValueError: Keys [...] are overridden by both model config and CLI/kwargs with different values` whenever a user passes
  `sparse_matmul=True` on the CLI without `override_model_config=True`.
  Inherit `base.yml` defaults where possible, and never default production
  700B+ MoE model YAMLs to `sparse_matmul: false` or reference-only debug
  modes (`ds41_activation_quant: true`).

- **Mirror `MaxTextConfig` Validation into `RLConfig` & Check Eval Flags
  Early**: Because `MaxTextConfig` is not in `RLConfig.mro` in
  `configs/types.py`, validation rules added to
  `MaxTextConfig.set_derived_and_validate_values` are bypassed by RL/vLLM
  configs unless also enforced in `RLConfig` (`set_derived_values_and_validate`). Validate eval-only constraints
  (e.g., `eval_sa_block_*` squareness in `validate_splash_diag_skip`) at
  config initialization instead of failing at the first `eval_interval` step.

- **Use `pkgutil` Fallback for YAML Package Resources & Align Config Gates
  with Model Gates**: When loading packaged YAML files
  (`custom_mesh_and_rule/*.yml`) in
  `MaxTextConfig._load_mesh_config_from_yaml`, fall back to `pkgutil.get_data`
  when `os.path.exists` returns `False` inside packaged archives.

- **Missing Mini / Variant Model Names in `HF_IDS`
  (`src/maxtext/utils/globals.py`)**: When adding both `<model>.yml` and
  `<model>-mini.yml`, verify both are registered in `HF_IDS` if the model
  relies on `AutoTokenizer.from_pretrained` during initialization.

- **Exclude Biases, Scalars, 1D Convs, & Rank-1 Gates from Muon
  Orthogonalization (PR #4843)**: In `muon_utils.transform_logic`
  (`utils/muon_utils.py`), return `None` (routing to AdamW) for all bias
  variants, 1D/scalar parameters (`A_log`), depthwise 1D convolution kernels
  (`conv1d`), and rank-1 scalar gate projections (`shared_expert_gate`), while
  keeping head-expanded attention Q/K/V and Out `MuonDimensionNumbers`
  consistent across attention variants.

- **Use `optax.multi_transform` Before `skip_step_on_spikes` for
  `trainable_parameters_mask`**: In `optimizers/optimizers.py`
  (`apply_trainable_parameters_mask`), partition frozen weights to
  `optax.set_to_zero()` via `optax.multi_transform` (placed before
  `skip_step_on_spikes`) rather than `optax.masked` so optimizer states are
  not allocated for frozen parameters, and guard against whitelist patterns
  that match zero leaves.

- **Remat Conflict Validation & MoE Config Co-Location in `configs/types.py`
  (PR #6249, PR #6281)**: In `configs/types.py`, never let explicit
  `tensors_on_device` / `tensors_to_offload` lists silently override
  per-tensor `remat_policy="custom"` flags without raising on conflicts, and
  co-locate new MoE config fields and validators inside `MoEGeneral`.

- **Reject CP Load Balancing with Linear Attention in `configs/types.py`
  (PR #4968)**: Disallow `context_parallel_load_balance=True` when context
  parallelism `> 1` on linear-attention models (`GatedDeltaNet`), because
  dual-chunk swap violates causal recurrence.
