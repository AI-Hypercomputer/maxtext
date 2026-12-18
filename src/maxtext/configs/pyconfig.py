# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pytype: skip-file
"""Pydantic-based configuration management for MaxText."""
import ast
import copy
import json
import logging
import os
import sys
from typing import Any
import warnings

# Disable dill to avoid conflict with gfile (dill requires buffering=0, which gfile forbids)
os.environ["HF_DATASETS_DISABLE_DILL"] = "1"

import jax
import jax.numpy as jnp

import omegaconf
import yaml

from maxtext.configs import pyconfig_deprecated
from maxtext.utils.globals import DEFAULT_TOKENIZER_PATH, MAXTEXT_CONFIGS_DIR, HF_IDS, MAXTEXT_PKG_DIR
from maxtext.common.common_types import DecoderBlockType, ShardMode
from maxtext.configs import types
from maxtext.inference.inference_utils import str2bool
from maxtext.utils import globals as maxtext_globals
from maxtext.utils import max_utils
from maxtext.utils import max_logging

logger = logging.getLogger(__name__)

_BASE_CONFIG_ATTR = "base_config"
_CONFIGS_MODULE_DIR = os.path.dirname(os.path.realpath(__file__))
_DEFAULT_CONFIGS_DIR = _CONFIGS_MODULE_DIR
_SKIP_WARNING_PREFIXES = tuple(dict.fromkeys((os.path.dirname(os.path.abspath(__file__)), _CONFIGS_MODULE_DIR)))
_MAX_PREFIX = "M_"
_yaml_types_to_parser = {str: str, int: int, float: float, bool: str2bool}

# Don't log the following keys.
KEYS_NO_LOGGING = maxtext_globals.KEYS_NO_LOGGING

# Module paths to their default config file (relative to MAXTEXT_CONFIGS_DIR).
_CONFIG_FILE_MAPPING: dict[str, str] = {
    "maxtext.trainers.pre_train.train": "base.yml",
    "maxtext.trainers.pre_train.train_compile": "base.yml",
    "maxtext.trainers.post_train.distillation.train_distill": "post_train/distillation.yml",
    "maxtext.trainers.post_train.dpo.train_dpo": "post_train/dpo.yml",
    "maxtext.trainers.post_train.rl.train_rl": "post_train/rl.yml",
    "maxtext.trainers.post_train.sft.train_sft": "post_train/sft.yml",
    "maxtext.trainers.post_train.sft.train_sft_native": "post_train/sft.yml",
    "maxtext.inference.decode": "base.yml",
    "maxtext.inference.decode_multi": "base.yml",
    "maxtext.inference.inference_microbenchmark": "base.yml",
    "maxtext.inference.inference_microbenchmark_sweep": "base.yml",
    "maxtext.inference.maxengine.maxengine_server": "base.yml",
    "maxtext.inference.mlperf.microbenchmarks.benchmark_chunked_prefill": "base.yml",
    "maxtext.inference.vllm_decode": "base.yml",
    "maxtext.checkpoint_conversion.to_maxtext": "base.yml",
    "maxtext.checkpoint_conversion.to_huggingface": "base.yml",
}


def _module_from_path(path: str) -> str | None:
  """Convert a file path to module path for config inference."""
  real_path = os.path.realpath(path)
  pkg_parent = os.path.realpath(os.path.dirname(MAXTEXT_PKG_DIR))
  if real_path.startswith(pkg_parent + os.sep):
    relative = os.path.relpath(real_path, pkg_parent)
    return relative.replace(os.sep, ".").removesuffix(".py")
  return None


def _resolve_or_infer_config(argv: list[str] | None = None, **kwargs) -> tuple[str, list[str]]:
  """Resolves or infers config file path from module."""
  if argv is None:
    argv = [""]

  if kwargs.get("base_config"):
    logger.info("Using config : %s", kwargs["base_config"])
    return resolve_config_path(kwargs["base_config"]), argv[1:]

  # if passing at least two arguments via list (no kwargs), then we have to specify
  # first one as either "" or python script like train_rl.py or train.py
  # the second argument is the yaml file
  if len(argv) >= 2 and argv[1].lower().endswith((".yml", ".yaml")):
    return resolve_config_path(argv[1]), argv[2:]
  module = _module_from_path(argv[0]) if len(argv) > 0 else None
  if module not in _CONFIG_FILE_MAPPING:
    config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    logger.warning("No config file provided and no default config found for module '%s', using base.yml", module)
  else:
    config_path = os.path.join(MAXTEXT_CONFIGS_DIR, _CONFIG_FILE_MAPPING[module])
    logger.warning("No config file provided, using default config mapping: %s", config_path)
  remaining_argv = argv[1:]

  return config_path, remaining_argv


def _resolve_or_infer_addl_config(**kwargs):
  """Resolves or infers more configs from module."""
  inferred_kwargs = {}
  # if base_output_directory key is not seen
  if not kwargs.get("base_output_directory"):
    max_logging.warning("base_output_directory is not provided; Using local directory called maxtext_output")
    base_output_directory = os.path.abspath("maxtext_output")
    inferred_kwargs["base_output_directory"] = base_output_directory

  # if hf_access_token key is not seen
  if not kwargs.get("hf_access_token"):
    hf_access_token = os.environ.get("HF_TOKEN")
    if hf_access_token:
      inferred_kwargs["hf_access_token"] = hf_access_token

  return inferred_kwargs


def yaml_key_to_env_key(s: str) -> str:
  return _MAX_PREFIX + s.upper()


def validate_no_keys_overridden_twice(model_loaded_cfg: omegaconf.DictConfig, overrides_cfg: omegaconf.DictConfig):
  """Validates that no keys are overridden by both model config and overrides with different values."""
  overridden_keys = [k for k in model_loaded_cfg.keys() if k in overrides_cfg.keys()]
  really_overridden_keys = []
  for k in overridden_keys:
    try:
      model_val = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.create({k: model_loaded_cfg[k]}), resolve=True)[k]
    except Exception:  # pylint: disable=broad-exception-caught
      model_val = model_loaded_cfg[k]

    try:
      override_val = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.create({k: overrides_cfg[k]}), resolve=True)[k]
    except Exception:  # pylint: disable=broad-exception-caught
      override_val = overrides_cfg[k]

    if model_val != override_val:
      really_overridden_keys.append(k)

  if really_overridden_keys:
    raise ValueError(
        f"Keys {really_overridden_keys} are overridden by both model config and CLI/kwargs with different values."
        "This is not allowed, unless setting `override_model_config=True`."
    )


def resolve_config_path(param: str) -> str:
  """Resolve config path to auto rewrite to use new src folder."""
  if os.path.isfile(param):
    return param
  # For pip-installed packages, strip the src prefix and resolve against
  # the installed configs directory (MAXTEXT_CONFIGS_DIR).
  if param.startswith("src/maxtext/configs/"):
    candidate = os.path.join(MAXTEXT_CONFIGS_DIR, param[len("src/maxtext/configs/") :])
    if os.path.isfile(candidate):
      return candidate
  return os.path.join("src", param)


def _merge_logical_axis_rules(base_rules, new_rules):
  """Merges two lists of logical_axis_rules. Rules in new_rules override all rules
  with the same name in base_rules."""
  if not new_rules:
    return base_rules

  new_rule_keys = {rule[0] for rule in new_rules}

  # Filter old rules to exclude any that will be replaced.
  updated_rules = [rule for rule in base_rules if rule[0] not in new_rule_keys]

  # Add all the new rules.
  updated_rules.extend(new_rules)
  return updated_rules


def _apply_rules(base_rules, new_rules, config):
  if config.get("override_logical_axis_rules"):
    return new_rules
  return _merge_logical_axis_rules(base_rules, new_rules)


def _load_config(config_name: str) -> omegaconf.DictConfig:
  """Loads a YAML file and its base_configs recursively using OmegaConf."""
  cfg = omegaconf.OmegaConf.load(config_name)
  if _BASE_CONFIG_ATTR in cfg:
    base_path = cfg[_BASE_CONFIG_ATTR]
    if not os.path.isabs(base_path):
      # Search relative to current config, then in the default configs folder
      loaded_parent_config_filename = os.path.join(os.path.dirname(config_name), base_path)
      if not os.path.isfile(loaded_parent_config_filename):
        loaded_parent_config_filename = os.path.join(MAXTEXT_CONFIGS_DIR, base_path)
    else:
      loaded_parent_config_filename = base_path

    base_cfg = _load_config(loaded_parent_config_filename)
    cfg = omegaconf.OmegaConf.merge(base_cfg, cfg)
  return cfg


def _get_child_yaml_keys(config_name: str) -> set[str]:
  """Returns keys explicitly defined in child/custom YAML files (excluding root base.yml)."""
  if os.path.realpath(config_name) == os.path.realpath(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")):
    return set()
  cfg = omegaconf.OmegaConf.load(config_name)
  keys = set(cfg.keys()) - {_BASE_CONFIG_ATTR}
  if _BASE_CONFIG_ATTR in cfg:
    base_path = cfg[_BASE_CONFIG_ATTR]
    if not os.path.isabs(base_path):
      loaded_parent = os.path.join(os.path.dirname(config_name), base_path)
      if not os.path.isfile(loaded_parent):
        loaded_parent = os.path.join(MAXTEXT_CONFIGS_DIR, base_path)
    else:
      loaded_parent = base_path
    keys |= _get_child_yaml_keys(loaded_parent)
  return keys


def _is_running_in_test() -> bool:
  """Returns True when running inside a test runner or when MAXTEXT_TEST_DISABLE_GOODPUT=1 is set."""
  if "pytest" in sys.modules or "unittest.__main__" in sys.modules:
    return True
  if os.environ.get("MAXTEXT_TEST_DISABLE_GOODPUT") == "1":
    return True
  main_file = getattr(sys.modules.get("__main__"), "__file__", None) or (sys.argv[0] if sys.argv else "")
  return os.path.basename(main_file).endswith(("_test.py", "_tests.py"))


def _tuples_to_lists(l: list | tuple | Any) -> list | Any:
  """Recursively converts nested tuples to lists for Pydantic compatibility."""
  return [_tuples_to_lists(x) for x in l] if isinstance(l, (list, tuple)) else l


def _lists_to_tuples(l: list | Any) -> tuple | Any:
  """Recursively converts nested lists to tuples for JAX compatibility."""
  return tuple(_lists_to_tuples(x) for x in l) if isinstance(l, list) else l


def _coerce_to_list(value: Any) -> list[str] | Any:
  """Coerce string/tuple inputs for list[str] configuration fields into Python lists.

  This prevents unhelpful Pydantic validation errors when users pass string values
  from the CLI (e.g., train_data_columns=messages is coerced to ['messages'], and
  stringified lists like "['col1', 'col2']" are safely parsed to a Python list).
  """
  if isinstance(value, str):
    cleaned = value.strip()
    if (cleaned.startswith("[") and cleaned.endswith("]")) or (cleaned.startswith("(") and cleaned.endswith(")")):
      try:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, (list, tuple)):
          return list(parsed)
        return [str(parsed)]
      except (ValueError, SyntaxError):
        return [value]
    return [value]
  if isinstance(value, tuple):
    return list(value)
  return value


def _check_for_invalid_keys(key: str, valid_fields: set[str]) -> bool:
  """Recursively checks if the key is valid according to the Pydantic model hierarchy."""
  if key in valid_fields:
    return True

  # Check inside nested Pydantic models
  for field_info in valid_fields.values():
    annotation = getattr(field_info, "annotation", None)
    if hasattr(annotation, "model_fields"):
      if _check_for_invalid_keys(key, annotation.model_fields):
        return True

  return False


def _with_field_defaults(pydantic_kwargs: dict[str, Any], config_class: type[Any]) -> dict[str, Any]:
  """Returns a copy of `pydantic_kwargs` with every absent field filled from the config class default.

  `pydantic_kwargs` only holds the keys spelled out in the YAML files and on the command line, so code
  that must run before validation (such as `max_utils.maybe_initialize_jax_distributed_system`) cannot
  index it by every field name. `base.yml` lists every `MaxTextConfig` field, but `post_train/rl.yml`
  does not list every `RLConfig` field, so without the defaults the RL path raises `KeyError` on
  `enable_single_controller` as soon as `skip_jax_distributed_system=False`.
  """
  filled = {}
  for name, field in config_class.model_fields.items():
    if field.default_factory is not None:
      filled[name] = field.default_factory()
    elif not field.is_required():
      filled[name] = field.default
  filled.update(pydantic_kwargs)
  return filled


def _prepare_for_pydantic(raw_keys: dict[str, Any], config_class: type[Any] = types.MaxTextConfig) -> dict[str, Any]:
  """Prepares the raw dictionary for Pydantic model instantiation."""
  pydantic_kwargs = {}
  valid_fields = config_class.model_fields

  # Check if multimodal is enabled in the current configuration
  use_multimodal = raw_keys.get("use_multimodal", False)

  for key, value in raw_keys.items():
    check_flag = _check_for_invalid_keys(key, valid_fields)
    if not check_flag:
      # Bypass the error for multimodal keys if use_multimodal is False
      if not use_multimodal and key in types.Multimodal.model_fields:
        logger.warning("Ignoring multimodal field %s because use_multimodal is False.", repr(key))
        continue

      logger.warning("Ignoring invalid/unsupported field from YAML/CLI: %s", repr(key))
      raise ValueError(f"{key!r} not in {', '.join(map(repr, valid_fields))}.")

    new_value = value
    if isinstance(new_value, str) and new_value.lower() == "none":
      new_value = None

    # Pydantic validates enums from their values, so string is fine.
    # It also handles type coercion for simple types.
    if key in ("logical_axis_rules", "data_sharding"):
      if isinstance(new_value, tuple):
        new_value = _tuples_to_lists(new_value)
      if key == "data_sharding" and isinstance(new_value, list) and new_value and isinstance(new_value[0], str):
        new_value = [new_value]

    # Coerce string/tuple inputs for list[str] configuration fields into Python lists.
    if key in (
        "train_data_columns",
        "eval_data_columns",
        "trainable_parameters_mask",
        "adamw_mask",
        "student_params_to_update",
    ):
      new_value = _coerce_to_list(new_value)

    # An empty value provided in the configuration is treated as None
    if (
        key
        in (
            "hf_train_files",
            "hf_eval_files",
            "hf_access_token",
            "hf_name",
            "hf_data_dir",
            "hf_eval_split",
            "tokenizer_path",
        )
        and new_value == ""
    ):
      new_value = None

    if key == "run_name" and new_value is None:
      new_value = ""

    if (
        key
        in (
            "dump_hlo_local_module_name",
            "dump_hlo_module_name",
            "load_parameters_path",
            "load_scanned_parameters_path",
            "load_full_state_path",
        )
        and new_value is None
    ):
      new_value = ""

    if key == "tokenizer_path" and new_value is None:
      try:
        model_name = raw_keys.get("model_name", "default")
        new_value = HF_IDS[model_name]
        if model_name != "default":
          pydantic_kwargs["_auto_hf_tokenizer"] = True
      except KeyError:
        new_value = DEFAULT_TOKENIZER_PATH
        max_logging.warning(
            "tokenizer_path not found in HF_IDS in maxtext/src/maxtext/utils/globals.py. \
          Using the default src/maxtext/assets/tokenizers/tokenizer.llama2 instead. \
          Please pass tokenizer_path in your command if this is not intended."
        )

    pydantic_kwargs[key] = new_value

  if pydantic_kwargs.pop("_auto_hf_tokenizer", False):
    pydantic_kwargs["tokenizer_type"] = "huggingface"

  return pydantic_kwargs


class HyperParameters:
  """
  Wrapper class to expose the configuration in a read-only manner,
  maintaining backward compatibility with attribute-style access and JAX object types.
  """

  def __init__(self, pydantic_config: types.MaxTextConfig):
    object.__setattr__(self, "_pydantic_config", pydantic_config)

    final_dict = pydantic_config.model_dump()
    final_dict["dtype"] = jnp.dtype(final_dict["dtype"])
    final_dict["grad_dtype"] = jnp.dtype(final_dict["grad_dtype"])
    final_dict["weight_dtype"] = jnp.dtype(final_dict["weight_dtype"])
    final_dict["rollout_weight_dtype"] = (
        final_dict["weight_dtype"]
        if not final_dict["rollout_weight_dtype"]
        else jnp.dtype(final_dict["rollout_weight_dtype"])
    )
    final_dict["mu_dtype"] = (
        final_dict["weight_dtype"] if not final_dict["mu_dtype"] else jnp.dtype(final_dict["mu_dtype"])
    )
    final_dict["logical_axis_rules"] = _lists_to_tuples(final_dict["logical_axis_rules"])
    final_dict["logical_axis_rules_for_eval"] = _lists_to_tuples(final_dict["logical_axis_rules_for_eval"])
    final_dict["data_sharding"] = _lists_to_tuples(final_dict["data_sharding"])

    final_dict["decoder_block"] = DecoderBlockType(final_dict["decoder_block"])
    final_dict["shard_mode"] = ShardMode(final_dict["shard_mode"])

    object.__setattr__(self, "_flat_config", final_dict)

  def __deepcopy__(self, memo):
    new_pydantic_config = copy.deepcopy(self._pydantic_config, memo)
    return HyperParameters(new_pydantic_config)

  def tree_flatten(self):
    return (), self

  def __getattr__(self, attr: str) -> Any:
    """Provides attribute-style access to the final configuration dictionary."""
    # Use object.__getattribute__ to avoid recursion when accessing _flat_config
    # This is necessary for proper pickling/unpickling support
    flat_config = object.__getattribute__(self, "_flat_config")
    if attr in flat_config:
      val = flat_config[attr]
      if isinstance(val, dict) and attr in ("debug", "rl", "lora"):
        return getattr(object.__getattribute__(self, "_pydantic_config"), attr)
      return val
    raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{attr}'")

  def __setattr__(self, attr: str, value: Any) -> None:
    """Makes the configuration object read-only."""
    raise ValueError("Configuration is read-only and cannot be modified after initialization.")

  def get_keys(self) -> dict[str, Any]:
    """Returns the configuration as a flat dictionary for backward compatibility."""
    return self._flat_config

  def replace(self, **updates: Any) -> "HyperParameters":
    """Returns a copy with `updates` applied verbatim.

    Validation and derived fields are not recomputed, so callers must pass consistent values for every field they
    change (e.g. both a batch size and the global batch sizes derived from it). In particular, changing `run_name`
    keeps the paths derived from the old one: `checkpoint_dir`, `metrics_dir`, `tensorboard_dir`,
    `managed_mldiagnostics_dir`, `mllog_file`, `dump_hlo_gcs_dir` and `dump_jaxpr_gcs_dir`. Only the data-replica
    checks (`DatasetGeneral.validate_data_replica_index`) are re-run.

    Raises:
      ValueError: If a key is not a config field, or the data-replica fields are inconsistent.
    """
    unknown = sorted(set(updates) - set(type(self._pydantic_config).model_fields))
    if unknown:
      raise ValueError(f"Unknown config fields: {unknown}.")
    pydantic_config = self._pydantic_config.model_copy(update=updates, deep=True)
    pydantic_config.validate_data_replica_index()
    return HyperParameters(pydantic_config)


def _handle_config_exception(e: Exception):
  """Handles configuration exceptions, prints to stderr, writes log, and exits or raises."""
  # Format a clear and concise error message
  err_msg = f"MAXTEXT CONFIG ERROR: {str(e)}"

  # Log in highly visible format
  max_logging.error("=" * 80)
  max_logging.error(err_msg)
  max_logging.error("=" * 80)

  # Try writing to /dev/termination-log for Kubernetes
  try:
    with open("/dev/termination-log", "w", encoding="utf-8") as f:
      f.write(err_msg)
  except Exception:  # pylint: disable=broad-exception-caught
    pass

  # Exit with code 2 if not running in a test framework
  if "pytest" not in sys.modules and "unittest" not in sys.modules:
    sys.exit(2)
  else:
    raise e


def initialize(argv: list[str] | None = None, config_class: type[Any] = types.MaxTextConfig, **kwargs) -> HyperParameters:
  """Initializes the configuration by loading YAML files, and applying CLI, env, and kwarg overrides."""
  try:
    pydantic_config = _initialize_pydantic(argv, config_class=config_class, **kwargs)
    config = HyperParameters(pydantic_config)
    return config
  except Exception as e:  # pylint: disable=broad-exception-caught
    if isinstance(e, (SystemExit, KeyboardInterrupt)):
      raise e
    _handle_config_exception(e)
    raise e


def initialize_pydantic(argv: list[str] | None = None, config_class: type[Any] = types.MaxTextConfig, **kwargs) -> Any:
  """Initializes the configuration by loading YAML files, and applying CLI, env, and overrides.

  Returns the pydantic config class.
  """
  try:
    return _initialize_pydantic(argv, config_class=config_class, **kwargs)
  except Exception as e:  # pylint: disable=broad-exception-caught
    if isinstance(e, (SystemExit, KeyboardInterrupt)):
      raise e
    _handle_config_exception(e)
    raise e


def resolve_model_config_path(config_path: str, model_name: str, configs_dir: str | None = None) -> tuple[str, bool]:
  """Resolves `<model_name>.yml` across active `models/` and fallback `models/deprecated/`.

  Returns:
    A `(resolved_path, is_deprecated)` tuple. Active `models/` directories take
    precedence over `models/deprecated/` directories. When no file exists on
    disk, returns the default package `models/<model_name>.yml` path with
    `is_deprecated=False`.
  """
  pkg_configs_dir = configs_dir if configs_dir is not None else _DEFAULT_CONFIGS_DIR
  config_dir = os.path.dirname(config_path)
  parent_config_dir = os.path.dirname(config_dir)

  active_candidates = (
      os.path.join(config_dir, "models", f"{model_name}.yml"),
      os.path.join(parent_config_dir, "models", f"{model_name}.yml"),
      os.path.join(pkg_configs_dir, "models", f"{model_name}.yml"),
  )
  for candidate in active_candidates:
    if os.path.isfile(candidate):
      return candidate, False

  deprecated_candidates = (
      os.path.join(config_dir, "models", "deprecated", f"{model_name}.yml"),
      os.path.join(parent_config_dir, "models", "deprecated", f"{model_name}.yml"),
      os.path.join(pkg_configs_dir, "models", "deprecated", f"{model_name}.yml"),
  )
  for candidate in deprecated_candidates:
    if os.path.isfile(candidate):
      return candidate, True

  return active_candidates[-1], False


def should_skip_default_jax_cache(raw_keys: dict[str, Any], config_class: type[Any]) -> bool:
  """Returns whether to leave the default JAX compilation cache off for this run.

  JAX writes persistent cache entries only from process 0 and expects the cache directory to be shared by all
  processes. The default `jax_cache_dir` (`~/jax_cache`) is local to each host, so in a multi-host GPU job only
  process 0 ever has entries. When a later command on the same hosts (a second decode, for example) compiles the
  same program again, process 0 loads it from its cache while the other processes compile it, and XLA's sharded
  autotuning (on by default) makes them wait for autotuning results that process 0 never produces. A directory
  other than the default is used as given.
  """
  if raw_keys.get("hardware") not in ("gpu", "gpu_multiprocess"):
    return False
  default_field = config_class.model_fields.get("jax_cache_dir")
  if default_field is None or raw_keys.get("jax_cache_dir") != default_field.default:
    return False
  return jax.distributed.is_initialized() and jax.process_count() > 1


def _has_top_level_comma(inner: str) -> bool:
  """Returns True if `inner` has a comma outside parentheses, braces, or regex char classes."""
  depth = 0
  in_char_class = False
  i = 0
  while i < len(inner):
    char = inner[i]
    if char == "\\" and i + 1 < len(inner):
      i += 2
      continue
    if in_char_class:
      if char == "]":
        in_char_class = False
    elif char == "[":
      in_char_class = True
    elif char in "({":
      depth += 1
    elif char in ")}":
      depth = max(0, depth - 1)
    elif char == "," and depth == 0:
      return True
    i += 1
  return False


def _quote_single_element_regex_list(arg: str) -> str:
  """Quotes `key=[elem]` CLI overrides whose single element is not valid YAML.

  OmegaConf parses CLI values as YAML, so an unquoted regex list such as
  `student_params_to_update=[decoder/layers_(?:[013])/]` fails to parse (the
  nested brackets). If the bracketed value has exactly one element (no
  top-level comma and not already quoted), it is rewritten to `key=["elem"]`
  and a warning is logged. Multi-element or malformed already-quoted values are
  left unchanged so OmegaConf reports the parse error; quote such elements
  explicitly, e.g. `'key=["regex1", "regex2"]'`.

  Args:
    arg: A single `key=value` CLI argument.

  Returns:
    The (possibly rewritten) argument.
  """
  if "=" not in arg:
    return arg
  key, value = arg.split("=", 1)
  value = value.strip()
  if not (value.startswith("[") and value.endswith("]")):
    return arg
  try:
    yaml.safe_load(value)
    return arg
  except yaml.YAMLError:
    pass
  inner = value[1:-1].strip()
  if not inner or inner[0] in ('"', "'") or inner[-1] in ('"', "'") or _has_top_level_comma(inner):
    logger.warning(
        'CLI override %r is not valid YAML; quote list elements explicitly, e.g. \'%s=["...", "..."]\'.',
        arg,
        key,
    )
    return arg
  quoted = f"{key}=[{json.dumps(inner)}]"
  logger.warning("Interpreting CLI override %r as %r (single quoted list element).", arg, quoted)
  return quoted


def _initialize_pydantic(argv: list[str] | None = None, config_class: type[Any] = types.MaxTextConfig, **kwargs) -> Any:
  """Initializes the configuration by loading YAML files, and applying CLI, env, and kwarg overrides.
  Returns pydantic config class whereas `initialize` returns the og `HyperParameters`
  """
  # 1. Load base and inherited configs from file(s)
  config_path, cli_args = _resolve_or_infer_config(argv, **kwargs)
  base_yml_config = _load_config(config_path)

  # 2. Get overrides from CLI and kwargs
  cli_cfg = omegaconf.OmegaConf.from_cli([_quote_single_element_regex_list(arg) for arg in cli_args])
  if "hf_access_token" in cli_cfg:
    logger.warning(
        "WARNING: Passing 'hf_access_token' via command-line arguments is deprecated and insecure because it makes "
        "your token visible in 'ps' and shell history. Please set the 'HF_TOKEN' environment variable instead."
    )
  kwargs_cfg = omegaconf.OmegaConf.create(kwargs)
  overrides_cfg = omegaconf.OmegaConf.merge(cli_cfg, kwargs_cfg)

  temp_cfg1 = omegaconf.OmegaConf.merge(base_yml_config, overrides_cfg)
  # 3.1. infer more configs if possible
  temp_cfg1 = _resolve_or_infer_addl_config(**temp_cfg1)
  # update overrides_cfg with temp_cfg1
  overrides_cfg = omegaconf.OmegaConf.merge(overrides_cfg, temp_cfg1)
  temp_cfg = omegaconf.OmegaConf.merge(base_yml_config, overrides_cfg)

  # 3.2. Handle model-specific config

  model_name = temp_cfg.get("model_name", "default")
  # The architecture for -Instruct v/s base models are the same, so for identifying the
  # architecture we replace "-Instruct" from the model_name and get the base model name
  model_name = model_name.replace("-Instruct", "") if "-Instruct" in model_name else model_name
  model_cfg = {}
  if model_name != "default":
    model_config_path, is_deprecated_model = resolve_model_config_path(config_path, model_name)

    model_loaded_cfg = None
    if os.path.exists(model_config_path):
      if is_deprecated_model:
        warnings.warn(
            f"Model config '{model_name}' is deprecated under the MaxText Model Lifecycle Policy and will be removed"
            " in a future release. Pin a prior release tag if you rely on this model.",
            DeprecationWarning,
            skip_file_prefixes=_SKIP_WARNING_PREFIXES,
        )
        logger.warning(
            "Model config '%s' is loaded from deprecated/ (%s) and will be removed in a future release.",
            model_name,
            model_config_path,
        )
      model_loaded_cfg = omegaconf.OmegaConf.load(model_config_path)
    else:
      # m3-only models have no YAML: use the registry preset's `to_pyconfig_dict()`.
      from maxtext.m3.models import registry as m3_registry  # pylint: disable=import-outside-toplevel

      m3_model_dict = m3_registry.get_pyconfig_model_dict(model_name)
      if m3_model_dict is not None:
        model_loaded_cfg = omegaconf.OmegaConf.create(m3_model_dict)
      else:
        logger.warning("Model config for '%s' not found at %s", model_name, model_config_path)

    if model_loaded_cfg is not None:
      # if override_model_config=True, only apply model configs for keys not present in overrides.
      if temp_cfg.get("override_model_config"):
        model_cfg = {k: v for k, v in model_loaded_cfg.items() if k not in overrides_cfg}
      else:
        model_cfg = model_loaded_cfg
        # Validate that no keys are overridden by both model config and CLI/kwargs
        validate_no_keys_overridden_twice(model_loaded_cfg, overrides_cfg)

      # Finally merge (base, model, then overrides)
  model_cfg_oc = omegaconf.OmegaConf.create(model_cfg)

  # 4. Manually merge logical_axis_rules to avoid OmegaConf's list replacement behavior.
  base_rules_oc = base_yml_config.get("logical_axis_rules", [])
  model_rules_oc = model_cfg_oc.get("logical_axis_rules", [])
  overrides_rules_oc = overrides_cfg.get("logical_axis_rules", [])

  base_rules = omegaconf.OmegaConf.to_container(base_rules_oc, resolve=True) if base_rules_oc else []
  model_rules = omegaconf.OmegaConf.to_container(model_rules_oc, resolve=True) if model_rules_oc else []
  overrides_rules = omegaconf.OmegaConf.to_container(overrides_rules_oc, resolve=True) if overrides_rules_oc else []

  merged_rules = _apply_rules(base_rules, model_rules, model_cfg_oc)
  merged_rules = _apply_rules(merged_rules, overrides_rules, overrides_cfg)

  # Remove the rules from the original configs before the main merge
  if "logical_axis_rules" in base_yml_config:
    del base_yml_config["logical_axis_rules"]
  if "logical_axis_rules" in model_cfg_oc:
    del model_cfg_oc["logical_axis_rules"]
  if "logical_axis_rules" in overrides_cfg:
    del overrides_cfg["logical_axis_rules"]

  # 5. Final merge for all other keys
  final_config = omegaconf.OmegaConf.merge(base_yml_config, model_cfg_oc, overrides_cfg)
  final_config["logical_axis_rules"] = merged_rules

  raw_keys_dict = omegaconf.OmegaConf.to_container(final_config, resolve=True)

  # 6. Handle environment variable overrides
  cli_keys = frozenset(omegaconf.OmegaConf.to_container(cli_cfg, resolve=True).keys())
  kwargs_keys = frozenset(kwargs.keys())
  env_keys = set()
  for k in tuple(raw_keys_dict.keys()):
    env_key = yaml_key_to_env_key(k)
    if env_key in os.environ:
      # Validate that no keys are overridden by both CLI/kwargs and environment variable
      if k in cli_keys or k in kwargs_keys:
        raise ValueError(
            f"Key '{k}' is overridden by both CLI/kwargs and environment variable '{env_key}'. This is not allowed."
        )
      # Validate that no keys are overridden by both model config and environment variable
      if not temp_cfg.get("override_model_config") and k in model_cfg.keys():
        raise ValueError(
            f"Key '{k}' is overridden by both model config and environment variable '{env_key}'."
            "This is not allowed, unless setting `override_model_config=True`."
        )

      env_keys.add(k)
      new_proposal = os.environ.get(env_key)
      original_value = raw_keys_dict.get(k)
      parser = None
      if isinstance(original_value, bool):
        parser = _yaml_types_to_parser[bool]
      elif isinstance(original_value, (str, int, float)):
        parser = type(original_value)

      if parser is None:
        raise TypeError(f"Type {type(original_value)} for key '{k}' not supported for ENV override.")

      try:
        raw_keys_dict[k] = parser(new_proposal)
      except (ValueError, KeyError) as e:
        raise ValueError(f"Couldn't parse value from ENV '{new_proposal}' for key '{k}'") from e

  # Disable Goodput recording and monitoring by default inside test runners
  # unless explicitly overridden via child/model YAML, CLI, kwargs, or M_* env vars.
  if _is_running_in_test():
    explicit_overrides = (
        cli_keys | kwargs_keys | env_keys | _get_child_yaml_keys(config_path) | frozenset(model_cfg.keys())
    )
    for goodput_key in ("enable_goodput_recording", "monitor_goodput"):
      if goodput_key not in explicit_overrides:
        raw_keys_dict[goodput_key] = False

  pydantic_kwargs = _prepare_for_pydantic(raw_keys_dict, config_class=config_class)

  if pydantic_kwargs.get("use_tokamax_splash") and pydantic_kwargs.get("use_jax_splash"):
    raise ValueError("At most one of `use_tokamax_splash` and `use_jax_splash` can be set to True.")

  # Pre-validation reads see every field: a config such as post_train/rl.yml spells out only some of them.
  filled_kwargs = _with_field_defaults(pydantic_kwargs, config_class)
  # Initialize JAX distributed system before device backend is initialized.
  if filled_kwargs.get("jax_debug_log_modules"):
    jax.config.update("jax_debug_log_modules", filled_kwargs["jax_debug_log_modules"])
  # Do not initialize jax distributed system during pytest runs.
  if "pytest" not in sys.modules:
    max_utils.maybe_initialize_jax_distributed_system(filled_kwargs)
  if filled_kwargs.get("jax_cache_dir"):
    if filled_kwargs.get("dump_hlo"):
      max_logging.warning(
          "JAX compilation cache is disabled because dump_hlo is True. HLO dumping requires recompilation."
      )
    elif should_skip_default_jax_cache(filled_kwargs, config_class):
      max_logging.warning(
          "JAX compilation cache is off: this is a multi-process GPU run and jax_cache_dir is the default, which is"
          " local to each host. JAX writes the cache only from process 0, so the other processes would compile alone"
          " and can hang in XLA's sharded autotuning. To use the cache, set jax_cache_dir to a directory shared by all"
          " processes (for example a gs:// path)."
      )
    else:
      from jax.experimental.compilation_cache import compilation_cache  # pylint: disable=import-outside-toplevel

      compilation_cache.set_cache_dir(os.path.expanduser(filled_kwargs["jax_cache_dir"]))

  pydantic_config = config_class(**pydantic_kwargs)
  explicit_keys = set((cli_keys | kwargs_keys | env_keys) & frozenset(config_class.model_fields.keys()))
  object.__setattr__(pydantic_config, "__pydantic_fields_set__", explicit_keys)
  config = HyperParameters(pydantic_config)

  if config.log_config:
    for k, v in sorted(config.get_keys().items()):
      if k not in KEYS_NO_LOGGING:
        logger.info("Config param %s: %s", k, v)

  return pydantic_config


# Shim for backward compatibility with pyconfig_deprecated_test.py
validate_and_update_keys = pyconfig_deprecated.validate_and_update_keys
__all__ = ["initialize", "initialize_pydantic"]


class _CallablePyconfigModule(sys.modules[__name__].__class__):
  """Allows calling the module directly as mt.pyconfig()."""

  def __call__(self, argv: list[str] | None = None, **kwargs) -> HyperParameters:
    return initialize(argv, **kwargs)


sys.modules[__name__].__class__ = _CallablePyconfigModule
