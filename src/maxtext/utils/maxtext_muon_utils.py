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


"""Utilities for MaxText Muon optimizer integration and dimension/sharding generation.

This module provides functions to automatically generate
ShardedMuonDimensionNumbers with physical NamedSharding for various MaxText
models.
"""

from typing import Tuple

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from maxtext.optimizers.muon import ShardedMuonDimensionNumbers as smdn
from maxtext.utils import maxtext_utils
from maxtext.utils import muon_utils
from maxtext.utils import sharding as sharding_lib


def _get_leaf_value(leaf):
  """Extracts value from leaf, unwrapping get_value() if present."""
  if hasattr(leaf, "get_value"):
    return leaf.get_value()
  return leaf


def _extract_sharding(leaf):
  """Extracts NamedSharding or PartitionSpec from a leaf or its attributes."""
  val = _get_leaf_value(leaf)
  if isinstance(val, (jax.sharding.NamedSharding, jax.sharding.PartitionSpec)):
    return val
  sharding = getattr(leaf, "sharding", None)
  if isinstance(sharding, (jax.sharding.NamedSharding, jax.sharding.PartitionSpec)):
    return sharding
  return None


def get_maxtext_muon_weight_dimension_numbers(model, config=None, mesh=None, verbose=False):
  """Extracts a matching pytree of ShardedMuonDimensionNumbers with physical shardings from a model."""
  if mesh is None:
    if config is None:
      raise ValueError("Either mesh or config must be provided to get_maxtext_muon_weight_dimension_numbers.")
    mesh = maxtext_utils.get_mesh_from_config(config)

  logical_rules = getattr(config, "logical_axis_rules", ()) if config is not None else ()
  transform_kwargs = muon_utils.get_transform_kwargs(config)
  prefuse_moe_weights = muon_utils.is_prefuse_moe_weights_enabled(config) if config is not None else False

  with jax.set_mesh(mesh), logical_axis_rules(logical_rules):
    # Extract abstract parameters from the NNX model hierarchy
    _, abstract_param, _ = nnx.split(model, nnx.Param, ...)

    # Resolve physical NamedSharding for each parameter under the active axis rules
    # Keeps the Variable wrappers of abstract_param, so the two states map together leaf for leaf.
    named_sharding_state = sharding_lib.nnx_construct_named_sharding(abstract_param, mesh)

    def apply_transform_nnx(path: Tuple[jax.tree_util.KeyEntry, ...], leaf, abs_leaf):
      path_strings = tuple(p.key for p in path if isinstance(p, jax.tree_util.DictKey))
      abs_val = _get_leaf_value(abs_leaf)
      val_shape = getattr(abs_val, "shape", None)
      scan_axes = muon_utils.get_scan_axes(abs_leaf)
      # Unscanned blocks inside a scanned model (e.g. DSpark `dspark_block`) have empty scan_axes.
      param_scan_layers = bool(scan_axes) if transform_kwargs["scan_layers"] else transform_kwargs["scan_layers"]
      leaf_transform_kwargs = {**transform_kwargs, "scan_layers": param_scan_layers}
      dim_num = muon_utils.to_stacked_layout(
          muon_utils.transform_logic(path_strings, shape=val_shape, **leaf_transform_kwargs),
          len(val_shape or ()),
          scan_axes,
      )
      if dim_num is not None:
        sharding = _extract_sharding(leaf)
        split_chunks = (
            2 if prefuse_moe_weights and muon_utils.is_prefused_moe_wi_path(path_strings, shape=val_shape) else 1
        )
        return smdn(
            reduction_axis=dim_num.reduction_axis,
            output_axis=dim_num.output_axis,
            sharding=sharding,
            split_output_chunks=split_chunks,
        )
      return None

    # Walk the parameter tree to produce a matching nnx.State of ShardedMuonDimensionNumbers
    muon_weight_dimension_numbers = jax.tree.map_with_path(
        apply_transform_nnx, named_sharding_state, abstract_param, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )

    if verbose:
      _print_structure_debug(abstract_param, muon_weight_dimension_numbers)
    return muon_weight_dimension_numbers


get_sharded_muon_weight_dimension_numbers = get_maxtext_muon_weight_dimension_numbers


def _print_structure_debug(abstract_param, muon_weight_dimension_numbers):
  """Prints the model structure and the resulting Muon config."""
  return muon_utils._print_structure_debug(abstract_param, muon_weight_dimension_numbers)  # pylint: disable=protected-access
