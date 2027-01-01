# Copyright 2023–2027 Google LLC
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

"""Consolidated weight conversion: rules, planner, and converters shared by every use case."""

from maxtext.weights import models
from maxtext.weights import ops
from maxtext.weights import rules
from maxtext.weights.convert import (
    DictSink,
    LazySink,
    Sink,
    Thunk,
    convert,
    convert_lazy,
    execute_manifest,
    from_hf,
    from_hf_impl,
    source_from_tree,
    to_hf,
    to_hf_impl,
)
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import (
    Layout,
    LayoutRule,
    LeafSpec,
    Names,
    ScanInfo,
    canonicalize_scanned_key,
    flatten_leaves,
    flatten_leaves_with_paths,
    leaf_specs,
    spec_mismatches,
)
from maxtext.weights.plan import Plan, PlanGroup, build_plan
from maxtext.weights.rules import Family, ModelSpec, src_rule

has_rules = models.has_rules
rules_for = models.rules_for

__all__ = [
    "DictSink",
    "Family",
    "Layout",
    "LayoutRule",
    "LazySink",
    "LeafSpec",
    "ModelSpec",
    "Names",
    "Plan",
    "PlanError",
    "PlanGroup",
    "ScanInfo",
    "Sink",
    "Thunk",
    "build_plan",
    "canonicalize_scanned_key",
    "convert",
    "convert_lazy",
    "execute_manifest",
    "flatten_leaves",
    "flatten_leaves_with_paths",
    "from_hf",
    "from_hf_impl",
    "has_rules",
    "leaf_specs",
    "ops",
    "rules",
    "rules_for",
    "source_from_tree",
    "spec_mismatches",
    "src_rule",
    "to_hf",
    "to_hf_impl",
]
