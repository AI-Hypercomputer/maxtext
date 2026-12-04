# Copyright 2026 Google LLC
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
from maxtext.weights.rules import Family, ModelSpec, src_rule

has_rules = models.has_rules
rules_for = models.rules_for

__all__ = [
    "Family",
    "Layout",
    "LayoutRule",
    "LeafSpec",
    "ModelSpec",
    "Names",
    "PlanError",
    "ScanInfo",
    "canonicalize_scanned_key",
    "flatten_leaves",
    "flatten_leaves_with_paths",
    "has_rules",
    "leaf_specs",
    "ops",
    "rules",
    "rules_for",
    "spec_mismatches",
    "src_rule",
]
