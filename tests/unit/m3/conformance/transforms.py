# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared scan/remat and abstract-sharding helpers for m3 conformance specs.

Kept under `tests/unit/m3/conformance/` so `src/maxtext/m3/models/` stays free
of `m3.infra` imports (`m3/README.md` Rule 4).
"""

from collections.abc import Sequence
import dataclasses

from flax import nnx
import jax
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan

_CORE_MESH_AXES = ("data", "fsdp", "tensor", "expert")


@dataclasses.dataclass(frozen=True)
class _TransformConfig:
  """Minimal runtime transform config consumed by `m3.infra.scan` and `m3.infra.remat`."""

  scan_layers: bool
  param_scan_axis: int
  remat_policy: str


@dataclasses.dataclass(frozen=True)
class ProjectedSharding(m3_sharding.Sharding):
  """Projects a strategy's `PartitionSpec`s onto a target `AbstractMesh` during 0-HBM `nnx.eval_shape`.

  `rules` supplies the logical-axis rules: `DefaultSharding`, or a family
  extension such as `DeepSeekV3Sharding`.
  """

  target_mesh: jax.sharding.AbstractMesh
  rules: m3_sharding.Sharding = m3_sharding.DefaultSharding()

  def map_axis(
      self,
      axis: str,
      tensor_name: str,
      tensor_type: m3_sharding.TensorType,
  ) -> m3_sharding.MeshAxes:
    return self.rules.map_axis(axis, tensor_name, tensor_type)

  def __call__(
      self,
      tensor_name: str,
      axes: Sequence[str | None],
      tensor_type: m3_sharding.TensorType = m3_sharding.TensorType.WEIGHT,
  ) -> jax.sharding.PartitionSpec:
    spec_p = super().__call__(tensor_name, axes, tensor_type)
    return m3_sharding.project_spec_to_mesh(spec_p, self.target_mesh, drop_explicit_unit_axes=False)


def four_axis_abstract_mesh(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
) -> jax.sharding.AbstractMesh:
  """Returns a 4-axis `('data', 'fsdp', 'tensor', 'expert')` `AbstractMesh` matching `mesh`."""
  return jax.sharding.AbstractMesh(
      tuple(int(mesh.shape.get(ax, 1)) for ax in _CORE_MESH_AXES),
      _CORE_MESH_AXES,
  )


def apply_scan_and_remat(
    model: nnx.Module,
    *,
    scan_layers: bool,
    param_scan_axis: int,
    remat_policy: str,
) -> nnx.Module:
  """Applies `m3.infra.scan` and `m3.infra.remat` in canonical m3 composition order."""
  t_cfg = _TransformConfig(
      scan_layers=scan_layers,
      param_scan_axis=param_scan_axis,
      remat_policy=remat_policy,
  )
  model = m3_scan.maybe_apply_scan(model, t_cfg)
  return m3_remat.maybe_apply_remat(model, t_cfg)
