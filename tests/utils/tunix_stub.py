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

"""Shared Tunix dataclass stubs for torch-free / tunix-free `MaxTextTrainingEngine` tests."""

import contextlib
import importlib.util
import sys
import types

import flax
from maxtext.configs import pyconfig

TE_PKG_NAME = f"{pyconfig.__name__.rsplit('.configs.', 1)[0]}.training_engine"


def _tunix_present() -> bool:
  return "tunix" in sys.modules or importlib.util.find_spec("tunix") is not None


HAS_TUNIX = _tunix_present()


@contextlib.contextmanager
def with_tunix_stub_if_needed():
  """Yields `(maxtext_engine, sft_utils)`, installing minimal `tunix` stubs when absent."""
  if _tunix_present():
    from maxtext.training_engine import maxtext_engine as real_eng  # pylint: disable=import-outside-toplevel

    yield real_eng, real_eng.sft_utils
    return

  stub_names = ("tunix", "tunix.rl", "tunix.rl.common", "tunix.rl.common.datatypes", "tunix.sft", "tunix.sft.utils")
  stub_modules = {name: types.ModuleType(name) for name in stub_names}
  datatypes, sft_utils = stub_modules["tunix.rl.common.datatypes"], stub_modules["tunix.sft.utils"]

  class _TrainerPayload:
    pass

  @flax.struct.dataclass
  class _RLTrainerPayload(_TrainerPayload):
    pass

  @flax.struct.dataclass
  class _LossOutput:
    primary_loss: object = None
    aux_metrics: object = None

  @flax.struct.dataclass
  class _WeightedMetric:
    """Minimal WeightedMetric stub for offline MaxTextTrainingEngine tests."""

    unreduced_sum: object
    denominator: object
    eps: float = flax.struct.field(pytree_node=False, default=1e-8)
    min_denom: float = flax.struct.field(pytree_node=False, default=0.0)

    @classmethod
    def from_mean_and_weight(cls, mean, weight):
      return cls(unreduced_sum=mean * weight, denominator=weight)

    def compute(self):
      return self.unreduced_sum / self.denominator

    def compute_scale(self):
      return self.denominator

  datatypes.TrainerPayload = _TrainerPayload
  datatypes.RLTrainerPayload = _RLTrainerPayload
  sft_utils.LossOutput = _LossOutput
  sft_utils.WeightedMetric = _WeightedMetric
  engine_submodules = (
      "base_engine checkpointing engine_sharding engine_types inflight_throttler "
      "maxtext_engine metrics micro_step_profiler rl_engine"
  ).split()
  tracked_keys = (*stub_modules, *(f"{TE_PKG_NAME}.{attr}" for attr in engine_submodules))
  saved_sys = {key: sys.modules[key] for key in tracked_keys if key in sys.modules}
  pkg = sys.modules.get(TE_PKG_NAME)
  saved_pkg_attrs = {attr: getattr(pkg, attr) for attr in engine_submodules if pkg is not None and hasattr(pkg, attr)}
  try:
    sys.modules.update(stub_modules)
    sys.modules.pop(f"{TE_PKG_NAME}.maxtext_engine", None)
    if pkg is not None and hasattr(pkg, "maxtext_engine"):
      delattr(pkg, "maxtext_engine")
    from maxtext.training_engine import maxtext_engine as stubbed_eng  # pylint: disable=import-outside-toplevel

    yield stubbed_eng, stubbed_eng.sft_utils
  finally:
    for key in tracked_keys:
      if key in saved_sys:
        sys.modules[key] = saved_sys[key]
      else:
        sys.modules.pop(key, None)
    pkg_after = sys.modules.get(TE_PKG_NAME)
    if pkg_after is not None:
      for attr in engine_submodules:
        if attr in saved_pkg_attrs:
          setattr(pkg_after, attr, saved_pkg_attrs[attr])
        elif hasattr(pkg_after, attr):
          delattr(pkg_after, attr)
