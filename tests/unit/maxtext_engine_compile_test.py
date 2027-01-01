# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for `maxtext_engine_compile`."""

import json
import os
import subprocess
import sys

from absl.testing import absltest
from maxtext.training_engine import maxtext_engine_compile
from tests.utils.test_helpers import get_test_config_path


class MaxTextEngineCompileTest(absltest.TestCase):
  """Tests `AbstractMaxTextEngine` ahead-of-time kernel compilation."""

  def test_abstract_maxtext_engine_compiles_without_rl_deps(self):
    """`AbstractMaxTextEngine` traces and compiles kernels in an isolated process without RL/Tunix deps."""
    pkg = maxtext_engine_compile.__package__
    root_pkg = pkg.rsplit(".", 1)[0]
    script = """
import importlib
from importlib.abc import MetaPathFinder
import json
import sys
from unittest import mock

sys.path[:] = json.loads(sys.argv[1])
pkg, root_pkg, test_config_path, tmp_dir = sys.argv[2:6]
blocked_segments = ("tunix", "vllm", "tpu_raiden", "tpu_sync", "rl_engine", "grpo_engine_compile")


def _is_blocked(mod_name: str) -> bool:
  return any(
      mod_name == seg
      or mod_name.startswith(f"{seg}.")
      or mod_name.endswith(f".{seg}")
      or f".{seg}." in mod_name
      for seg in blocked_segments
  )


class _BlockFinder(MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
    if _is_blocked(fullname):
      raise ModuleNotFoundError(f"Blocked import: {fullname}", name=fullname)
    return None


sys.meta_path.insert(0, _BlockFinder())

from flax import nnx
import jax
import jax.numpy as jnp
import optax

pyconfig = importlib.import_module(f"{root_pkg}.configs.pyconfig")
engine_types = importlib.import_module(f"{pkg}.engine_types")
compile_mod = importlib.import_module(f"{pkg}.maxtext_engine_compile")
maxtext_utils = importlib.import_module(f"{root_pkg}.utils.maxtext_utils")
model_creation_utils = importlib.import_module(f"{root_pkg}.utils.model_creation_utils")
train_utils = importlib.import_module(f"{root_pkg}.utils.train_utils")


class _DummyNNXModel(nnx.Module):
  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


config = pyconfig.initialize(
    [None, test_config_path],
    run_name="xaot_compile_test",
    base_output_directory=tmp_dir,
    skip_jax_distributed_system=True,
    enable_checkpointing=False,
)
mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)

with (
    mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.001), optax.sgd(0.01)),
    ),
    mock.patch.object(
        model_creation_utils,
        "create_nnx_abstract_model",
        return_value=(None, nnx.eval_shape(_DummyNNXModel)),
    ),
):
  engine = compile_mod.AbstractMaxTextEngine(config, mesh)
  engine.with_loss_fn(
      lambda model, *_args, **_kwargs: engine_types.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]),
          denominator=jnp.array(1.0),
      )
  )
  compiled = engine.compile_kernels({"inputs": jax.ShapeDtypeStruct((2, 2), jnp.float32)})

assert tuple(compiled.keys()) == engine_types.KERNEL_NAMES, tuple(compiled.keys())
leaked = [m for m in sys.modules if _is_blocked(m)]
assert not leaked, f"Blocked modules loaded during XAOT compile: {leaked}"
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            json.dumps([p for p in sys.path if p]),
            pkg,
            root_pkg,
            get_test_config_path(),
            self.create_tempdir().full_path,
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
    )
    self.assertEqual(
        result.returncode,
        0,
        msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
    )


if __name__ == "__main__":
  absltest.main()
