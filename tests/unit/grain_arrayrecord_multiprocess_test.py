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

"""Sharded ArrayRecord record counting across two real JAX CPU processes, as on a 2-host slice."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from unittest import mock

from absl.testing import absltest
import grain.python as grain
import jax
from jax.experimental import multihost_utils

from maxtext.input_pipeline import arrayrecord_utils
from maxtext.input_pipeline import grain_data_processing

_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-*",
)


def _run_scenario(
    name,
    process_indices,
    pattern,
    real_source,
    real_find,
    *,
    manifest_path=None,
    write_manifest=False,
    expect_error=False,
):
  """Runs one resolver scenario on this process and prints its summary line."""
  arrayrecord_utils.clear_arrayrecord_metadata_cache()
  opened, listed = [], []

  def source(filename, **kwargs):
    opened.append(filename)
    return real_source(filename, **kwargs)

  def find(data_file_pattern, hf_access_token=None):
    listed.append(data_file_pattern)
    return real_find(data_file_pattern, hf_access_token=hf_access_token)

  with (
      mock.patch.object(arrayrecord_utils.grain, "ArrayRecordDataSource", side_effect=source),
      mock.patch.object(grain_data_processing, "find_data_files", side_effect=find),
  ):
    try:
      result = arrayrecord_utils.resolve_arrayrecord_file_instructions(
          pattern, process_indices, max_workers=4, manifest_path=manifest_path, write_manifest=write_manifest
      )
    except ValueError as e:
      if not expect_error:
        raise
      print(f"SCENARIO={name} ERROR={e}", flush=True)
      return
  if result is None:
    summary = "RESULT=none RECORDS=0"
  else:
    instructions = [i for pattern_instructions in result.values() for i in pattern_instructions]
    summary = f"RESULT={len(instructions)} RECORDS={sum(i.examples_in_shard for i in instructions)}"
  print(f"SCENARIO={name} {summary} OPENED={len(opened)} LISTED={bool(listed)}", flush=True)


def _run_worker():
  """Runs all scenarios in each of the two JAX processes; prints one summary line per scenario."""
  process_id = int(os.environ["PROCESS_ID"])
  jax.distributed.initialize(
      coordinator_address=os.environ["COORDINATOR_ADDRESS"],
      num_processes=2,
      process_id=process_id,
      initialization_timeout=60,
  )
  try:
    real_source, real_find = grain.ArrayRecordDataSource, grain_data_processing.find_data_files
    failure_pattern = "/no/such/dir/c4-train.array_record-*" if process_id == 1 else _PATTERN
    _run_scenario("both", [0, 1], _PATTERN, real_source, real_find)
    _run_scenario("only_second", [1], _PATTERN, real_source, real_find)
    _run_scenario(
        "write_manifest",
        [0, 1],
        _PATTERN,
        real_source,
        real_find,
        manifest_path=os.environ["MANIFEST_PATH"],
        write_manifest=True,
    )
    multihost_utils.sync_global_devices("manifest_written")
    _run_scenario("manifest", [0, 1], _PATTERN, real_source, real_find, manifest_path=os.environ["MANIFEST_PATH"])
    _run_scenario("failure", [0, 1], failure_pattern, real_source, real_find, expect_error=True)
  finally:
    jax.distributed.shutdown()


class GrainArrayRecordTwoProcessTest(absltest.TestCase):
  """`resolve_arrayrecord_file_instructions` across two real JAX CPU processes (2 devices each)."""

  def _run(self, manifest_path):
    """Runs both workers across all scenarios in one session; returns `[(returncode, output)]` per process."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("JAX_", "TPU_", "LIBTPU_", "XML_OUTPUT_FILE", "GTEST_")) and not k.lower().endswith("_proxy")
    }
    env.update(
        {
            "JAX_PLATFORMS": "cpu",
            "JAX_CPU_COLLECTIVES_IMPLEMENTATION": "gloo",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
            "PYTHONPATH": os.pathsep.join(sys.path),
            "MANIFEST_PATH": manifest_path,
        }
    )
    with socket.socket() as listener:
      listener.bind(("127.0.0.1", 0))
      env["COORDINATOR_ADDRESS"] = f"127.0.0.1:{listener.getsockname()[1]}"
    workers = [
        subprocess.Popen(  # pylint: disable=consider-using-with
            [sys.executable, os.path.abspath(__file__)],
            env={**env, "PROCESS_ID": str(process_id)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for process_id in range(2)
    ]
    try:
      outputs = [worker.communicate(timeout=300)[0] for worker in workers]
    finally:
      for worker in workers:
        if worker.poll() is None:
          worker.kill()
          worker.wait()
    return [(worker.returncode, output) for worker, output in zip(workers, outputs)]

  def _summary(self, scenario, output):
    match = re.search(
        rf"^SCENARIO={scenario} RESULT=(\S+) RECORDS=(\d+) OPENED=(\d+) LISTED=(\w+)$", output, re.MULTILINE
    )
    self.assertIsNotNone(match, output)
    result, records, opened, listed = match.groups()
    return result, int(records), int(opened), listed == "True"

  def test_sharded_counting_across_two_processes(self):
    with tempfile.TemporaryDirectory() as td:
      manifest_path = os.path.join(td, "manifest.json")
      runs = self._run(manifest_path)
      with open(manifest_path, "r", encoding="utf-8") as f:
        written_manifest = json.load(f)
    for process_id, (returncode, output) in enumerate(runs):
      self.assertEqual(returncode, 0, f"process {process_id} failed:\n{output}")

    with self.subTest("both_processes_load"):
      summaries = [self._summary("both", output) for _, output in runs]
      self.assertEqual([s[0] for s in summaries], ["8", "8"])
      self.assertEqual(summaries[0][1], summaries[1][1])
      self.assertGreater(summaries[0][1], 0)
      # Each process counts half of the 8 shards.
      self.assertEqual([s[2] for s in summaries], [4, 4])

    with self.subTest("only_second_process_loads"):
      first, second = (self._summary("only_second", output) for _, output in runs)
      self.assertEqual(first, ("none", 0, 0, False))
      self.assertEqual((second[0], second[2], second[3]), ("8", 8, True))

    with self.subTest("write_then_reuse_manifest"):
      both_records = self._summary("both", runs[0][1])[1]
      self.assertLen(written_manifest, 8)
      self.assertEqual(sum(written_manifest.values()), both_records)
      write_summaries = [self._summary("write_manifest", output) for _, output in runs]
      self.assertEqual(write_summaries, [("8", both_records, 4, True), ("8", both_records, 4, True)])
      reuse_summaries = [self._summary("manifest", output) for _, output in runs]
      self.assertEqual(reuse_summaries, [("8", both_records, 0, False), ("8", both_records, 0, False)])

    with self.subTest("listing_failure_raises_on_both"):
      for process_id, (_, output) in enumerate(runs):
        match = re.search(r"^SCENARIO=failure ERROR=(.+)$", output, re.MULTILINE)
        self.assertIsNotNone(match, f"process {process_id} did not raise ValueError:\n{output}")
        self.assertIn("ArrayRecord shard counting failed on process(es) [1]", match.group(1), f"process {process_id}")


if __name__ == "__main__":
  if "PROCESS_ID" in os.environ and "COORDINATOR_ADDRESS" in os.environ:
    _run_worker()
  else:
    absltest.main()
