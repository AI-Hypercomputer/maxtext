# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the zero-dependency XLA HLO HBM and collective auditor."""

from contextlib import redirect_stdout
import io
import json
import os
import tempfile
import unittest

from maxtext.utils import hlo_audit


def _write_file(directory: str, name: str, content: str) -> str:
  path = os.path.join(directory, name)
  with open(path, "w", encoding="utf-8") as f:
    f.write(content)
  return path


class HloAuditTest(unittest.TestCase):

  def test_hbm_accounting_tib_units_and_negative_color_isolation(self):
    """Parses TiB/GiB/MiB/KiB/B rows, splits HBM spaces, and isolates negative colors."""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          """Memory Space: default (color=0)
Total bytes: 1580257986560 (1.44TiB)
  cumulative_size;       size;       offset; used_by_n_values; shapes_list
  ------------------------------------------------------------
  505.00GiB( 31%);  505.00GiB; 542239621120;                3; 2×bf16[2097152,129280]
    1.21TiB( 76%);  224.00GiB; 1084479242240;               1; bf16[8,2097152,7168]
    1.21TiB( 76%);   512.00MiB;           0;                2; bf16[1024,262144]
    1.21TiB( 76%);    16.00KiB;         128;                1; f32[4096]
    1.21TiB( 76%);       512B;          256;                1; s32[128]

Memory Space: unknown (color=-1)
Total bytes: 42 (42B)

Memory Space: vmem (color=1)
Total bytes: 134217728 (128.00MiB)

Memory Space: host (color=5)
Total bytes: 28658168832 (26.69GiB)
""",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          """BufferAssignment:
allocation 0: size 13153337344, color 0, parameter 0, shape f32[1024]
allocation 1: size 1567104649216, color 0, preallocated temp
allocation 2: size 999999999, color 0, thread-local
allocation 3: size 1073741824, color 0, constant
allocation 4: size 28658168832, color 5, preallocated temp
""",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations.txt",
          """// Leading comment before HloModule header
HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: f32[4]) -> f32[4] {
  ROOT %p0 = f32[4]{0} parameter(0)
}
""",
      )

      res = hlo_audit.audit_dump(tmpdir, hbm_limit_gib=94.74)
      self.assertTrue(res["oom"])
      self.assertTrue(res["is_scheduled"])
      self.assertEqual(res["hbm_total_bytes"], 1580257986560)
      self.assertEqual(res["memory_spaces"]["unknown(color=-1)"], 42)
      self.assertAlmostEqual(res["hbm_total_gib"], 1471.73, places=2)
      self.assertAlmostEqual(res["hbm_param_gib"], 12.25, places=2)
      self.assertAlmostEqual(res["hbm_temp_alloc_gib"], 1459.48, places=2)
      self.assertAlmostEqual(res["hbm_other_gib"], 1.0, places=2)
      self.assertAlmostEqual(res["host_offload_gib"], 26.69, places=2)
      self.assertAlmostEqual(res["vmem_gib"], 0.125, places=4)
      self.assertEqual(len(res["top_hbm_buffers"]), 5)
      self.assertAlmostEqual(res["top_hbm_buffers"][1]["size_gib"], 224.0, places=2)
      self.assertEqual(res["top_hbm_buffers"][4]["size_bytes"], 512)
      kinds = [r["kind"] for r in res["recommendations"]]
      self.assertIn("CAPACITY_OR_SPEED", kinds)

  def test_memory_report_sorts_across_multiple_allocations(self):
    """Large buffers appearing after >25 smaller rows in an earlier allocation are retained."""
    small_rows = "\n".join(
        f"   {i + 1}.00GiB(  1%);    1.00GiB; {i * 1024};                1; bf16[512,1048576]" for i in range(30)
    )
    report = (
        "Memory Space: default (color=0)\n"
        "Total bytes: 53687091200 (50.00GiB)\n"
        "  cumulative_size;       size;       offset; used_by_n_values; shapes_list\n"
        "  ------------------------------------------------------------\n"
        f"{small_rows}\n"
        "   20.00GiB( 40%);   20.00GiB;            0;                1; bf16[81920,129280]\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt", report)
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations.txt",
          "HloModule jit_train_step, is_scheduled=true\nENTRY %main () -> () { ROOT %t = () tuple() }\n",
      )

      res = hlo_audit.audit_dump(tmpdir)
      self.assertAlmostEqual(res["top_hbm_buffers"][0]["size_gib"], 20.0, places=2)
      self.assertIn("CAPACITY_OR_SPEED", [r["kind"] for r in res["recommendations"]])

  def test_reused_slot_small_vocab_tensor_does_not_false_positive(self):
    """Small vocab weights sharing a large MoE buffer slot must not trigger logits advice."""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          """Memory Space: default (color=0)
Total bytes: 96394285056 (89.77GiB)
  cumulative_size;       size;       offset; used_by_n_values; shapes_list
  ------------------------------------------------------------
    7.00GiB(  5%);    7.00GiB;  22548578304;               26; bf16[7168,129280], 2×bf16[256,2,1024,7168]
   14.00GiB( 10%);    7.00GiB;  30064771072;               18; bf16[129280,7168], bf16[256,7168,2048]
""",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: f32[4]) -> f32[4] {
  ROOT %p0 = f32[4]{0} parameter(0)
}
""",
      )

      res = hlo_audit.audit_dump(tmpdir, hbm_limit_gib=94.74)
      self.assertFalse(res["oom"])
      rec_kinds = [r["kind"] for r in res["recommendations"]]
      self.assertNotIn("CAPACITY_OR_SPEED", rec_kinds)
      self.assertNotIn("CAPACITY_HALF_SLICE", rec_kinds)

  def test_tuple_output_collective_sums_all_tensors_and_dtypes(self):
    """Combined tuple collectives sum every element shape across dtypes."""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      ar_line = (
          "  %ar = (bf16[1024,1024]{1,0:T(8,128)}, bf16[2048,1024]{1,0:T(8,128)}, "
          "f32[512]{0}, f32[]{:T(128)}, s4[1024]{0}) "
          "all-reduce(%p0, %p1, %p2, %p3, %p4), replica_groups={}"
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations.txt",
          (
              "HloModule jit_train_step, is_scheduled=true\n\n"
              "ENTRY %main (p0: bf16[1024,1024], p1: bf16[2048,1024], p2: f32[512], "
              "p3: f32[], p4: s4[1024]) -> f32[] {\n"
              "  %p0 = bf16[1024,1024]{1,0:T(8,128)} parameter(0)\n"
              "  %p1 = bf16[2048,1024]{1,0:T(8,128)} parameter(1)\n"
              "  %p2 = f32[512]{0} parameter(2)\n"
              "  %p3 = f32[]{:T(128)} parameter(3)\n"
              "  %p4 = s4[1024]{0} parameter(4)\n"
              f"{ar_line}\n"
              "  ROOT %out = f32[] get-tuple-element(%ar), index=3\n"
              "}\n"
          ),
      )

      res = hlo_audit.audit_dump(tmpdir)
      expected_bytes = (
          1024 * 1024 * 2  # bf16[1024,1024]
          + 2048 * 1024 * 2  # bf16[2048,1024]
          + 512 * 4  # f32[512]
          + 4  # f32[]
          + 512  # s4[1024]
      )
      self.assertEqual(res["collectives"]["all-reduce"]["count"], 1)
      self.assertEqual(res["collectives"]["all-reduce"]["bytes"], expected_bytes)

  def test_multiline_custom_call_multi_collective_async_and_comp_end_variants(self):
    """Handles multi-line backend_config, comp backend_config/comments, and multi-op async."""
    padding_lines = "\n".join(f'  {i} "maxtext/src/maxtext/dummy_{i}.py"' for i in range(2, 8010))
    cc_line = (
        "  ROOT %cc = (bf16[4,1024,1024]{2,1,0}, bf16[1,256,1024]{2,1,0}) custom-call(%p), "
        'custom_call_target="sc_wrap", called_computations={%called_computation.1}'
    )
    ag_start = (
        "  %ag.start = ((), (), (s32[8192]{0:T(1024)}, /*index=1*/s32[16]{0:S(8)})) "
        'async-start(), async_execution_thread="sparsecore", calls=%async_computation.1, '
        'frontend_attributes={is_spmd_generated="true"}, metadata={op_name="ag" stack_frame_id=42}'
    )
    ag_upd = (
        "  %ag.upd = ((bf16[1,1024,1024]{2,1,0}), (bf16[4,1024,1024]{2,1,0}, bf16[1,256,1024]{2,1,0}), "
        "(s32[8192]{0:T(1024)})) async-update(%ag.start, %splash)"
    )
    ag_done = (
        "  %ag.done = (bf16[4,1024,1024]{2,1,0}, bf16[1,256,1024]{2,1,0}) async-done(%ag.upd), "
        'frontend_attributes={is_spmd_generated="true"}, metadata={op_name="ag" stack_frame_id=42}'
    )
    cp_start = (
        "  %cp.start = (bf16[1,49152,2048]{2,1,0}, bf16[1,49152,2048]{2,1,0}, u32[], u32[]) "
        'collective-permute-start(%p1), frontend_attributes={is_spmd_generated="true"}, '
        'metadata={op_name="cp" stack_frame_id=42}'
    )
    cp_done = (
        "  %cp.done = bf16[1,49152,2048]{2,1,0} collective-permute-done(%cp.start), "
        'frontend_attributes={is_spmd_generated="true"}, metadata={op_name="cp" stack_frame_id=42}'
    )
    hlo_text = f"""HloModule jit_train_step, is_scheduled=true

FileNames
  1 "maxtext/src/maxtext/utils/vocabulary_tiling.py"
{padding_lines}

FileLocations
  1 {{file_name_id=1 function_name_id=1 line=215 end_line=215 column=1 end_column=1}}

StackFrames
  42 {{file_location_id=1 parent_frame_id=0}}

%called_computation.1 (p: bf16[1,1024,1024]) -> (bf16[4,1024,1024], bf16[1,256,1024]) {{
  %p = bf16[1,1024,1024]{{2,1,0}} parameter(0)
  %ag = bf16[4,1024,1024]{{2,1,0}} all-gather(%p), dimensions={{0}}
  %rs = bf16[1,256,1024]{{2,1,0}} reduce-scatter(%p), dimensions={{1}}
  ROOT %tup = (bf16[4,1024,1024]{{2,1,0}}, bf16[1,256,1024]{{2,1,0}}) tuple(%ag, %rs)
}}, execution_thread="sparsecore", backend_config={{"flag": true}} // called_computation.1

%async_computation.1 (p: bf16[1,1024,1024]) -> (bf16[4,1024,1024], bf16[1,256,1024]) {{
  %p = bf16[1,1024,1024]{{2,1,0}} parameter(0)
{cc_line}
}}, execution_thread="sparsecore" // async_computation.1

ENTRY %main (p0: bf16[1,1024,1024], p1: bf16[1,49152,2048]) -> bf16[4,1024,1024] {{
  %p0 = bf16[1,1024,1024]{{2,1,0}} parameter(0)
  %p1 = bf16[1,49152,2048]{{2,1,0}} parameter(1)
  %splash = bf16[1,1024,1024] custom-call(%p0), metadata={{op_name="splash"}}, backend_config={{"tpu_custom_call": {{
    "kernel": "splash_attention"
  }}
}}
{ag_start}
{ag_upd}
{ag_done}
{cp_start}
{cp_done}
  ROOT %out = bf16[4,1024,1024]{{2,1,0}} get-tuple-element(%ag.done), index=0
}}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 10737418240 (10.00GiB)\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", hlo_text)

      res = hlo_audit.audit_dump(tmpdir)
      # Both inner collectives from the multi-op async wrapper must be counted with exact bytes.
      self.assertEqual(res["collectives"]["all-gather"]["count"], 1)
      self.assertEqual(res["collectives"]["all-gather"]["bytes"], 4 * 1024 * 1024 * 2)
      self.assertEqual(res["collectives"]["reduce-scatter"]["count"], 1)
      self.assertEqual(res["collectives"]["reduce-scatter"]["bytes"], 256 * 1024 * 2)
      self.assertEqual(res["collectives"]["collective-permute"]["count"], 1)
      self.assertEqual(res["collectives"]["collective-permute"]["bytes"], 49152 * 2048 * 2)
      bug_recs = [r for r in res["recommendations"] if r["kind"] == "BUG_SUSPECT"]
      self.assertEqual(len(bug_recs), 1)
      self.assertIn("src/maxtext/utils/vocabulary_tiling.py:215", bug_recs[0]["title"])

  def test_direct_update_unclosed_start_and_short_parsable_hlo(self):
    """Handles <op>-update, unclosed direct <op>-start output shapes, and ShortParsable format."""
    rs_start = "  rs.s = (bf16[8,1024,1024], bf16[1,1024,1024], u32[]) reduce-scatter-start(p0)"
    rs_upd = "  rs.u = (bf16[8,1024,1024], bf16[1,1024,1024], u32[]) reduce-scatter-update(rs.s)"
    cp_unclosed = "  cp.s = (bf16[1,1024,1024], bf16[1,1024,1024], u32[], u32[]) collective-permute-start(p1)"
    hlo_text = (
        "HloModule jit_train_step, is_scheduled=true\n\n"
        "ENTRY main {\n"
        "  p0 = bf16[8,1024,1024] parameter(0)\n"
        "  p1 = bf16[1,1024,1024] parameter(1)\n"
        f"{rs_start}\n"
        f"{rs_upd}\n"
        "  rs.d = bf16[1,1024,1024] reduce-scatter-done(rs.u)\n"
        f"{cp_unclosed}\n"
        "  ROOT out = bf16[1,1024,1024] add(rs.d, rs.d)\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", hlo_text)

      res = hlo_audit.audit_dump(tmpdir)
      self.assertEqual(res["collectives"]["reduce-scatter"]["count"], 1)
      self.assertEqual(res["collectives"]["reduce-scatter"]["bytes"], 1024 * 1024 * 2)
      # Unclosed collective-permute-start must extract element index 1 (output shape), not sum input+output.
      self.assertEqual(res["collectives"]["collective-permute"]["count"], 1)
      self.assertEqual(res["collectives"]["collective-permute"]["bytes"], 1024 * 1024 * 2)

  def test_host_offload_and_half_slice_recommendations(self):
    """Recommends dropping host offload and trying half-slice when headroom allows."""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          """Memory Space: default (color=0)
Total bytes: 53687091200 (50.00GiB)

Memory Space: host (color=5)
Total bytes: 21474836480 (20.00GiB)
""",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          """allocation 0: size 10737418240, color 0, parameter 0
allocation 1: size 42949672960, color 0, preallocated temp
""",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: f32[4]) -> f32[4] {
  ROOT %p0 = f32[4]{0} parameter(0)
}
""",
      )

      res = hlo_audit.audit_dump(tmpdir, hbm_limit_gib=94.74)
      kinds = {r["kind"] for r in res["recommendations"]}
      self.assertIn("SPEED_MFU", kinds)
      self.assertIn("CAPACITY_HALF_SLICE", kinds)

  def test_cli_inspect_and_diff_collective_deltas_and_exit_codes(self):
    """CLI inspect and diff emit HBM + collective deltas and return exit code 2 on OOM."""
    with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
      _write_file(
          dir_a,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 107374182400 (100.00GiB)\n",
      )
      _write_file(
          dir_a,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: bf16[1,49152,2048]) -> bf16[1,49152,2048] {
  %p0 = bf16[1,49152,2048]{2,1,0} parameter(0)
  ROOT %a2a = bf16[1,49152,2048]{2,1,0} all-to-all(%p0), dimensions={0}
}
""",
      )
      _write_file(
          dir_b,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 85899345920 (80.00GiB)\n",
      )
      _write_file(
          dir_b,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: bf16[1,49152,2048]) -> bf16[1,49152,2048] {
  ROOT %p0 = bf16[1,49152,2048]{2,1,0} parameter(0)
}
""",
      )

      buf_info = io.StringIO()
      with redirect_stdout(buf_info):
        rc_info = hlo_audit.main(["inspect", dir_a])
      self.assertEqual(rc_info, 0)
      self.assertIn("[INFO]", buf_info.getvalue())

      buf_oom = io.StringIO()
      with redirect_stdout(buf_oom):
        rc_oom = hlo_audit.main(["inspect", dir_a, "--hbm-limit-gib", "94.74"])
      self.assertEqual(rc_oom, 2)
      self.assertIn("[OOM]", buf_oom.getvalue())

      buf_json = io.StringIO()
      with redirect_stdout(buf_json):
        rc_json = hlo_audit.main(["diff", dir_a, dir_b, "--hbm-limit-gib", "94.74", "--json"])
      self.assertEqual(rc_json, 0)
      diff_data = json.loads(buf_json.getvalue())
      self.assertAlmostEqual(diff_data["delta_hbm_gib"], -20.0, places=3)
      self.assertEqual(diff_data["delta_collectives"]["all-to-all"]["delta_count"], -1)
      self.assertLess(diff_data["delta_collectives"]["all-to-all"]["delta_gib"], 0.0)

      # Candidate dir_a OOMing in diff returns exit code 2.
      buf_diff_oom = io.StringIO()
      with redirect_stdout(buf_diff_oom):
        rc_diff_oom = hlo_audit.main(["diff", dir_b, dir_a, "--hbm-limit-gib", "94.74"])
      self.assertEqual(rc_diff_oom, 2)

      buf_md = io.StringIO()
      with redirect_stdout(buf_md):
        rc_md = hlo_audit.main(["diff", dir_a, dir_b, "--hbm-limit-gib", "94.74"])
      self.assertEqual(rc_md, 0)
      self.assertIn("### Collective Deltas", buf_md.getvalue())
      self.assertIn("all-to-all", buf_md.getvalue())

  def test_multi_module_selection_anchors_to_single_prefix(self):
    """Selects files from one module prefix and never mixes across modules on missing files."""
    min_hlo = "HloModule m, is_scheduled=true\nENTRY %main () -> () { ROOT %t = () tuple() }\n"
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_init.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_init.after_optimizations-buffer-assignment.txt",
          "allocation 0: size 1073741824, parameter 0, shape |f32[1]| at ShapeIndex {}:\n",
      )
      _write_file(tmpdir, "module_0000.jit_init.after_optimizations.txt", min_hlo)
      _write_file(tmpdir, "module_0001.jit_train_step.after_optimizations.txt", min_hlo)

      # Unmatched hint must fail rather than falling back to module_0000.
      with self.assertRaisesRegex(FileNotFoundError, "module_hint='jit_typo'"):
        hlo_audit.audit_dump(tmpdir, module_hint="jit_typo")

      # Matched module missing memory-usage-report must fail instead of borrowing jit_init's report.
      with self.assertRaises(FileNotFoundError):
        hlo_audit.audit_dump(tmpdir, module_hint="jit_train_step")

      # Once memory-usage-report exists, missing optional buffer-assignment must NOT borrow jit_init's.
      _write_file(
          tmpdir,
          "module_0001.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 10737418240 (10.00GiB)\n",
      )
      res = hlo_audit.audit_dump(tmpdir, module_hint="jit_train_step")
      self.assertAlmostEqual(res["hbm_total_gib"], 10.0, places=2)
      self.assertEqual(res["hbm_param_gib"], 0.0)
      self.assertEqual(
          res["memory_report_file"], "module_0001.jit_train_step.after_optimizations-memory-usage-report.txt"
      )
      self.assertIsNone(res["buffer_assignment_file"])
      self.assertEqual(res["hlo_file"], "module_0001.jit_train_step.after_optimizations.txt")

  def test_real_xla_buffer_assignment_headers_and_zero_temp_no_double_count(self):
    """Parses trailing colons, omitted color 0, untagged persistent allocs, and zero-temp dumps."""
    gib = 1024**3
    min_hlo = "HloModule m, is_scheduled=true\nENTRY %main () -> () { ROOT %t = () tuple() }\n"
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          f"Memory Space: default (color=0)\nTotal bytes: {6 * gib} (6.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          f"""BufferAssignment:
allocation 0: size {2 * gib}, parameter 0, shape |f32[1]| at ShapeIndex {{}}:
allocation 1: size {gib}, page 1:
allocation 2: size {gib}:
allocation 3: size {2 * gib}, maybe-live-out:
allocation 4: size {3 * gib}, color 5:
allocation 5: size {gib}, thread-local:
""",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", min_hlo)

      res = hlo_audit.audit_dump(tmpdir)
      self.assertAlmostEqual(res["hbm_param_gib"], 2.0, places=3)
      self.assertEqual(res["hbm_temp_alloc_gib"], 0.0)
      self.assertAlmostEqual(res["hbm_other_gib"], 4.0, places=3)
      self.assertAlmostEqual(res["host_offload_gib"], 3.0, places=3)

    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          f"Memory Space: default (color=0)\nTotal bytes: {5 * gib} (5.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          f"allocation 0: size {5 * gib}, preallocated-temp:\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", min_hlo)
      res_tmp = hlo_audit.audit_dump(tmpdir)
      self.assertAlmostEqual(res_tmp["hbm_temp_alloc_gib"], 5.0, places=3)
      self.assertEqual(res_tmp["hbm_other_gib"], 0.0)

  def test_fp4_fp8_repeated_async_helper_branch_computations_and_suspicious_ops(self):
    """Covers f4/f8 dtypes, DAG helper reuse, branch_computations, copies, giant AG, and unclosed starts."""
    hlo_text = """HloModule jit_train_step, is_scheduled=true

%helper (x: f4e2m1fn[1024,1024]) -> f4e2m1fn[1024,1024] {
  %x = f4e2m1fn[1024,1024]{1,0} parameter(0)
  ROOT %ag = f4e2m1fn[1024,1024]{1,0} all-gather(%x), dimensions={0}
}

%async_wrap (x: f4e2m1fn[1024,1024]) -> f4e2m1fn[1024,1024] {
  %x = f4e2m1fn[1024,1024]{1,0} parameter(0)
  %c1 = f4e2m1fn[1024,1024]{1,0} call(%x), to_apply=%helper
  ROOT %c2 = f4e2m1fn[1024,1024]{1,0} conditional(%idx, %c1, %c1), branch_computations={%helper}
}

%loop_body (s: f32[1]) -> f32[1] {
  ROOT %s = f32[1]{0} parameter(0)
}

%loop_cond (s: f32[1]) -> pred[] {
  ROOT %c = pred[] constant(false)
}

ENTRY %main (p: f4e2m1fn[1024,1024], q: f8e4m3fn[1024,1024], big: bf16[268435456], s: f32[1]) -> f32[1] {
  %p = f4e2m1fn[1024,1024]{1,0} parameter(0)
  %q = f8e4m3fn[1024,1024]{1,0} parameter(1)
  %big = bf16[268435456]{0} parameter(2)
  %s = f32[1]{0} parameter(3)
  %a_s = (f4e2m1fn[1024,1024], f4e2m1fn[1024,1024], u32[]) async-start(%p), calls=%async_wrap
  %ar_s = f8e4m3fn[1024,1024]{1,0} all-reduce-start(%q), replica_groups={}
  %g_ag1 = bf16[268435456]{0} all-gather(%big), dimensions={0}
  %g_ag2 = bf16[268435456]{0} all-gather(%big), dimensions={0}
  %cp1 = bf16[134217728]{0} copy(%big), metadata={op_name="c1"}
  %cp2 = bf16[134217728]{0} copy(%big), metadata={op_name="c2"}
  ROOT %w = f32[1]{0} while(%s), condition=%loop_cond, body=%loop_body
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", hlo_text)

      res = hlo_audit.audit_dump(tmpdir)
      fp4_bytes = (1024 * 1024 * 4) // 8  # 512 KiB
      giant_ag_bytes = 268435456 * 2  # 512 MiB
      # 2 calls to %helper inside unclosed async-start (call + branch_computations) + 2 giant all-gathers.
      self.assertEqual(res["collectives"]["all-gather"]["count"], 4)
      self.assertEqual(res["collectives"]["all-gather"]["bytes"], 2 * fp4_bytes + 2 * giant_ag_bytes)
      # Unclosed all-reduce-start keeps direct output shape (f8e4m3fn = 1 byte/elem).
      self.assertEqual(res["collectives"]["all-reduce"]["count"], 1)
      self.assertEqual(res["collectives"]["all-reduce"]["bytes"], 1024 * 1024)
      self.assertEqual(res["while_loop_count"], 1)
      by_op = {op["op"]: op for op in res["top_suspicious_ops"]}
      self.assertEqual(by_op["all-gather"]["count"], 2)
      self.assertEqual(by_op["copy"]["count"], 2)
      self.assertAlmostEqual(by_op["copy"]["size_mib"], 256.0, places=1)

  def test_sugared_all_reduce_start_long_text_operands_and_metadata_free_copy(self):
    """Handles syntax-sugared all-reduce-start, long-text -update/-done operands, and untagged copies."""
    hlo_text = """HloModule jit_train_step, is_scheduled=true

FileNames
  1 "maxtext/src/maxtext/layers/attention.py"

FileLocations
  1 {file_name_id=1 function_name_id=1 line=88 end_line=88 column=1 end_column=1}

StackFrames
  7 {file_location_id=1 parent_frame_id=0}

%async_a2a (x: bf16[1,8192,1024]) -> bf16[1,8192,1024] {
  %x = bf16[1,8192,1024]{2,1,0} parameter(0)
  ROOT %a2a = bf16[1,8192,1024]{2,1,0} all-to-all(%x), dimensions={0}
}

ENTRY %main (p0: f32[1024], p1: f32[512], big: bf16[134217728], q: bf16[8,256], x: bf16[1,8192,1024]) -> f32[1024] {
  %p0 = f32[1024]{0} parameter(0)
  %p1 = f32[512]{0} parameter(1)
  %big = bf16[134217728]{0} parameter(2)
  %q = bf16[8,256]{1,0} parameter(3)
  %x = bf16[1,8192,1024]{2,1,0} parameter(4)
  %ar_sugar = ((f32[1024]{0}), f32[1024]{0}, u32[]) all-reduce-start(f32[1024]{0} %p0)
  %ar_sugar_multi = ((f32[1024]{0}, f32[512]{0}), (f32[1024]{0}, f32[512]{0}), u32[]) all-reduce-start(f32[1024]{0} %p0, f32[512]{0} %p1)
  %ar_legacy_multi = (f32[1024]{0}, f32[512]{0}) all-reduce-start(f32[1024]{0} %p0, f32[512]{0} %p1)
  %ag_s = (bf16[8,256]{1,0}, bf16[16,256]{1,0}) all-gather-start(bf16[8,256]{1,0} %q), dimensions={0}
  %ag_d = bf16[16,256]{1,0} all-gather-done((bf16[8,256]{1,0}, bf16[16,256]{1,0}) %ag_s)
  %a_s = ((bf16[1,8192,1024]{2,1,0}), bf16[1,8192,1024]{2,1,0}, /*index=2*/u32[]) async-start(bf16[1,8192,1024]{2,1,0} %x), calls=%async_a2a
  %a_u = ((bf16[1,8192,1024]{2,1,0}), bf16[1,8192,1024]{2,1,0}, /*index=2*/u32[]) async-update(((bf16[1,8192,1024]{2,1,0}), bf16[1,8192,1024]{2,1,0}, /*index=2*/u32[]) %a_s, f32[1024]{0} %p0)
  %a_d = bf16[1,8192,1024]{2,1,0} async-done(((bf16[1,8192,1024]{2,1,0}), bf16[1,8192,1024]{2,1,0}, /*index=2*/u32[]) %a_u), frontend_attributes={is_spmd_generated="true"}, metadata={stack_frame_id=7}
  %cp_nometa = bf16[134217728]{0} copy(bf16[134217728]{0} %big)
  ROOT %out = f32[1024]{0} copy(f32[1024]{0} %p0)
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", hlo_text)

      res = hlo_audit.audit_dump(tmpdir)
      expected_ar = 1024 * 4 + (1024 + 512) * 4 + (1024 + 512) * 4
      self.assertEqual(res["collectives"]["all-reduce"]["count"], 3)
      self.assertEqual(res["collectives"]["all-reduce"]["bytes"], expected_ar)
      self.assertEqual(res["collectives"]["all-gather"]["count"], 1)
      self.assertEqual(res["collectives"]["all-gather"]["bytes"], 16 * 256 * 2)
      self.assertEqual(res["collectives"]["all-to-all"]["count"], 1)
      self.assertEqual(res["collectives"]["all-to-all"]["bytes"], 8192 * 1024 * 2)
      by_op = {op["op"]: op for op in res["top_suspicious_ops"]}
      # Confirms long-text async-update -> async-done pairing preserved metadata on async-done.
      self.assertTrue(by_op["all-to-all"]["spmd"])
      self.assertEqual(by_op["all-to-all"]["source"], "src/maxtext/layers/attention.py:88")
      # Confirms large copy without metadata= is still reported.
      self.assertEqual(by_op["copy"]["source"], "unknown")
      self.assertFalse(by_op["copy"]["spmd"])
      self.assertAlmostEqual(by_op["copy"]["size_mib"], 256.0, places=1)

  def test_markdown_includes_hbm_other_and_delta_other(self):
    """Inspect and diff Markdown (and diff_audits dict) surface Other HBM and its delta."""
    gib = 1024**3
    min_hlo = "HloModule m, is_scheduled=true\nENTRY %main () -> () { ROOT %t = () tuple() }\n"
    with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
      _write_file(
          dir_a,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          f"Memory Space: default (color=0)\nTotal bytes: {6 * gib} (6.00GiB)\n",
      )
      _write_file(
          dir_a,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          f"allocation 0: size {2 * gib}, parameter 0:\n"
          f"allocation 1: size {gib}, preallocated temp:\n"
          f"allocation 2: size {3 * gib}, constant:\n",
      )
      _write_file(dir_a, "module_0000.jit_train_step.after_optimizations.txt", min_hlo)
      _write_file(
          dir_b,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          f"Memory Space: default (color=0)\nTotal bytes: {4 * gib} (4.00GiB)\n",
      )
      _write_file(
          dir_b,
          "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt",
          f"allocation 0: size {2 * gib}, parameter 0:\n"
          f"allocation 1: size {gib}, preallocated temp:\n"
          f"allocation 2: size {gib}, constant:\n",
      )
      _write_file(dir_b, "module_0000.jit_train_step.after_optimizations.txt", min_hlo)

      ra = hlo_audit.audit_dump(dir_a)
      rb = hlo_audit.audit_dump(dir_b)
      md_inspect = hlo_audit.format_inspect_markdown(ra, "A")
      self.assertIn("`Other 3.00 GiB`", md_inspect)
      diff_obj = hlo_audit.diff_audits(ra, rb, "A", "B")
      self.assertAlmostEqual(diff_obj["delta_other_gib"], -2.0, places=3)
      md_diff = hlo_audit.format_diff_markdown(diff_obj)
      self.assertIn("- **Other HBM:** `3.000` -> `1.000 GiB` (`-2.000 GiB`)", md_diff)

  def test_async_collective_resolution_diamond_dag_deep_chain_and_cycle(self):
    """Handles exponential diamond DAGs, deep >1000-level chains, and cycles without blowup."""
    depth = 40
    parts = ["HloModule jit_train_step, is_scheduled=true\n"]
    for i in range(depth):
      parts.append(
          f"%d{i} (x: f32[4]) -> f32[4] {{\n"
          f"  %x = f32[4]{{0}} parameter(0)\n"
          f"  %a = f32[4]{{0}} call(%x), to_apply=%d{i + 1}\n"
          f"  ROOT %b = f32[4]{{0}} call(%a), to_apply=%d{i + 1}\n"
          f"}}\n"
      )
    parts.append(
        f"%d{depth} (x: f32[4]) -> f32[4] {{\n"
        f"  %x = f32[4]{{0}} parameter(0)\n"
        f"  ROOT %ag = f32[4]{{0}} all-gather(%x), dimensions={{0}}\n"
        f"}}\n"
    )
    chain_len = 1200
    for i in range(chain_len):
      parts.append(
          f"%c{i} (x: f32[4]) -> f32[4] {{\n"
          f"  %x = f32[4]{{0}} parameter(0)\n"
          f"  ROOT %r = f32[4]{{0}} call(%x), to_apply=%c{i + 1}\n"
          f"}}\n"
      )
    parts.append(
        f"%c{chain_len} (x: f32[4]) -> f32[4] {{\n"
        f"  %x = f32[4]{{0}} parameter(0)\n"
        f"  ROOT %ar = f32[4]{{0}} all-reduce(%x), replica_groups={{}}\n"
        f"}}\n"
    )
    parts.append(
        "%cyc_a (x: f32[4]) -> f32[4] {\n"
        "  %x = f32[4]{0} parameter(0)\n"
        "  %rs = f32[4]{0} reduce-scatter(%x), dimensions={0}\n"
        "  ROOT %r = f32[4]{0} call(%rs), to_apply=%cyc_b\n"
        "}\n"
        "%cyc_b (x: f32[4]) -> f32[4] {\n"
        "  %x = f32[4]{0} parameter(0)\n"
        "  %self = f32[4]{0} call(%x), to_apply=%cyc_b\n"
        "  ROOT %r = f32[4]{0} call(%self), to_apply=%cyc_a\n"
        "}\n"
        "ENTRY %main (p: f32[4]) -> f32[4] {\n"
        "  %p = f32[4]{0} parameter(0)\n"
        "  %s1 = ((f32[4]), f32[4]) async-start(%p), calls=%d0\n"
        "  %s2 = ((f32[4]), f32[4]) async-start(%p), calls=%c0\n"
        "  %s3 = ((f32[4]), f32[4]) async-start(%p), calls=%cyc_a\n"
        "  %s4 = ((f32[4]), f32[4]) async-start(%p), calls=%cyc_b\n"
        "  ROOT %o = f32[4]{0} async-done(%s2)\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      _write_file(tmpdir, "module_0000.jit_train_step.after_optimizations.txt", "\n".join(parts))

      res = hlo_audit.audit_dump(tmpdir)
      self.assertEqual(res["collectives"]["all-gather"]["count"], 1 << depth)
      self.assertEqual(res["collectives"]["all-gather"]["bytes"], (1 << depth) * 16)
      self.assertEqual(res["collectives"]["all-reduce"]["count"], 1)
      self.assertEqual(res["collectives"]["all-reduce"]["bytes"], 16)
      # %cyc_a and %cyc_b each reach %rs exactly once without double-counting via cached cycle state.
      self.assertEqual(res["collectives"]["reduce-scatter"]["count"], 2)

  def test_missing_required_dumps_raises_file_not_found(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaises(FileNotFoundError):
        hlo_audit.audit_dump(tmpdir)


if __name__ == "__main__":
  unittest.main()
