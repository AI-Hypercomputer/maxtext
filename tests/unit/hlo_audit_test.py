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

"""Unit tests for the zero-dependency XLA HLO HBM, collective, and scheduling auditor."""

from contextlib import redirect_stdout
import gzip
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
        "  f_after = bf16[1,1024,1024] fusion(rs.d), kind=kLoop\n"
        f"{cp_unclosed}\n"
        "  ROOT out = bf16[1,1024,1024] add(f_after, f_after)\n"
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
      # Direct reduce-scatter-start -> update -> done with fusion AFTER done must be exposed and 1x bytes.
      self.assertEqual(res["collectives"]["reduce-scatter"]["count"], 1)
      self.assertEqual(res["collectives"]["reduce-scatter"]["bytes"], 1024 * 1024 * 2)
      self.assertEqual(res["scheduling"]["by_op"]["reduce-scatter"]["exposed_count"], 1)
      self.assertEqual(res["scheduling"]["by_op"]["reduce-scatter"]["overlapped_count"], 0)
      # Unclosed collective-permute-start must extract element index 1 (output shape), not sum input+output,
      # and be classified exposed since only a non-compute add follows before computation end.
      self.assertEqual(res["collectives"]["collective-permute"]["count"], 1)
      self.assertEqual(res["collectives"]["collective-permute"]["bytes"], 1024 * 1024 * 2)
      self.assertEqual(res["scheduling"]["by_op"]["collective-permute"]["exposed_count"], 1)
      self.assertEqual(res["scheduling"]["by_op"]["collective-permute"]["overlapped_count"], 0)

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
      # Unclosed async-start wrapping 2 all-gathers and unclosed all-reduce-start before ROOT while are overlapped.
      sched = res["scheduling"]
      self.assertEqual(sched["total_collectives"], 5)
      self.assertEqual(sched["overlapped_collectives"], 3)
      self.assertEqual(sched["exposed_collectives"], 2)
      self.assertEqual(sched["by_op"]["all-gather"]["overlapped_count"], 2)
      self.assertEqual(sched["by_op"]["all-gather"]["exposed_count"], 2)
      self.assertEqual(sched["by_op"]["all-reduce"]["overlapped_count"], 1)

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
      total_from_collectives = sum(v["count"] for v in res["collectives"].values())
      self.assertEqual(res["scheduling"]["total_collectives"], total_from_collectives)
      self.assertEqual(res["scheduling"]["exposed_collectives"], total_from_collectives)
      self.assertEqual(res["scheduling"]["by_op"]["all-gather"]["exposed_count"], 1 << depth)

  def test_missing_required_dumps_raises_file_not_found(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaises(FileNotFoundError):
        hlo_audit.audit_dump(tmpdir)

  def test_scheduling_overlap_sync_direct_async_and_multi_update_chains(self):
    """Classifies sync, direct async, SparseCore two-phase, and multi-update chains."""
    cc_ag = (
        "  ROOT %cc = bf16[256,1024,1024]{2,1,0} custom-call(%p), "
        'custom_call_target="sc_wrap", called_computations={%called_ag}'
    )
    sc_exp_start = (
        "  %sc_exp.start = ((), (), (s32[8]{0})) async-start(), "
        'async_execution_thread="sparsecore", calls=%async_ag, metadata={op_name="exp" stack_frame_id=1}'
    )
    sc_exp_upd = (
        "  %sc_exp.upd = ((bf16[1,1024,1024]{2,1,0}), bf16[256,1024,1024]{2,1,0}, (s32[8]{0})) "
        "async-update(%sc_exp.start, %p0)"
    )
    sc_ov_start = (
        "  %sc_ov.start = ((), (), (s32[8]{0})) async-start(), " 'async_execution_thread="sparsecore", calls=%async_ag'
    )
    sc_ov_upd1 = (
        "  %sc_ov.upd1 = ((bf16[1,1024,1024]{2,1,0}), bf16[256,1024,1024]{2,1,0}, (s32[8]{0})) "
        "async-update(%sc_ov.start, %p0)"
    )
    sc_ov_upd2 = (
        "  %sc_ov.upd2 = ((bf16[1,1024,1024]{2,1,0}), bf16[256,1024,1024]{2,1,0}, (s32[8]{0})) "
        "async-update(%sc_ov.upd1)"
    )
    hlo_text = f"""HloModule jit_train_step, is_scheduled=true

FileNames
  1 "maxtext/src/maxtext/layers/decoders.py"

FileLocations
  1 {{file_name_id=1 function_name_id=1 line=88 end_line=88 column=1 end_column=1}}

StackFrames
  1 {{file_location_id=1 parent_frame_id=0}}

%called_ag (p: bf16[1,1024,1024]) -> bf16[256,1024,1024] {{
  %p = bf16[1,1024,1024]{{2,1,0}} parameter(0)
  ROOT %ag = bf16[256,1024,1024]{{2,1,0}} all-gather(%p), dimensions={{0}}
}}, execution_thread="sparsecore"

%async_ag (p: bf16[1,1024,1024]) -> bf16[256,1024,1024] {{
  %p = bf16[1,1024,1024]{{2,1,0}} parameter(0)
{cc_ag}
}}, execution_thread="sparsecore"

ENTRY %main (p0: bf16[1,1024,1024], p1: bf16[256,1024,1024]) -> bf16[256,1024,1024] {{
  %p0 = bf16[1,1024,1024]{{2,1,0}} parameter(0)
  %p1 = bf16[256,1024,1024]{{2,1,0}} parameter(1)
  %ar = bf16[256,1024,1024]{{2,1,0}} all-reduce(%p1), replica_groups={{}}
  %cp.s = (bf16[256,1024,1024], bf16[256,1024,1024], u32[], u32[]) collective-permute-start(%p1)
  %bc0 = bf16[256,1024,1024]{{2,1,0}} bitcast(%p1)
  %cp.d = bf16[256,1024,1024]{{2,1,0}} collective-permute-done(%cp.s)
  %a2a.s = (bf16[256,1024,1024], bf16[256,1024,1024]) all-to-all-start(%p1)
  %f0 = bf16[256,1024,1024]{{2,1,0}} fusion(%p1), kind=kLoop
  %a2a.d = bf16[256,1024,1024]{{2,1,0}} all-to-all-done(%a2a.s)
{sc_exp_start}
  %f_before_handoff = bf16[256,1024,1024]{{2,1,0}} fusion(%p1), kind=kLoop
{sc_exp_upd}
  %bc1 = bf16[256,1024,1024]{{2,1,0}} bitcast(%f_before_handoff)
  %sc_exp.done = bf16[256,1024,1024]{{2,1,0}} async-done(%sc_exp.upd)
{sc_ov_start}
{sc_ov_upd1}
  %dot0 = bf16[256,1024,1024]{{2,1,0}} dot(%p1, %p1)
{sc_ov_upd2}
  %sc_ov.done = bf16[256,1024,1024]{{2,1,0}} async-done(%sc_ov.upd2)
  ROOT %out = bf16[256,1024,1024]{{2,1,0}} add(%sc_ov.done, %dot0)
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
      sched = res["scheduling"]
      self.assertTrue(sched["is_scheduled"])
      self.assertEqual(sched["total_collectives"], 5)
      # Overlapped: direct all-to-all + SparseCore all-gather (1-arg polling upd2 preserves handoff before dot0).
      self.assertEqual(sched["overlapped_collectives"], 2)
      # Exposed: sync all-reduce + direct collective-permute + SparseCore all-gather (fusion was before handoff).
      self.assertEqual(sched["exposed_collectives"], 3)
      self.assertAlmostEqual(sched["overlap_ratio_by_bytes"], 0.4, places=3)
      self.assertEqual(sched["by_op"]["all-gather"]["overlapped_count"], 1)
      self.assertEqual(sched["by_op"]["all-gather"]["exposed_count"], 1)
      self.assertIn("sparsecore", sched["by_op"]["all-gather"]["threads"])
      self.assertEqual(sched["by_op"]["all-to-all"]["overlapped_count"], 1)
      self.assertEqual(sched["by_op"]["collective-permute"]["exposed_count"], 1)
      self.assertEqual(sched["by_op"]["all-reduce"]["exposed_count"], 1)
      mfu_recs = [r for r in res["recommendations"] if r["kind"] == "SPEED_MFU"]
      self.assertEqual(len(mfu_recs), 1)
      self.assertIn("Exposed collectives on critical path", mfu_recs[0]["title"])
      md = hlo_audit.format_inspect_markdown(res, "sched_test")
      self.assertIn("### Collective Scheduling (Exposed vs. Overlapped)", md)
      self.assertIn("40.0% overlapped by bytes", md)

  def test_scheduling_unscheduled_hlo_and_hinted_lhs_fallback_priority(self):
    """Prioritizes module_hint LHS dump over unhinted other module and guards unscheduled HLO."""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0001.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 1073741824 (1.00GiB)\n",
      )
      # Unrelated jit_init after_optimizations must NOT shadow hinted jit_train_step LHS dump.
      _write_file(
          tmpdir,
          "module_0000.jit_init.after_optimizations.txt",
          "HloModule jit_init, is_scheduled=true\nENTRY %main () -> () { ROOT %t = () tuple() }\n",
      )
      _write_file(
          tmpdir,
          "module_0001.jit_train_step.after_latency_hiding_scheduler.txt",
          """HloModule jit_train_step, is_scheduled=false

ENTRY %main (p0: bf16[1024,1024]) -> bf16[1024,1024] {
  %p0 = bf16[1024,1024]{1,0} parameter(0)
  ROOT %ar = bf16[1024,1024]{1,0} all-reduce(%p0), replica_groups={}
}
""",
      )

      res = hlo_audit.audit_dump(tmpdir, module_hint="jit_train_step")
      self.assertEqual(res["hlo_file"], "module_0001.jit_train_step.after_latency_hiding_scheduler.txt")
      self.assertFalse(res["scheduling"]["is_scheduled"])
      self.assertIsNone(res["scheduling"]["exposed_collectives"])
      self.assertIsNone(res["scheduling"]["overlap_ratio_by_bytes"])
      self.assertIsNone(res["scheduling"]["by_op"]["all-reduce"]["exposed_count"])
      self.assertIsNone(res["scheduling"]["by_op"]["all-reduce"]["overlapped_count"])
      self.assertIsNone(res["scheduling"]["by_op"]["all-reduce"]["threads"]["main"]["exposed_count"])
      md = hlo_audit.format_inspect_markdown(res, "unsched")
      self.assertIn("does not have `is_scheduled=true`", md)

  def test_diff_scheduling_exposed_deltas_and_unscheduled_skip(self):
    """Diff reports exposed collective deltas when scheduled and notes skip when unscheduled."""
    with (
        tempfile.TemporaryDirectory() as dir_a,
        tempfile.TemporaryDirectory() as dir_b,
        tempfile.TemporaryDirectory() as dir_unsched,
    ):
      for d in (dir_a, dir_b, dir_unsched):
        _write_file(
            d,
            "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
            "Memory Space: default (color=0)\nTotal bytes: 10737418240 (10.00GiB)\n",
        )
      _write_file(
          dir_a,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: bf16[256,1024,1024]) -> bf16[256,1024,1024] {
  %p0 = bf16[256,1024,1024]{2,1,0} parameter(0)
  %cp.s = (bf16[256,1024,1024], bf16[256,1024,1024], u32[], u32[]) collective-permute-start(%p0)
  ROOT %cp.d = bf16[256,1024,1024]{2,1,0} collective-permute-done(%cp.s)
}
""",
      )
      _write_file(
          dir_b,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=true

ENTRY %main (p0: bf16[256,1024,1024]) -> bf16[256,1024,1024] {
  %p0 = bf16[256,1024,1024]{2,1,0} parameter(0)
  %cp.s = (bf16[256,1024,1024], bf16[256,1024,1024], u32[], u32[]) collective-permute-start(%p0)
  %f0 = bf16[256,1024,1024]{2,1,0} fusion(%p0), kind=kLoop
  ROOT %cp.d = bf16[256,1024,1024]{2,1,0} collective-permute-done(%cp.s)
}
""",
      )
      _write_file(
          dir_unsched,
          "module_0000.jit_train_step.after_optimizations.txt",
          """HloModule jit_train_step, is_scheduled=false

ENTRY %main (p0: bf16[256,1024,1024]) -> bf16[256,1024,1024] {
  %p0 = bf16[256,1024,1024]{2,1,0} parameter(0)
  ROOT %ar = bf16[256,1024,1024]{2,1,0} all-reduce(%p0), replica_groups={}
}
""",
      )

      ra = hlo_audit.audit_dump(dir_a)
      rb = hlo_audit.audit_dump(dir_b)
      ru = hlo_audit.audit_dump(dir_unsched)
      diff_obj = hlo_audit.diff_audits(ra, rb, "Exposed", "Overlapped")
      ds = diff_obj["delta_scheduling"]
      self.assertTrue(ds["both_scheduled"])
      self.assertEqual(ds["delta_exposed_collectives"], -1)
      self.assertAlmostEqual(ds["delta_exposed_gib"], -0.5, places=3)
      self.assertAlmostEqual(ds["delta_overlapped_gib"], 0.5, places=3)
      md = hlo_audit.format_diff_markdown(diff_obj)
      self.assertIn("### Scheduling Overlap Deltas (Exposed Collectives)", md)
      self.assertIn("`collective-permute` exposed", md)

      diff_unsched = hlo_audit.diff_audits(ra, ru, "Sched", "Unsched")
      self.assertFalse(diff_unsched["delta_scheduling"]["both_scheduled"])
      md_unsched = hlo_audit.format_diff_markdown(diff_unsched)
      self.assertIn("Skipped:", md_unsched)

  def test_real_xla_lhs_filenames_and_preparation_exclusion(self):
    """Pairs real per-pass XLA LHS dumps with memory reports and ignores lhs-preparation."""
    min_sched_hlo = (
        "HloModule jit_train_step, is_scheduled=true\n"
        "ENTRY %main (p0: bf16[1024,1024]) -> bf16[1024,1024] {\n"
        "  %p0 = bf16[1024,1024]{1,0} parameter(0)\n"
        "  ROOT %ar = bf16[1024,1024]{1,0} all-reduce(%p0), replica_groups={}\n"
        "}\n"
    )
    unsched_prep_hlo = "HloModule jit_train_step, is_scheduled=false\nENTRY %main () -> () { ROOT %t = () tuple() }\n"

    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 2147483648 (2.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.0005.tpu_pipeline.after_latency-hiding-scheduler-preparation"
          ".before_latency-hiding-scheduler.txt",
          unsched_prep_hlo,
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.0007.async_scheduling.after_latency-hiding-scheduler"
          ".before_layout-assignment.txt",
          unsched_prep_hlo,
      )
      sc_lhs = "module_0000.jit_train_step.0008.tpu_pipeline.after_sparsecore-latency-hiding-scheduler.before_post.txt"
      _write_file(tmpdir, sc_lhs, min_sched_hlo)
      res = hlo_audit.audit_dump(tmpdir)
      self.assertEqual(res["hlo_file"], sc_lhs)
      self.assertTrue(res["scheduling"]["is_scheduled"])

    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 2147483648 (2.00GiB)\n",
      )
      ilp_lhs = "module_0000.jit_train_step.0009.xla.after_ilp_latency_hiding_scheduler.before_end.txt"
      _write_file(tmpdir, ilp_lhs, min_sched_hlo)
      res = hlo_audit.audit_dump(tmpdir)
      self.assertEqual(res["hlo_file"], ilp_lhs)
      self.assertTrue(res["scheduling"]["is_scheduled"])

    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 2147483648 (2.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.0005.tpu_pipeline.after_latency-hiding-scheduler-preparation"
          ".before_latency-hiding-scheduler.txt",
          unsched_prep_hlo,
      )
      with self.assertRaises(FileNotFoundError):
        hlo_audit.audit_dump(tmpdir)

  def test_noncompute_custom_calls_stay_exposed_and_thread_fallbacks(self):
    """Keeps bookkeeping custom-calls exposed, attributes non-main threads, and formats counts."""
    hlo_text = """HloModule jit_train_step, is_scheduled=true

%sc_multi (x: bf16[256,1024,1024]) -> bf16[256,1024,1024] {
  %x = bf16[256,1024,1024]{2,1,0} parameter(0)
  %ar = bf16[256,1024,1024]{2,1,0} all-reduce(%x), replica_groups={}
  ROOT %rs = bf16[256,1024,1024]{2,1,0} reduce-scatter(%ar), dimensions={0}
}, execution_thread="sparsecore"

%sync_helper (x: bf16[1,1024,1024]) -> bf16[256,1024,1024] {
  %x = bf16[1,1024,1024]{2,1,0} parameter(0)
  %cb = bf16[1,1024,1024]{2,1,0} collective-broadcast(%x), replica_groups={}
  %d.s = (bf16[1,1024,1024], bf16[256,1024,1024]) all-gather-start(%cb), dimensions={0}
  ROOT %d.d = bf16[256,1024,1024]{2,1,0} all-gather-done(%d.s)
}, execution_thread="custom_thread"

%leaf_cp (x: bf16[128,1024,1024]) -> bf16[128,1024,1024] {
  %x = bf16[128,1024,1024]{2,1,0} parameter(0)
  ROOT %cp = bf16[128,1024,1024]{2,1,0} collective-permute(%x)
}

%dup_wrap (x: bf16[128,1024,1024]) -> bf16[128,1024,1024] {
  %x = bf16[128,1024,1024]{2,1,0} parameter(0)
  %c1 = bf16[128,1024,1024]{2,1,0} call(%x), to_apply=%leaf_cp
  ROOT %c2 = bf16[128,1024,1024]{2,1,0} call(%c1), to_apply=%leaf_cp
}

ENTRY %main (p0: bf16[1,1024,1024], p1: bf16[256,1024,1024], p2: bf16[128,1024,1024]) -> bf16[256,1024,1024] {
  %p0 = bf16[1,1024,1024]{2,1,0} parameter(0)
  %p1 = bf16[256,1024,1024]{2,1,0} parameter(1)
  %p2 = bf16[128,1024,1024]{2,1,0} parameter(2)
  %ag.s = (bf16[1,1024,1024], bf16[256,1024,1024]) all-gather-start(%p0), dimensions={0}
  %alloc = bf16[1,1024,1024]{2,1,0} custom-call(), custom_call_target="AllocateBuffer"
  %pin = bf16[1,1024,1024]{2,1,0} custom-call(%alloc), custom_call_target="Pin"
  %ag.d = bf16[256,1024,1024]{2,1,0} all-gather-done(%ag.s)
  %sc.s = ((bf16[256,1024,1024]{2,1,0}), bf16[256,1024,1024]{2,1,0}, (s32[8]{0})) async-start(%p1), calls=%sc_multi
  %splash = bf16[256,1024,1024]{2,1,0} custom-call(%p1), custom_call_target="splash_attention"
  %sc.d = bf16[256,1024,1024]{2,1,0} async-done(%sc.s)
  %dup.s = ((bf16[128,1024,1024]{2,1,0}), bf16[128,1024,1024]{2,1,0}, u32[]) async-start(%p2), calls=%dup_wrap
  %dup.d = bf16[128,1024,1024]{2,1,0} async-done(%dup.s)
  ROOT %sync_call = bf16[256,1024,1024]{2,1,0} call(%p0), to_apply=%sync_helper
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 10737418240 (10.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.0007.async_scheduling.after_latency-hiding-scheduler.txt",
          hlo_text,
      )
      res = hlo_audit.audit_dump(tmpdir)
      sched = res["scheduling"]
      # 1 exposed direct all-gather (AllocateBuffer+Pin ignored), 2 overlapped in %sc_multi,
      # 2 exposed via %dup_wrap (x2), and 2 exposed in %sync_helper (cb + direct ag).
      self.assertEqual(sched["total_collectives"], 7)
      self.assertEqual(sched["overlapped_collectives"], 2)
      self.assertEqual(sched["exposed_collectives"], 5)
      self.assertEqual(sched["by_op"]["all-reduce"]["overlapped_count"], 1)
      self.assertIn("sparsecore", sched["by_op"]["all-reduce"]["threads"])
      self.assertEqual(sched["by_op"]["reduce-scatter"]["overlapped_count"], 1)
      self.assertIn("sparsecore", sched["by_op"]["reduce-scatter"]["threads"])
      self.assertEqual(sched["by_op"]["all-gather"]["exposed_count"], 2)
      self.assertIn("main", sched["by_op"]["all-gather"]["threads"])
      self.assertIn("custom_thread", sched["by_op"]["all-gather"]["threads"])
      self.assertIn("custom_thread", sched["by_op"]["collective-broadcast"]["threads"])
      self.assertEqual(sched["by_op"]["collective-permute"]["exposed_count"], 2)
      md = hlo_audit.format_inspect_markdown(res, "custom_call_threads")
      self.assertIn("`collective-permute` 512.0 MiB (256.0 MiB x2)", md)

  def test_interleaved_collectives_commented_update_and_multiplied_rec(self):
    """Tracks interleaved same-op ops, commented/2-arg async-updates, bare custom-calls, and count>1 rec sizes."""
    hlo_text = """HloModule jit_train_step, is_scheduled=true

%fused_add (a: bf16[8,8], b: bf16[8,8]) -> bf16[8,8] {
  %a = bf16[8,8]{1,0} parameter(0)
  %b = bf16[8,8]{1,0} parameter(1)
  ROOT %add = bf16[8,8]{1,0} add(%a, %b)
}

%async_ag (x: bf16[1,8]) -> bf16[8,8] {
  %x = bf16[1,8]{1,0} parameter(0)
  ROOT %ag = bf16[8,8]{1,0} all-gather(%x), dimensions={0}
}

%async_rs (x: bf16[8]) -> bf16[8] {
  %x = bf16[8]{0} parameter(0)
  ROOT %rs = bf16[8]{0} reduce-scatter(%x), dimensions={0}
}

%leaf_cp (x: bf16[150,1024,1024]) -> bf16[150,1024,1024] {
  %x = bf16[150,1024,1024]{2,1,0} parameter(0)
  ROOT %cp = bf16[150,1024,1024]{2,1,0} collective-permute(%x)
}

%dup_wrap (x: bf16[150,1024,1024]) -> bf16[150,1024,1024] {
  %x = bf16[150,1024,1024]{2,1,0} parameter(0)
  %c1 = bf16[150,1024,1024]{2,1,0} call(%x), to_apply=%leaf_cp
  ROOT %c2 = bf16[150,1024,1024]{2,1,0} call(%c1), to_apply=%leaf_cp
}

ENTRY %main (p0: bf16[1,8], p1: bf16[150,1024,1024], p2: bf16[8]) -> bf16[150,1024,1024] {
  %p0 = bf16[1,8]{1,0} parameter(0)
  %p1 = bf16[150,1024,1024]{2,1,0} parameter(1)
  %p2 = bf16[8]{0} parameter(2)
  %ag1.s = (bf16[1,8], bf16[8,8]) all-gather-start(%p0), dimensions={0}
  %ag2.s = (bf16[1,8], bf16[8,8]) all-gather-start(%p0), dimensions={0}
  %ag1.d = bf16[8,8]{1,0} all-gather-done(%ag1.s)
  %dot0 = bf16[8,8]{1,0} dot(%ag1.d, %ag1.d), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %ag2.d = bf16[8,8]{1,0} all-gather-done(%ag2.s)
  %u1.s = ((bf16[1,8]), bf16[8,8], u32[]) async-start(%p0), calls=%async_ag
  %u2.s = ((bf16[1,8]), bf16[8,8], u32[]) async-start(%p0), calls=%async_ag
  %u2.d = bf16[8,8]{1,0} async-done(%u2.s)
  %f0 = bf16[8,8]{1,0} fusion(%dot0, %u2.d), kind=kLoop, calls=%fused_add
  %u1.u = (bf16[1,8]) async-update(/*, x */ (bf16[1,8]) %u1.s /*, z */), metadata={op_type="a", op_name="b"}
  %u1.d = bf16[8,8]{1,0} async-done(%u1.u)
  %u_cc.s = ((bf16[1,8]), bf16[8,8], u32[]) async-start(%p0), calls=%async_ag
  %bare_cc = bf16[8,8]{1,0} custom-call(%p0)
  %u_cc.d = bf16[8,8]{1,0} async-done(%u_cc.s)
  %u2t.s = ((bf16[8]), bf16[8], u32[]) async-start(%p2), calls=%async_rs
  %dot_pre = bf16[8,8]{1,0} dot(%ag2.d, %ag2.d), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %u2t.u = ((bf16[8]), bf16[8]) async-update(/* (x */ ((bf16[8]), bf16[8]) %u2t.s /*, z */, bf16[8,8] %dot_pre)
  %u2t.d = bf16[8]{0} async-done(%u2t.u)
  %dup.s = ((bf16[150,1024,1024]{2,1,0}), bf16[150,1024,1024]{2,1,0}, u32[]) async-start(%p1), calls=%dup_wrap
  ROOT %dup.d = bf16[150,1024,1024]{2,1,0} async-done(%dup.s)
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.after_optimizations-memory-usage-report.txt",
          "Memory Space: default (color=0)\nTotal bytes: 10737418240 (10.00GiB)\n",
      )
      _write_file(
          tmpdir,
          "module_0000.jit_train_step.0007.async_scheduling.after_latency-hiding-scheduler.txt",
          hlo_text,
      )
      res = hlo_audit.audit_dump(tmpdir)
      sched = res["scheduling"]
      self.assertEqual(sched["total_collectives"], 8)
      self.assertEqual(sched["overlapped_collectives"], 3)
      self.assertEqual(sched["exposed_collectives"], 5)
      self.assertEqual(sched["by_op"]["all-gather"]["overlapped_count"], 3)
      self.assertEqual(sched["by_op"]["all-gather"]["exposed_count"], 2)
      self.assertEqual(sched["by_op"]["reduce-scatter"]["overlapped_count"], 0)
      self.assertEqual(sched["by_op"]["reduce-scatter"]["exposed_count"], 1)
      self.assertEqual(sched["by_op"]["collective-permute"]["exposed_count"], 2)
      mfu_recs = [r for r in res["recommendations"] if r["kind"] == "SPEED_MFU"]
      self.assertEqual(len(mfu_recs), 1)
      self.assertIn("600.0 MiB (300.0 MiB x2)", mfu_recs[0]["action"])
      md = hlo_audit.format_inspect_markdown(res, "interleaved_commented")
      self.assertIn("`collective-permute` 600.0 MiB (300.0 MiB x2)", md)


_SC_ND = (
    '{"device_type":"DEVICE_TYPE_SPARSECORE","ici_strategy_config":'
    '{"r":["ICI_RING_DIM_X_MESH","ICI_RING_DIM_Y_MESH"]}}'
)
_SC_1D = '{"device_type":"DEVICE_TYPE_SPARSECORE","ici_strategy_config":{"ring_type":"UNIDIR"}}'


def _hlo(body: str, header: str = "") -> str:
  return f"HloModule jit_train_step, is_scheduled=true\n{header}\nENTRY %main (p: bf16[2048,2048]) -> () {{\n{body}}}\n"


class CrossScaleDiffTest(unittest.TestCase):

  def test_equivalent_via_stack_frame_and_global_shape_gzip(self):
    """Renamed op_name aligns by StackFrames; metadata-free reduce-scatter aligns by global shape."""
    header = (
        'FileNames\n  1 "maxtext/layers/linears.py"\n'
        "FileLocations\n  1 {file_name_id=1 function_name_id=1 line=523}\n"
        "StackFrames\n  7 {file_location_id=1 parent_frame_id=0}\n"
    )

    def body(n: int, op_name: str) -> str:
      mesh = f"replica_groups=mesh['fsdp'={n}] {{'fsdp'}}"
      return (
          "  %p = bf16[2048,2048]{1,0} parameter(0)\n"
          f'  %ag = bf16[2048,2048]{{1,0}} all-gather(%p), {mesh}, metadata={{op_name="{op_name}" stack_frame_id=7}}, '
          f"backend_config={_SC_ND}\n"
          f"  ROOT %rs = bf16[{2048 // n},2048]{{1,0}} reduce-scatter(%p), dimensions={{0}}, {mesh}, "
          f"backend_config={_SC_ND}\n"
      )

    with tempfile.TemporaryDirectory() as tmpdir:
      ref_p, tgt_p = os.path.join(tmpdir, "ref.hlo.gz"), os.path.join(tmpdir, "tgt.hlo.gz")
      with gzip.open(ref_p, "wt") as f:
        f.write(_hlo(body(16, "ag_16d"), header))
      with gzip.open(tgt_p, "wt") as f:
        f.write(_hlo(body(128, "ag_128d"), header))
      res = hlo_audit.diff_cross_scale(ref_p, tgt_p)
    self.assertEqual(res["status"], "EQUIVALENT")
    self.assertEqual(res["matched_by"], {"op_name": 0, "source": 1, "global_shape": 1})

  def test_regressions_permute_surge_and_combined_tuple_slots(self):
    """Flags SC->TC, ND->1D, RS->AR byte amplification, and permute surge; unpacks tuple slots."""
    ref = _hlo(
        "  %p = bf16[2048,2048]{1,0} parameter(0)\n"
        f'  %ag = bf16[2048,2048]{{1,0}} all-gather(%p), metadata={{op_name="qkv"}}, backend_config={_SC_ND}\n'
        f"  %rs1 = bf16[128,2048]{{1,0}} reduce-scatter(%p), dimensions={{0}}, replica_groups=[1,16]<=[16], "
        f'metadata={{op_name="up"}}, backend_config={_SC_ND}\n'
        f"  %rs2 = bf16[128,2048]{{1,0}} reduce-scatter(%p), dimensions={{0}}, replica_groups=[1,16]<=[16], "
        f'metadata={{op_name="down"}}, backend_config={_SC_1D}\n'
        f'  %a = bf16[64]{{0}} all-gather(%p), metadata={{op_name="a"}}, backend_config={_SC_ND}\n'
        f'  ROOT %b = bf16[32]{{0}} all-gather(%p), metadata={{op_name="b"}}, backend_config={_SC_ND}\n'
    )
    permutes = "".join(f"  %cp{i} = bf16[8,8]{{1,0}} collective-permute(%p)\n" for i in range(6))
    tgt = _hlo(
        "  %p = bf16[2048,2048]{1,0} parameter(0)\n"
        '  %ag = bf16[2048,2048]{1,0} all-gather(%p), metadata={op_name="qkv"}\n'
        f"  %rs1 = bf16[128,2048]{{1,0}} reduce-scatter(%p), dimensions={{0}}, replica_groups=[1,16]<=[16], "
        f'metadata={{op_name="up"}}, backend_config={_SC_1D}\n'
        f'  %ar2 = bf16[2048,2048]{{1,0}} all-reduce(%p), metadata={{op_name="down"}}, backend_config={_SC_ND}\n'
        f"  %ab = (bf16[64]{{0}}, bf16[32]{{0}}) all-gather(%p, %p), backend_config={_SC_ND}\n"
        '  %g0 = bf16[64]{0} get-tuple-element(%ab), index=0, metadata={op_name="a"}\n'
        '  ROOT %g1 = bf16[32]{0} get-tuple-element(%ab), index=1, metadata={op_name="b"}\n' + permutes
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      res = hlo_audit.diff_cross_scale(_write_file(tmpdir, "r.txt", ref), _write_file(tmpdir, "t.txt", tgt))
    self.assertEqual(res["status"], "LOWERING_REGRESSION")
    self.assertTrue(res["permute_surge"])
    self.assertEqual(res["matched_by"]["op_name"], 5)
    reasons = {r["site"]: r["reasons"] for r in res["regressions"]}
    self.assertEqual(
        reasons,
        {
            "qkv": ["ENGINE_DOWNGRADE"],
            "up": ["SCHEDULE_DOWNGRADE"],
            "down": ["BYTE_AMPLIFICATION(16.0x)"],
        },
    )
    self.assertEqual(res["ref_summary"], {"sparsecore": 5, "tensorcore": 0, "collective_permute": 0})
    self.assertEqual(res["target_summary"], {"sparsecore": 4, "tensorcore": 7, "collective_permute": 6})

  def test_sparsecore_execution_thread_and_permute_surge_alone(self):
    """SparseCore comes from the async computation's thread; a permute surge alone is a regression."""
    ag = 'all-gather(%p), dimensions={0}, metadata={op_name="qkv"}'
    sc_ref = (
        "HloModule jit_train_step, is_scheduled=true\n\n"
        "%async_ag (p: bf16[2048,2048]) -> bf16[2048,2048] {\n"
        "  %p = bf16[2048,2048]{1,0} parameter(0)\n"
        f"  ROOT %ag = bf16[2048,2048]{{1,0}} {ag}\n"
        '}, execution_thread="sparsecore"\n\n'
        "ENTRY %main (p: bf16[2048,2048]) -> bf16[2048,2048] {\n"
        "  %p = bf16[2048,2048]{1,0} parameter(0)\n"
        "  %s = ((bf16[2048,2048]{1,0}), bf16[2048,2048]{1,0}) async-start(%p), calls=%async_ag\n"
        "  ROOT %d = bf16[2048,2048]{1,0} async-done(%s)\n"
        "}\n"
    )

    def tc(n_permutes: int) -> str:
      permutes = "".join(f"  %cp{i} = bf16[8,8]{{1,0}} collective-permute(%p)\n" for i in range(n_permutes))
      return _hlo("  %p = bf16[2048,2048]{1,0} parameter(0)\n" + permutes + f"  ROOT %ag = bf16[2048,2048]{{1,0}} {ag}\n")

    with tempfile.TemporaryDirectory() as tmpdir:
      sc_p = _write_file(tmpdir, "sc.txt", sc_ref)
      tc_p = _write_file(tmpdir, "tc.txt", tc(0))
      engine = hlo_audit.diff_cross_scale(sc_p, _write_file(tmpdir, "tc4.txt", tc(4)))
      below = hlo_audit.diff_cross_scale(tc_p, _write_file(tmpdir, "tc4b.txt", tc(4)))
      surge = hlo_audit.diff_cross_scale(tc_p, _write_file(tmpdir, "tc5.txt", tc(5)))

    self.assertEqual(engine["ref_summary"], {"sparsecore": 1, "tensorcore": 0, "collective_permute": 0})
    self.assertEqual(engine["target_summary"], {"sparsecore": 0, "tensorcore": 5, "collective_permute": 4})
    self.assertFalse(engine["permute_surge"])
    self.assertEqual([r["reasons"] for r in engine["regressions"]], [["ENGINE_DOWNGRADE"]])
    self.assertEqual(engine["status"], "LOWERING_REGRESSION")

    self.assertFalse(below["permute_surge"])
    self.assertEqual(below["status"], "EQUIVALENT")

    self.assertTrue(surge["permute_surge"])
    self.assertEqual(surge["regressions"], [])
    self.assertEqual(surge["alignment_coverage"], 1.0)
    self.assertEqual(surge["status"], "LOWERING_REGRESSION")

  def test_cli_insufficient_coverage_exit_code(self):
    """Unaligned sites return INSUFFICIENT_COVERAGE with exit code 1 from dump directories."""
    with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
      for d, name, n in ((dir_a, "site_a", 512), (dir_b, "site_b", 256)):
        _write_file(
            d,
            "module_0000.jit_train_step.after_optimizations.txt",
            _hlo(f'  ROOT %ag = bf16[{n}]{{0}} all-gather(%p), metadata={{op_name="{name}"}}\n'),
        )
      buf = io.StringIO()
      with redirect_stdout(buf):
        rc = hlo_audit.main(["diff", dir_a, dir_b, "--cross-scale", "--json"])
    self.assertEqual(rc, 1)
    self.assertEqual(json.loads(buf.getvalue())["status"], "INSUFFICIENT_COVERAGE")


if __name__ == "__main__":
  unittest.main()
