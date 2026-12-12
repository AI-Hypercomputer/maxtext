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


if __name__ == "__main__":
  unittest.main()
