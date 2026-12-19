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

# Ported tooling; these checks are not yet addressed in this file.
# pylint: disable=unused-variable

"""Fast self-tests of the gates and tools (no Lean, no ML stack). Run: make selftest."""

import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "checkers"))

import ltv  # noqa: E402
from gates import blindness, citations, coverage, hygiene, premise_audit, schema  # noqa: E402
import mutants  # noqa: E402
import make_report  # noqa: E402
import permalinks  # noqa: E402
import replay  # noqa: E402


def write(path, text):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    f.write(text)
  return path


class TmpCase(unittest.TestCase):

  def setUp(self):
    self.d = tempfile.mkdtemp(prefix="ltv_test_")

  def tearDown(self):
    shutil.rmtree(self.d, ignore_errors=True)


class CitationTest(TmpCase):

  def setUp(self):
    super().setUp()
    hf = write(
        os.path.join(self.d, "sources", "hf", "pkg", "model.py"), "a = 1\n\nclass M:\n  def f(self):\n    return 2\n"
    )
    mt = write(os.path.join(self.d, "sources", "mt", "src", "layer.py"), "x = 1\ny = 2\n")
    self.cfg = {
        "sources": [
            {"side": "hf", "path": "pkg/model.py", "blob": ltv.git_blob_sha(hf), "repo": "o/r", "commit": "c"},
            {"side": "mt", "path": "src/layer.py", "blob": ltv.git_blob_sha(mt), "repo": "o/m", "commit": "d"},
        ]
    }
    self.idx = citations.source_index(self.cfg, self.d)

  def check(self, body, side="hf"):
    return citations.check(write(os.path.join(self.d, "X.lean"), body), side, self.idx)[0]

  def test_good(self):
    self.assertEqual(self.check("/-- does f: pkg/model.py:3-5, :1 -/\ndef f := 1\n"), [])

  def test_missing_docstring(self):
    self.assertTrue(any("no docstring" in f for f in self.check("def f := 1\n")))

  def test_other_side(self):
    self.assertTrue(any("other side" in f for f in self.check("/-- src/layer.py:1 -/\ndef f := 1\n")))

  def test_out_of_range_and_blank(self):
    self.assertTrue(any("outside the file" in f for f in self.check("/-- pkg/model.py:3-99 -/\ndef f := 1\n")))
    self.assertTrue(any("blank" in f for f in self.check("/-- pkg/model.py:2 -/\ndef f := 1\n")))

  def test_pins(self):
    self.assertEqual(citations.verify_pins(self.cfg, self.d), [])
    os.chmod(os.path.join(self.d, "sources", "hf", "pkg", "model.py"), 0o644)
    write(os.path.join(self.d, "sources", "hf", "pkg", "model.py"), "changed\n")
    self.assertTrue(citations.verify_pins(self.cfg, self.d))

  def test_call_site_cover(self):
    lf = write(os.path.join(self.d, "Y.lean"), "/-- pkg/model.py:3-5 -/\ndef f := 1\n")
    dc = citations.decl_citations(lf)
    self.assertTrue(citations.covers(dc["f"], "pkg/model.py", 4))
    self.assertFalse(citations.covers(dc["f"], "pkg/model.py", 1))


class BlindnessTest(TmpCase):

  def test_tool_log(self):
    log = write(
        os.path.join(self.d, "log.jsonl"),
        "\n".join(
            [
                json.dumps({"tool_calls": [{"name": "read_file", "args": {"Path": "/w/sources/hf/a.py"}}]}),
                json.dumps(
                    {"tool_calls": [{"name": "write_file", "args": {"Path": "/w/out/HF.lean", "Content": "src/maxtext"}}]}
                ),
            ]
        )
        + "\n",
    )
    f, n = blindness.check_tool_log(log, ["/other/sources/mt"], [r"src/maxtext"])
    self.assertEqual((f, n), ([], 2))
    write(log, json.dumps({"tool_calls": [{"name": "run_command", "args": {"CommandLine": "grep x src/maxtext/a.py"}}]}))
    self.assertTrue(blindness.check_tool_log(log, [], [r"src/maxtext"])[0])
    write(log, json.dumps({"tool": "read", "args": {"path": "/other/sources/mt/x.py"}}))
    self.assertTrue(blindness.check_tool_log(log, ["/other/sources/mt"], [])[0])

  def test_confinement(self):
    log = write(
        os.path.join(self.d, "log.jsonl"),
        "\n".join(
            [
                json.dumps(
                    {
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": "cat /srv/u/ws/a.lean && ls /tmp/x"}}
                        ]
                    }
                ),
                json.dumps(
                    {
                        "tool_calls": [
                            {
                                "name": "run_command",
                                "args": {
                                    "CommandLine": "python3 /srv/u/repo/workflow/driver.py selfcheck --run /srv/u/run"
                                },
                            }
                        ]
                    }
                ),
            ]
        )
        + "\n",
    )
    ok = blindness.check_confinement(log, ["/srv/u/ws", "/tmp"], ["/srv/u/repo/workflow/driver.py", "/srv/u/run"])
    self.assertEqual(ok, [])
    write(log, json.dumps({"tool_calls": [{"name": "run_command", "args": {"CommandLine": "ls /srv/u/repo/examples"}}]}))
    self.assertTrue(blindness.check_confinement(log, ["/srv/u/ws"], ["/srv/u/repo/workflow/driver.py"]))

  def test_missing_log(self):
    self.assertTrue(blindness.check_tool_log(os.path.join(self.d, "none"), [], [])[0])

  def test_workspace(self):
    ws = os.path.join(self.d, "ws")
    write(os.path.join(ws, "sources", "hf", "a.py"), "ok\n")
    os.makedirs(os.path.join(ws, "out"))
    _, lines = ltv.sha256_tree(ws, exclude=("out", "MANIFEST.sha256"))
    write(os.path.join(ws, "MANIFEST.sha256"), "\n".join(lines) + "\n")
    forbidden = write(os.path.join(self.d, "mt", "b.py"), "secret\n")
    blobs = blindness.blobs_under([os.path.dirname(forbidden)])
    self.assertEqual(blindness.check_workspace(ws, blobs), [])
    write(os.path.join(ws, "out", "copy.py"), "secret\n")
    self.assertTrue(any("forbidden source" in f for f in blindness.check_workspace(ws, blobs)))
    os.remove(os.path.join(ws, "out", "copy.py"))
    write(os.path.join(ws, "extra.txt"), "x")
    self.assertTrue(any("not placed" in f for f in blindness.check_workspace(ws, blobs)))


class PremiseAuditTest(unittest.TestCase):

  def test_classify(self):
    self.assertEqual(premise_audit.classify("∀ (z : α), P.actA z = P.actB z")[1], "EQUATES_PRIMITIVES")
    self.assertEqual(premise_audit.classify("P.round x = x")[1], "PRIMITIVE_PREMISE")
    self.assertEqual(premise_audit.classify("∀ (z : Nat), z < 200 → P.round (z - 100) = z - 100")[1], "PRIMITIVE_PREMISE")
    f, _ = premise_audit.audit(
        "info: PREMISE\tStmt.u\tEq\t0C\tc = cfgBig\ninfo: CONCLUSION\tStmt.u\tmt x = hf x", {"Iface.CfgMatch"}, ["Stmt.u"]
    )
    self.assertTrue(any("FIXED_CONSTANT" in x for x in f))
    self.assertEqual(premise_audit.classify("n < 5")[1], "FIXED_LITERALS")
    self.assertEqual(premise_audit.classify("b < c.nb"), ("INFO", "RANGE_GUARD"))

  def test_audit(self):
    out = "\n".join(
        [
            "info: PREMISE\tStmt.u\tIface.CfgMatch\t0\tCfgMatch c",
            "info: PREMISE\tStmt.u\t_\t0\t∀ (z : α), P.f z = P.g z",
            "info: CONCLUSION\tStmt.u\tmt P c (copy c W) x = hf P c W x",
        ]
    )
    f, rep = premise_audit.audit(out, {"Iface.CfgMatch"}, ["Stmt.u"])
    self.assertEqual(len(f), 1)
    self.assertIn("EQUATES_PRIMITIVES", f[0])
    out2 = "info: PREMISE\tStmt.u\tIface.CfgMatch\t1\tCfgMatch (hf ...)\ninfo: CONCLUSION\tStmt.u\ta = a"
    f2, _ = premise_audit.audit(out2, {"Iface.CfgMatch"}, ["Stmt.u"])
    self.assertTrue(any("ASSUMED_MODEL_FACT" in x for x in f2))
    self.assertTrue(any("reflexive" in x for x in f2))

  def test_docstrings_with_attributes(self):
    src = "/-- foo.py:1-2 -/\n@[inline]\n@[simp]\ndef f (x : Nat) := x\n"
    decls = citations.docstrings_before_decls(src)
    self.assertEqual(len(decls), 1)
    self.assertEqual(decls[0][1], "f")
    self.assertIn("foo.py:1-2", decls[0][2])


class CoverageHygieneSchemaTest(TmpCase):

  def test_coverage(self):
    p = write(
        os.path.join(self.d, "C.tsv"),
        "unit\tcomponent\tinput_path\tstatus\tevidence\nu\tc\tp\tTODO\t\n" "v\tc\tp\tOUT_OF_SCOPE\t\n",
    )
    f, _ = coverage.check(p)
    self.assertEqual(len(f), 1)  # OUT_OF_SCOPE without reason
    f, _ = coverage.check(p, final=True)
    self.assertEqual(len(f), 2)

  def test_hygiene(self):
    p = write(os.path.join(self.d, "A.lean"), "theorem t : True := by\n  sorry\naxiom bad : False\n")
    self.assertEqual(len(hygiene.check_sources([p])), 2)
    f, ax = hygiene.check_axioms(
        "'a' depends on axioms: [propext, sorryAx]\n'b' does not depend on any axioms\n", require=["b", "c"]
    )
    self.assertEqual(len(f), 2)
    self.assertEqual(ax["b"], [])

  def test_schema(self):
    self.assertTrue(schema.scope({}))
    self.assertEqual(schema.outcome({"u": {"status": "proved", "theorem": "Proofs.t"}}, ["u"]), [])
    self.assertTrue(
        schema.triage(
            {"items": [{"unit": "u", "goal": "g", "class": "real_difference", "explanation": "", "citations": {}}]}, ["u"]
        )
    )


class MutantsTest(unittest.TestCase):

  SRC = """namespace M
/-- doc with P.g inside -/
def f (P : Prims α) (W : Wt α) (x : Fin n → α) : α :=
  P.actA (W.a 0 + vsum n (fun k => W.K k 1 * x k)) * (1 + W.s 0)
theorem keep : 1 + 1 = 2 := rfl
end M
"""

  def test_candidates(self):
    types = {
        "actA": "α → α",
        "actB": "α → α",
        "a": "Fin n → α",
        "s": "Fin n → α",
        "K": "Fin n → Fin n → α",
        "__prims__": ["actA", "actB", "sub"],
    }
    ops = {c[0] for c in mutants.candidates(self.SRC, types)}
    self.assertTrue({"PRIMSWAP", "FIELDSWAP", "ARITH", "CONST", "ONEPLUS", "NATOP"} <= ops)
    lines = {c[6] for c in mutants.candidates(self.SRC, types)}
    self.assertNotIn(5, lines)  # theorems are never mutated
    self.assertNotIn(2, lines)  # docstrings are never mutated

  def test_field_types_and_rename(self):
    t = mutants.field_types("structure Prims (α : Type) where\n  f : α → α\n  g : α → α\n\nend\n")
    self.assertEqual(t["__prims__"], ["f", "g"])
    r = mutants.rename_module(
        "import Run.MT\nnamespace MTFixed\ndef a := MT.b\nend MTFixed\n",
        "MTFixed",
        "MTFixedOrig",
        [("MTFixed", "MTFixedOrig"), ("MT", "MTOrig")],
    )
    self.assertIn("import Run.MTOrig", r)
    self.assertIn("MTOrig.b", r)
    self.assertIn("namespace MTFixedOrig", r)

  def test_pin_missing_overwrites_readonly_file(self):
    sys.path.insert(0, os.path.join(REPO, "workflow"))
    import driver  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as d:
      run_dir = os.path.join(d, "run")
      os.makedirs(run_dir, exist_ok=True)
      ltv.write_json(
          os.path.join(run_dir, "run.json"),
          {
              "sources": [{"side": "mt", "repo": "o/r", "commit": "abc", "path": "src/maxtext/a.py", "blob": "0" * 40}],
          },
      )
      sc_path = os.path.join(d, "SCOPE.json")
      ltv.write_json(sc_path, {"missing_sources": ["src/maxtext/b.py"]})

      class _FakeResp:

        def __enter__(self):
          return self

        def __exit__(self, *a):
          return False

        def read(self):
          return b"x = 1\n"

      with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
        args = SimpleNamespace(run=run_dir, scope_json=sc_path)
        driver.cmd_pin_missing(args)
        driver.cmd_pin_missing(args)
      dst = os.path.join(run_dir, "sources", "mt", "src/maxtext/b.py")
      self.assertTrue(os.path.isfile(dst))
      self.assertEqual(os.stat(dst).st_mode & 0o777, 0o444)

  def test_pin_missing_uses_source_cache_offline(self):
    sys.path.insert(0, os.path.join(REPO, "workflow"))
    import driver  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as d:
      cache = os.path.join(d, "cache")
      cached_file = os.path.join(cache, "o__r@abc", "src/maxtext/b.py")
      write(cached_file, "y = 2\n")
      run_dir = os.path.join(d, "run")
      os.makedirs(run_dir, exist_ok=True)
      ltv.write_json(
          os.path.join(run_dir, "run.json"),
          {"sources": [{"side": "mt", "repo": "o/r", "commit": "abc", "path": "src/maxtext/a.py", "blob": "0" * 40}]},
      )
      sc_path = os.path.join(d, "SCOPE.json")
      ltv.write_json(sc_path, {"missing_sources": ["src/maxtext/b.py"]})
      with mock.patch.dict(os.environ, {"LTV_SOURCE_CACHE": cache}):
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("should not hit network")):
          driver.cmd_pin_missing(SimpleNamespace(run=run_dir, scope_json=sc_path))
      dst = os.path.join(run_dir, "sources", "mt", "src/maxtext/b.py")
      with open(dst, encoding="utf-8") as fh:
        self.assertEqual(fh.read(), "y = 2\n")


class ToolsTest(unittest.TestCase):

  def test_replay_helpers(self):
    self.assertAlmostEqual(replay.clopper_pearson_upper(0, 100), 0.0295, places=3)
    self.assertEqual(replay.unbits(replay.bits(0.1)), 0.1)
    self.assertIn("Float.ofBits", replay.lean_array("a", [1.5]))

  def test_permalinks(self):
    src = [{"repo": "o/r", "commit": "abc", "path": "src/x/model.py"}]
    self.assertEqual(
        permalinks.link_citation("model.py:3-4", src), "https://github.com/o/r/blob/abc/src/x/model.py#L3-L4"
    )
    md = permalinks.link_markdown("see `src/x/model.py:7`\n```\nmodel.py:1\n```\n", src)
    self.assertIn("[src/x/model.py:7](https://github.com/o/r/blob/abc/src/x/model.py#L7)", md)
    self.assertIn("\nmodel.py:1\n", md)

  def test_make_report_helpers(self):
    alias_src, names = make_report.alias_file(
        [{"name": "mlp"}],
        {"mlp": {"status": "proved", "theorem": "Proofs.mlp_equiv"}},
        {},
    )
    self.assertIn("mlp_equiv", names)
    self.assertIn("#print axioms Report.mlp_equiv", alias_src)
    marked = make_report.mark(["def f := MT.a", "  + 1"], ["def f := MTFixed.a", "  + 2"], "diff")
    self.assertNotIn("-- ◀ diff", marked[0])
    self.assertIn("-- ◀ diff", marked[1])


if __name__ == "__main__":
  unittest.main()
