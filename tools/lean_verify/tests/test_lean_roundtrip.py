"""Full-precision round trip of float64 values from Lean to Python (needs Lean; skipped without it).

Both transfer paths used by replay must be bit-exact, so that a bit-exact replay reports a difference of 0.0:
  * `ReplayIO.dump2` (tools/replay.py): values printed as `Float.toBits` integers;
  * `Replay.jf` (Verify/ReplayCore.lean): values written to JSON as exact decimals, read with `json.loads`.
"""

import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
sys.path.insert(0, os.path.join(REPO, "tools"))
import ltv  # noqa: E402
import replay  # noqa: E402

VALUES = [0.1, 1 / 3, 1e-30, 2.0**-30, 1e-300, 2.0**-1070, -2.5, 123456789.125, 0.0]


def bits(x):
  return struct.pack("<d", x)


@unittest.skipUnless(ltv.find_lean(), "Lean not found (set LEAN or put lean on PATH)")
class LeanRoundTripTest(unittest.TestCase):

  def setUp(self):
    self.d = tempfile.mkdtemp(prefix="ltv_rt_")
    src = os.path.join(REPO, "skill", "templates", "lean", "Verify")
    os.makedirs(os.path.join(self.d, "Verify"))
    for fn in ("Basic.lean", "Prims.lean", "ReplayCore.lean"):
      shutil.copy(os.path.join(src, fn), os.path.join(self.d, "Verify", fn))
    self.host = ltv.host_settings()
    for m in ("Verify.Basic", "Verify.Prims", "Verify.ReplayCore"):
      rc, out = ltv.lean_compile(self.d, m, self.host)
      self.assertEqual(rc, 0, out[-2000:])

  def tearDown(self):
    shutil.rmtree(self.d, ignore_errors=True)

  def run_lean(self, body):
    os.makedirs(os.path.join(self.d, "Run"), exist_ok=True)
    with open(os.path.join(self.d, "Run", "T.lean"), "w", encoding="utf-8") as f:
      f.write("import Verify.ReplayCore\n" + replay.LEAN_HELPERS + body)
    rc, out = ltv.lean_compile(self.d, "Run.T", self.host, olean=False)
    self.assertEqual(rc, 0, out[-2000:])
    return out

  def test_bits_path(self):
    body = replay.lean_array("vals", VALUES)
    body += f'#eval ReplayIO.dump2 "v" 0 1 {len(VALUES)} (fun _ j => ReplayIO.at! vals j)\n'
    out = self.run_lean(body)
    got = {}
    for line in out.splitlines():
      if line.startswith("R\t"):
        _, _, _, _, j, b = line.split("\t")
        got[int(j)] = replay.unbits(b)
    self.assertEqual([bits(got[j]) for j in range(len(VALUES))], [bits(v) for v in VALUES])

  def test_rat_bits_path(self):
    body = replay.lean_array_rat("vals", VALUES)
    body += f'#eval ReplayIO.dump2 "v" 0 1 {len(VALUES)} (fun _ j => Replay.toFloat (vals.getD j 0))\n'
    out = self.run_lean(body)
    got = {int(l.split("\t")[4]): replay.unbits(l.split("\t")[5]) for l in out.splitlines() if l.startswith("R\t")}
    self.assertEqual([bits(got[j]) for j in range(len(VALUES))], [bits(v) for v in VALUES])

  def test_json_path(self):
    body = replay.lean_array_rat("vals", VALUES)
    body += (
        f"open Lean in\n#eval IO.println (Json.compress (Json.arr ((Array.range {len(VALUES)}).map "
        "(fun j => Replay.jf (vals.getD j 0)))))\n"
    )
    out = self.run_lean(body)
    line = [l for l in out.splitlines() if l.startswith("[")][-1]
    got = json.loads(line)
    self.assertEqual([bits(float(g)) for g in got], [bits(v) for v in VALUES])


if __name__ == "__main__":
  unittest.main()
