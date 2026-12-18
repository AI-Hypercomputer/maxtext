# pylint: disable=missing-function-docstring,missing-class-docstring,subprocess-run-check,line-too-long,consider-using-f-string
"""Inventory and matrix tests on a tiny synthetic pair of packages (no network, no ML stack).

  python3 -m unittest tests.test_inventory -v
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "lib"))
sys.path.insert(0, REPO)
import inventory  # noqa: E402
from gates import matrix_gate  # noqa: E402

MT = {
    "src/maxtext/__init__.py": "",
    "src/maxtext/configs/base.yml": "scan_layers: true\nuse_qk_norm: false\n",
    "src/maxtext/configs/models/toy-7b.yml": 'decoder_block: "toy"\nuse_qk_norm: true\n',
    "src/maxtext/configs/models/other-2b.yml": 'decoder_block: "other"\n',
    "src/maxtext/configs/models/toy-1b.yml": 'decoder_block: "toy"\nvision_encoder_block: "toyvit"\nuse_qk_norm: true\n',
    "src/maxtext/common/types.py": (
        "import enum\nclass DecoderBlockType(enum.Enum):\n  TOY = 'toy'\n  OTHER = 'other'\n"
        "class VisionEncoderBlockType(enum.Enum):\n  TOYVIT = 'toyvit'\n  OTHERVIT = 'othervit'\n"
    ),
    "src/maxtext/models/__init__.py": "",
    "src/maxtext/models/toy.py": (
        "from maxtext.layers import attn\nclass ToyLayer:\n  def __init__(self, config):\n"
        "    self.a = attn.Attention(config)\n  def __call__(self, x, video=None):\n"
        "    if video is not None:\n      from maxtext.models import toyvideo\n"
        "      return toyvideo.f(x)\n    return self.a(x)\n"
        "  def unused(self):\n    return 1\n"
    ),
    "src/maxtext/models/toyvideo.py": "def f(x):\n  return x\n",
    "src/maxtext/models/other.py": "class OtherLayer:\n  def __call__(self, x):\n    return x\n",
    "src/maxtext/models/toyvit.py": "def rope_2d(x):\n  return x\nclass ToyVit:\n  def __call__(self, x):\n    return rope_2d(x)\n",
    "src/maxtext/models/othervit.py": "class OtherVit:\n  pass\n",
    "src/maxtext/models/models.py": (
        "from maxtext.layers.decoders import Decoder\nclass Transformer:\n"
        "  def __init__(self, config):\n    self.decoder = Decoder(config)\n"
    ),
    "src/maxtext/layers/__init__.py": "",
    "src/maxtext/layers/attn.py": (
        "from maxtext.layers import qknorm\nclass Attention:\n  def __init__(self, config):\n"
        "    if config.use_qk_norm:\n      self.n = qknorm.QKNorm()\n    else:\n"
        "      self.n = None\n  def __call__(self, x, decoder_segment_ids=None):\n"
        "    return x\n"
    ),
    "src/maxtext/layers/qknorm.py": "class QKNorm:\n  pass\n",
    "src/maxtext/layers/decoders.py": (
        "from maxtext.common.types import DecoderBlockType, VisionEncoderBlockType\n"
        "from maxtext.models import toy, other, toyvit, othervit\nclass Decoder:\n  def __init__(self, config):\n"
        "    self.is_other = config.decoder_block == DecoderBlockType.OTHER\n"
        "    m = {DecoderBlockType.TOY: [toy.ToyLayer], DecoderBlockType.OTHER: [other.OtherLayer]}\n"
        "    self.layers = m[config.decoder_block]\n"
        "    if self.is_other:\n      self.x = other.OtherLayer()\n"
        "    if config.scan_layers:\n      self.scan = True\n"
        "    if config.vision_encoder_block == VisionEncoderBlockType.TOYVIT:\n      self.v = toyvit.ToyVit()\n"
        "    elif config.vision_encoder_block == VisionEncoderBlockType.OTHERVIT:\n      self.v = othervit.OtherVit()\n"
    ),
    "src/maxtext/inference/__init__.py": "",
    "src/maxtext/inference/engine.py": (
        "from maxtext.models import models\nclass Engine:\n  def __init__(self, config):\n"
        "    self.m = models.Transformer(config)\n  def generate(self, state, num_samples=1):\n"
        "    return self._generate_jit(state, num_samples)\n"
        "  def _generate_jit(self, state, num_samples):\n"
        "    for _ in range(num_samples):\n      state = state + 1\n    return state\n"
    ),
    "src/maxtext/checkpoint_conversion/__init__.py": "",
    "src/maxtext/checkpoint_conversion/param_mapping.py": (
        "def TOY_MAPPING(c):\n  return {'a': 'b'}\ndef OTHER_MAPPING(c):\n  return {}\n"
        "PARAM_MAPPING = {'toy-1b': TOY_MAPPING, 'other-2b': OTHER_MAPPING}\n"
    ),
    "src/maxtext/checkpoint_conversion/hf_configs.py": (
        "toy_1b_dict = {'model_type': 'toy', 'hidden_size': 8}\ntoy_7b_dict = {'model_type': 'toy', 'hidden_size': 16}\n"
        "other_dict = {'model_type': 'other'}\ntoy_7b_config = Cfg(**toy_7b_dict)\n"
        "HF_MODEL_CONFIGS = {'toy-1b': toy_1b_dict, 'toy-7b': toy_7b_config, 'other-2b': other_dict}\n"
    ),
}
HF = {
    "src/transformers/__init__.py": "",
    "src/transformers/masking_utils.py": "def create_causal_mask(x):\n  return x\n",
    "src/transformers/unrelated.py": "def nothing():\n  pass\n",
    "src/transformers/models/__init__.py": "",
    "src/transformers/models/toy/__init__.py": "",
    "src/transformers/models/toy/configuration_toy.py": "class ToyConfig:\n  model_type = 'toy'\n",
    "src/transformers/models/toy/modeling_toy.py": (
        "from ...masking_utils import create_causal_mask\n"
        "class ToyModel:\n  def forward(self, x, image_grid_thw=None):\n"
        "    return create_causal_mask(x)\n"
    ),
    "src/transformers/models/auto/__init__.py": "",
}


def _read_tsv(path):
  with open(path, encoding="utf-8") as f:
    return list(csv.DictReader(f, delimiter="\t"))


def _read_text(path):
  with open(path, encoding="utf-8") as f:
    return f.read()


def make_repo(root, files):
  for p, t in files.items():
    os.makedirs(os.path.dirname(os.path.join(root, p)), exist_ok=True)
    with open(os.path.join(root, p), "w", encoding="utf-8") as fh:
      fh.write(t)
  env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
  for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "x"]):
    subprocess.run(cmd, cwd=root, check=True, env=env, capture_output=True)
  return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()


class InventoryTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.mkdtemp(prefix="inv_test_")
    mt_c = make_repo(os.path.join(cls.tmp, "mtsrc"), MT)
    hf_c = make_repo(os.path.join(cls.tmp, "hfsrc"), HF)
    cls.cfg = {
        "model": "toy",
        "mt": {
            "repo": os.path.join(cls.tmp, "mtsrc"),
            "commit": mt_c,
            "ymls": ["src/maxtext/configs/models/toy-1b.yml"],
            "extra_ymls": ["src/maxtext/configs/base.yml"],
            "entries": ["src/maxtext/inference/engine.py:Engine.generate"],
            "variable_fields": ["scan_layers"],
            "config_table_module": "src/maxtext/checkpoint_conversion/hf_configs.py",
        },
        "family": True,
        "hf": {"repo": os.path.join(cls.tmp, "hfsrc"), "commit": hf_c, "model_dir": "src/transformers/models/toy"},
        "run": {"tolerance": {"rtol": 0.001, "atol": 0.001}},
    }
    cls.out = os.path.join(cls.tmp, "inv")
    cls.summary, cls.sources = inventory.run(cls.cfg, cls.out, os.path.join(cls.tmp, "cache"))
    cls.items = _read_tsv(os.path.join(cls.out, "ITEMS.tsv"))

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)

  def files(self, side):
    return {it["file"] for it in self.items if it["side"] == side}

  def test_dispatch_keeps_this_model_only(self):
    mt = self.files("mt")
    for f in (
        "src/maxtext/models/toy.py",
        "src/maxtext/models/toyvit.py",
        "src/maxtext/models/models.py",
        "src/maxtext/layers/attn.py",
        "src/maxtext/checkpoint_conversion/param_mapping.py",
    ):
      self.assertIn(f, mt)
    for f in ("src/maxtext/models/other.py", "src/maxtext/models/othervit.py"):
      self.assertNotIn(f, mt)
    quals = {(it["file"], it["qualname"]) for it in self.items}
    self.assertIn(("src/maxtext/checkpoint_conversion/param_mapping.py", "TOY_MAPPING"), quals)
    self.assertNotIn(("src/maxtext/checkpoint_conversion/param_mapping.py", "OTHER_MAPPING"), quals)
    self.assertNotIn(("src/maxtext/models/toy.py", "ToyLayer.unused"), quals)  # methods only when referenced

  def test_config_constant_pruning(self):
    self.assertIn("src/maxtext/layers/qknorm.py", self.files("mt"))  # use_qk_norm: true in the model yml

  def test_hf_side(self):
    hf = self.files("hf")
    self.assertIn("src/transformers/models/toy/modeling_toy.py", hf)
    self.assertIn("src/transformers/masking_utils.py", hf)
    self.assertNotIn("src/transformers/unrelated.py", hf)

  def test_units_matrix_sources(self):
    self.assertTrue(all(s["blob"] and len(s["blob"]) == 40 for s in self.sources))
    cells = _read_tsv(os.path.join(self.out, "MATRIX.tsv"))
    units = {c["unit"] for c in cells}
    self.assertIn("converter", units)
    self.assertTrue(any(c["property"] == "input:packed_rows" for c in cells))
    self.assertTrue(any(c["property"] == "weight_copy" for c in cells))

  def test_deterministic(self):
    out2 = os.path.join(self.tmp, "inv2")
    inventory.run(self.cfg, out2, os.path.join(self.tmp, "cache"))
    for fn in ("ITEMS.tsv", "UNITS.tsv", "MATRIX.tsv", "SOURCES.json"):
      self.assertEqual(_read_text(os.path.join(self.out, fn)), _read_text(os.path.join(out2, fn)))

  def test_reach_and_switches(self):
    dyn = _read_tsv(os.path.join(self.out, "DYNAMIC.tsv"))
    row = [r for r in dyn if r["file"] == "src/maxtext/models/toyvideo.py"]
    self.assertTrue(row and "[runtime]" in row[0]["branch_site"] and "toy.py" in row[0]["branch_site"], dyn)
    self.assertIn("src/maxtext/models/toyvideo.py", {s["path"] for s in self.sources})  # runtime branch: pinned
    cells = {c["property"] for c in _read_tsv(os.path.join(self.out, "MATRIX.tsv"))}
    self.assertIn("switch:arg:video", cells)  # argument tested for presence on an interface method
    units = _read_tsv(os.path.join(self.out, "UNITS.tsv"))
    self.assertTrue(any("cfg:scan_layers" in u["switches"] for u in units), units)

  def test_family_sweep(self):
    cells = {c["property"] for c in _read_tsv(os.path.join(self.out, "MATRIX.tsv"))}
    for name in ("toy-1b", "toy-7b", "table:toy-1b", "table:toy-7b"):
      self.assertIn("config_fit:" + name, cells)
    self.assertFalse(any("other" in c for c in cells if c.startswith("config_fit:")))
    self.assertIn("src/maxtext/configs/models/toy-7b.yml", {s["path"] for s in self.sources})

  def test_loop_switch_on_private_impl(self):
    cells = {c["property"] for c in _read_tsv(os.path.join(self.out, "MATRIX.tsv"))}
    self.assertIn("switch:arg:num_samples", cells)

  def test_matrix_gate(self):
    cells = _read_tsv(os.path.join(self.out, "MATRIX.tsv"))
    units = sorted({c["unit"] for c in cells})
    scope = {
        "units": [{"name": "u_" + u.replace(".", "_"), "inventory_unit": u} for u in units[:-1]],
        "inventory_out_of_scope": {},
    }
    cov = os.path.join(self.tmp, "COVERAGE.tsv")
    with open(cov, "w", encoding="utf-8") as f:
      f.write("unit\tcomponent\tinput_path\tstatus\tevidence\n")
      for c in cells:
        if c["unit"] in units[:-1]:
          ip = c["property"].split(":", 1)[1] if c["property"].startswith("input:") else "*"
          f.write("u_%s\t%s\t%s\tTODO\t\n" % (c["unit"].replace(".", "_"), c["property"], ip))
    fnd, _ = matrix_gate.check(os.path.join(self.out, "MATRIX.tsv"), scope, cov)
    self.assertTrue(any("mapped by no scope unit" in x for x in fnd), fnd)
    scope["inventory_out_of_scope"] = {units[-1]: "not reached by the compared configurations (toy)"}
    fnd, _ = matrix_gate.check(os.path.join(self.out, "MATRIX.tsv"), scope, cov)
    self.assertEqual(fnd, [])
    fnd, _ = matrix_gate.check(os.path.join(self.out, "MATRIX.tsv"), scope, cov, final=True)
    self.assertTrue(any("still TODO" in x for x in fnd))


if __name__ == "__main__":
  unittest.main()
