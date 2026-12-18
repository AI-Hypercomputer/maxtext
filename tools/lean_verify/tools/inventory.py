# pylint: disable=consider-using-f-string,missing-function-docstring,missing-class-docstring,broad-except,too-many-locals,too-many-branches,too-many-statements,too-many-nested-blocks,unused-variable,unused-argument,unnecessary-lambda-assignment,cell-var-from-loop,line-too-long,protected-access,redefined-outer-name,import-outside-toplevel,unnecessary-comprehension,superfluous-parens,no-else-return,no-else-continue,inconsistent-return-statements,subprocess-run-check,too-many-return-statements
#!/usr/bin/env python3
"""Mechanical inventory of a model translation (MaxText vs Hugging Face) at pinned commits: no judgement in scope.

  python3 tools/inventory.py --config INVENTORY_CONFIG.json --out DIR [--cache DIR] [--write-config RUN_CONFIG.json]

Entry points (all mechanical):
  MaxText  * dispatch on the model yml: every dict entry and if / elif branch in the package keyed by the yml's block
             values (`decoder_block`, `vision_encoder_block`, `audio_*_block`, as strings or as members of the enum
             whose value they are) or by the model name (the yml stem): layer classes, vision / audio encoders,
             converter mappings and hooks (`checkpoint_conversion`), multimodal processors, input-pipeline branches;
           * the configured engine entry points (MaxEngine prefill / insert / generate, KV cache classes), with the
             constructor of each entry method's class (it builds the model the methods run);
           * the model yml(s) and base.yml (config).
  HF       * every top-level class and function of the model's modules (modeling / processing / image / video
             processing / configuration);
           * the auto mappings keyed by the model's `model_type` values (processor / image / video processor classes
             named by string), resolved to their defining files.
From the entry points, Python imports and references (ast) are followed inside each pinned package to a closed set
of functions, methods and classes. Dispatch inside the closure is pruned the same way (only the branches / entries
of this model), including tests on derived predicates (`self.is_x = cfg.decoder_block == X`), and branches whose test
depends only on configuration fields with one value in every model yml (after base.yml) are resolved, except for the
`variable_fields` a user selects per run (scan, dtype, quantization, attention kernel, chunked prefill, ...); every
resolved branch is listed in INVENTORY.json `config_pruned`. Files matching `stop_globs` are boundaries: their symbols are recorded, not expanded.

Family sweep (`family: true`): every sibling yml with one of the run's decoder blocks and every converter
checkpoint-table entry of the same model family becomes a `config_fit:<name>` cell of the config unit (and its yml is
pinned), so one model's run also checks its siblings' configurations. `family_exclude` (globs on yml stems) leaves
out siblings that are their own targets (e.g. a vision-language variant sharing the text decoder block).

Reference-side entry points outside the model's modules (e.g. the quantised-checkpoint loading path) are listed in
`hf.entries` as `file:qualname`.

Outputs (DIR): ITEMS.tsv, UNITS.tsv, MATRIX.tsv (units x properties), SOURCES.json (every reached file with blob
sha, for the run config), INVENTORY.json (counts, dispatch keys, entry points).
Units = category x modality, both sides together. Categories (fixed rules, first match wins): converter, config,
cache_engine, processor, mask_packing, rope, attention, layer. Modality: vision / audio / text.
"""
import argparse
import ast
import collections
import fnmatch
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lib"))
import gitsrc  # noqa: E402

ITEM_COLS = [
    "item",
    "side",
    "file",
    "line",
    "end_line",
    "qualname",
    "kind",
    "category",
    "modality",
    "unit",
    "reach",
    "branch_site",
    "switches",
    "via",
]
UNIT_COLS = [
    "unit",
    "category",
    "modality",
    "hf_items",
    "mt_items",
    "hf_files",
    "mt_files",
    "reach",
    "dynamic_files",
    "input_paths",
    "switches",
]
MATRIX_COLS = ["cell", "unit", "property", "applicability", "status", "evidence"]


def match_any(p, globs):
  return any(fnmatch.fnmatchcase(p, g) for g in globs)


# ================================================================================================ python packages
class Package:
  """A pinned Python package tree: module <-> file, parsed modules, symbol tables."""

  def __init__(self, tree, src_root, package, exclude=(), stop=()):
    self.tree = tree
    self.src_root = src_root.rstrip("/") + "/"  # e.g. "src/"
    self.package = package  # e.g. "maxtext"
    self.files = {p: s for p, s in tree.files(self.src_root + package + "/").items()}
    self.exclude = list(exclude)
    self.stop = list(stop)
    self.all_methods_globs = []
    # generic entry-method names; model-specific ones come from the inventory config (interface_methods)
    self.interface_methods = {"__call__", "forward", "prefill", "insert", "bulk_insert", "generate", "preprocess"}
    self.class_methods = {"__init__", "__call__", "__post_init__", "setup", "forward"}
    self._ast = {}
    self._tables = {}

  def module_file(self, mod):
    base = self.src_root + mod.replace(".", "/")
    for cand in (base + ".py", base + "/__init__.py"):
      if cand in self.files:
        return cand
    return None

  def file_module(self, path):
    m = path[len(self.src_root) : -3].replace("/", ".")
    return m[:-9] if m.endswith(".__init__") else m

  def usable(self, path):
    return path in self.files and path.endswith(".py") and not match_any(path, self.exclude)

  def parse(self, path):
    if path not in self._ast:
      try:
        self._ast[path] = ast.parse(self.tree.read(path))
      except (SyntaxError, ValueError):
        self._ast[path] = ast.Module(body=[], type_ignores=[])
    return self._ast[path]

  def resolve_import(self, path, node):
    """[(alias, target)] for an Import / ImportFrom node; target = ('mod', name) or ('sym', mod, name)."""
    out = []
    if isinstance(node, ast.Import):
      for a in node.names:
        if a.asname:
          out.append((a.asname, ("mod", a.name)))
        else:
          out.append((a.name.split(".")[0], ("mod", a.name.split(".")[0])))
          out.append((a.name, ("mod", a.name)))
    elif isinstance(node, ast.ImportFrom):
      mod = node.module or ""
      if node.level:
        here = self.file_module(path).split(".")
        if not path.endswith("__init__.py"):
          here = here[:-1]
        here = here[: len(here) - (node.level - 1)] if node.level > 1 else here
        mod = ".".join(here + ([mod] if mod else []))
      for a in node.names:
        sub = "%s.%s" % (mod, a.name) if mod else a.name
        if self.module_file(sub):
          out.append((a.asname or a.name, ("mod", sub)))
        else:
          out.append((a.asname or a.name, ("sym", mod, a.name)))
    return out

  def table(self, path):
    """Module-level symbols: name -> ('def', node) | ('assign', node) | import target."""
    if path not in self._tables:
      t = {}
      for node in self.parse(path).body:
        self._collect(path, node, t)
      self._tables[path] = t
    return self._tables[path]

  def _collect(self, path, node, t):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      t[node.name] = ("def", node)
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
      targets = node.targets if isinstance(node, ast.Assign) else [node.target]
      for tg in targets:
        if isinstance(tg, ast.Name):
          t[tg.id] = ("assign", node)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
      for alias, target in self.resolve_import(path, node):
        t.setdefault(alias, target)
    elif isinstance(node, (ast.If, ast.Try)):
      for sub in node.body + getattr(node, "orelse", []) + [x for h in getattr(node, "handlers", []) for x in h.body]:
        self._collect(path, sub, t)

  def lookup(self, path, name, local=None, depth=0):
    """Resolve a name used in module `path` to [(file, qualname)] or a module file ('<module>')."""
    if depth > 6:
      return []
    tgt = (local or {}).get(name) or self.table(path).get(name)
    if tgt is None:
      return []
    if tgt[0] == "def":
      return [(path, name)]
    if tgt[0] == "assign":
      return [(path, name)]
    if tgt[0] == "mod":
      f = self.module_file(tgt[1])
      return [(f, "<module>")] if f else []
    if tgt[0] == "sym":
      f = self.module_file(tgt[1])
      if not f or not self.usable(f):
        return []
      return self.lookup(f, tgt[2], None, depth + 1) or ([(f, tgt[2])] if tgt[2] in self.table(f) else [])
    return []


def attr_chain(node):
  parts = []
  while isinstance(node, ast.Attribute):
    parts.append(node.attr)
    node = node.value
  if isinstance(node, ast.Name):
    parts.append(node.id)
    return list(reversed(parts))
  return None


def find_def(pkg, path, qual):
  node = pkg.parse(path)
  for part in qual.split("."):
    nxt = None
    for sub in getattr(node, "body", []):
      if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub.name == part:
        nxt = sub  # keep the LAST definition: `@overload` stubs come before the implementation
        continue
      if (
          nxt is None
          and isinstance(sub, (ast.Assign, ast.AnnAssign))
          and part
          in [t.id for t in (sub.targets if isinstance(sub, ast.Assign) else [sub.target]) if isinstance(t, ast.Name)]
      ):
        nxt = sub
    if nxt is None:
      return None
    node = nxt
  return node


# ================================================================================================ dispatch keys
class Keys:
  """The dispatch keys of one model: strings and enum members (class name, member) whose value is a key string."""

  def __init__(self, strings):
    self.strings = set(strings)
    self.members = set()  # (EnumClass, MEMBER)
    self.enums = set()  # enum classes with at least one matched member
    self.flags = {}  # derived predicate name (e.g. is_gemma4) -> "match" | "other"
    self.enum_values = {}  # (EnumClass, MEMBER) -> value, every enum of the package
    self.config = {}  # yml field -> value, constant for this model (see Keys.const_test)
    self.variable = set()  # config fields a user selects per run (never folded; they are switches)
    self.config_names = ("config", "cfg", "_config", "c")
    self.pruned = []  # (where, reason) of branches removed by configuration constants

  def learn_enums(self, pkg, enum_only=()):
    """Enum members whose value is a key, and (for `enum_only` values: defaults of dispatch fields the ymls leave
    unset, e.g. `none`) members matched only as enum members, never as bare strings."""
    self.enum_only = set(enum_only)
    self._learn_enums(pkg)

  def _learn_enums(self, pkg):
    for path in pkg.files:
      if not pkg.usable(path):
        continue
      text = pkg.tree.read(path)
      if "Enum" not in text:
        continue
      for node in pkg.parse(path).body:
        if isinstance(node, ast.ClassDef) and any("Enum" in (attr_chain(b) or [""])[-1] for b in node.bases):
          for st in node.body:
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant):
              for tg in st.targets:
                if isinstance(tg, ast.Name):
                  self.enum_values[(node.name, tg.id)] = st.value.value
            if (
                isinstance(st, ast.Assign)
                and isinstance(st.value, ast.Constant)
                and st.value.value in self.strings | self.enum_only
            ):
              for tg in st.targets:
                if isinstance(tg, ast.Name):
                  self.members.add((node.name, tg.id))
                  self.enums.add(node.name)

  def learn_flags(self, pkg):
    """Names assigned from a key comparison (`self.is_x = cfg.decoder_block == DecoderBlockType.X`, or a property /
    function returning one): later tests on them dispatch like the comparison itself."""
    for path in pkg.files:
      if not pkg.usable(path):
        continue
      for n in ast.walk(pkg.parse(path)):
        name, val = None, None
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
          tg = n.targets[0]
          name = tg.attr if isinstance(tg, ast.Attribute) else tg.id if isinstance(tg, ast.Name) else None
          val = n.value
        elif isinstance(n, ast.FunctionDef) and len(n.body) <= 3 and isinstance(n.body[-1], ast.Return):
          name, val = n.name, n.body[-1].value
        if name and val is not None and isinstance(val, (ast.Compare, ast.BoolOp)):
          k = self.test_kind(val, use_flags=False)
          if k and self.flags.get(name, k) == k:
            self.flags[name] = k
          elif k:
            self.flags[name] = "conflict"
    self.flags = {k: v for k, v in self.flags.items() if v in ("match", "other")}

  def _cfg_field(self, node):
    ch = attr_chain(node) if isinstance(node, ast.Attribute) else None
    if ch and len(ch) >= 2 and ch[-2] in self.config_names and ch[-1] in self.config:
      return ch[-1]
    if (
        isinstance(node, ast.Call)
        and attr_chain(node.func) == ["getattr"]
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value in self.config
    ):
      base = attr_chain(node.args[0]) or []
      if base and base[-1] in self.config_names:
        return node.args[1].value
    return None

  def _const(self, node):
    if isinstance(node, ast.Constant):
      return True, node.value
    ch = attr_chain(node) if isinstance(node, ast.Attribute) else None
    if ch and len(ch) >= 2 and (ch[-2], ch[-1]) in self.enum_values:
      return True, self.enum_values[(ch[-2], ch[-1])]
    f = self._cfg_field(node)
    if f:
      return True, self.config[f]
    return False, None

  def const_test(self, test):
    """True / False if the test depends only on configuration constants of this model, else None."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
      v = self.const_test(test.operand)
      return None if v is None else (not v)
    if isinstance(test, ast.BoolOp):
      vals = [self.const_test(v) for v in test.values]
      if isinstance(test.op, ast.And):
        return False if False in vals else (True if all(v is True for v in vals) else None)
      return True if True in vals else (False if all(v is False for v in vals) else None)
    if (
        isinstance(test, ast.Call)
        and attr_chain(test.func) == ["hasattr"]
        and len(test.args) == 2
        and isinstance(test.args[1], ast.Constant)
        and (attr_chain(test.args[0]) or [""])[-1] in self.config_names
    ):
      return test.args[1].value in self.config or test.args[1].value in self.variable
    if self._cfg_field(test):
      return bool(self.config[self._cfg_field(test)])
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and (self._cfg_field(test.left) or self._cfg_field(test.comparators[0]))
    ):
      ok1, a = self._const(test.left)
      ok2, b = self._const(test.comparators[0])
      if not (ok1 and ok2):
        return None
      norm = lambda v: v.lower() if isinstance(v, str) else v  # noqa: E731
      a, b = norm(a), norm(b)
      op = test.ops[0]
      try:
        return {
            ast.Eq: a == b,
            ast.NotEq: a != b,
            ast.Gt: a > b,
            ast.GtE: a >= b,
            ast.Lt: a < b,
            ast.LtE: a <= b,
            ast.Is: a is b,
            ast.IsNot: a is not b,
        }.get(type(op))
      except TypeError:
        return None
    return None

  def condition_kind(self, test):
    """'config' if a branch test reads only configuration fields (those a user can set, or yml constants), enum
    members and literals: it can be true for some run of this model's ymls. 'runtime' otherwise (arguments, shapes,
    state): it cannot be evaluated from the ymls."""
    for n in ast.walk(test):
      if isinstance(n, ast.Name):
        if n.id in self.config_names or n.id in (
            "None",
            "True",
            "False",
            "getattr",
            "hasattr",
            "self",
            "isinstance",
            "len",
        ):
          continue
        return "runtime"
      if isinstance(n, ast.Attribute):
        ch = attr_chain(n)
        if not ch:
          return "runtime"
        if len(ch) >= 2 and (ch[-2], ch[-1]) in self.enum_values:
          continue
        if ch[0] == "self" and len(ch) == 2 and ch[1] in self.config_names:
          continue
        if len(ch) >= 2 and ch[-2] in self.config_names:
          continue
        if ch[-1] in self.flags:
          continue
        return "runtime"
    return "config"

  def key_of(self, node):
    """'match' if the node is one of this model's keys, 'other' if it is a key-like value of another model, None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
      return "match" if node.value in self.strings else "other_str"
    ch = attr_chain(node) if isinstance(node, ast.Attribute) else None
    if ch and len(ch) >= 2:
      if (ch[-2], ch[-1]) in self.members:
        return "match"
      if ch[-2] in self.enums:
        return "other"
    return None

  def test_kind(self, test, use_flags=True):
    """For an if-test: 'match', 'other' (dispatch on another model), or None (not a dispatch test)."""
    if use_flags:
      ch = attr_chain(test) if isinstance(test, (ast.Attribute, ast.Name)) else None
      if ch and ch[-1] in self.flags:
        return self.flags[ch[-1]]
      if isinstance(test, ast.Call):
        ch = attr_chain(test.func)
        if ch and ch[-1] in self.flags:
          return self.flags[ch[-1]]
      if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        ks = [self.test_kind(v) for v in test.values]
        if "match" in ks:
          return "match"
        if all(k == "other" for k in ks):
          return "other"
        return None
      if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        ks = [self.test_kind(v) for v in test.values]
        if "other" in ks:
          return "other"
    found = set()
    for n in ast.walk(test):
      if isinstance(n, ast.Compare):
        for c in [n.left] + n.comparators:
          k = self.key_of(c)
          if k:
            found.add(k)
          if isinstance(c, (ast.List, ast.Set, ast.Tuple)):
            ks = {self.key_of(e) for e in c.elts}
            if "match" in ks:
              found.add("match")
            elif ks and ks <= {"other"}:
              found.add("other")  # a tuple of other models' enum members
            elif ks & {"other", "other_str"} and self._looks_dispatch(c):
              found.add("other")
    if "match" in found:
      return "match"
    if "other" in found:
      return "other"
    return None

  def _looks_dispatch(self, coll):
    # a list of strings is a dispatch list if it shares the shape of the keys (model names / block names)
    vals = [e.value for e in coll.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return (
        bool(vals)
        and all(re.fullmatch(r"[a-z0-9][a-z0-9_.\-]*", v) for v in vals)
        and any(re.search(r"\d|_|-", v) for v in vals)
    )

  def dict_kind(self, node):
    ks = [self.key_of(k) for k in node.keys if k is not None]
    if "match" in ks:
      return "match"
    if (
        ks
        and all(k in ("other", "other_str") for k in ks)
        and (
            any(k == "other" for k in ks) or self._looks_dispatch(ast.List(elts=[k for k in node.keys if k is not None]))
        )
    ):
      return "other"
    return None


# ================================================================================================ closure
class Closure:

  def __init__(self, side, pkg, keys):
    self.side = side
    self.pkg = pkg
    self.keys = keys
    self.items = collections.OrderedDict()  # (file, qual) -> via
    self.queue = []
    self.dyn = {}  # (file, qual) -> None (static reach) | "file:line: test" of the first unresolved branch
    self.site = None  # unresolved branch currently being walked
    self.parent_dyn = None
    self.cur = None  # item being expanded
    self.switches = collections.defaultdict(dict)  # (file, qual) -> {switch: "file:line"}

  def add(self, path, qual, via):
    if not path or not self.pkg.usable(path):
      return
    key = (path, qual)
    d = self.site or self.parent_dyn
    if key in self.items:
      if d is None and self.dyn.get(key) is not None:
        self.dyn[key] = None  # also reached statically
        self.items[key] = via
        if not match_any(path, self.pkg.stop):
          self.queue.append(key)  # re-expand: its callees become static too
      return
    self.items[key] = via
    self.dyn[key] = d
    if not match_any(path, self.pkg.stop):
      self.queue.append(key)

  def run(self, limit=20000):
    n = 0
    while self.queue and n < limit:
      path, qual = self.queue.pop(0)
      n += 1
      if qual == "<module>":
        continue
      node = find_def(self.pkg, path, qual)
      if node is None:
        continue
      self.parent_dyn, self.site, self.cur = self.dyn.get((path, qual)), None, (path, qual)
      self.expand(path, qual, node)
      self.parent_dyn, self.cur = None, None

  def local_imports(self, path, node):
    loc = {}
    for n in ast.walk(node):
      if isinstance(n, (ast.Import, ast.ImportFrom)):
        for alias, target in self.pkg.resolve_import(path, n):
          loc.setdefault(alias, target)
    return loc

  def expand(self, path, qual, node):
    via = "%s:%s" % (path, qual)
    if isinstance(node, ast.ClassDef):
      for b in node.bases:
        self.refs(path, b, {}, via, qual)
      every = match_any(path, self.pkg.all_methods_globs)
      for sub in node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
          # a class brings its constructor, its call protocol and dunder methods; other methods enter when
          # referenced (`self.m`, `Cls.m`), so dispatch inside a class (one init method per model) stays pruned.
          # Classes in `all_methods_globs` (the reference model's own modules) bring every method.
          if every or sub.name in self.pkg.class_methods or (sub.name.startswith("__") and sub.name.endswith("__")):
            self.add(path, "%s.%s" % (qual, sub.name), via)
        elif isinstance(sub, (ast.Assign, ast.AnnAssign)) and getattr(sub, "value", None) is not None:
          self.refs(path, sub.value, {}, via, qual)
      return
    loc = self.local_imports(path, node)
    body = node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else [node]
    cls = qual.rsplit(".", 1)[0] if "." in qual else None
    # nested functions are walked only when referenced (a local helper of a dispatch dict belongs to its entry)
    self._nested = {
        n.name: n for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not node
    }
    self._nested_done = set()
    self.walk_block(path, body, loc, via, cls)
    self._nested = {}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      for d in node.decorator_list:
        self.refs(path, d, loc, via, cls)
      for a in node.args.defaults + node.args.kw_defaults:
        if a is not None:
          self.refs(path, a, loc, via, cls)

  def walk_block(self, path, stmts, loc, via, cls):
    """Walk a statement list; stop after an `if` that is statically taken and always leaves (return / raise)."""
    for st in stmts:
      self.walk(path, st, loc, via, cls)
      if isinstance(st, (ast.Return, ast.Raise)):
        return
      if (
          isinstance(st, ast.If)
          and self.keys.test_kind(st.test) is None
          and self.keys.const_test(st.test) is True
          and st.body
          and isinstance(st.body[-1], (ast.Return, ast.Raise))
      ):
        return

  def record_switches(self, path, test):
    """Behaviour switches of the current item from an unresolved branch test: variable config fields
    (`cfg.scan_layers`, `config.attention == ...`) and arguments tested for presence (`if video_grid_thw is not None`,
    `if segment_ids:`)."""
    if self.cur is None:
      return
    where = "%s:%d" % (path, test.lineno)
    for n in ast.walk(test):
      if isinstance(n, ast.Attribute):
        ch = attr_chain(n)
        if ch and len(ch) >= 2 and ch[-2] in self.keys.config_names and ch[-1] in self.keys.variable:
          self.switches[self.cur].setdefault("cfg:" + ch[-1], where)
      if (
          isinstance(n, ast.Call)
          and attr_chain(n.func) == ["getattr"]
          and len(n.args) >= 2
          and isinstance(n.args[1], ast.Constant)
          and n.args[1].value in self.keys.variable
      ):
        self.switches[self.cur].setdefault("cfg:" + n.args[1].value, where)
    node = find_def(self.pkg, *self.cur) if self.cur[1] != "<module>" else None
    params = set()
    meth = self.cur[1].rsplit(".", 1)[-1]
    # an interface method's private implementation (`_prefill_jit`, `_insert_impl`) carries the same arguments
    if (
        meth not in self.pkg.interface_methods
        and re.sub(r"^_+|_(jit|impl|fn|inner)$", "", meth) not in self.pkg.interface_methods
    ):
      return  # argument switches only on interface methods: an inner helper's flags are its caller's business
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      params = {a.arg for a in node.args.args + node.args.kwonlyargs} - {"self", "cls"}
    for n in ast.walk(test):
      if isinstance(n, ast.Name) and n.id in params:
        self.switches[self.cur].setdefault("arg:" + n.id, where)

  def walk(self, path, node, loc, via, cls):
    """Visit a statement / expression, pruning dispatch on other models."""
    if isinstance(node, ast.If):
      k = self.keys.test_kind(node.test)
      if k is None:
        cv = self.keys.const_test(node.test)
        if cv is not None:
          self.keys.pruned.append("%s:%d %s branch" % (path, node.lineno, "else" if cv else "if"))
          self.walk_block(path, node.body if cv else node.orelse, loc, via, cls)
          return
      self.refs(path, node.test, loc, via, cls, shallow=True)
      if k == "match":
        self.walk_block(path, node.body, loc, via, cls)
        return
      if k == "other":
        self.walk_block(path, node.orelse, loc, via, cls)
        return
      self.record_switches(path, node.test)
      outer = self.site
      kind = self.keys.condition_kind(node.test)
      here = "%s:%d [%s]: %s" % (path, node.lineno, kind, ast.unparse(node.test)[:160])
      # the reach of code under nested branches is as weak as its weakest branch: a runtime branch wins
      self.site = outer if (outer and ("[runtime]" in outer or kind != "runtime")) else here
      self.walk_block(path, node.body, loc, via, cls)
      self.walk_block(path, node.orelse, loc, via, cls)
      self.site = outer
      return
    if isinstance(node, ast.Dict):
      k = self.keys.dict_kind(node)
      for key, val in zip(node.keys, node.values):
        if k is None or (k == "match" and self.keys.key_of(key) == "match"):
          if key is not None:
            self.refs(path, key, loc, via, cls, shallow=True)
          self.walk(path, val, loc, via, cls)
      return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in getattr(self, "_nested", {}):
      return  # walked when referenced
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      self.walk_block(path, node.body, loc, via, cls)
      return
    if isinstance(node, ast.Lambda):
      self.walk(path, node.body, loc, via, cls)
      return
    if isinstance(node, (ast.Name, ast.Attribute)):
      self.refs(path, node, loc, via, cls)
      return
    if isinstance(node, (ast.For, ast.While)):
      # a loop whose trip count is an argument or a run-selectable config field (`for _ in range(num_samples)`,
      # `while i < cfg.max_target_length`) is a behaviour switch too: zero, one and several iterations
      self.record_switches(path, node.iter if isinstance(node, ast.For) else node.test)
    if isinstance(node, ast.IfExp):
      cv = (
          self.keys.const_test(node.test)
          if self.keys.test_kind(node.test) is None
          else (self.keys.test_kind(node.test) == "match")
      )
      if cv is not None:
        self.walk(path, node.body if cv else node.orelse, loc, via, cls)
        return
      self.record_switches(path, node.test)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load):
      # `layer_map[cfg.decoder_block]`: the dict was already pruned where it was defined
      self.walk(path, node.slice, loc, via, cls)
      self.refs(path, node.value, loc, via, cls, shallow=True)
      return
    for child in ast.iter_child_nodes(node):
      self.walk(path, child, loc, via, cls)

  def refs(self, path, node, loc, via, cls, shallow=False):
    for n in [node] if shallow else [node]:
      for sub in ast.walk(n):
        if isinstance(sub, ast.Attribute):
          ch = attr_chain(sub)
          if not ch:
            continue
          if ch[0] in ("self", "cls") and cls and len(ch) >= 2:
            self.add_method(path, cls, ch[1], via)
            continue
          self.resolve_chain(path, ch, loc, via)
        elif isinstance(sub, ast.Name):
          nested = getattr(self, "_nested", {})
          if sub.id in nested and sub.id not in self._nested_done:
            self._nested_done.add(sub.id)
            self.walk_block(path, nested[sub.id].body, loc, via, cls)
            continue
          for f, q in self.pkg.lookup(path, sub.id, loc):
            self.add(f, q, via)

  def add_method(self, path, cls, name, via, depth=0):
    """`self.name` in class `cls` of `path`: the method of the class, else of its in-package bases."""
    if depth > 8:
      return
    if find_def(self.pkg, path, "%s.%s" % (cls, name)) is not None:
      self.add(path, "%s.%s" % (cls, name), via)
      return
    node = find_def(self.pkg, path, cls)
    if not isinstance(node, ast.ClassDef):
      return
    for b in node.bases:
      ch = attr_chain(b)
      if not ch:
        continue
      for f, q in self.pkg.lookup(path, ch[0]):
        if q == "<module>" and len(ch) >= 2:
          for g, q2 in self.pkg.lookup(f, ch[-1]):
            self.add_method(g, q2, name, via, depth + 1)
        elif q != "<module>":
          self.add_method(f, q, name, via, depth + 1)

  def resolve_chain(self, path, ch, loc, via):
    hits = self.pkg.lookup(path, ch[0], loc)
    for f, q in hits:
      if q != "<module>":
        self.add(f, q, via)
        if len(ch) >= 2 and isinstance(find_def(self.pkg, f, q), ast.ClassDef):
          self.add_method(f, q, ch[1], via)
        continue
      # module attribute chain: a.b.c -> submodule or symbol
      mod = self.pkg.file_module(f)
      for i in range(1, len(ch)):
        sub = "%s.%s" % (mod, ch[i])
        sf = self.pkg.module_file(sub)
        if sf:
          mod, f = sub, sf
          continue
        for g, q2 in self.pkg.lookup(f, ch[i]):
          self.add(g, q2, via)
          if i + 1 < len(ch) and isinstance(find_def(self.pkg, g, q2), ast.ClassDef):
            self.add_method(g, q2, ch[i + 1], via)
        break


# ================================================================================================ entry points
def dispatch_sites(pkg, keys):
  """[(file, enclosing qual or '<module>', node)] of dict entries / if-branches keyed by this model's keys."""
  out = []
  for path in sorted(pkg.files):
    if not pkg.usable(path):
      continue
    text = pkg.tree.read(path)
    if not (any(s in text for s in keys.strings) or any(m in text for _, m in keys.members)):
      continue
    tree = pkg.parse(path)

    def visit(node, qual):
      for child in ast.iter_child_nodes(node):
        q = qual
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
          q = child.name if qual == "<module>" else "%s.%s" % (qual, child.name)
        if isinstance(child, ast.If) and keys.test_kind(child.test) == "match":
          out.append((path, qual, child))
        if isinstance(child, ast.Dict) and keys.dict_kind(child) == "match":
          out.append((path, qual, child))
        visit(child, q)

    visit(tree, "<module>")
  return out


def yml_values(text, fields):
  vals = {}
  for f in fields:
    m = re.search(r"(?m)^%s\s*:\s*['\"]?([\w.\-]+)" % re.escape(f), text)
    if m:
      vals[f] = m.group(1)
  return vals


def yml_scalars(text):
  vals = {}
  for m in re.finditer(r"(?m)^([A-Za-z_]\w*)\s*:\s*(.*?)\s*(?:#.*)?$", text):
    k, v = m.group(1), m.group(2).strip()
    if v == "" or v.startswith(("[", "{", "|", ">")):
      continue
    v = v.strip("'\"")
    low = v.lower()
    if low in ("true", "false"):
      vals[k] = low == "true"
    elif low in ("null", "none", "~"):
      vals[k] = None if low != "none" else "none"
    elif re.fullmatch(r"-?\d+", v):
      vals[k] = int(v)
    elif re.fullmatch(r"-?\d*\.\d+(e-?\d+)?|-?\d+e-?\d+", low):
      vals[k] = float(v)
    else:
      vals[k] = v
  return vals


def typed_defaults(tree, path, enum_values):
  """Defaults of a typed config module: `name: T = Field(<default>, ...)` / `name: T = <constant>` in its classes."""
  out = {}
  if not path or not tree.blob(path):
    return out
  for cls in ast.parse(tree.read(path)).body:
    if not isinstance(cls, ast.ClassDef):
      continue
    for st in cls.body:
      if not (isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None):
        continue
      v = st.value
      if isinstance(v, ast.Call) and (attr_chain(v.func) or [""])[-1] == "Field":
        v = v.args[0] if v.args else next((k.value for k in v.keywords if k.arg == "default"), None)
      if isinstance(v, ast.Constant):
        out[st.target.id] = v.value
      elif isinstance(v, ast.Attribute):
        ch = attr_chain(v)
        if ch and len(ch) >= 2 and (ch[-2], ch[-1]) in enum_values:
          out[st.target.id] = enum_values[(ch[-2], ch[-1])]
  return out


def config_constants(tree, mt_cfg, ymls, enum_values=None):
  """Fields with the same value in every model yml (after base.yml) and not declared variable: branches on them are
  resolved for this model. Variable fields (`variable_fields`: settings a user selects per run, e.g. scan_layers,
  dtype, quantization, attention kernel, chunked prefill) are never constant-folded."""
  base = typed_defaults(tree, mt_cfg.get("typed_config"), enum_values or {})
  for y in mt_cfg.get("extra_ymls", ["src/maxtext/configs/base.yml"]):
    if tree.blob(y):
      base.update(yml_scalars(tree.read(y)))
  per = []
  for y in ymls:
    d = dict(base)
    d.update(yml_scalars(tree.read(y)))
    per.append(d)
  var = set(mt_cfg.get("variable_fields", []))
  out = {}
  for k in set().union(*per) if per else ():
    vs = [d.get(k, "__missing__") for d in per]
    if "__missing__" not in vs and all(v == vs[0] for v in vs) and k not in var:
      out[k] = vs[0]
  return out


def family_members(cfg, tree, ymls, hf_types):
  """Siblings of the run's model (`family: true`): every yml under the model-config directory whose decoder block is
  one of the run's, and every entry of the converter's checkpoint-config tables (`config_table_module`) keyed by such a
  yml's model name or pointing at a config whose `model_type` is one of the reference's model types."""
  mt_cfg = cfg["mt"]
  blocks = {yml_values(tree.read(y), ["decoder_block"]).get("decoder_block") for y in ymls} - {None}
  ydir = os.path.dirname(ymls[0]).rstrip("/") + "/"
  out, stems = [], set()
  for p in sorted(tree.files(ydir)):
    if (
        p.endswith(".yml")
        and yml_values(tree.read(p), ["decoder_block"]).get("decoder_block") in blocks
        and not any(fnmatch.fnmatchcase(os.path.basename(p)[:-4], g) for g in cfg.get("family_exclude", []))
    ):
      stem = os.path.basename(p)[:-4]
      stems.add(stem)
      out.append({"kind": "yml", "name": stem, "path": p, "where": p})
  mod = mt_cfg.get("config_table_module")
  if mod and tree.blob(mod):
    tm = ast.parse(tree.read(mod))
    dicts, configs = {}, {}
    for n in tm.body:
      if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
        name = n.targets[0].id
        if isinstance(n.value, ast.Dict):
          mtype = None
          for k, v in zip(n.value.keys, n.value.values):
            if isinstance(k, ast.Constant) and k.value == "model_type" and isinstance(v, ast.Constant):
              mtype = v.value
          dicts[name] = mtype
        elif isinstance(n.value, ast.Call):
          for kw in n.value.keywords:
            if kw.arg is None and isinstance(kw.value, ast.Name):
              configs[name] = kw.value.id
    for n in tm.body:
      if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict):
        for k, v in zip(n.value.keys, n.value.values):
          if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Name)):
            continue
          dname = configs.get(v.id, v.id if v.id in dicts else None)
          if k.value in stems or (dname and dicts.get(dname) in hf_types):
            out.append(
                {
                    "kind": "table_entry",
                    "name": "table:" + k.value,
                    "path": mod,
                    "where": "%s:%d (%s -> %s)" % (mod, k.lineno, k.value, dname or v.id),
                }
            )
  seen, uniq = set(), []
  for m in out:
    if m["name"] not in seen:
      seen.add(m["name"])
      uniq.append(m)
  return uniq


def hf_model_types(pkg, files):
  types = set()
  for f in files:
    for n in ast.walk(pkg.parse(f)):
      if (
          isinstance(n, ast.Assign)
          and any(isinstance(t, ast.Name) and t.id == "model_type" for t in n.targets)
          and isinstance(n.value, ast.Constant)
          and isinstance(n.value.value, str)
      ):
        types.add(n.value.value)
  return types


def class_by_name(pkg, name, hint_dirs):
  """File defining class `name`, searched in the model directories whose name matches the class name prefix."""
  low = name.lower()
  dirs = sorted({p.rsplit("/", 2)[0] + "/" + p.rsplit("/", 2)[1] for p in pkg.files if "/models/" in p})
  cands = [d for d in dirs if low.startswith(d.rsplit("/", 1)[1].replace("_", ""))] + list(hint_dirs)
  for d in sorted(cands, key=len, reverse=True):
    for p in sorted(pkg.files):
      if p.startswith(d + "/") and p.endswith(".py") and ("class %s(" % name) in pkg.tree.read(p):
        return p
  return None


# ================================================================================================ clustering
CATEGORY_RULES = [
    ("converter", r"checkpoint_conversion/|convert_|param_mapping|weight_mapping|hook_fn|_HOOK_|_PARAM_MAPPING"),
    ("config", r"\.yml$|/configs?/|configuration_|pyconfig|Config\b|config_types|hf_model_configs"),
    (
        "cache_engine",
        r"/inference/|kvcache|KVCache|maxengine|MaxEngine|cache_utils|Cache\b|generate|prefill|" r"insert|decode_state",
    ),
    ("processor", r"/multimodal/|input_pipeline|processing_|processor|Processor|preprocess|tokeniz"),
    ("mask_packing", r"mask|Mask|segment|packing|packed|causal|bidirectional"),
    ("rope", r"rope|Rope|RoPE|rotary|Rotary|position_id|positional"),
    ("attention", r"attention|Attention|attn|Attn|splash|flash|dot_product|ragged|paged|/kernels/"),
    ("layer", r".*"),
]
MODALITY_RULES = [
    ("vision", r"vision|Vision|visual|Visual|vit|ViT|image|Image|video|Video|patch|Patch|pixel|grid"),
    ("audio", r"audio|Audio|mel|whisper|speech"),
]

INPUT_PATHS = [
    ("images", r"pixel_values|image|images"),
    ("video", r"video|frames|pixel_values_videos|video_grid_thw"),
    ("several_media", r"grid_thw|num_images|num_videos|split_sizes|seqlens"),
    ("packed_rows", r"segment_ids|packing|packed|seqlens"),
    ("decode", r"MODEL_MODE_AUTOREGRESSIVE|autoregressive|past_key_values?|cache_position|decode"),
    ("chunked_prefill", r"chunk(ed)?_prefill|prefill_chunk|existing_prefix|ExistingPrefix"),
    ("scan_layers", r"scan_layers"),
    ("dtype", r"\bdtype\b|bfloat16|weight_dtype|quant"),
]


def categorize(path, qual):
  s = "%s %s" % (path, qual)
  for cat, rx in CATEGORY_RULES:
    if re.search(rx, s):
      return cat
  return "layer"


def modality_of(path, qual):
  s = "%s %s" % (path, qual)
  for mod, rx in MODALITY_RULES:
    if re.search(rx, s):
      return mod
  return "text"


# ================================================================================================ main
DEPRECATED_ENGINE_GLOBS = [
    "src/maxtext/inference/maxengine/*",
    "src/maxtext/inference/jetstream*",
    "src/maxtext/inference/jetstream_pathways/*",
    # drivers built on MaxEngine
    "src/maxtext/inference/decode.py",
    "src/maxtext/inference/decode_multi.py",
    "src/maxtext/inference/offline_engine.py",
    "src/maxtext/inference/inference_microbenchmark*.py",
]
# kvcache.py stays in scope: the model's attention layers call it directly. A finding there that only the engine reaches
# is logged as "deprecated target" by triage.


def run(cfg, out, cache):
  mt_cfg, hf_cfg = cfg["mt"], cfg["hf"]
  mt_tree = gitsrc.GitTree(mt_cfg["repo"], mt_cfg["commit"], cache)
  hf_tree = gitsrc.GitTree(hf_cfg["repo"], hf_cfg["commit"], cache)
  # MaxEngine / JetStream (src/maxtext/inference/maxengine, the decode engine) is a deprecated target: excluded by
  # default (the closure stops there); `include_deprecated_engine: true` brings it back for an explicit engine study
  mt_stop = list(mt_cfg.get("stop_globs", []))
  if not cfg.get("include_deprecated_engine"):
    mt_stop += DEPRECATED_ENGINE_GLOBS
  mt = Package(
      mt_tree, mt_cfg.get("src_root", "src/"), mt_cfg.get("package", "maxtext"), mt_cfg.get("exclude_globs", []), mt_stop
  )
  hf = Package(
      hf_tree,
      hf_cfg.get("src_root", "src/"),
      hf_cfg.get("package", "transformers"),
      hf_cfg.get("exclude_globs", []),
      hf_cfg.get("stop_globs", []),
  )
  # --- MaxText keys from the yml(s)
  strings, ymls = set(), []
  for y in mt_cfg["ymls"]:
    text = mt_tree.read(y)
    ymls.append(y)
    strings.update(
        yml_values(
            text,
            mt_cfg.get(
                "dispatch_fields", ["decoder_block", "vision_encoder_block", "audio_encoder_block", "audio_decoder_block"]
            ),
        ).values()
    )
    strings.add(os.path.basename(y)[:-4])  # model name = yml stem
  strings -= set(mt_cfg.get("ignore_keys", ["none", "default", "None"]))
  mkeys = Keys(strings)
  mkeys.learn_enums(mt)
  mkeys.config = config_constants(mt_tree, mt_cfg, ymls, mkeys.enum_values)
  dfields = mt_cfg.get(
      "dispatch_fields", ["decoder_block", "vision_encoder_block", "audio_encoder_block", "audio_decoder_block"]
  )
  mkeys.learn_enums(mt, enum_only={str(mkeys.config[f]) for f in dfields if f in mkeys.config} - strings)
  mkeys.variable = set(mt_cfg.get("variable_fields", []))
  mkeys.learn_flags(mt)
  mt.class_methods |= set(mt_cfg.get("class_methods", []))
  mt.interface_methods |= set(mt_cfg.get("interface_methods", []))
  mcl = Closure("mt", mt, mkeys)
  sites = dispatch_sites(mt, mkeys)
  for path, qual, node in sites:
    via = "dispatch %s:%d" % (path, node.lineno)
    if qual != "<module>":
      mcl.add(path, qual, via)
    loc = mcl.local_imports(path, find_def(mt, path, qual) or node) if qual != "<module>" else {}
    loc.update(mcl.local_imports(path, node))
    if isinstance(node, ast.If):
      for s in node.body:
        mcl.walk(path, s, loc, via, qual.rsplit(".", 1)[0] if "." in qual else None)
    else:
      for k, v in zip(node.keys, node.values):
        if mkeys.key_of(k) == "match":
          mcl.walk(path, v, loc, via, None)

  skipped_engine = []
  for e in mt_cfg.get("entries", []):
    f, q = e.split(":", 1)
    if not cfg.get("include_deprecated_engine") and any(fnmatch.fnmatch(f, g) for g in DEPRECATED_ENGINE_GLOBS):
      skipped_engine.append(e)
      continue
    mcl.add(f, q, "entry")
    # an entry method runs on an object its class's constructor built: the constructor is an entry too
    if "." in q and find_def(mt, f, q.rsplit(".", 1)[0] + ".__init__") is not None:
      mcl.add(f, q.rsplit(".", 1)[0] + ".__init__", "entry (constructor of %s)" % q.rsplit(".", 1)[0])
  mcl.run()
  # --- HF entries
  model_files = [
      p
      for p in sorted(hf.files)
      if p.startswith(hf_cfg["model_dir"].rstrip("/") + "/")
      and re.match(
          r"(%s)"
          % "|".join(
              hf_cfg.get(
                  "module_prefixes",
                  ["modeling_", "processing_", "image_processing_", "video_processing_", "configuration_"],
              )
          ),
          os.path.basename(p),
      )
  ]
  types = hf_model_types(hf, model_files)
  hkeys = Keys(types)
  hf.all_methods_globs = [hf_cfg["model_dir"].rstrip("/") + "/*"]
  hf.class_methods |= set(hf_cfg.get("class_methods", ["preprocess", "_preprocess", "__call__"]))
  hf.interface_methods |= set(hf_cfg.get("interface_methods", []))
  hcl = Closure("hf", hf, hkeys)
  for f in model_files:
    for node in hf.parse(f).body:
      if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        hcl.add(f, node.name, "model module")
  for e in hf_cfg.get("entries", []):  # reference-side entry points outside the model's modules (e.g. dequantisation)
    f, q = e.split(":", 1)
    hcl.add(f, q, "entry")
  auto_hits = []
  for f in sorted(p for p in hf.files if p.startswith(hf_cfg.get("auto_dir", "src/transformers/models/auto/"))):
    for n in ast.walk(hf.parse(f)):
      if isinstance(n, ast.Tuple) and n.elts and isinstance(n.elts[0], ast.Constant) and n.elts[0].value in types:
        for e in ast.walk(n):
          if isinstance(e, ast.Constant) and isinstance(e.value, str) and re.fullmatch(r"[A-Z]\w+", e.value):
            cf = class_by_name(hf, e.value, [hf_cfg["model_dir"].rstrip("/")])
            if cf:
              hcl.add(cf, e.value, "auto mapping %s:%d" % (f, n.lineno))
              auto_hits.append((f, e.value, cf))
  hcl.run()
  # --- items
  items = []
  for side, cl, pkg in (("mt", mcl, mt), ("hf", hcl, hf)):
    for (f, q), via in cl.items.items():
      node = find_def(pkg, f, q) if q != "<module>" else None
      kind = (
          "class"
          if isinstance(node, ast.ClassDef)
          else "function"
          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
          else "assign"
          if node is not None
          else "module"
      )
      if kind == "function" and "." in q and isinstance(find_def(pkg, f, q.rsplit(".", 1)[0]), ast.ClassDef):
        kind = "method"
      line = getattr(node, "lineno", 1)
      end = getattr(node, "end_lineno", line)
      boundary = match_any(f, pkg.stop)
      site = cl.dyn.get((f, q))
      items.append(
          {
              "side": side,
              "file": f,
              "line": line,
              "end_line": end,
              "qualname": q,
              "kind": kind + (" (boundary)" if boundary else ""),
              "via": via,
              "reach": "dynamic" if site else "static",
              "branch_site": site or "",
              "switches": ",".join(sorted(cl.switches.get((f, q), {}))),
              "_switches": dict(cl.switches.get((f, q), {})),
          }
      )
  family = family_members(cfg, mt_tree, ymls, types) if cfg.get("family") else []
  for y in (
      ymls
      + mt_cfg.get("extra_ymls", ["src/maxtext/configs/base.yml"])
      + sorted({m["path"] for m in family if m["kind"] == "yml" and m["path"] not in ymls})
  ):
    if mt_tree.blob(y):
      items.append(
          {
              "side": "mt",
              "file": y,
              "line": 1,
              "end_line": mt_tree.read(y).count("\n") + 1,
              "qualname": "<yml>",
              "kind": "yml",
              "via": "model config",
              "reach": "static",
              "branch_site": "",
              "switches": "",
              "_switches": {},
          }
      )
  items.sort(key=lambda it: (it["side"], it["file"], it["line"], it["qualname"]))
  for i, it in enumerate(items, 1):
    it["item"] = "I%05d" % i
    it["category"] = categorize(it["file"], it["qualname"])
    it["modality"] = modality_of(it["file"], it["qualname"])
    it["unit"] = (
        "%s.%s" % (it["category"], it["modality"])
        if it["category"] not in ("converter", "config", "cache_engine")
        else it["category"]
    )
  # --- file reach: a file is static if any of its items is reached statically; a dynamic file is pinned when its
  # branch reads only configuration (it can be true for some run of the ymls), not when it depends on runtime values
  file_reach = {}
  for it in items:
    key = (it["side"], it["file"])
    if it["reach"] == "static":
      file_reach[key] = ("static", "")
    elif key not in file_reach:
      file_reach[key] = ("dynamic", it["branch_site"])
    elif file_reach[key][0] == "dynamic" and "[runtime]" in file_reach[key][1] and "[config]" in it["branch_site"]:
      file_reach[key] = ("dynamic", it["branch_site"])
  # "all" (default): a runtime condition cannot be evaluated from the ymls, so it can be true; branches whose
  # condition the ymls decide are resolved during the closure and never reach. "config": pin dynamic files only when
  # their branch reads configuration alone. "none": static files only.
  pin_dynamic = cfg.get("pin_dynamic", "all")

  def pinned(key):
    reach, site = file_reach[key]
    return reach == "static" or pin_dynamic == "all" or (pin_dynamic == "config" and "[config]" in site)

  # --- units and input paths
  units = collections.OrderedDict()
  for it in items:
    u = units.setdefault(
        it["unit"],
        {
            "unit": it["unit"],
            "category": it["category"],
            "modality": it["modality"],
            "hf": [],
            "mt": [],
            "paths": collections.OrderedDict(),
            "switches": collections.OrderedDict(),
        },
    )
    u[it["side"]].append(it)
    if pinned((it["side"], it["file"])):
      for sw, where in sorted(it["_switches"].items()):
        u["switches"].setdefault(sw, where)
  for u in units.values():
    for it in u["hf"] + u["mt"]:
      tree = hf_tree if it["side"] == "hf" else mt_tree
      if it["kind"].startswith("module"):
        continue
      lines = tree.read(it["file"]).split("\n")[it["line"] - 1 : it["end_line"]]
      text = "\n".join(lines)
      for pid, rx in INPUT_PATHS:
        if pid not in u["paths"] and re.search(rx, text):
          u["paths"][pid] = "%s:%d" % (it["file"], it["line"])
  # --- matrix
  with open(os.path.join(REPO, "tools", "translation_catalog.json"), encoding="utf-8") as cf:
    cat = json.load(cf)
  rows = []
  for u in units.values():
    for prop in cat["properties"]:
      pid = prop["id"]
      app = cat["applicability"].get(u["category"], {}).get(pid, "na")
      if pid == "switch":
        for sw, where in u["switches"].items():
          kind = sw.split(":", 1)[0]
          a = cat["switch_applicability"].get(u["category"], {}).get(kind, "na")
          if a != "na":
            rows.append(
                {
                    "cell": "%s/switch:%s" % (u["unit"], sw),
                    "unit": u["unit"],
                    "property": "switch:" + sw,
                    "applicability": a,
                    "status": "TODO",
                    "evidence": "branch at " + where,
                }
            )
        continue
      if pid == "input_path":
        for ip, ev in u["paths"].items():
          a = cat["input_path_applicability"].get(u["category"], {}).get(ip, "na")
          if a != "na":
            rows.append(
                {
                    "cell": "%s/input:%s" % (u["unit"], ip),
                    "unit": u["unit"],
                    "property": "input:" + ip,
                    "applicability": a,
                    "status": "TODO",
                    "evidence": "detected at " + ev,
                }
            )
        continue
      if app == "na":
        continue
      if pid == "switch":
        for sw, where in u["switches"].items():  # (handled before the applicability check below)
          kind = sw.split(":", 1)[0]
          a = cat["switch_applicability"].get(u["category"], {}).get(kind, "na")
          if a != "na":
            rows.append(
                {
                    "cell": "%s/switch:%s" % (u["unit"], sw),
                    "unit": u["unit"],
                    "property": "switch:" + sw,
                    "applicability": a,
                    "status": "TODO",
                    "evidence": "branch at " + where,
                }
            )
        continue
      if pid == "kernel_dispatch" and not any(
          re.search(r"/kernels/|splash|flash|ragged|paged|pallas", it["file"] + it["qualname"]) for it in u["mt"]
      ):
        continue
      rows.append(
          {
              "cell": "%s/%s" % (u["unit"], pid),
              "unit": u["unit"],
              "property": pid,
              "applicability": app,
              "status": "TODO",
              "evidence": "",
          }
      )
  # family sweep: every sibling yml and converter checkpoint-table entry of the same decoder block is a config_fit cell
  cfg_unit = next((u for u in units if units[u]["category"] == "config"), "config")
  for m in family:
    rows.append(
        {
            "cell": "%s/config_fit:%s" % (cfg_unit, m["name"]),
            "unit": cfg_unit,
            "property": "config_fit:" + m["name"],
            "applicability": "req",
            "status": "TODO",
            "evidence": "family %s: %s" % (m["kind"], m["where"]),
        }
    )
  # --- write
  os.makedirs(out, exist_ok=True)
  with open(os.path.join(out, "ITEMS.tsv"), "w", encoding="utf-8") as fh:
    fh.write("\t".join(ITEM_COLS) + "\n")
    for it in items:
      fh.write("\t".join(str(it[c]).replace("\t", " ") for c in ITEM_COLS) + "\n")
  with open(os.path.join(out, "UNITS.tsv"), "w", encoding="utf-8") as fh:
    fh.write("\t".join(UNIT_COLS) + "\n")
    for u in units.values():
      fs = sorted({(it["side"], it["file"]) for it in u["hf"] + u["mt"]})
      dyn = [
          "%s@%s" % (f, file_reach[(sd, f)][1].split(" ", 1)[0]) for sd, f in fs if file_reach[(sd, f)][0] == "dynamic"
      ]
      reach = "dynamic" if len(dyn) == len(fs) else ("mixed" if dyn else "static")
      fh.write(
          "\t".join(
              [
                  u["unit"],
                  u["category"],
                  u["modality"],
                  str(len(u["hf"])),
                  str(len(u["mt"])),
                  ",".join(sorted({it["file"] for it in u["hf"]})),
                  ",".join(sorted({it["file"] for it in u["mt"]})),
                  reach,
                  ",".join(dyn),
                  ",".join(u["paths"]),
                  ",".join(u["switches"]),
              ]
          )
          + "\n"
      )
  with open(os.path.join(out, "DYNAMIC.tsv"), "w", encoding="utf-8") as fh:
    fh.write("side\tfile\tpinned\tbranch_site\n")
    for (sd, f), (reach, site) in sorted(file_reach.items()):
      if reach == "dynamic":
        fh.write("%s\t%s\t%s\t%s\n" % (sd, f, "yes" if pinned((sd, f)) else "no", site.replace("\t", " ")))
  with open(os.path.join(out, "MATRIX.tsv"), "w", encoding="utf-8") as fh:
    fh.write("\t".join(MATRIX_COLS) + "\n")
    for r in rows:
      fh.write("\t".join(r[c] for c in MATRIX_COLS) + "\n")
  sources = []
  for side, cfgs, tree in (("hf", hf_cfg, hf_tree), ("mt", mt_cfg, mt_tree)):
    for f in sorted({it["file"] for it in items if it["side"] == side}):
      if not pinned((side, f)):
        continue
      sources.append(
          {
              "side": side,
              "repo": cfgs["repo"],
              "commit": cfgs["commit"],
              "path": f,
              "blob": tree.blob(f),
              "reach": file_reach[(side, f)][0],
          }
      )
  with open(os.path.join(out, "SOURCES.json"), "w", encoding="utf-8") as sf:
    json.dump(sources, sf, indent=1)
  summary = {
      "model": cfg.get("model"),
      "deprecated_engine_entries_skipped": skipped_engine,
      "mt_keys": sorted(mkeys.strings),
      "mt_flags": {k: v for k, v in sorted(mkeys.flags.items())},
      "config_pruned": sorted(set(mkeys.pruned)),
      "variable_fields": sorted(mt_cfg.get("variable_fields", [])),
      "mt_enum_members": sorted("%s.%s" % m for m in mkeys.members),
      "hf_model_types": sorted(types),
      "dispatch_sites": ["%s:%d" % (p, n.lineno) for p, _, n in sites],
      "auto_mappings": ["%s -> %s (%s)" % x for x in auto_hits],
      "items": {"mt": sum(1 for it in items if it["side"] == "mt"), "hf": sum(1 for it in items if it["side"] == "hf")},
      "files": {
          "mt": len({it["file"] for it in items if it["side"] == "mt"}),
          "hf": len({it["file"] for it in items if it["side"] == "hf"}),
      },
      "units": len(units),
      "cells": len(rows),
      "family": family,
      "reach": {
          "static_files": sum(1 for v in file_reach.values() if v[0] == "static"),
          "dynamic_files": sum(1 for v in file_reach.values() if v[0] == "dynamic"),
          "dynamic_pinned": sum(1 for k, v in file_reach.items() if v[0] == "dynamic" and pinned(k)),
          "dynamic_not_pinned": sum(1 for k, v in file_reach.items() if v[0] == "dynamic" and not pinned(k)),
          "pin_dynamic": pin_dynamic,
      },
      "pinned_files": {
          "mt": sum(1 for x in sources if x["side"] == "mt"),
          "hf": sum(1 for x in sources if x["side"] == "hf"),
      },
      "by_unit": {u["unit"]: {"hf": len(u["hf"]), "mt": len(u["mt"]), "paths": list(u["paths"])} for u in units.values()},
  }
  with open(os.path.join(out, "INVENTORY.json"), "w", encoding="utf-8") as sf:
    json.dump(summary, sf, indent=1, sort_keys=True)
  return summary, sources


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument(
      "--cache",
      default=os.environ.get("LTV_SOURCE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "ltv-sources"),
  )
  ap.add_argument("--write-config", help="write a run config: the input config's `run` fields + the generated sources")
  a = ap.parse_args()
  with open(a.config, encoding="utf-8") as cf:
    cfg = json.load(cf)
  summary, sources = run(cfg, a.out, a.cache)
  print(
      "INVENTORY units %d cells %d files mt %d hf %d items mt %d hf %d"
      % (
          summary["units"],
          summary["cells"],
          summary["files"]["mt"],
          summary["files"]["hf"],
          summary["items"]["mt"],
          summary["items"]["hf"],
      )
  )
  if a.write_config:
    run_cfg = dict(cfg.get("run", {}))
    run_cfg["model"] = cfg.get("model", run_cfg.get("model"))
    run_cfg["sources"] = sources
    run_cfg["blind_patterns"] = qualify_blind_patterns(run_cfg.get("blind_patterns", {}), sources)
    run_cfg["inventory_dir"] = os.path.relpath(os.path.abspath(a.out), os.path.dirname(os.path.abspath(a.write_config)))
    with open(a.write_config, "w", encoding="utf-8") as wf:
      json.dump(run_cfg, wf, indent=1)
    print("RUN CONFIG %s sources %d" % (a.write_config, len(sources)))


def qualify_blind_patterns(bp, sources):
  """Make each side's blind patterns side-specific: a pattern that also matches a source of the other side (e.g. a
  model name present in both trees) is anchored to its own side's source root, so it cannot flag legitimate reads."""
  out = {}
  roots = {"mt": "src/maxtext/", "hf": "src/transformers/"}
  for side, pats in (bp or {}).items():
    other = [s["path"] for s in sources if s["side"] != side]
    new = []
    for p in pats:
      if any(re.search(p, x, re.I) for x in other):
        q = p if p.startswith(roots.get(side, "")) else roots.get(side, "") + ".*" + p
        new.append(q)
      else:
        new.append(p)
    out[side] = new
  return out


if __name__ == "__main__":
  main()
