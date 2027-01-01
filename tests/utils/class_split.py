# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deals whole test classes to CI shards.

A test's duration depends on which test ran before it on the same shard: the first test of a
compile family pays the XLA compile, later ones reuse it. pytest-split deals single tests and its
deal changes whenever the selected tests or the recorded durations change, so a different test
pays in the nightly run and in a PR run and the per-test duration check fires falsely. Dealing
whole classes keeps the tests of a class together and in collection order, so the compile shared
inside a class lands on the same test in every run. Reuse across classes is not controlled: the
deal still follows the recorded durations, so a class can move to another shard, away from the
class that compiled its programs first.

Used through the `--class-splits=N --class-group=G` options registered in tests/conftest.py. Keep
the `=` form: pytest reads the command line once before tests/conftest.py registers the options,
and in that pass a separate value counts as a test path. If a file or directory of that name
exists and no test path is given, pytest looks for conftest files there instead of under tests/
and then rejects the options. The durations are read from DURATIONS_FILE in the working directory,
the file the CI workflow downloads next to the checkout.
"""

import json
import os

import pytest

# `{nodeid: seconds}` written by tools/dev/convert_durations.py from the nightly baseline.
DURATIONS_FILE = ".test_durations"


def _strip_xdist_group_suffix(nodeid):
  """Strips a trailing `@<group>` added by pytest-xdist `--dist loadgroup`, ignoring `@` in paths or `[...]`."""
  sep_idx = nodeid.rfind("::")
  if sep_idx == -1:
    return nodeid
  if nodeid.endswith("]") and "]@" in nodeid:
    close_at = nodeid.rfind("]@")
    if close_at > sep_idx:
      prefix = nodeid[: close_at + 1]
      if prefix.count("[") > 0 and prefix.count("[") == prefix.count("]"):
        return prefix
  at_idx = nodeid.rfind("@")
  if at_idx > max(nodeid.rfind("]"), sep_idx):
    return nodeid[:at_idx]
  return nodeid


def group_key(nodeid):
  """Returns the split unit a nodeid belongs to: its class, or the function itself for module-level tests.

  'tests/unit/moe_test.py::RoutedMoeTest::test_x[p]' -> 'tests/unit/moe_test.py::RoutedMoeTest'
  'tests/unit/moe_test.py::test_fn[p]' -> 'tests/unit/moe_test.py::test_fn'
  The path is kept whole, so a '[' in a directory or file name cannot cut the key short, and parameters
  are stripped only from the class or function part, so a parameter value containing '::' cannot shift it.
  """
  nodeid = _strip_xdist_group_suffix(nodeid)
  parts = nodeid.split("::")
  if len(parts) < 2:
    return parts[0]
  name = parts[1]
  if nodeid.endswith("]") and "[" in name:
    name = name[: name.index("[")]
  return f"{parts[0]}::{name}"


def load_durations(path):
  """Reads a `{nodeid: seconds}` JSON file.

  Returns `(durations, warning)`; `warning` is empty when the file was usable. A missing or
  unreadable file is not fatal: the caller falls back to equal weights, which still gives a
  deterministic deal that keeps classes together.
  """
  if not os.path.isfile(path):
    return {}, f"durations file {path!r} not found; using equal weights"
  try:
    with open(path, "r", encoding="utf-8") as f:
      raw = json.load(f)
  except (OSError, ValueError) as e:
    return {}, f"durations file {path!r} could not be read ({e}); using equal weights"
  if not isinstance(raw, dict):
    return {}, f"durations file {path!r} is not a JSON object; using equal weights"
  durations = {}
  for key, value in raw.items():
    try:
      durations[str(key)] = float(value)
    except (TypeError, ValueError):
      continue
  for key, value in list(durations.items()):
    base = _strip_xdist_group_suffix(key)
    if base != key and base not in durations:
      durations[base] = value
  if not durations:
    return {}, f"durations file {path!r} holds no usable entries; using equal weights"
  return durations, ""


def xdist_group_key(item):
  """Returns the shard-split key for `item` in `xdist_group` mode.

  Items carrying an `xdist_group` marker (either explicit or auto-applied by `tests/conftest.py`
  for classes with `setUpClass` / class-scoped fixtures) share a key so they stay on the same CI
  shard and xdist worker. Ungrouped items use their own nodeid so stateless classes (such as
  `TrainCompile`) balance individually across all shards and workers.
  """
  marker = item.get_closest_marker("xdist_group") if hasattr(item, "get_closest_marker") else None
  if marker is None:
    return item.nodeid
  name = marker.kwargs.get("name")
  if not name and marker.args:
    name = marker.args[0]
  return f"xdist_group:{name}" if name else group_key(item.nodeid)


def _lookup_duration(durations, nodeid):
  """Returns the recorded duration for `nodeid`, falling back to the ungrouped nodeid without `@<group>`."""
  if nodeid in durations:
    return durations[nodeid]
  base = _strip_xdist_group_suffix(nodeid)
  if base != nodeid and base in durations:
    return durations[base]
  return None


def _is_unconditionally_skipped(item):
  """Returns whether `item` is statically skipped at collection time.

  Recognizes `@pytest.mark.skip`, `@pytest.mark.skipif` with no condition or a boolean `True`
  condition (without evaluating string expressions), and `@unittest.skip` / `skipIf(True, ...)`
  on either the test class or method.
  """
  get_closest_marker = getattr(item, "get_closest_marker", None)
  if get_closest_marker is not None and get_closest_marker("skip") is not None:
    return True
  iter_markers = getattr(item, "iter_markers", None)
  if iter_markers is not None:
    for mark in iter_markers("skipif"):
      conditions = (mark.kwargs["condition"],) if "condition" in mark.kwargs else mark.args
      if not conditions or any(isinstance(c, bool) and c for c in conditions):
        return True
  cls = getattr(item, "cls", None)
  if cls is not None and getattr(cls, "__unittest_skip__", False):
    return True
  obj = getattr(cls, getattr(item, "originalname", None) or "", None) if cls is not None else getattr(item, "obj", None)
  return bool(getattr(obj, "__unittest_skip__", False))


def _weights_and_members(nodeids, durations, key_fn=group_key, zero_weight_nodeids=()):
  """Returns `(weight per group key, members per group key as (collection index, nodeid))`.

  An item with no recorded duration is charged the mean of the durations recorded for the non-skipped
  items being dealt (1.0 when none are recorded), so entries for deselected or statically skipped
  tests cannot influence it. Items in `zero_weight_nodeids` receive weight 0.0 so large skipped
  suites cannot monopolize a CI shard.
  """
  zero_weight = set(zero_weight_nodeids)
  resolved = {n: d for n in nodeids if n not in zero_weight and (d := _lookup_duration(durations, n)) is not None}
  fallback = sum(resolved.values()) / len(resolved) if resolved else 1.0
  weights = {}
  members = {}
  for index, nodeid in enumerate(nodeids):
    key = key_fn(nodeid)
    weight = 0.0 if nodeid in zero_weight else resolved.get(nodeid, fallback)
    weights[key] = weights.get(key, 0.0) + weight
    members.setdefault(key, []).append((index, nodeid))
  return weights, members


def deal_groups(nodeids, durations, splits, key_fn=group_key, zero_weight_nodeids=(), order="collection"):
  """Deals whole group keys into `splits` shards, heaviest key first.

  Deterministic: keys are ordered by (-weight, key), each key goes to the currently lightest shard
  with ties broken by fewest items then lowest shard index. Inside each shard:
    - `order="collection"` (default): restores full collection order across groups (required on TPU
      so class order and compile sharing stay stable between PR and scheduled runs).
    - `order="longest_first"`: keeps groups in descending weight order (`(-weight, key)`), while
      preserving collection order within each group. Used on CPU with `pytest-xdist --dist loadgroup
      --no-loadscope-reorder` so 100s+ tests start at t=0 instead of forming a late-shard tail.
  Returns one list of nodeids per shard.
  """
  if splits < 1:
    raise ValueError(f"splits must be >= 1, got {splits}")
  if order not in ("collection", "longest_first"):
    raise ValueError(f"order must be 'collection' or 'longest_first', got {order!r}")
  weights, members = _weights_and_members(nodeids, durations, key_fn=key_fn, zero_weight_nodeids=zero_weight_nodeids)
  totals = [0.0] * splits
  shards = [[] for _ in range(splits)]
  for key in sorted(weights, key=lambda k: (-weights[k], k)):
    target = min(range(splits), key=lambda i: (totals[i], len(shards[i]), i))
    totals[target] += weights[key]
    shards[target].extend(members[key])
  if order == "longest_first":
    return [[nodeid for _, nodeid in shard] for shard in shards]
  return [[nodeid for _, nodeid in sorted(shard)] for shard in shards]


class ClassSplitPlugin:
  """Keeps only the groups dealt to this shard. Registered by tests/conftest.py."""

  def __init__(self, config, durations_path=DURATIONS_FILE):
    self.splits = config.getoption("class_splits")
    self.group = config.getoption("class_group")
    self.split_by = config.getoption("class_split_by") or "class"
    self.order = config.getoption("class_order") or "collection"
    self.durations_path = durations_path
    if self.splits is None or self.group is None:
      raise pytest.UsageError("--class-splits and --class-group must be given together")
    if self.splits < 1:
      raise pytest.UsageError(f"--class-splits must be >= 1, got {self.splits}")
    if not 1 <= self.group <= self.splits:
      raise pytest.UsageError(f"--class-group must be between 1 and {self.splits}, got {self.group}")
    if self.split_by not in ("class", "xdist_group"):
      raise pytest.UsageError(f"--class-split-by must be 'class' or 'xdist_group', got {self.split_by!r}")
    if self.order not in ("collection", "longest_first"):
      raise pytest.UsageError(f"--class-order must be 'collection' or 'longest_first', got {self.order!r}")
    self._report_lines = []

  def _report(self, config, text):
    """Shows `text` after pytest's collection summary, or prints it at once when there is no terminal reporter."""
    if config.pluginmanager.get_plugin("terminalreporter") is None:  # xdist worker, or -p no:terminal
      print(text)
    else:
      # Written now, the line would be glued to pytest's unterminated "collecting ... " in CI logs.
      self._report_lines.append(text)

  def pytest_report_collectionfinish(self):
    """Returns the class-split lines; pytest prints each on its own line after the collection summary."""
    return self._report_lines

  # trylast: run after pytest's -m deselection and after the marker hooks in tests/conftest.py.
  @pytest.hookimpl(trylast=True)
  def pytest_collection_modifyitems(self, config, items):
    """Keeps only the items dealt to this shard's group, deselecting the rest."""
    if not items:
      return
    durations, warning = load_durations(self.durations_path)
    if warning:
      self._report(config, f"[class-split] warning: {warning}")
    if self.split_by == "xdist_group":
      nodeid_to_key = {item.nodeid: xdist_group_key(item) for item in items}
      key_fn = nodeid_to_key.__getitem__
      unit_label = "groups"
    else:
      key_fn = group_key
      unit_label = "classes"
    zero_weight = {item.nodeid for item in items if _is_unconditionally_skipped(item)}
    shards = deal_groups(
        [item.nodeid for item in items],
        durations,
        self.splits,
        key_fn=key_fn,
        zero_weight_nodeids=zero_weight,
        order=self.order,
    )
    ordered_keep = shards[self.group - 1]
    keep = set(ordered_keep)
    if self.order == "longest_first":
      # Duplicate nodeids cannot occur in standard pytest, but map to queues defensively.
      by_nodeid = {}
      for item in items:
        by_nodeid.setdefault(item.nodeid, []).append(item)
      kept = [by_nodeid[nodeid].pop(0) for nodeid in ordered_keep if by_nodeid.get(nodeid)]
    else:
      kept = [item for item in items if item.nodeid in keep]
    dropped = [item for item in items if item.nodeid not in keep]
    items[:] = kept
    if dropped:
      config.hook.pytest_deselected(items=dropped)
    units = len({key_fn(item.nodeid) for item in kept})
    recorded = sum(
        1 for item in kept if item.nodeid not in zero_weight and _lookup_duration(durations, item.nodeid) is not None
    )
    self._report(
        config,
        f"[class-split] Running group {self.group}/{self.splits}: {len(kept)} tests in {units} {unit_label}, "
        f"{recorded} with a recorded duration",
    )


def pytest_addoption(parser):
  """Registers the class-level shard split options; pass them as --opt=value."""
  group = parser.getgroup("class-split", "deal whole test classes or xdist groups to CI shards")
  group.addoption(
      "--class-splits",
      type=int,
      default=None,
      help="Number of shards the collected tests are dealt into.",
  )
  group.addoption(
      "--class-group",
      type=int,
      default=None,
      help="1-based index of the shard to run; requires --class-splits.",
  )
  group.addoption(
      "--class-split-by",
      choices=("class", "xdist_group"),
      default="class",
      help="Grouping unit: 'class' keeps whole classes together; 'xdist_group' keeps only xdist_group items together.",
  )
  group.addoption(
      "--class-order",
      choices=("collection", "longest_first"),
      default="collection",
      help=(
          "Item ordering inside a shard: 'collection' keeps pytest collection order; "
          "'longest_first' orders groups heaviest-first (preserving order within each group)."
      ),
  )


def pytest_configure(config):
  """Registers ClassSplitPlugin when --class-splits or --class-group is set."""
  if (
      config.getoption("class_splits") is not None or config.getoption("class_group") is not None
  ) and not config.pluginmanager.has_plugin("classsplitplugin"):
    config.pluginmanager.register(ClassSplitPlugin(config), "classsplitplugin")
