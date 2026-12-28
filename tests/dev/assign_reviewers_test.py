# Copyright 2026 Google LLC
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

"""Unit tests for `.github/scripts/assign_reviewers.py`."""

import importlib.util
import pathlib
import types

import pytest
import yaml

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("assign_reviewers", _ROOT / ".github" / "scripts" / "assign_reviewers.py")
assign_reviewers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(assign_reviewers)

Pick = assign_reviewers.Pick

# A small stand-in for `.github/reviewers.yml`, shaped like the real pools.
CONFIG_DATA = {
    "reviewers_per_pr": 2,
    "fallback": ["fb1", "fb2", "fb3"],
    "pools": {
        "checkpoint_conversion": {
            "paths": ["src/maxtext/checkpoint_conversion"],
            "reviewers": ["ckpt1", "ckpt2", "ckpt3"],
        },
        "m3": {"paths": ["src/maxtext/m3/"], "reviewers": ["m3a", "m3b"]},
        "m3_diffuser_pipelines": {"paths": ["src/maxtext/m3/diffuser_pipelines"], "reviewers": ["diffuser"]},
        "docs": {"paths": ["docs"], "reviewers": ["doc1", "doc2"]},
        "eval": {"paths": ["src/maxtext/eval", "tests/unit/eval"], "reviewers": ["eval1", "eval2"]},
    },
}
CONFIG = assign_reviewers.parse_config(CONFIG_DATA)

CKPT_FILES = [
    "src/maxtext/checkpoint_conversion/utils/hf_model_configs.py",
    "src/maxtext/checkpoint_conversion/utils/hf_shape.py",
    "src/maxtext/checkpoint_conversion/utils/param_mapping.py",
]
DIFFUSER_FILE = "src/maxtext/m3/diffuser_pipelines/pipeline.py"
NO_LOAD = types.MappingProxyType({})


def _select(files, author="author", load=NO_LOAD, unavailable=(), config=CONFIG):
  return assign_reviewers.select_reviewers(files, config, author, load, unavailable)


def _logins(picks):
  return [pick.login for pick in picks]


def test_picks_the_least_loaded_reviewers_of_the_pool():
  picks = _select(CKPT_FILES[:1], load={"ckpt1": 3, "ckpt2": 0, "ckpt3": 1})

  assert picks == [
      Pick("ckpt2", "checkpoint_conversion", "checkpoint_conversion"),
      Pick("ckpt3", "checkpoint_conversion", "checkpoint_conversion"),
  ]


def test_unmatched_test_files_do_not_pull_in_the_fallback_pool():
  # Shaped like PR #7245: checkpoint conversion code plus a test that no pool covers. The fallback reviewers have
  # no open requests, but the test file must not make them candidates.
  files = [*CKPT_FILES, "tests/unit/m3/qwen3_8_flash_next/checkpoint_conversion_test.py"]

  picks = _select(files, load={"ckpt1": 5, "ckpt2": 5, "ckpt3": 5})

  assert _logins(picks) == ["ckpt1", "ckpt2"]


def test_uncovered_non_test_files_form_the_core_area():
  picks = _select(["src/maxtext/trainers/pre_train/train.py", "docs/guides/index.md"])

  assert picks == [Pick("fb1", "core", "fallback"), Pick("doc1", "docs", "docs")]


def test_most_specific_pool_wins_even_when_its_reviewer_is_busier():
  picks = _select([DIFFUSER_FILE], load={"diffuser": 9})

  assert picks == [
      Pick("diffuser", "m3_diffuser_pipelines", "m3_diffuser_pipelines"),
      Pick("m3a", "m3_diffuser_pipelines", "m3"),
  ]


def test_broader_pool_fills_in_when_the_author_owns_the_pool():
  picks = _select([DIFFUSER_FILE], author="diffuser")

  assert picks == [Pick("m3a", "m3_diffuser_pipelines", "m3"), Pick("m3b", "m3_diffuser_pipelines", "m3")]


def test_fallback_pool_fills_in_when_broader_pools_run_out():
  picks = _select([DIFFUSER_FILE], author="diffuser", unavailable=["m3a"])

  assert picks == [Pick("m3b", "m3_diffuser_pipelines", "m3"), Pick("fb1", "m3_diffuser_pipelines", "fallback")]


def test_each_of_the_top_areas_gets_one_reviewer():
  # Checkpoint conversion has more changed files, so it ranks first, but the diffuser area still gets its reviewer
  # even though the remaining checkpoint reviewers are less loaded.
  picks = _select([DIFFUSER_FILE, *CKPT_FILES[:2]], load={"diffuser": 9})

  assert picks == [
      Pick("ckpt1", "checkpoint_conversion", "checkpoint_conversion"),
      Pick("diffuser", "m3_diffuser_pipelines", "m3_diffuser_pipelines"),
  ]


def test_areas_beyond_the_top_ones_get_no_reviewer():
  files = [*CKPT_FILES[:2], "docs/a.md", "docs/b.md", "src/maxtext/eval/runner.py"]

  picks = _select(files)

  assert [(pick.login, pick.area) for pick in picks] == [("ckpt1", "checkpoint_conversion"), ("doc1", "docs")]


def test_test_files_covered_by_a_pool_use_that_pool():
  assert _logins(_select(["tests/unit/eval/runner_test.py"])) == ["eval1", "eval2"]


def test_a_pr_with_only_uncovered_test_files_uses_the_fallback_pool():
  picks = _select(["tests/unit/train_test.py"])

  assert picks == [Pick("fb1", "fallback", "fallback"), Pick("fb2", "fallback", "fallback")]


def test_logins_are_compared_case_insensitively():
  picks = _select(CKPT_FILES[:1], author="CKPT1", load={"Ckpt2": 1})

  assert _logins(picks) == ["ckpt3", "ckpt2"]


def test_reviewers_per_pr_limits_the_picks():
  config = assign_reviewers.parse_config({**CONFIG_DATA, "reviewers_per_pr": 1})

  picks = _select([DIFFUSER_FILE, *CKPT_FILES[:2]], config=config)

  assert _logins(picks) == ["ckpt1"]


def test_returns_fewer_picks_when_everyone_is_excluded():
  config = assign_reviewers.parse_config({"reviewers_per_pr": 2, "fallback": ["fb1"], "pools": {}})

  assert not _select(["README.md"], author="fb1", config=config)


@pytest.mark.parametrize(
    "override, error",
    [
        ({"reviewers_per_pr": 0}, "reviewers_per_pr must be a positive integer"),
        ({"fallback": []}, "fallback must be a non-empty list"),
        ({"pools": {"docs": {"paths": ["docs"], "reviewers": []}}}, "pools.docs.reviewers must be a non-empty list"),
        ({"pools": {"docs": {"paths": ["/"], "reviewers": ["doc1"]}}}, "pools.docs.paths must be a non-empty list"),
    ],
)
def test_parse_config_rejects_invalid_values(override, error):
  with pytest.raises(ValueError, match=error):
    assign_reviewers.parse_config({**CONFIG_DATA, **override})


def test_the_repository_reviewer_pools_are_valid():
  config = assign_reviewers.parse_config(
      yaml.safe_load((_ROOT / ".github" / "reviewers.yml").read_text(encoding="utf-8"))
  )

  paths = [path for pool in config.pools for path in pool.paths]
  missing = [path for path in paths if not (_ROOT / path).exists()]
  assert not missing, f"reviewers.yml lists paths that don't exist: {missing}"
  duplicates = sorted({path for path in paths if paths.count(path) > 1})
  assert not duplicates, f"reviewers.yml lists these paths in more than one pool: {duplicates}"
  logins = [*config.fallback.reviewers, *(login for pool in config.pools for login in pool.reviewers)]
  prefixed = sorted({login for login in logins if login.startswith("@")})
  assert not prefixed, f"reviewers.yml logins must not start with '@': {prefixed}"
