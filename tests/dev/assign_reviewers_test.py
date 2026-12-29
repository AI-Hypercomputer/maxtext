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
import json
import pathlib
import re
import subprocess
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


REPO = "AI-Hypercomputer/maxtext"
PERMISSION_ENDPOINT = re.compile(rf"repos/{REPO}/collaborators/[^/]+/permission")


def _pull(**overrides):
  return {
      "number": 42,
      "state": "open",
      "draft": False,
      "user": {"login": "author"},
      "requested_reviewers": [],
      **overrides,
  }


def _fake_gh_api(responses):
  """Answers `gh_api` calls from `responses`, keyed by endpoint path. Pool members have write access by default."""

  def gh_api(endpoint, *, paginate=False):
    path = endpoint.split("?", 1)[0]
    if path in responses:
      response = responses[path]
    elif PERMISSION_ENDPOINT.fullmatch(path):
      response = {"permission": "write"}
    else:
      raise AssertionError(f"unexpected gh api call: {endpoint}")
    if isinstance(response, Exception):
      raise response
    return [response] if paginate else response

  return gh_api


def _responses(pull=None, files=(CKPT_FILES[0],), jobs=(), open_pulls=()):
  return {
      f"repos/{REPO}/pulls/42": pull or _pull(),
      f"repos/{REPO}/pulls/42/files": [{"filename": path} for path in files],
      f"repos/{REPO}/actions/runs/77/jobs": {"jobs": [{"name": name, "conclusion": result} for name, result in jobs]},
      f"repos/{REPO}/pulls": list(open_pulls),
  }


@pytest.fixture(name="run_main")
def fixture_run_main(tmp_path, monkeypatch):
  """Runs `main()` against fake GitHub responses and returns the job summary it wrote, if any."""

  def run(responses, ci_run_id="77", step_summary=True):
    config_path = tmp_path / "reviewers.json"
    config_path.write_text(json.dumps(CONFIG_DATA), encoding="utf-8")
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("CI_RUN_ID", ci_run_id)
    monkeypatch.setenv("REVIEWERS_JSON", str(config_path))
    if step_summary:
      monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))
    else:
      monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(assign_reviewers, "gh_api", _fake_gh_api(responses))
    assign_reviewers.main()
    return summary_path.read_text(encoding="utf-8") if step_summary else None

  return run


def test_main_writes_the_dry_run_picks_to_the_summary(run_main):
  open_pulls = [
      {"requested_reviewers": [{"login": "ckpt1"}, {"login": "Ckpt3"}]},
      {"requested_reviewers": [{"login": "ckpt1"}]},
  ]
  pull = _pull(requested_reviewers=[{"login": "ckpt1"}, {"login": "ckpt2"}])

  text = run_main(_responses(pull=pull, open_pulls=open_pulls, jobs=[("Development Tests", "success")]))

  assert "| ckpt2 | checkpoint_conversion | checkpoint_conversion | 0 |" in text
  assert "| ckpt3 | checkpoint_conversion | checkpoint_conversion | 1 |" in text
  assert "Reviewers requested now, by CODEOWNERS or the author: 2." in text
  assert text.endswith("Dry run: no reviews were requested.\n")


def test_main_ignores_the_ci_summary_jobs_failing_on_held_heavy_tests(run_main):
  # Both summary jobs fail while `skip-ci-tests` holds the heavy suites; "All Notebooks Passed" only on PRs that
  # touch notebooks.
  jobs = [
      ("CPU Pretrain Tests", "success"),
      ("TPU Pretrain Tests", "skipped"),
      ("All Required Tests Passed", "failure"),
      ("All Notebooks Passed", "failure"),
  ]

  assert "| ckpt1 |" in run_main(_responses(jobs=jobs))


def test_main_only_prints_without_a_step_summary_file(run_main, capsys):
  run_main(_responses(), step_summary=False)

  assert "| ckpt1 | checkpoint_conversion | checkpoint_conversion | 0 |" in capsys.readouterr().out


def test_main_skips_prs_whose_light_ci_checks_failed(run_main):
  jobs = [
      ("Development Tests", "failure"),
      ("Code Quality Check / Pre-commit Linters", "cancelled"),
      ("All Required Tests Passed", "failure"),
  ]

  text = run_main(_responses(jobs=jobs))

  assert text == "Skipped #42: CI jobs failed: Code Quality Check / Pre-commit Linters, Development Tests.\n"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"draft": True}, "the PR is a draft"),
        ({"state": "closed"}, "the PR is closed"),
        ({"user": {"login": "copybara-service[bot]"}}, "Copybara PRs are already reviewed internally"),
    ],
)
def test_main_skips_prs_that_get_no_reviewers(run_main, overrides, reason):
  assert run_main(_responses(pull=_pull(**overrides))) == f"Skipped #42: {reason}.\n"


def test_main_leaves_out_pool_members_whose_approval_would_not_count(run_main):
  responses = _responses(files=[DIFFUSER_FILE])
  responses[f"repos/{REPO}/collaborators/diffuser/permission"] = {"permission": "read"}
  responses[f"repos/{REPO}/collaborators/m3a/permission"] = assign_reviewers.ApiError(404, "gh: Not Found (HTTP 404)")

  text = run_main(responses)

  assert "| m3b | m3_diffuser_pipelines | m3 | 0 |" in text
  assert "| fb1 | m3_diffuser_pipelines | fallback | 0 |" in text
  assert "approval wouldn't count: diffuser (read access), m3a (not a GitHub user)." in text


def test_main_routes_prs_without_a_ci_run_without_checking_ci(run_main):
  responses = _responses()
  del responses[f"repos/{REPO}/actions/runs/77/jobs"]

  assert "| ckpt1 |" in run_main(responses, ci_run_id="")


def test_gh_api_raises_with_the_http_status(monkeypatch):
  failure = subprocess.CompletedProcess([], returncode=1, stdout="", stderr="gh: Not Found (HTTP 404)\n")
  monkeypatch.setattr(assign_reviewers.subprocess, "run", lambda *args, **kwargs: failure)

  with pytest.raises(assign_reviewers.ApiError, match="Not Found") as error:
    assign_reviewers.gh_api(f"repos/{REPO}/collaborators/nobody/permission")
  assert error.value.status == 404


def test_changed_files_include_the_old_paths_of_renamed_files(monkeypatch):
  files = [{"filename": "src/new.py", "previous_filename": "src/old.py"}, {"filename": "docs/a.md"}]
  monkeypatch.setattr(assign_reviewers, "gh_api", _fake_gh_api({f"repos/{REPO}/pulls/42/files": files}))

  assert assign_reviewers.fetch_changed_files(REPO, 42) == ["src/new.py", "src/old.py", "docs/a.md"]
