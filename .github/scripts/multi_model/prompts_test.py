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

"""Contract tests for the multi-model review prompts in .gemini/commands/."""

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest

import gemini_review_state as review_state
from multi_model import combiner, runners, schema

_ROOT = pathlib.Path(__file__).resolve().parents[3]
_COMMANDS = _ROOT / ".gemini" / "commands"
# The data files that the review workflow writes for the single-model review prompt.
_REVIEW_DATA = {
    ".gemini/context.json",
    ".gemini/review_mode.json",
    ".gemini/review_delta.md",
    ".gemini/previous_threads.json",
    ".gemini/other_findings.json",
}
# Tools that write to GitHub or the workspace, or run commands; the prompts must not offer them.
_WRITE_TOOLS = ("pull_request_review_write", "add_comment_to_pending_review", "run_shell_command", "write_file")


def _load(command: str) -> dict:
  with open(_COMMANDS / f"{command}.toml", "rb") as file:
    return tomllib.load(file)


def _prompt(step: str) -> str:
  return _load(runners.COMMANDS[step])["prompt"]


def _injected(prompt: str) -> set[str]:
  return set(re.findall(r"@\{([^}]*)\}", prompt))


def _example(prompt: str, tag: str) -> str:
  """Returns the prompt's example block with `tag`, as a model response would end with it."""
  (body,) = re.findall(r"```json " + re.escape(tag) + r"\n(.*?)\n```", prompt, flags=re.DOTALL)
  return f"```json {tag}\n{body}\n```"


def _finding(key: str) -> schema.Finding:
  reviewer = schema.PRIMARY if key.startswith("P") else schema.SECONDARY
  evidence = schema.Evidence("src/m.py", 10, "x = 1")
  return schema.Finding(key, reviewer, "src/m.py", "RIGHT", 10, 10, "high", "Bug", "Problem.", evidence)


class PromptContractTest(unittest.TestCase):

  def test_prompts_parse_read_the_pull_request_and_cannot_start_shell_injection_or_writes(self):
    for step, command in runners.COMMANDS.items():
      with self.subTest(step=step):
        data = _load(command)
        self.assertTrue(data["description"].strip())
        # Either one makes Gemini CLI run shell injection, which would include the injected files.
        self.assertNotIn("!{", data["prompt"])
        self.assertNotIn("{{args}}", data["prompt"])
        for tool in _WRITE_TOOLS:
          self.assertNotIn(tool, data["prompt"])
        # The runner fails a reviewer step that read nothing from GitHub, and the verifiers read the code there.
        self.assertIn("pull_request_read", data["prompt"])

  def test_prompts_inject_the_inputs_of_the_single_model_review_and_their_own(self):
    review = _injected(_load("maxtext-review")["prompt"])
    self.assertLessEqual(_REVIEW_DATA, review)
    rules = review - _REVIEW_DATA
    self.assertIn(".agents/review/protocol.md", rules)
    for path in rules:
      self.assertTrue((_ROOT / path).is_file(), path)
    self.assertEqual(_injected(_prompt(runners.CANDIDATE)), review)
    self.assertEqual(_injected(_prompt(runners.CROSSCHECK)), review | {runners.CROSSCHECK_INPUT})
    self.assertEqual(_injected(_prompt(runners.MERGE)), review | {runners.MERGE_INPUT})

  def test_the_runner_makes_every_input_visible_and_keeps_the_rest_hidden(self):
    # Gemini CLI filters files with the .gitignore patterns followed by the .geminiignore patterns, under gitignore
    # rules, so `git check-ignore` on the two files joined stands in for it.
    workspace = pathlib.Path(tempfile.mkdtemp())
    self.addCleanup(shutil.rmtree, workspace)
    shutil.copytree(_COMMANDS, workspace / ".gemini" / "commands")
    hidden = [".agents/skills/example/SKILL.md", ".gemini/settings.json", "gha-creds-1a2b.json"]
    # Without the caller's GIT_DIR and the like (set in hooks and `git rebase -x`), git uses the repository below.
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    for step, command in runners.COMMANDS.items():
      with self.subTest(step=step):
        inputs = sorted(_injected(_prompt(step)))
        for path in inputs:
          (workspace / path).parent.mkdir(parents=True, exist_ok=True)
          (workspace / path).touch()
        runners.prepare_workspace(workspace, command)
        repo = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, repo)
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
        patterns = (_ROOT / ".gitignore").read_text(encoding="utf-8") + "\n"
        (repo / ".gitignore").write_text(patterns + (workspace / ".geminiignore").read_text(encoding="utf-8"))
        result = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", "--stdin"],
            input="\n".join(inputs + hidden) + "\n",
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(sorted(result.stdout.split()), sorted(hidden), result.stderr)

  def test_example_blocks_parse_without_problems(self):
    candidate = _prompt(runners.CANDIDATE)
    review = schema.parse_review(_example(candidate, schema.REVIEW_TAG), schema.PRIMARY)
    self.assertTrue(review.parsed)
    self.assertEqual(review.problems, ())
    self.assertEqual([finding.key for finding in review.findings], ["P1"])
    self.assertEqual(review.summary.top_issues[0].finding, "P1")
    self.assertTrue(review.summary.spec_markdown)
    verdicts = review_state.extract_verdicts(_example(candidate, review_state.VERDICTS_TAG))
    self.assertEqual([verdict["verdict"] for verdict in verdicts], [review_state.VERDICT_FIXED])

    checks = schema.parse_checks(_example(_prompt(runners.CROSSCHECK), schema.CHECKS_TAG), {"P1", "P2"}, {"S2"})
    self.assertEqual(checks[1], ())
    self.assertEqual(
        [(check.key, check.verdict, check.same_as) for check in checks[0]], [("P1", "real", "S2"), ("P2", "not_real", "")]
    )

    merge = schema.parse_merge(_example(_prompt(runners.MERGE), schema.MERGE_TAG), {"P2"}, {"S1"})
    self.assertEqual(merge.problems, ())
    self.assertEqual([check.key for check in merge.contested + merge.second_findings], ["P2", "S1"])
    self.assertEqual(merge.summary.top_issues[0].finding, "S1")

  def test_prompts_name_the_sections_of_their_data(self):
    primary = schema.Review(schema.PRIMARY, True, (_finding("P1"),), schema.Summary("One bug."))
    secondary = schema.Review(schema.SECONDARY, True, (_finding("S1"),))
    data = {
        runners.CROSSCHECK: combiner.build_crosscheck_input(primary, secondary),
        runners.MERGE: combiner.build_merge_input(primary, secondary, (schema.Check("P1", schema.VERDICT_NOT_REAL),)),
    }
    for step, text in data.items():
      with self.subTest(step=step):
        headings = re.findall(r"^### (.+)$", text, flags=re.MULTILINE)
        self.assertGreaterEqual(len(headings), 2)
        for heading in headings:
          self.assertIn(f'"{heading}"', _prompt(step))


if __name__ == "__main__":
  unittest.main()
