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

"""Tests for multi_model.runners, with a stand-in for Gemini CLI that records how it was started."""

import contextlib
import json
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

from multi_model import runners

# Records its arguments, working directory, environment, settings, and .geminiignore next to itself, then behaves as
# scenario.json says. A "grandchild" stays in its process group; an "escapee" starts a session of its own.
_FAKE_CLI = """
import json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
scenario = json.loads((here / "scenario.json").read_text())
record = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "env": dict(os.environ),
    "settings": json.loads((pathlib.Path(os.environ["HOME"]) / ".gemini" / "settings.json").read_text()),
    "geminiignore": pathlib.Path(".geminiignore").read_text(),
}
(here / "record.json").write_text(json.dumps(record))
for name in ("grandchild", "escapee"):
  if scenario.get(name):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=name == "escapee")
    (here / f"{name}.pid").write_text(str(child.pid))
time.sleep(scenario.get("sleep", 0))
sys.stdout.write(scenario.get("stdout", ""))
sys.stderr.write(scenario.get("stderr", ""))
sys.exit(scenario.get("exit", 0))
"""
_PROMPT = "Data @{.gemini/multi_model_crosscheck.md} @{.gemini/context.json}; rules @{AGENTS.md} @{.agents/review/m3.md}"
_INPUTS = (".gemini/multi_model_crosscheck.md", ".gemini/context.json", "AGENTS.md", ".agents/review/m3.md")
# Built-in and GitHub MCP tools that change files, run commands, reach the web, or write to GitHub.
_WRITE_OR_WEB_TOOLS = ("run_shell_command", "write_file", "replace", "web_fetch", "google_web_search", "save_memory")
_GITHUB_WRITE_TOOLS = ("add_comment_to_pending_review", "pull_request_review_write", "create_pull_request")


def _stdout(response: str = "ok", tools: dict | None = None, tokens: dict | None = None) -> str:
  """Returns Gemini CLI's JSON output; by default, the model read the pull request once."""
  tools = {"mcp_github_pull_request_read": {"count": 1, "success": 1, "fail": 0}} if tools is None else tools
  models = {"gemini-test-model": {"api": {"totalRequests": 3}, "tokens": tokens}} if tokens else {}
  return json.dumps({"response": response, "stats": {"models": models, "tools": {"byName": tools}}})


def _alive(pid: int) -> bool:
  """Returns whether the process exists and, where /proc shows it, is not a zombie."""
  try:
    with open(f"/proc/{pid}/stat", encoding="utf-8") as file:
      return file.read().rsplit(")", 1)[1].split()[0] != "Z"
  except FileNotFoundError:
    if os.path.isdir("/proc"):
      return False
  except ProcessLookupError:  # It exited between the open and the read.
    return False
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    return False
  return True


class GeminiCliRunnerTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(tempfile.mkdtemp())
    self.addCleanup(shutil.rmtree, self.dir)
    self.workspace = self.dir / "workspace"
    for path in _INPUTS:
      self._write(path, "data")
    self._write_command(_PROMPT)
    self.bin = self.dir / "bin"
    self.bin.mkdir()
    self.cli = self.bin / "gemini"
    self.cli.write_text(f"#!{sys.executable}\n{_FAKE_CLI}", encoding="utf-8")
    self.cli.chmod(0o755)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(self.dir / "home"),
        "GITHUB_TOKEN": "test-token",
        "GEMINI_API_KEY": "test-key",
        "GOOGLE_GENAI_USE_GCA": "true",
        "GOOGLE_CLOUD_ACCESS_TOKEN": "test-access",
        "UNRELATED_SETTING": "1",
    }
    patcher = mock.patch.dict(os.environ, env, clear=True)
    patcher.start()
    self.addCleanup(patcher.stop)

  def _write(self, path: str, text: str) -> None:
    target = self.workspace / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")

  def _write_command(self, prompt: str) -> None:
    for step in (runners.CANDIDATE, runners.CROSSCHECK):
      self._write(f".gemini/commands/{runners.COMMANDS[step]}.toml", f"description = 'test'\nprompt = '''{prompt}'''\n")

  def _scenario(self, **scenario) -> None:
    (self.bin / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")

  def _record(self) -> dict:
    return json.loads((self.bin / "record.json").read_text(encoding="utf-8"))

  def _run(self, timeout: float = 60, step: str = runners.CROSSCHECK, **runner_args) -> runners.RunResult:
    runner = runners.GeminiCliRunner("gemini-test-model", cli=str(self.cli), **runner_args)
    return runner.run(step, self.workspace, timeout_seconds=timeout)

  def _kill_later(self, pid_file: str) -> None:
    def kill():
      with contextlib.suppress(FileNotFoundError, ProcessLookupError):
        os.kill(int((self.bin / pid_file).read_text(encoding="utf-8")), signal.SIGKILL)

    self.addCleanup(kill)

  def test_returns_the_response_and_the_token_counts(self):
    tokens = {"prompt": 100, "candidates": 20, "cached": 40, "thoughts": 5, "total": 125}
    self._scenario(stdout=_stdout("Review text.", tokens=tokens))
    result = self._run()
    self.assertTrue(result.ok)
    self.assertEqual((result.response, result.failure_type, result.error, result.exit_code), ("Review text.", "", "", 0))
    self.assertEqual(result.tokens, {"requests": 3, **tokens})
    self.assertEqual(result.github_reads, 1)
    self.assertGreater(result.seconds, 0)

  def test_runs_the_step_command_with_read_only_tools_in_its_own_home(self):
    self._scenario(stdout=_stdout())
    self._run(thinking_level="high")
    record = self._record()
    argv = ["--model", "gemini-test-model", "--prompt", "/maxtext-review-crosscheck", "--output-format", "json", "--yolo"]
    self.assertEqual(record["argv"], argv)
    self.assertEqual(pathlib.Path(record["cwd"]).resolve(), self.workspace.resolve())
    env = record["env"]
    self.assertNotEqual(env["HOME"], str(self.dir / "home"))
    self.assertFalse(pathlib.Path(env["HOME"]).exists())  # Removed after the run.
    self.assertEqual(env["GEMINI_CLI_TRUST_WORKSPACE"], "true")
    for name in ("GITHUB_TOKEN", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_GCA", "GOOGLE_CLOUD_ACCESS_TOKEN"):
      self.assertEqual(env[name], os.environ[name])
    self.assertNotIn("UNRELATED_SETTING", env)
    tools = record["settings"]["tools"]
    self.assertIn("read_file", tools["core"])
    self.assertFalse(set(tools["core"]) & set(_WRITE_OR_WEB_TOOLS))
    self.assertLessEqual(set(_WRITE_OR_WEB_TOOLS), set(tools["exclude"]))
    github = record["settings"]["mcpServers"]["github"]
    self.assertIn("get_file_contents", github["includeTools"])
    self.assertFalse(set(github["includeTools"]) & set(_GITHUB_WRITE_TOOLS))
    self.assertIn("@sha256:", github["args"][-1])
    # The server itself offers only read tools: `-e NAME` passes the variable that `env` sets.
    self.assertEqual(github["args"][github["args"].index("GITHUB_READ_ONLY") - 1], "-e")
    self.assertEqual(github["env"]["GITHUB_READ_ONLY"], "1")
    thinking = {"generateContentConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}
    overrides = [{"match": {"model": "gemini-test-model"}, "modelConfig": thinking}]
    self.assertEqual(record["settings"]["modelConfigs"], {"customOverrides": overrides})

  def test_leaves_the_thinking_level_to_the_model_by_default(self):
    self.assertNotIn("modelConfigs", runners.GeminiCliRunner("gemini-test-model").settings())

  def test_writes_the_geminiignore_for_the_injected_files_and_nothing_else(self):
    self._scenario(stdout=_stdout())
    self._run()
    lines = self._record()["geminiignore"].splitlines()
    self.assertEqual(lines[0], ".geminiignore")
    for line in ("!.gemini/multi_model_crosscheck.md", "!.gemini/context.json", ".agents/*", "!.agents/review/*.md"):
      self.assertIn(line, lines)
    self.assertEqual(
        sorted(path.name for path in self.workspace.iterdir()), [".agents", ".gemini", ".geminiignore", "AGENTS.md"]
    )

  def test_a_failed_replace_leaves_no_temporary_file(self):
    with mock.patch.object(runners.os, "replace", side_effect=OSError("disk full")):
      with self.assertRaisesRegex(OSError, "disk full"):
        runners.prepare_workspace(self.workspace, runners.COMMANDS[runners.CROSSCHECK])
    self.assertEqual(sorted(path.name for path in self.workspace.iterdir()), [".agents", ".gemini", "AGENTS.md"])

  def test_a_missing_input_stops_the_step_before_the_cli_starts(self):
    (self.workspace / ".gemini" / "multi_model_crosscheck.md").unlink()
    with self.assertRaisesRegex(runners.RunnerError, r"do not exist: \.gemini/multi_model_crosscheck\.md"):
      self._run()
    self.assertFalse((self.bin / "record.json").exists())

  def test_refuses_inputs_it_cannot_make_visible(self):
    self._write("maxtext_output/notes.txt", "data")
    self._write_command("Data @{maxtext_output/notes.txt}")
    with self.assertRaisesRegex(runners.RunnerError, r"maxtext_output/notes\.txt, which the runner cannot make visible"):
      self._run()

  def test_refuses_project_settings_and_extensions(self):
    self._write(".gemini/settings.json", "{}")
    with self.assertRaisesRegex(runners.RunnerError, r"settings\.json would override"):
      self._run()
    (self.workspace / ".gemini" / "settings.json").unlink()
    (self.workspace / ".gemini" / "extensions").mkdir()
    with self.assertRaisesRegex(runners.RunnerError, "extensions would override"):
      self._run()
    self.assertFalse((self.bin / "record.json").exists())

  def test_refuses_credential_files_in_the_workspace(self):
    self._write("gha-creds-1a2b.json", "{}")
    with self.assertRaisesRegex(runners.RunnerError, r"credential files in the workspace: gha-creds-1a2b\.json"):
      self._run()
    (self.workspace / "gha-creds-1a2b.json").unlink()
    self._write("keys/service.json", "{}")
    # Relative paths are relative to the workspace, where the CLI runs, not to this process's directory.
    for path in (str(self.workspace / "keys" / ".." / "keys" / "service.json"), "keys/service.json"):
      os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path
      with self.assertRaisesRegex(runners.RunnerError, r"service\.json; keep them outside it"):
        self._run()
    self.assertFalse((self.bin / "record.json").exists())
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(self.dir / "service.json")  # Outside the workspace.
    self._scenario(stdout=_stdout())
    self.assertTrue(self._run().ok)
    self.assertEqual(self._record()["env"]["GOOGLE_APPLICATION_CREDENTIALS"], str(self.dir / "service.json"))

  def test_needs_a_github_token_for_the_mcp_server(self):
    del os.environ["GITHUB_TOKEN"]
    with self.assertRaisesRegex(runners.RunnerError, "GITHUB_TOKEN must be set"):
      self._run()

  def test_a_reviewer_that_read_nothing_from_github_fails(self):
    # Gemini CLI runs on without an MCP server that failed to start, so the model answers without the pull request.
    for tools in ({}, {"read_file": {"success": 4}}, {"mcp_github_get_file_contents": {"success": 0, "fail": 2}}):
      with self.subTest(tools=tools):
        self._scenario(stdout=_stdout("No significant issues found.", tools=tools))
        result = self._run(step=runners.CANDIDATE)
        self.assertEqual((result.failure_type, result.response, result.github_reads), (runners.FAILURE_NO_GITHUB, "", 0))
        self.assertIn("GitHub MCP server", result.error)
    # Older Gemini CLI versions name MCP tools without the `mcp_<server>_` prefix.
    tools = {"pull_request_read": {"success": 1}, "github__get_file_contents": {"success": 2}, "glob": {"success": 5}}
    self._scenario(stdout=_stdout(tools=tools))
    result = self._run(step=runners.CANDIDATE)
    self.assertEqual((result.ok, result.github_reads), (True, 3))

  def test_a_cross_check_with_nothing_to_verify_needs_no_github_read(self):
    self._scenario(stdout=_stdout('{"checks": []}', tools={}))
    result = self._run()
    self.assertEqual((result.ok, result.response, result.github_reads), (True, '{"checks": []}', 0))

  def test_classifies_failed_runs(self):
    error = {"error": {"type": "ApiError", "message": "429 Too Many Requests: quota exceeded", "code": 429}}
    self._scenario(stderr=json.dumps(error), exit=1)
    result = self._run()
    self.assertEqual((result.ok, result.failure_type, result.retryable), (False, "rate_limited", True))
    self.assertEqual((result.response, result.error, result.exit_code), ("", "429 Too Many Requests: quota exceeded", 1))
    error = {"error": {"type": "FatalTurnLimitedError", "message": "Reached the session turn limit.", "code": 53}}
    self._scenario(stdout=_stdout("Partial."), stderr=json.dumps(error), exit=53)
    result = self._run()
    self.assertEqual((result.failure_type, result.retryable, result.response), ("turn_limit", False, ""))

  def test_a_run_without_a_response_fails(self):
    for stdout in (_stdout("  \n"), "not JSON", ""):
      with self.subTest(stdout=stdout):
        self._scenario(stdout=stdout)
        result = self._run()
        self.assertEqual(
            (result.failure_type, result.retryable, result.exit_code), (runners.FAILURE_NO_RESPONSE, False, 0)
        )

  def test_a_timeout_stops_the_cli_and_the_processes_it_started(self):
    self._scenario(sleep=60, grandchild=True)
    self._kill_later("grandchild.pid")
    started = time.monotonic()
    result = self._run(timeout=5)
    self.assertLess(time.monotonic() - started, 30)
    self.assertEqual((result.failure_type, result.exit_code, result.response), (runners.FAILURE_TIMEOUT, None, ""))
    pid = int((self.bin / "grandchild.pid").read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while _alive(pid) and time.monotonic() < deadline:
      time.sleep(0.1)
    self.assertFalse(_alive(pid))

  def test_a_process_that_left_the_group_cannot_hang_the_runner(self):
    # It keeps the output pipes open after the group is killed, so the runner stops waiting for them.
    self._scenario(sleep=60, escapee=True)
    self._kill_later("escapee.pid")
    started = time.monotonic()
    with mock.patch.object(runners, "_KILL_WAIT_SECONDS", 1):
      result = self._run(timeout=5)
    self.assertLess(time.monotonic() - started, 30)
    self.assertEqual((result.failure_type, result.exit_code), (runners.FAILURE_TIMEOUT, None))

  def test_setup_errors(self):
    with self.assertRaisesRegex(ValueError, "thinking_level must be one of"):
      runners.GeminiCliRunner("gemini-test-model", thinking_level="max")
    with self.assertRaisesRegex(ValueError, "model must not be empty"):
      runners.GeminiCliRunner(" ")
    with self.assertRaisesRegex(ValueError, "unknown step"):
      runners.GeminiCliRunner("gemini-test-model", cli=str(self.cli)).run("review", self.workspace)
    with self.assertRaisesRegex(runners.RunnerError, "cannot run .*no-such-cli"):
      runners.GeminiCliRunner("gemini-test-model", cli=str(self.dir / "no-such-cli")).run(
          runners.CROSSCHECK, self.workspace
      )


if __name__ == "__main__":
  unittest.main()
