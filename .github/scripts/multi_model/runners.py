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

"""Runs one model step of the multi-model review: a reviewer, the cross-check, or the merge pass.

`GeminiCliRunner` runs Gemini CLI headless on one of the `maxtext-review-*` commands in `.gemini/commands/`, with the
review workflow's read-only tools: the workspace read tools and the GitHub MCP server's read tools, with the server
itself in read-only mode. The prompt is the command name alone. The data reaches the model through the command's
`@{...}` files, which Gemini CLI does not scan for `@` again, so unlike text passed with `--prompt`, nothing needs
escaping.

Before each run, `prepare_workspace` checks that every injected file exists and writes a `.geminiignore` that makes the
injected files under `.gemini/` and `.agents/review/` visible: both directories are git-ignored, and Gemini CLI injects
nothing for an ignored file. A workspace with project settings or extensions is refused, since they would override the
runner's settings, and so is one with credential files, since tool arguments can turn off ignore filtering. The CLI
runs with an empty home directory of its own and only the environment variables that it, the GitHub MCP server, and
authentication need.

Gemini CLI runs on without an MCP server that failed to start, so a reviewer step with no successful GitHub read fails
(`FAILURE_NO_GITHUB`) instead of returning a review of nothing. The cross-check and merge pass can have nothing to
verify (e.g., no primary findings), so for them the count is only reported.

POSIX only: a timeout stops the CLI's whole process group, including the MCP server that it started.
"""

import contextlib
import dataclasses
import json
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import time
import tomllib

import gemini_review_state as review_state

CANDIDATE = "candidate"
CROSSCHECK = "crosscheck"
MERGE = "merge"
COMMANDS = {CANDIDATE: "maxtext-review-candidate", CROSSCHECK: "maxtext-review-crosscheck", MERGE: "maxtext-review-merge"}
# Where the workflow writes the prompt data from `cli build-crosscheck` and `cli build-merge`.
CROSSCHECK_INPUT = ".gemini/multi_model_crosscheck.md"
MERGE_INPUT = ".gemini/multi_model_merge.md"

THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
DEFAULT_TIMEOUT_SECONDS = 20 * 60  # The review workflow's limit for one model step.
MAX_SESSION_TURNS = 100  # As in the review workflow.

FAILURE_TIMEOUT = "timeout"
FAILURE_NO_RESPONSE = "no_response"
FAILURE_NO_GITHUB = "no_github_reads"

# The review workflow's tools, without the two that write the review.
READ_TOOLS = ("read_file", "grep_search", "glob", "list_directory")
GITHUB_READ_TOOLS = ("get_commit", "get_file_contents", "issue_read", "pull_request_read", "search_code")
EXCLUDED_TOOLS = ("run_shell_command", "write_file", "replace", "web_fetch", "google_web_search", "save_memory")
# Pinned by digest, so that moving the tag cannot change the code that receives the GitHub token.
GITHUB_MCP_IMAGE = (
    "ghcr.io/github/github-mcp-server:v0.27.0@sha256:a1d43076a36638ee24520fd6e83c3905ae41bc9850179081df1de2ba3a7afae0"
)
# The environment variables passed to the CLI (those that run-gemini-cli sets for authentication included); all
# others, such as unrelated credentials, are left out.
PASSED_ENV = (
    "PATH",
    "TMPDIR",
    "GITHUB_TOKEN",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_GCA",
    "GOOGLE_CLOUD_ACCESS_TOKEN",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "NO_PROXY",
    "no_proxy",
    "NODE_EXTRA_CA_CERTS",
)

_INJECTION_RE = re.compile(r"@\{([^}]*)\}")
# As in the review workflow: of `.agents/`, only the review guides are visible.
_AGENTS_REVIEW_PATTERNS = ("!.agents/", ".agents/*", "!.agents/review/", ".agents/review/*", "!.agents/review/*.md")
_KILL_WAIT_SECONDS = 10
_MAX_ERROR_CHARS = 500


class RunnerError(Exception):
  """The step cannot start because the workspace or the machine is not set up for it; not a model failure."""


@dataclasses.dataclass(frozen=True)
class RunResult:
  """The outcome of one model step.

  Attributes:
    response: The model's final response, or "" if the step failed.
    failure_type: "" on success; otherwise `FAILURE_TIMEOUT`, `FAILURE_NO_RESPONSE` (the CLI succeeded without a
      response), `FAILURE_NO_GITHUB` (a reviewer step succeeded without reading GitHub), or a
      `gemini_review_state.FAILURE_*` value for a failed CLI.
    error: A short description of the failure, or "".
    exit_code: The CLI's exit code, or None if it was stopped at the timeout.
    seconds: How long the step took.
    tokens: Token counts from `gemini_review_state.gemini_token_stats`, or {} if the CLI reported none.
    github_reads: The number of successful GitHub MCP tool calls.
  """

  response: str
  failure_type: str
  error: str
  exit_code: int | None
  seconds: float
  tokens: dict[str, int]
  github_reads: int

  @property
  def ok(self) -> bool:
    return not self.failure_type

  @property
  def retryable(self) -> bool:
    return self.failure_type in review_state.RETRYABLE_FAILURES


def prepare_workspace(workspace: pathlib.Path, command: str) -> None:
  """Checks that `workspace` can run `command`, and (over)writes the `.geminiignore` that makes its inputs visible.

  Raises:
    RunnerError: If the command or one of its injected files is missing, an injected file is in a place this function
      cannot make visible, or the workspace has project settings or extensions.
  """
  for name in ("settings.json", "extensions"):
    if (workspace / ".gemini" / name).exists():
      raise RunnerError(f"{workspace / '.gemini' / name} would override the runner's read-only settings")
  toml_path = workspace / ".gemini" / "commands" / f"{command}.toml"
  if not toml_path.is_file():
    raise RunnerError(f"{toml_path} does not exist")
  with open(toml_path, "rb") as file:
    paths = list(dict.fromkeys(_INJECTION_RE.findall(tomllib.load(file)["prompt"])))
  missing = [path for path in paths if not (workspace / path).is_file()]
  if missing:
    raise RunnerError(f"{command} injects files that do not exist: {', '.join(missing)}")
  lines, agents_review = [".geminiignore"], False
  for path in paths:
    parts = path.split("/")
    if len(parts) == 2 and parts[0] == ".gemini":
      lines.append(f"!{path}")
    elif len(parts) == 3 and parts[:2] == [".agents", "review"] and path.endswith(".md"):
      agents_review = True
    elif len(parts) > 1 or path.startswith("."):
      raise RunnerError(f"{command} injects {path}, which the runner cannot make visible to Gemini CLI")
  if agents_review:
    lines.extend(_AGENTS_REVIEW_PATTERNS)
  # Replaced in one step, so that a CLI starting meanwhile (e.g., the other reviewer) never reads a partial file.
  descriptor, temp_path = tempfile.mkstemp(dir=workspace, prefix=".geminiignore.")
  try:
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
      file.write("\n".join(lines) + "\n")
    os.replace(temp_path, workspace / ".geminiignore")
  finally:
    with contextlib.suppress(FileNotFoundError):  # Already gone after a successful replace.
      os.unlink(temp_path)


def _check_credentials(workspace: pathlib.Path) -> None:
  """Refuses credential files inside `workspace`: tool arguments such as `no_ignore` can make the model read them."""
  found = sorted(path.name for path in workspace.glob("gha-creds-*.json"))
  credentials = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
  # The CLI runs in `workspace`, so a relative path is relative to it.
  if credentials and (workspace / credentials).resolve().is_relative_to(workspace.resolve()):
    found.append(credentials)
  if found:
    raise RunnerError(
        f"the model could read these credential files in the workspace: {', '.join(found)}; keep them outside it"
        " (with google-github-actions/auth, check the repository out into a subdirectory)"
    )


def _run(argv: list[str], cwd: pathlib.Path, env: dict[str, str], timeout: float) -> tuple[int | None, str, str]:
  """Runs `argv` in a new process group and returns `(exit code, stdout, stderr)`; the exit code is None if the group
  was killed at the timeout."""
  try:
    process = subprocess.Popen(  # pylint: disable=consider-using-with  # The `with` below owns it.
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
  except OSError as error:
    raise RunnerError(f"cannot run {argv[0]}: {error}") from error
  with process:
    try:
      stdout, stderr = process.communicate(timeout=timeout)
      return process.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
      with contextlib.suppress(ProcessLookupError):  # The whole group may have exited just now.
        os.killpg(process.pid, signal.SIGKILL)
      try:
        stdout, stderr = process.communicate(timeout=_KILL_WAIT_SECONDS)
      except subprocess.TimeoutExpired:  # A process that left the group still holds the pipes.
        stdout, stderr = "", ""
      return None, stdout, stderr


def _github_reads(data: object) -> int:
  """Counts the successful GitHub MCP tool calls in the CLI's stats, whatever prefix the CLI version gives MCP tool
  names (`mcp_github_pull_request_read` in recent versions)."""
  tools = ((data.get("stats") or {}).get("tools") or {}) if isinstance(data, dict) else {}
  by_name = tools.get("byName") if isinstance(tools, dict) else None
  if not isinstance(by_name, dict):
    return 0
  reads = 0
  for name, calls in by_name.items():
    if isinstance(calls, dict) and any(name == tool or name.endswith(f"_{tool}") for tool in GITHUB_READ_TOOLS):
      success = calls.get("success")
      reads += success if isinstance(success, int) and not isinstance(success, bool) else 0
  return reads


def _result(exit_code: int | None, stdout: str, stderr: str, seconds: float, needs_github: bool) -> RunResult:
  """Reads the outcome of `gemini --output-format json` (the response and stats on stdout, a JSON error on failure)."""
  tokens = review_state.gemini_token_stats(stdout)
  if exit_code is None:
    return RunResult("", FAILURE_TIMEOUT, "the step timed out", None, seconds, tokens, 0)
  try:
    data = json.loads(stdout)
  except ValueError:
    data = None
  reads = _github_reads(data)
  response = data.get("response") if isinstance(data, dict) else None
  if exit_code == 0 and isinstance(response, str) and response.strip():
    if reads or not needs_github:
      return RunResult(response, "", "", 0, seconds, tokens, reads)
    message = "the reviewer read nothing from GitHub; check that the GitHub MCP server runs (Docker, GITHUB_TOKEN)"
    return RunResult("", FAILURE_NO_GITHUB, message, 0, seconds, tokens, 0)
  error = review_state.extract_terminal_error(stderr) or review_state.extract_terminal_error(stdout) or {}
  message = str(error.get("message") or "") or stderr.strip()[-_MAX_ERROR_CHARS:] or "no response"
  failure_type = review_state.classify_failure(stderr, stdout) if exit_code else FAILURE_NO_RESPONSE
  return RunResult("", failure_type, message[:_MAX_ERROR_CHARS], exit_code, seconds, tokens, reads)


class GeminiCliRunner:
  """Runs the steps of the multi-model review with one Gemini model.

  Args:
    model: The model name, passed to `--model`.
    thinking_level: One of `THINKING_LEVELS`, or "" for the model's default.
    cli: The Gemini CLI executable.
  """

  def __init__(self, model: str, thinking_level: str = "", cli: str = "gemini"):
    if not model.strip():
      raise ValueError("model must not be empty")
    if thinking_level and thinking_level not in THINKING_LEVELS:
      raise ValueError(f"thinking_level must be one of {', '.join(THINKING_LEVELS)}, not {thinking_level!r}")
    self.model = model.strip()
    self.thinking_level = thinking_level
    self.cli = cli

  def settings(self) -> dict:
    """Returns the CLI settings: the read-only tools, the GitHub MCP server, and the thinking level."""
    settings = {
        "model": {"maxSessionTurns": MAX_SESSION_TURNS},
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {"enabled": False},
        "security": {"environmentVariableRedaction": {"enabled": True, "allowed": []}},
        "mcpServers": {
            "github": {
                "command": "docker",
                "args": [
                    "run",
                    "-i",
                    "--rm",
                    "-e",
                    "GITHUB_PERSONAL_ACCESS_TOKEN",
                    "-e",
                    "GITHUB_READ_ONLY",
                    GITHUB_MCP_IMAGE,
                ],
                "includeTools": list(GITHUB_READ_TOOLS),
                # Read-only mode makes the server offer no write tools at all, whatever `includeTools` says.
                "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}", "GITHUB_READ_ONLY": "1"},
            }
        },
        "tools": {"core": list(READ_TOOLS), "exclude": list(EXCLUDED_TOOLS)},
    }
    if self.thinking_level:
      # Added to the CLI's built-in model settings, for this model only.
      thinking = {"thinkingConfig": {"thinkingLevel": self.thinking_level.upper()}}
      override = {"match": {"model": self.model}, "modelConfig": {"generateContentConfig": thinking}}
      settings["modelConfigs"] = {"customOverrides": [override]}
    return settings

  def run(self, step: str, workspace: str | pathlib.Path, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> RunResult:
    """Runs `step` (`CANDIDATE`, `CROSSCHECK`, or `MERGE`) in `workspace`, a checkout that holds the step's inputs.

    Raises:
      RunnerError: If the step cannot start (see `prepare_workspace`), `GITHUB_TOKEN` is not set, the workspace holds
        credential files, or the CLI cannot be run.
    """
    if step not in COMMANDS:
      raise ValueError(f"unknown step: {step!r}")
    if not os.environ.get("GITHUB_TOKEN"):
      raise RunnerError("GITHUB_TOKEN must be set for the GitHub MCP server")
    workspace = pathlib.Path(workspace)
    _check_credentials(workspace)
    prepare_workspace(workspace, COMMANDS[step])
    with tempfile.TemporaryDirectory(prefix="multi-model-gemini-") as home:
      pathlib.Path(home, ".gemini").mkdir()
      pathlib.Path(home, ".gemini", "settings.json").write_text(json.dumps(self.settings()), encoding="utf-8")
      env = {name: os.environ[name] for name in PASSED_ENV if name in os.environ}
      # Trusting the workspace lets the CLI load the project's commands.
      env.update(HOME=home, GEMINI_CLI_TRUST_WORKSPACE="true")
      # `--yolo`, as in run-gemini-cli: only the tools allowed by the settings above exist.
      argv = [self.cli, "--model", self.model, "--prompt", f"/{COMMANDS[step]}", "--output-format", "json", "--yolo"]
      started = time.monotonic()
      exit_code, stdout, stderr = _run(argv, workspace, env, timeout_seconds)
      seconds = time.monotonic() - started
    return _result(exit_code, stdout, stderr, seconds, needs_github=step == CANDIDATE)
