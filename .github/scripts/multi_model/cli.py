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

"""Subcommands that the multi-model review workflow runs between model steps.

Run from the repository root:

  PYTHONPATH=.github/scripts python3 -m multi_model.cli <subcommand> [flags]

Subcommands:
  prepare-diff      Fetches the pull request's files and writes `pr.diff` and `pr.json`.
  validate          Parses one reviewer's response and keeps the findings that pass the diff and evidence checks.
  build-crosscheck  Writes the untrusted data section of the cross-check prompt.
  build-merge       Writes the untrusted data section of the merge prompt.
  combine-and-post  Merges both reviews under the budget and posts one COMMENT review (`--dry-run` only prints it).
  telemetry         Adds the multi-model counts to a review telemetry record.

Each subcommand also writes its key results as GitHub Actions step outputs. A missing or empty model response file
means that the model step failed; the later subcommands then fall back as described in `combiner`. `telemetry` never
fails on a missing input: without a `combine-and-post` result it records the post status `no_result`, and without a
base record it starts a new one. Every other input must exist: `validate` writes its output even when the model
failed, so a missing file is a workflow error.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import sys

import gemini_review_state as review_state
from multi_model import combiner, poster, schema, validator

POST_FAILED = "failed"
# What `telemetry` records when `combine-and-post` wrote no result (it did not run, or it crashed).
_NO_RESULT = {"post": {"status": "no_result"}, "fallback": "", "counts": {}, "validation": {}}


def _read(path: str | pathlib.Path) -> str:
  # newline="" keeps a lone "\r" inside a line of code; universal newlines would split the line in two.
  with open(path, encoding="utf-8", newline="") as file:
    return file.read()


def _read_optional(path: str | None) -> str:
  """Returns the file's text, or "" if no path is given or the file does not exist (the step that writes it failed)."""
  return _read(path) if path and os.path.isfile(path) else ""


def _write(path: str | pathlib.Path, text: str) -> None:
  with open(path, "w", encoding="utf-8", newline="") as file:
    file.write(text)


def _load_review(path: str, reviewer: str) -> tuple[schema.Review | None, dict[str, object]]:
  """Reads a file written by `validate`.

  Returns:
    The review (None if the reviewer failed) and its validation counts.

  Raises:
    schema.SchemaError: If the file does not hold a review by `reviewer`.
  """
  data = json.loads(_read(path))
  review = schema.review_from_json(data)
  if review.reviewer != reviewer:
    raise schema.SchemaError(f"{path} holds the {review.reviewer} review, not the {reviewer} review")
  counts = {name: data[name] for name in ("status", "dropped", "evidence_unverified")}
  return (review if review.parsed else None), counts


def _keys(review: schema.Review) -> set[str]:
  return {finding.key for finding in review.findings}


def _parse_verdicts(
    args: argparse.Namespace, primary: schema.Review | None, secondary: schema.Review | None
) -> tuple[tuple[schema.Check, ...] | None, schema.Merge | None, list[str]]:
  """Returns the cross-check verdicts and the merge pass (None for each that is missing), and their parse problems."""
  if primary is None or secondary is None:
    return None, None, []
  parsed = schema.parse_checks(_read_optional(args.checks_response), _keys(primary), _keys(secondary))
  if parsed is None:
    return None, None, []
  checks, problems = parsed
  merge = schema.parse_merge(_read_optional(args.merge_response), _keys(primary), _keys(secondary))
  if merge is None:
    return checks, None, list(problems)
  # The merge summary is model-written text that `validate` never saw.
  merge = dataclasses.replace(merge, summary=validator.sanitize_summary(merge.summary))
  return checks, merge, list(problems + merge.problems)


def cmd_prepare_diff(args: argparse.Namespace) -> int:
  """Writes `pr.diff` (from the paginated files API, which lists up to 3,000 files) and `pr.json`."""
  poster.check_repository(args.repository)
  pull_path = f"repos/{args.repository}/pulls/{args.pr}"
  pull = json.loads(poster.call_gh(["api", pull_path]))
  files = poster.list_all(f"{pull_path}/files")
  # The files API lists the latest head: if the author pushed meanwhile, the diff would not match the head SHA.
  head_sha = json.loads(poster.call_gh(["api", pull_path]))["head"]["sha"]
  if head_sha != pull["head"]["sha"]:
    raise poster.GitHubError(f"the head moved from {pull['head']['sha']} to {head_sha} while the files were read")
  if len(files) != pull["changed_files"]:
    print(f"::warning::The files API listed {len(files)} of the {pull['changed_files']} changed files.")
  out_dir = pathlib.Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  _write(out_dir / "pr.diff", validator.synthesize_diff(files))
  info = {
      "number": args.pr,
      "head_sha": head_sha,
      "base_sha": pull["base"]["sha"],
      "changed_files": pull["changed_files"],
      "listed_files": len(files),
      "changed_lines": pull["additions"] + pull["deletions"],
      "files_without_patch": [entry["filename"] for entry in files if entry.get("filename") and not entry.get("patch")],
  }
  review_state.write_json(out_dir / "pr.json", info)
  review_state.write_output("head_sha", head_sha)
  review_state.write_output("changed_lines", info["changed_lines"])
  return 0


def cmd_validate(args: argparse.Namespace) -> int:
  """Parses one reviewer's response, keeps the findings that pass `validator`, and writes them with drop counts."""
  response = _read_optional(args.response)
  review = schema.parse_review(response, args.reviewer)
  files = validator.parse_unified_diff(_read(args.diff))
  earlier = validator.load_earlier(json.loads(_read(args.previous_threads)))
  report = validator.validate_review(review, files, earlier)
  status = "ok" if review.parsed else "unparsed" if response.strip() else "missing"
  data = schema.review_to_json(report.review)
  data.update(status=status, dropped=report.dropped, evidence_unverified=report.evidence_unverified)
  review_state.write_json(args.out, data)
  review_state.write_output("status", status)
  review_state.write_output("findings", len(report.review.findings))
  return 0


def cmd_build_crosscheck(args: argparse.Namespace) -> int:
  """Writes the cross-check prompt's data section; skipped if either review is missing (no cross-check)."""
  theirs, _ = _load_review(args.theirs, schema.PRIMARY)
  mine, _ = _load_review(args.mine, schema.SECONDARY)
  if theirs is None or mine is None:
    review_state.write_output("status", "skipped")
    return 0
  _write(args.out, combiner.build_crosscheck_input(theirs, mine))
  review_state.write_output("status", "ok")
  return 0


def cmd_build_merge(args: argparse.Namespace) -> int:
  """Writes the merge prompt's data section; skipped if a review or the cross-check is missing (no merge pass)."""
  primary, _ = _load_review(args.primary, schema.PRIMARY)
  secondary, _ = _load_review(args.secondary, schema.SECONDARY)
  parsed = None
  if primary is not None and secondary is not None:
    parsed = schema.parse_checks(_read_optional(args.checks_response), _keys(primary), _keys(secondary))
  if parsed is None:
    review_state.write_output("status", "skipped")
    return 0
  checks, _ = parsed
  _write(args.out, combiner.build_merge_input(primary, secondary, checks))
  review_state.write_output("status", "ok")
  return 0


def cmd_combine_and_post(args: argparse.Namespace) -> int:
  """Combines whatever model outputs exist (see `combiner.combine` for the fallbacks), posts the review, and writes
  a result record with the post status, fallback, counts, and per-finding decisions (keys and reasons only).

  Returns 1 if both reviewers failed. If posting fails, the record is still written, with the post status `failed`,
  and the error is raised again.
  """
  primary, primary_counts = _load_review(args.primary, schema.PRIMARY)
  secondary, secondary_counts = _load_review(args.secondary, schema.SECONDARY)
  checks, merge, problems = _parse_verdicts(args, primary, secondary)
  incremental = args.mode == "incremental"
  combined = combiner.combine(primary, secondary, checks, merge, incremental)
  record = {
      "fallback": combined.fallback,
      "counts": combined.counts,
      "validation": {schema.PRIMARY: primary_counts, schema.SECONDARY: secondary_counts},
      "decisions": [dataclasses.asdict(decision) for decision in combined.decisions],
      "over_budget": list(combined.over_budget),
      "problems": problems,
  }
  review_state.write_output("fallback", combined.fallback)
  try:
    result, payload = poster.publish(
        combined,
        repository=args.repository,
        number=args.pr,
        head_sha=args.head_sha,
        run_id=args.run_id,
        bot_login=args.bot_login,
        incremental=incremental,
        dry_run=args.dry_run,
    )
  except poster.GitHubError as error:
    record["post"] = {"status": POST_FAILED, "http_status": error.status}
    review_state.write_json(args.result_out, record)
    review_state.write_output("post_status", POST_FAILED)
    raise
  record["post"] = dataclasses.asdict(result)
  if args.dry_run:
    record["payload"] = payload
  review_state.write_json(args.result_out, record)
  review_state.write_output("post_status", result.status)
  if combined.fallback == combiner.FALLBACK_NOTHING:
    print("::error::Both reviewers failed, so there is no review to post.")
    return 1
  return 0


def cmd_telemetry(args: argparse.Namespace) -> int:
  """Adds a `multi_model` section (counts and status values only) to a telemetry record."""
  result_text = _read_optional(args.result)
  result = json.loads(result_text) if result_text.strip() else _NO_RESULT
  base_text = _read_optional(args.base)
  record = json.loads(base_text) if base_text.strip() else {}
  if not isinstance(record, dict):
    raise ValueError(f"{args.base} must hold a JSON object")
  record["multi_model"] = {
      "models": {"primary": args.primary_model, "secondary": args.secondary_model},
      "fallback": result["fallback"],
      "post": result["post"],
      "counts": result["counts"],
      "validation": result["validation"],
  }
  review_state.write_json(args.out, record)
  return 0


def build_parser() -> argparse.ArgumentParser:
  """Returns the argument parser; each subcommand stores its handler in `func`."""
  parser = argparse.ArgumentParser(prog="multi_model.cli", description=__doc__.split("\n", maxsplit=1)[0])
  sub = parser.add_subparsers(dest="command", required=True)

  prepare = sub.add_parser("prepare-diff", help="write pr.diff and pr.json")
  prepare.add_argument("--repository", required=True)
  prepare.add_argument("--pr", type=int, required=True)
  prepare.add_argument("--out-dir", required=True)
  prepare.set_defaults(func=cmd_prepare_diff)

  validate = sub.add_parser("validate", help="validate one reviewer's response")
  validate.add_argument("--reviewer", choices=(schema.PRIMARY, schema.SECONDARY), required=True)
  validate.add_argument("--response", required=True, help="the model's final response")
  validate.add_argument("--diff", required=True, help="pr.diff from prepare-diff")
  validate.add_argument("--previous-threads", required=True, help="previous_threads.json from gemini_review_state.py")
  validate.add_argument("--out", required=True)
  validate.set_defaults(func=cmd_validate)

  crosscheck = sub.add_parser("build-crosscheck", help="write the cross-check prompt data")
  crosscheck.add_argument("--theirs", required=True, help="validated primary review, whose findings are checked")
  crosscheck.add_argument("--mine", required=True, help="validated secondary review, of the checker")
  crosscheck.add_argument("--out", required=True)
  crosscheck.set_defaults(func=cmd_build_crosscheck)

  merge = sub.add_parser("build-merge", help="write the merge prompt data")
  merge.add_argument("--primary", required=True)
  merge.add_argument("--secondary", required=True)
  merge.add_argument("--checks-response", required=True)
  merge.add_argument("--out", required=True)
  merge.set_defaults(func=cmd_build_merge)

  post = sub.add_parser("combine-and-post", help="merge the reviews and post one COMMENT review")
  post.add_argument("--repository", required=True)
  post.add_argument("--pr", type=int, required=True)
  post.add_argument("--head-sha", required=True, help="head_sha from prepare-diff")
  post.add_argument("--run-id", type=int, required=True)
  post.add_argument("--bot-login", required=True, help="the login that posts the review")
  post.add_argument("--mode", choices=("full", "incremental"), required=True)
  post.add_argument("--primary", required=True)
  post.add_argument("--secondary", required=True)
  # Required, so that a workflow cannot leave out a step by accident; a missing file means the step failed.
  post.add_argument("--checks-response", required=True)
  post.add_argument("--merge-response", required=True)
  post.add_argument("--result-out", required=True)
  post.add_argument("--dry-run", action="store_true", help="post nothing; the result record includes the payload")
  post.set_defaults(func=cmd_combine_and_post)

  telemetry = sub.add_parser("telemetry", help="add the multi-model counts to a telemetry record")
  telemetry.add_argument("--result", required=True, help="result JSON from combine-and-post")
  telemetry.add_argument("--base", help="existing telemetry record to extend, if it exists")
  telemetry.add_argument("--primary-model", default="")
  telemetry.add_argument("--secondary-model", default="")
  telemetry.add_argument("--out", required=True)
  telemetry.set_defaults(func=cmd_telemetry)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  return args.func(args)


if __name__ == "__main__":
  sys.exit(main())
