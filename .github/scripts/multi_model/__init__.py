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

"""Multi-model pull request review.

Two reviewer models review a pull request independently, the secondary reviewer checks the primary reviewer's
findings, a fresh primary pass verifies the secondary findings, and one COMMENT review is posted. This package holds
the deterministic pieces around those model calls, and the runner that makes them:

- `schema`: the findings, cross-check, and merge formats, parsed strictly from model output.
- `validator`: diff parsing, line and evidence checks, de-duplication against open bot threads, and sanitizing.
- `combiner`: the untrusted data sections of the cross-check and merge prompts, and the merge rules.
- `poster`: renders the final review and posts it as one COMMENT review, once per workflow run.
- `cli`: the subcommands that the workflow runs between model steps.
- `runners`: runs one model step with Gemini CLI and the `.gemini/commands/maxtext-review-*.toml` prompts.

Standard library only. Run the tests from the repository root with:

  python3 -m unittest discover -s .github/scripts/multi_model -t .github/scripts -p '*_test.py'
"""
