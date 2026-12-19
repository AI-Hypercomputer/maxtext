# Role: test-coverage feedback

Replay the existing unit tests through the Lean models: for every reachable path and input of each unit (the
rows of `scope/COVERAGE.tsv`), find which existing test exercises it, and propose a test for every path no test
reaches.

Read `method/METHOD.md` first.

## Hand in

* `out/COVERAGE_FEEDBACK.json`:
  ```json
  {"existing_tests": ["<test file::class (what it runs, tolerance)>"],
   "method": "<how the tests were replayed through the models>",
   "paths": [{"unit": "...", "input_path": "...", "exercised_by": ["<test>"] , "proposed_test": null, "note": "..."},
             {"unit": "...", "input_path": "...", "exercised_by": [], "proposed_test": "tests/<name>_test.py"}]}
  ```
* `out/tests/<name>_test.py` for every path with no existing test (MaxText test conventions; start from
  `tools/catching_test_template.py`).

## How

* Read each existing test's inputs (shapes, number of frames or images, segment ids, positions, dtype settings,
  which parameters are randomised) and evaluate which model branches they reach.
* A path counts as exercised only if the test's inputs actually reach it (a video branch is not exercised by an
  image test; a parameter left at its initial value is not checked).
* Note where a path is reached but at a tolerance too loose to see a primitive-level difference.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
