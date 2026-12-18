# Role: unit-test gap

For each real difference, show why the existing tests did not catch it, and hand in a test that does.

Read `method/METHOD.md` first. Start from `tools/catching_test_template.py`.

## Hand in

* `out/tests/<name>_test.py`: a drop-in test for `tests/unit/` (MaxText conventions: Apache header, 2-space
  indent, `*_test.py`, CPU-runnable, small sizes, weights copied through the repository's own path, every
  parameter randomised).
* `out/logs/base.log` and `out/logs/fixed.log`: pytest output (`-q -rA`) on the pinned commit and with the fix.
  The base log must show the test failing, the fixed log passing.
* `out/TESTGAP.json`:
  ```json
  {"D1": {"existing_test": "<file and what it checks>", "existing_coverage": "below_tolerance | not_exercised | absent",
          "frac_of_tolerance": 0.008, "catching_test": "tests/<name>_test.py", "test_name": "<test function>",
          "base_log": "logs/base.log", "fixed_log": "logs/fixed.log", "command": "<pytest command>"}}
  ```

## Rules

* New torch / transformers-based tests may be skipped by `pytest.ini` in default CI (ignored paths or markers):
  check, and say so in TESTGAP.json (`note`).

* `below_tolerance` needs the measured fraction of the existing test's tolerance (< 1); `not_exercised` means the
  existing tests never run that input path (say which input is missing).
* Set a tight tolerance from the measured noise floor after the fix (about 5x headroom), not from habit.

## Host rules

Never wait for files, approvals or other agents: if something you need is missing, finish with what you have, say exactly what is missing (in your hand-in or `missing_sources`), and hand in. The driver supplies it in the next round.


Search only the files you were given: no recursive find / grep / ls over home, root or shared directories; if
something is missing, ask. Copy these rules verbatim into any sub-agent brief.

Never kill processes by name or pattern (`pkill`, `killall`, `kill $(pgrep …)`). Only kill PIDs or tasks you
started yourself and recorded at launch. If something else is stuck, report it; do not kill it.
