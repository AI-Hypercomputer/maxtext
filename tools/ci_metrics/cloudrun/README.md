# CI Pulse collector on Cloud Run (PoC)

This folder runs the collector in `../collector/` as a Cloud Run job every hour (at :20 UTC; without
a token each execution reads only about 20 runs, so hourly runs keep up with MaxText's CI). The store and the
views live in a private GCS bucket instead of a branch. It is a proof of concept: it reads GitHub
**without a token**, to show that the pipeline works before a GitHub App is requested. GitHub refuses
artifact downloads without a token, so the test results come from the bucket's **inbox** instead,
which a workflow on `main` fills (see [Test results: the inbox](#test-results-the-inbox)).

```mermaid
flowchart LR
  S["Cloud Scheduler<br/>maxtext-ci-pulse-collector-hourly<br/>20 * * * * UTC"] --> J["Cloud Run job<br/>maxtext-ci-pulse-collector"]
  J -- "anonymous GETs" --> G["api.github.com"]
  J -- "lock, download, upload" --> B[("gs://maxtext-ci-pulse<br/>data/ + views/")]
  W["workflow on main<br/>hourly at :05"] -- "test-results zips" --> I[("gs://maxtext-ci-pulse<br/>inbox/")]
  J -- "copy, read only" --> I
```

## What one execution does (`job.py`)

1. **Lock.** Creates `.lock` in the bucket, but only if it does not exist yet (`ifGenerationMatch=0`).
   A lock older than 30 minutes belongs to an execution that died, and is taken over. If another
   execution holds the lock, this one exits 75 and touches nothing.
2. **Download.** Copies every store and view file (`data/`, `views/`) to a temporary directory.
   Each copy is checked against the MD5 the bucket lists.
3. **Copy the inbox** (when `CI_PULSE_TESTS_INBOX` is set). Copies the inbox objects of the last two
   days into a second temporary directory; see [Test results: the inbox](#test-results-the-inbox).
4. **Tick.** Runs `python -m collector.tick --out <tmp>/store --tests-dir <tmp>/tests-inbox` with
   `CI_PULSE_TICK_ARGS`. The tick is stopped after 10 minutes.
5. **Upload.** First rewrites `views/insights.json` (see [The dashboard's per-test
   insights](#the-dashboards-per-test-insights)). Then uploads only the files that changed, in this
   order: rows, `state.json`, month views and the other views, and `meta.json` **last**. Every write has
   a generation precondition, so a file that changed in the bucket meanwhile is never overwritten.
   Files the tick pruned are deleted after `meta.json`. It refuses to delete more than half of the
   stored files (and more than 20), because that would be a lost store, not pruning.
6. **Unlock**, then one JSON log line with everything worth knowing, including the tick's own
   budget readings (`tick_budget`), why it stopped early (`tick_stopped_early`), any problem it
   reported (`tick_problems`), what the inbox copy did (`inbox`) and what happened to the insights
   view (`insights`). With no token the budget belongs to an IP address, and on Cloud Run
   two connections can leave from different addresses, so only the tick's readings describe the
   budget it actually spent.

It uploads after exit 0 (ok), exit 1 (some data lost: the next tick re-reads it) and a timeout,
because every store file is written whole. It does not upload after exit 2 (bad arguments) or
a crash.

| Exit | Meaning |
| --- | --- |
| 0 | The tick finished and the bucket is up to date. |
| 1 | The tick lost some data. What it did collect was saved, and the next tick tries again. |
| 2 | Bad settings or bad tick arguments. Nothing was saved. |
| 3 | The bucket could not be read or written (the inbox could not be listed, say), or the lock was lost. |
| 4 | The tick ran past `CI_PULSE_TICK_TIMEOUT_SECONDS`. What it wrote was saved. |
| 5 | The tick was killed by a signal (out of memory, for example). Nothing was saved. |
| 75 | Another execution holds the lock. |

## Settings (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `CI_PULSE_BUCKET` | (required) | The bucket that holds the store |
| `CI_PULSE_PREFIX` | empty | A folder in the bucket, ending in `/` |
| `CI_PULSE_TICK_ARGS` | empty | Extra `collector.tick` arguments. `--out`, `--repo`, `--dry-run` and `--tests-dir` are refused, and so is `--skip-tests` while `CI_PULSE_TESTS_INBOX` is set. |
| `CI_PULSE_TESTS_INBOX` | empty (off) | The inbox folder at the top of the bucket, e.g. `inbox`, not under `CI_PULSE_PREFIX`. Set: the tick reads the test zips from it. |
| `CI_PULSE_REPO` | `AI-Hypercomputer/maxtext` | The repository to read |
| `CI_PULSE_TICK_TIMEOUT_SECONDS` | 600 | When the tick is stopped |
| `CI_PULSE_LOCK_STALE_SECONDS` | 1800 | When a lock counts as left behind |
| `CI_PULSE_NO_UPLOAD` | unset | `1`: run the tick on a copy and upload nothing (for checks) |
| `GITHUB_TOKEN` | unset | Passed to the tick. Unset in the PoC; an App token goes here later. |

`deploy.sh job` sets `CI_PULSE_TESTS_INBOX=inbox` and runs the tick with `--rate-floor 15 --max-wait 30
--merge-checks list --defer-running --backfill-days 3` (see the tick options in `../collector/README.md`).

## Test results: the inbox

GitHub answers 401 to an artifact download without a token, so from 2026-11-09 the job ran the tick
with `--skip-tests` and stored no test counts. Now a workflow on `main` copies the test-result zips
into the bucket, and the tick reads them from there:

- **What is in it.** Once an hour at :05, looking back 3 hours, the workflow copies each finished
  `ci_pipeline.yml` run's `merged-test-results-<run_id>-<run_attempt>` zip (falling back to the per-worker
  `test-results-*` zips when `track_performance` was skipped or the merged zip is unusable) to
  `gs://<bucket>/inbox/<run_id>/<sha256>.zip`: the bytes GitHub serves, named by their SHA-256,
  which is also the `digest` GitHub's artifact listing gives (`sha256:<hex>`). After a run's zips
  it writes an empty `inbox/<run_id>/attempt-<run_attempt>.done`, even for a run with no zips.
- **Trust.** The account that writes the inbox is shared with pull request jobs, so anyone could
  add objects to it (but not overwrite them). The tick trusts only bytes whose SHA-256 equals a
  digest that GitHub's own listing of that run reports (the listing needs no token), and ignores
  names: a file under the right name with the wrong content is just a file that matches nothing,
  and that artifact's worker is stored as missing with the reason `not_in_inbox`. Junk in the inbox
  can cost a run its test results, never its run and job rows. A forged marker can only end a run's
  wait early.
- **The copy.** Before the tick, the job copies the inbox objects created in the last 26 hours whose
  names have exactly the shape above, skipping any over 50 MiB (`junit.MAX_ARTIFACT_BYTES`), up to
  1 GiB in all: the markers first, then the newest zips. An object that cannot be downloaded
  (anyone can write one that cannot be read back) is skipped and counted; an inbox that cannot be
  listed fails the execution (exit 3). The job never writes or deletes inbox objects; a bucket rule
  (`deploy.sh infra`) deletes them after 7 days.
- **The wait.** A run read before its zips arrive would keep `not_in_inbox` for good, because a
  stored run is not read again. So a finished `ci_pipeline.yml` run (younger than a day, not
  superseded) whose `attempt-<n>.done` is missing waits for a later tick, at no request, until
  90 minutes after it finished (`--tests-wait-minutes`); after that it is read with whatever the
  inbox holds. The tick report counts the runs waiting (`Runs waiting for tests`) and the zips read,
  missing and matching nothing (`Test zips from the inbox`); the summary line ends with the same
  counts, and the job's log line carries the copy's own counts under `inbox`.
- **Rollback.** Back to no tests at all, with the image as it is:

      CI_PULSE_TESTS_INBOX= \
      CI_PULSE_TICK_ARGS="--skip-tests --rate-floor 15 --max-wait 30 --merge-checks list --defer-running --backfill-days 3" \
        cloudrun/deploy.sh job

  `CI_PULSE_TESTS_INBOX=` (set, but empty) turns the inbox off; `--skip-tests` with the inbox on is
  refused (exit 2).

## The dashboard's per-test insights

The page's Slowed Tests and New Heavy Tests cards read `views/insights.json`. Before each upload the
job rewrites it from the store with the same code, thresholds and PR window as the email's insights
(`email_report.per_test_insights`): the test rows in the views of recent merged PRs, against
`per_test_baseline.json` from gh-pages. The file lists every flagged test; the email shows the top
few. It is written only when a PR view in the window has test rows and the baseline can be read;
otherwise it is removed (and so deleted from the bucket), and the page says "No data" rather than
"nothing slowed". A fault while building it removes it too, and does not stop the upload.

## Files

| File | What it is |
| --- | --- |
| `job.py` | The entry point (`python -m cloudrun.job`) |
| `email_report.py` | The 8-hour digest and failure alert, sent through Application Integration |
| `Dockerfile` | `python:3.12-slim` pinned by digest, hashed dependencies, non-root user |
| `requirements.in` / `requirements.txt` | The two direct dependencies, and the full pinned and hashed set |
| `deploy.sh` | `infra`, `image`, `job`, `schedule`, `alerts`, `run`, `status`, `teardown` |
| `alerts.sh` | The email channel and the two alert policies |
| `tests/job_test.py` | Offline tests: a bucket held in memory with real generation rules |
| `tests/gcs_live_test.py` | The GCS adapter against a real bucket (`CI_PULSE_LIVE_BUCKET=...`) |

## Running the tests

    # From tools/ci_metrics:
    python3 -B cloudrun/tests/job_test.py
    CI_PULSE_LIVE_BUCKET=maxtext-ci-pulse python3 -B cloudrun/tests/gcs_live_test.py   # needs google-cloud-storage

## What a token would change

Set `GITHUB_TOKEN` (an App installation token) and remove `--rate-floor 15`, `--max-wait 30`,
`--merge-checks list` and `--defer-running` from `CI_PULSE_TICK_ARGS`. The tests can keep coming
from the inbox; to download them from GitHub instead, set `CI_PULSE_TESTS_INBOX=` (empty). Nothing
else changes.

## The email's Runner Queue Watchdog

The 8-hour digest lists, for each TPU, GPU and CPU runner pool, how long jobs waited for a runner
(`email_report._queue_watchdog`). It reads the raw `job` and `run` rows, not the views, so it counts
every run of the collected workflows: open and merged PRs, scheduled, manual, superseded and re-run.

- **Window:** the 48 hours that end at the newest run the collector has listed
  (`watermark_created_at` in `data/state.json`), or at the update time if that is earlier. The email
  says so when the two are more than an hour apart.
- **Per pool:** jobs, the share that waited 5+ minutes, the p90 wait, the longest wait with its PR
  (merged if any stored run of that PR is merged; "not merged" means the collector has not seen a
  merge yet), and the share in the 7 days before the window.
- **`WORSE:`** when that share, in whole percent, is 10+ points above the 7 days before, with 20+
  jobs in both periods. Pools with fewer than 5 jobs are left out. A runner label missing from
  `derive.RUNNER_LABEL_LANES` is shown as an "unlisted label" instead of being dropped; a GitHub-hosted
  label other than `ubuntu-latest` would show up the same way, as a sign that the list needs updating.
- **Not counted:** jobs that never got a runner, and runs still in progress at the update (the next
  update counts them).
- **Cost:** at a month boundary it reads two months of job rows: about 10 s and 1.4 GB on a
  workstation.

## Known limits

- **Memory grows with the store.** Every execution downloads the whole store into `/tmp`, which
  Cloud Run keeps in memory. Since 2026-10-21 the store holds the full history (runs from Aug 26,
  about 550 MB), and rebuilding one month's views takes up to about 1.2 GB more (measured:
  October 845 MB, September 1,190 MB). So the job has 8 GiB and 2 vCPUs (`deploy.sh job`; Cloud
  Run jobs allow at most 4 GiB with 1 vCPU). The store levels off at about 1 GB, because the tick
  deletes the months that leave the 90-day window. To use less, download only the months the tick
  reads (the open months' rows and every month's views), plus the job and run rows of the 9 days
  before each email, which the Runner Queue Watchdog reads and which can reach into the previous month.
- **Tests only from the inbox.** A run's tests are as complete as the inbox was when the run was
  read: a zip that arrives after the wait, one whose name someone took first with other bytes, or
  one left out by the copy's 1 GiB cap is stored as `not_in_inbox` for good. Every execution copies
  the last 26 hours of the inbox again, though the tick mostly reads the zips of the last couple of hours.
- **60 requests an hour per IP address.** One execution collects about 25 runs. Two connections
  from Cloud Run can leave from different addresses, so each execution may get a fresh 60.
