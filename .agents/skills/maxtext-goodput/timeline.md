# (Optional) Goodput Timeline Page

Besides Metrics Explorer and the Cloud Monitoring dashboard, a finished (or
running) job can be visualized as a **Goodput timeline page**: the timeline
tool of `ml-goodput-measurement`
([README](https://github.com/AI-Hypercomputer/ml-goodput-measurement/blob/main/ml_goodput_measurement/timeline/README.md))
pulls the job's Goodput log (`goodput_<RUN_NAME>`) from Cloud Logging and writes
one self-contained HTML page:

- Goodput %, disruptions and MTBI, MTTR and its 10 recovery sub-phases, lost
  progress (steps redone after a restart).
- A Gantt chart of every run of the job (startup, stepping, interruptions,
  checkpoint saves), step time vs. the steady-state baseline, and one section
  per run.

It needs no console login, so the page can be opened locally, screenshotted or
shared as a file, and it shows *when* each overhead happened, not only how much.

## 1. Install the Timeline Tool

The tool needs the `timeline` extra (plotly, pandas). Install it in a separate
virtual environment so the training environment stays unchanged:

```bash
python3 -m venv ~/timeline_venv
~/timeline_venv/bin/pip install "ml-goodput-measurement[timeline]"
```

It reads Cloud Logging with Application Default Credentials (on a TPU VM, its
service account; elsewhere `gcloud auth application-default login`), which
need read access to the project's logs.

## 2. Render the Page of a Job

Use the job's `run_name` (or `goodput_job_name`, if set) and the job's own time
range, padded by a few minutes on both sides. Always give a start time: without
one, Cloud Logging only returns the last 24 hours, and entries outside the range
are not read.

```bash
TIMELINE_PY=~/timeline_venv/bin/python PROJECT=<PROJECT_ID> \
bash .agents/skills/maxtext-goodput/scripts/render_timeline.sh \
  <RUN_NAME> <START_UTC> <END_UTC> $PWD/timeline_out
```

For example, `<START_UTC>` / `<END_UTC>` = `2026-12-17T06:28:00Z` /
`2026-12-17T06:43:00Z` for a job that ran from 06:33 to 06:38 UTC.

This runs `python -m ml_goodput_measurement.timeline --command=export` and
writes `timeline_out/<RUN_NAME>_timeline.html` in the current directory. Flags
after the output directory are passed to the tool.

- The log entries are cached in `timeline_out/cache/<RUN_NAME>.json`, and a later
  render whose time range is inside the cached one reuses them. For a job that
  was still running at the last render, set `REFRESH_CACHE=true` to read the new
  entries from Cloud Logging.
- To put several jobs side by side (e.g. different recovery strategies), use
  `--command=compare` with a JSON config; see the timeline README.
- A job that never restarted only shows a startup and stepping; the recovery
  sections fill in when the same `run_name` restarted after a failure.
