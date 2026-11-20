# MaxText Input Pipeline GCS QPS Benchmark

Measures real end-to-end GCS request volume, peak 1-second QPS, bytes received,
and step latency for MaxText's input pipeline (starting with PyGrain +
ArrayRecord) using `pyconfig.initialize` -> `create_device_mesh` ->
`create_data_iterator`.

Every metric is measured from observed events—`google-cloud-cpp` C++ client
logs, `/proc` counters, and wall-clock step timings—never from hardcoded
estimates. You can compare new MaxText flags, environment variables,
`array-record` / `grain` releases, and MaxText commits without editing
the benchmark script.

## How It Works

- **Three commands (`run`, `merge`, `compare`):**
  - `run` executes the benchmark on the current machine/venv and writes a JSON
    report (on a single CPU VM, `run` merges all simulated hosts automatically).
  - `merge` combines per-host `host_*.json` files from a multi-VM or multi-host
    TPU/GPU run into one cluster-wide report without copying raw trace logs.
  - `compare` diffs any baseline JSON against one or more candidate JSONs,
    showing version/config differences, `% change vs. baseline`, and SHA-256
    batch-order parity.
- **Paired timing and trace passes:** Turning on detailed GCS logging slows down
  reads. By default (`--measure_mode=paired`), each config runs twice: once with
  logging off (clean step latency) and once with logging on (exact GCS request
  counts). Pass `--measure_mode=timing` or `--measure_mode=trace` to run once.
- **Automatic worker log capture:** For every run, `run` places a tiny
  temporary `sitecustomize.py` first on `PYTHONPATH` so both the host process
  and every spawned Grain background worker redirect C++ GCS logs before
  opening any GCS files.

## 1. Setup & Quickstart

Run from the MaxText repository root with `PYTHONPATH=$PWD:$PWD/src` (or with
MaxText installed editable):

```bash
# Offline smoke check (local fake GCS server, 2 simulated CPU hosts)
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=emulator --num_hosts=2 --steps=5 --warmup_steps=1 \
  --set grain_worker_count=0 --set max_target_length=256

# Live GCS baseline (run from a VM in the same region as the bucket)
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 --steps=20 --warmup_steps=3 \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --output_json=baseline.json --output_markdown=baseline.md
```

If you need a synthetic ArrayRecord dataset on GCS, generate one locally and
upload it:

```bash
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.generate_synthetic_arrayrecords \
  --output_dir=/tmp/synth_ar --num_shards=16 --records_per_shard=256
```

## 2. Generic Sweeps

Any MaxText YAML flag or environment variable can be fixed or swept:

- `--set K=V`, `--sweep K=V1,V2,...` — MaxText config overrides.
- `--env K=V`, `--sweep_env K=V1,V2,...` — environment variables propagated to
  host and spawned Grain workers (e.g., `ARRAY_RECORD_GCS_TRANSPORT`).
- `--sweep_mode=single_factor` *(default)* keeps the first value of every axis as
  the baseline and varies one axis at a time. `--sweep_mode=grid` runs the full
  Cartesian product.
- If a sweep value contains `,` or `:`, separate values with `|` instead of `,`
  (e.g., `--sweep grain_reader_options='footer_prefetch_bytes:1M|footer_prefetch_bytes:8M'`).

```bash
# Sweep MaxText config flags (one-factor-at-a-time)
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --hardware=cpu --num_hosts=1 --devices_per_host=4 \
  --steps=20 --warmup_steps=3 \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --sweep grain_worker_count=0,2,4,8,16 \
  --sweep grain_prefetch_buffer_size=500,128,32,16 \
  --sweep_mode=single_factor --output_json=sweep.json

# Fix an environment variable (--env) on a run
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 --steps=20 --warmup_steps=3 \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --env ARRAY_RECORD_GCS_TRANSPORT=grpc \
  --output_json=grpc.json
```

## 3. Comparing Package Releases and MaxText Commits

### Different `array-record` or `grain` venvs (`--python`)

```bash
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --python="$HOME/venvs/ar086/bin/python" --backend=gcs --num_hosts=4 \
  --set grain_worker_count=4 --set grain_train_files='gs://BUCKET/c4-*' \
  --output_json=ar086.json

python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --python="$HOME/venvs/ar0100/bin/python" --backend=gcs --num_hosts=4 \
  --set grain_worker_count=4 --set grain_train_files='gs://BUCKET/c4-*' \
  --sweep_env ARRAY_RECORD_GCS_TRANSPORT=http,grpc \
  --output_json=ar0100.json

python3 -m benchmarks.input_pipeline.benchmark_qps compare ar086.json ar0100.json
```

### Different MaxText commits or branches (`git worktree` + `--maxtext_src`)

`--maxtext_src` puts the target checkout's `src/` first on `PYTHONPATH` (and
defaults `--maxtext_config` to `<maxtext_src>/maxtext/configs/base.yml`) while
keeping the current benchmark harness.

```bash
git worktree add /tmp/maxtext_base <base_sha>

python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 --maxtext_src=/tmp/maxtext_base/src \
  --set grain_train_files='gs://BUCKET/c4-*' --output_json=base.json

python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 \
  --set grain_train_files='gs://BUCKET/c4-*' --output_json=head.json

python3 -m benchmarks.input_pipeline.benchmark_qps compare base.json head.json
```

## 4. Multi-Host CPU, TPU, and GPU Runs

| `--hardware` | `--devices_per_host` | Multi-host coordination |
| :--- | :--- | :--- |
| `cpu` *(default)* | Default `1`. Sets `--xla_force_host_platform_device_count=D` (use `4` or `8` to simulate a multi-chip TPU/GPU host). | Omit `--coordinator_address` to spawn `H` local processes on 1 VM; pass `--coordinator_address`, `--num_hosts`, `--host_id` for multi-VM runs. |
| `tpu` | Auto-detected from `jax.local_device_count()` (errors if an explicit value doesn't match). | Runs 1 process per host with native TPU auto-discovery when coordinator flags are omitted. |
| `gpu` / `gpu_multiprocess` | Auto-detected from visible GPUs (`CUDA_VISIBLE_DEVICES`). | Accepts `--coordinator_address` / `--num_hosts` / `--host_id` or `JAX_COORDINATOR_IP`, `JAX_COORDINATOR_PORT`, `NNODES`, `NODE_RANK`. |

```bash
# Multi-VM CPU (run on each VM i in 0..3)
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --hardware=cpu --devices_per_host=4 \
  --coordinator_address=10.0.0.2:29500 --num_hosts=4 --host_id=$i \
  --set grain_worker_count=4 --set grain_train_files='gs://BUCKET/c4-*' \
  --output_json='gs://BUCKET/runs/exp1/host_{host_id}.json'

# Multi-host TPU slice (run the same command on every host; auto-discovers peers)
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --hardware=tpu --steps=50 --warmup_steps=5 \
  --set grain_train_files='gs://BUCKET/c4-*' \
  --output_json='gs://BUCKET/runs/tpu_exp/host_{host_id}.json'

# Merge & compare from any machine
python3 -m benchmarks.input_pipeline.benchmark_qps merge \
  'gs://BUCKET/runs/exp1/host_*.json' --output_json=exp1.json
python3 -m benchmarks.input_pipeline.benchmark_qps compare base.json exp1.json
```

## 5. Backends (`--backend`) & Measurement Modes (`--measure_mode`)

### Backends

| `--backend` | Storage target | What it measures | When to use |
| :--- | :--- | :--- | :--- |
| `gcs` | Live `gs://` buckets (Standard, HNS, Rapid/zonal). | Paired untraced timing + `google-cloud-cpp` client traces (per-phase GETs, peak 1s QPS, 429/503, bytes received, NIC RX) and SHA-256 parity. | Any real latency, throughput, peak-QPS, transport (HTTP vs. gRPC), or storage-tier benchmark. |
| `emulator` *(default)* | Local HTTP/1.1 fake GCS server serving synthetic shards (`--num_shards`, `--records_per_shard`). | Exact server-side request counts (`emulator_server`) and SHA-256 parity. Does **not** model real GCS latency, peak QPS, throttling, or gRPC. | Fast offline smoke tests and verifying code changes reduce request counts without touching GCS. |
| `posix` | Any mounted POSIX path (Google Cloud Managed Lustre, GCSFuse, local NVMe). | Single untraced pass: timing/throughput, SHA-256 parity, NIC RX (`/proc/net/dev`), and `/proc/<pid>/io` (no `google-cloud-cpp` request traces). | Benchmarking Lustre, GCSFuse, or local disk, or comparing them against a `gcs` baseline. |

```bash
# Example: multi-host TPU run on a Managed Lustre mount, compared against GCS
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=posix --hardware=tpu --steps=50 --warmup_steps=5 \
  --set grain_train_files='/mnt/lustre/c4-train.array_record-*' \
  --output_json='/mnt/lustre/runs/lustre_exp/host_{host_id}.json'

python3 -m benchmarks.input_pipeline.benchmark_qps merge \
  '/mnt/lustre/runs/lustre_exp/host_*.json' --output_json=lustre.json
python3 -m benchmarks.input_pipeline.benchmark_qps compare gcs_baseline.json lustre.json
```

> **Note (`posix` page cache):** Mounted POSIX filesystems use the Linux page
> cache. When sweeping configs back to back, use a dataset larger than host RAM
> (or drop page caches between runs) so later runs don't measure cached RAM.

### Measurement Modes (`--measure_mode`)

Turning on C++ `google-cloud-cpp` request logging adds CPU/I/O overhead that
can skew init and step latency, so `--measure_mode` controls which pass(es) run
when using `--backend=gcs`:

| `--measure_mode` | Passes run | What you get | When to use |
| :--- | :--- | :--- | :--- |
| `paired` *(default)* | 2 (`timing`, then `trace`) | Clean untraced latency/throughput **plus** exact GCS request counts/QPS, verifying both passes match via SHA-256. | Default for accurate latency + QPS comparisons. |
| `timing` | 1 (tracing **off**) | Clean init time, step p50/p90/p99, throughput, NIC RX, and SHA-256 parity (no per-request GCS breakdown). | Fast latency/throughput sweeps when you don't need request counts (cuts runtime in half). |
| `trace` | 1 (tracing **on**) | Exact GCS GETs, peak 1s QPS, 429/503, bytes received, and SHA-256 parity. Timings are tagged `[traced]` to flag logging overhead. | When you only need GCS QPS/request counts, or one-shot runs (e.g., cold manifest write) that cannot repeat the same cold state twice. |

*(On `--backend=posix` or `--backend=emulator`, C++ client tracing is not used,
so runs always execute a single pass regardless of `--measure_mode`.)*

## 6. Example Output

Running a baseline commit against a candidate commit (here, comparing `main`
vs. a branch with ArrayRecord manifest support across 4 simulated hosts on a
1,024-shard GCS dataset):

```bash
# 1. Baseline run on main worktree -> base.json
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 --steps=3 --warmup_steps=0 \
  --maxtext_src=/tmp/maxtext_base/src \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --set grain_worker_count=0 --set max_target_length=512 \
  --set per_device_batch_size=1 --set grain_prefetch_buffer_size=8 \
  --output_json=base.json

# 2. Candidate run with manifest enabled -> manifest.json
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --num_hosts=4 --steps=3 --warmup_steps=0 \
  --maxtext_src=/tmp/maxtext_manifest/src \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --set grain_train_file_manifest_path='gs://BUCKET/manifests/c4_1024.json' \
  --set grain_worker_count=0 --set max_target_length=512 \
  --set per_device_batch_size=1 --set grain_prefetch_buffer_size=8 \
  --output_json=manifest.json

# 3. Compare both reports
PYTHONPATH=$PWD:$PWD/src python3 -m benchmarks.input_pipeline.benchmark_qps compare \
  base.json manifest.json
```

`compare` names each single-run JSON by its filename stem (`base`, `manifest`;
multi-point sweep files use `<file_stem>:<sweep_label>`) and prints up to four
Markdown tables:

````markdown
## Versions and config diff

| Field | base | manifest |
|---|---|---|
| `maxtext_git_sha` | 799a038ad | 4e3f22b8b |
| `maxtext_overrides.grain_train_file_manifest_path` | - | gs://BUCKET/manifests/c4_1024.json |

## Step time and throughput (untraced pass unless marked `[traced]`)

| Run | Init s (max) | 1st batch s (max) | Step p50 s | Step p90 s | Step p99 s | Examples/s/host | Init vs. base | p99 vs. base |
|---|---|---|---|---|---|---|---|---|
| base | 35.207 | 5.178 | 1.3890 | 5.4162 | 6.1536 | 0.3 | Baseline | Baseline |
| manifest | 2.014 | 4.512 | 1.8978 | 5.4386 | 5.7909 | 0.3 | -94.3% | -5.9% |

## Measured GCS requests

| Run | Source | GETs total | init | first_batch | warmup | steady | Steady GETs/step | Startup peak 1s QPS | Peak 1s QPS | 429 | 503 | Cancelled | Bytes recv MiB | NIC RX MiB | GETs vs. base | Startup peak vs. base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | client_trace | 2155 | 2048 | 28 | 0 | 62 | 20.67 | 68 | 68 | 0 | 0 | 1093 | 3113.65 | 3735.21 | Baseline | Baseline |
| manifest | client_trace | 90 | 0 | 28 | 0 | 61 | 20.33 | 9 | 9 | 0 | 0 | 60 | 87.85 | 180.46 | -95.8% | -86.8% |

## Batch-order parity (SHA-256 over local shards)

| Run | Baseline | Status | Distinct streams | Per-host digests (first 12 hex) |
|---|---|---|---|---|
| base | base | BASELINE | 4 | 804cf3ce59c5, 6fd75d700ef5, c2aa55846282, 89e3c6be878b |
| manifest | base | MATCH | 4 | 804cf3ce59c5, 6fd75d700ef5, c2aa55846282, 89e3c6be878b |
````

`--output_json` saves the full structured report (`kind: "cluster_report"` for
merged/local runs, or `"host_report"` for per-host multi-VM files) with `runs[]`
containing `label`, `metadata` (package versions, git SHA, overrides, env),
`timing`, `requests` (`per_phase`, `by_outcome`, `steady_gets_per_step`,
`per_second_gets`), `nic_rx_bytes`, `digests`, `parity_vs_baseline`, and
per-host `passes` (including `process_tree_io_delta`) for downstream plotting
or `compare`.

## 7. Common Recipes

- **Storage tier comparison:** Sweep bucket paths with `|` (`--sweep grain_train_files='gs://std/c4-*|gs://hns/c4-*|gs://zonal/c4-*'`).
- **Paced steady-state runs:** Pass `--target_step_time_s=0.4` to simulate model compute time between dataloader steps.

## Appendix: CLI Reference

### `run` — Execute a Single Config or Sweep

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--maxtext_config` | `base.yml` | Path to a MaxText YAML config file (defaults to `<maxtext_src>/maxtext/configs/base.yml`). |
| `--set K=V` | `[]` | Fixed MaxText config override (repeatable). |
| `--sweep K=V1,V2` | `[]` | MaxText config sweep axis, comma- or `\|`-separated values (repeatable). |
| `--env K=V` | `[]` | Fixed environment variable propagated to host and Grain worker processes (repeatable). |
| `--sweep_env K=V1,V2` | `[]` | Environment variable sweep axis, comma- or `\|`-separated values (repeatable). |
| `--sweep_mode` | `single_factor` | Sweep expansion strategy: `single_factor` (vary one axis at a time from the first value of each axis) or `grid` (full Cartesian product). |
| `--hardware` | `cpu` | Accelerator target for `host_worker.py`: `cpu`, `tpu`, `gpu`, or `gpu_multiprocess`. |
| `--devices_per_host` | `1` (CPU) / auto (TPU, GPU) | Devices per host (virtual count via `XLA_FLAGS` on CPU; validated against local devices on TPU/GPU). |
| `--num_hosts` | `1` (CPU) / auto (TPU) | Total hosts in the run. On a single CPU VM without `--coordinator_address`, spawns this many local processes. |
| `--host_id` | auto | This host's rank in `0..num_hosts-1` for multi-VM runs (falls back to `JAX_PROCESS_ID` / `NODE_RANK`). |
| `--coordinator_address` | `""` | `HOST:PORT` of rank 0 for multi-VM runs (falls back to `JAX_COORDINATOR_ADDRESS`). |
| `--maxtext_src` | `""` | Path to another MaxText checkout's `src/` directory to benchmark across commits/worktrees. |
| `--python` | current Python | Python interpreter used to run `host_worker.py` (useful for comparing venvs with different `array-record` / `grain` versions). |
| `--backend` | `emulator` | Storage backend: `emulator` (local fake GCS), `gcs` (live `gs://`), or `posix` (Lustre, GCSFuse, local disk). |
| `--num_shards` | `16` | Number of synthetic ArrayRecord shards generated for `--backend=emulator`. |
| `--records_per_shard` | `256` | Number of records per synthetic shard for `--backend=emulator`. |
| `--warmup_steps` | `2` | Unmeasured warmup steps per host before steady-state timing. |
| `--steps` | `10` | Measured steady-state steps per host. |
| `--target_step_time_s` | `0.0` | Optional target step duration in seconds; sleeps after data load to simulate training compute. |
| `--measure_mode` | `paired` | Passes for `--backend=gcs`: `paired` (untraced timing then traced QPS), `timing` (untraced only), or `trace` (traced only). |
| `--trace_dir` | `""` | Optional directory to keep raw per-process `google-cloud-cpp` C++ GCS request logs (`.clog`) after parsing for debugging. If unset, logs go to a temp dir and are deleted automatically. |
| `--host_timeout_s` | `3600.0` | Per-pass timeout in seconds before killing unresponsive host workers. |
| `--output_json` | `""` | Optional output JSON path, local or `gs://` (supports `{host_id}` in multi-VM mode). |
| `--output_markdown` | `""` | Optional output Markdown summary path, local or `gs://`. |

### `merge` — Combine Multi-Host Per-Host JSON Reports

| Argument | Default | Description |
| :--- | :--- | :--- |
| `inputs` *(positional)* | *(required)* | One or more per-host JSON paths, globs, or directories (local or `gs://`). |
| `--output_json` | *(required)* | Output path for the merged `cluster_report` JSON. |
| `--output_markdown` | `""` | Optional output path for the rendered Markdown tables. |

### `compare` — Diff Baseline vs. Candidate Reports

| Argument | Default | Description |
| :--- | :--- | :--- |
| `baseline` *(positional)* | *(required)* | Baseline cluster report JSON, host report JSON, or host directory. |
| `candidates` *(positional)* | *(required)* | One or more candidate reports or host directories to compare against `baseline`. |
| `--output_markdown` | `""` | Optional output path for the comparison Markdown tables. |
| `--fail_on_parity_mismatch` | `False` | Exit with code `1` if any compatible candidate has a SHA-256 batch-order mismatch vs. `baseline`. |
