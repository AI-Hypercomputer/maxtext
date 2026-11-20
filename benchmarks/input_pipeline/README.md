# MaxText Input Pipeline GCS QPS Benchmark

Measures real end-to-end GCS request volume, peak 1-second QPS, bytes received,
and step latency for MaxText's input pipeline (starting with PyGrain +
ArrayRecord) using `pyconfig.initialize` -> `create_device_mesh` ->
`create_data_iterator`.

Every metric is measured from observed events—`google-cloud-cpp` C++ client
logs, `/proc` counters, and wall-clock step timings—never from hardcoded
estimates. You can compare new MaxText flags, environment variables, `absl`
flags, `array-record` / `grain` releases, and MaxText commits without editing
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
- **Automatic worker log & flag capture:** When tracing or extra `absl` flags
  are enabled, `run` places a tiny temporary `sitecustomize.py` first on
  `PYTHONPATH` so both the host process and every spawned Grain background
  worker redirect C++ GCS logs and parse `--absl_flag` values before opening any
  GCS files.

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
  --output_dir=/tmp/synth_ar --modality=text --num_shards=16 --text_records_per_shard=256
```

## 2. Generic Sweeps

Any MaxText YAML flag, environment variable, or `absl` flag can be fixed or
swept:

- `--set K=V`, `--sweep K=V1,V2,...` — MaxText config overrides.
- `--env K=V`, `--sweep_env K=V1,V2,...` — environment variables (e.g.,
  `ARRAY_RECORD_GCS_TRANSPORT`).
- `--absl_flag F=V`, `--sweep_absl F=V1,V2,...` — `absl` flags propagated to
  host and spawned Grain workers (e.g., `grain_reuse_gcs_readers`).
- `--sweep_mode=ofat` *(default)* keeps the first value of every axis as the
  baseline and varies one axis at a time. `--sweep_mode=grid` runs the full
  Cartesian product.
- If a sweep value contains `,` or `:`, separate values with `|` instead of `,`
  (e.g., `--sweep grain_reader_options='footer_prefetch_bytes:1M|footer_prefetch_bytes:8M'`).

```bash
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --backend=gcs --hardware=cpu --num_hosts=1 --devices_per_host=4 \
  --steps=20 --warmup_steps=3 \
  --set grain_train_files='gs://BUCKET/c4-train.array_record-*' \
  --sweep grain_worker_count=0,2,4,8,16 \
  --sweep grain_prefetch_buffer_size=500,128,32,16 \
  --sweep_mode=ofat --output_json=sweep.json
```

## 3. Comparing Package Releases and MaxText Commits

### Different `array-record` or `grain` venvs (`--python`)

```bash
python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --python=~/venvs/ar086/bin/python --backend=gcs --num_hosts=4 \
  --set grain_worker_count=4 --set grain_train_files='gs://BUCKET/c4-*' \
  --output_json=ar086.json

python3 -m benchmarks.input_pipeline.benchmark_qps run \
  --python=~/venvs/ar0100/bin/python --backend=gcs --num_hosts=4 \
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

## 5. Common Recipes

- **Storage tier comparison:** Sweep bucket paths with `|` (`--sweep grain_train_files='gs://std/c4-*|gs://hns/c4-*|gs://zonal/c4-*'`). For GCSFuse mounts, pass `--backend=posix --set grain_train_files='/mnt/gcs/c4-*'` and optionally `--gcsfuse_metrics_url=http://127.0.0.1:2112/metrics`.
- **Reader reuse toggle (`array-record`):** Pass `--sweep_absl grain_reuse_gcs_readers=false,true`.
- **Paced steady-state runs:** Pass `--target_step_time_s=0.4` to simulate model compute time between dataloader steps.
- **Simulated `429` / `503` retries (offline):** Pass `--backend=emulator --emulator_fail_every_n=10 --emulator_fail_status=429`.
- **Cloud Monitoring cross-check:** Pass `--cloud_monitoring_project=MY_PROJECT` to query `storage.googleapis.com/api/request_count` after the run (note Cloud Monitoring lags by a few minutes; `--cloud_monitoring_delay_s` defaults to `240`).
