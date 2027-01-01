(grain-pipeline)=

# Grain pipeline

## The recommended input pipeline for determinism and resilience!

[Grain](https://google-grain.readthedocs.io/en/latest/) is a library for reading data for training and evaluating JAX models. It’s designed to be:

- **Powerful**: Users can bring arbitrary Python transformations.
- **Flexible**: Users can readily override Grain components for their needs.
- **Deterministic**: Multiple runs of the same pipeline will produce the same outputs.
- **Resilient to preemptions**: With minimal-sized checkpoints, users can resume the dataloader from the point at which it was preempted and produce the same output as if it was never preempted.
- **Performant**: Achieved with multiprocessing with shared memory. Tested on multiple data modalities.
- **With minimal dependencies**: Does not depend on ML frameworks (Tensorflow).

## Why is determinism important for a data input pipeline?

Determinism in a data input pipeline means that the same input data always results in the same sequence of batches at each step. This is typically achieved by setting a fixed [shuffle seed](https://google-grain.readthedocs.io/en/stable/tutorials/dataset_basic_tutorial.html#mapdataset) during pipeline initialization. In an ideal scenario, where training runs uninterrupted, this determinism is straightforward (deterministic without preemption). However, real-world distributed training environments often face preemptions due to maintenance, hardware failures, or resource constraints. When a preempted training run resumes, the data input pipeline is re-initialized. If the same shuffle seed is used, the pipeline restarts from the beginning, potentially re-training the model on initial data. Conversely, a new seed produces a different batch sequence, making it difficult to track which data has been seen and how often each example is used for training. This lack of control can impact model performance and reproducibility.

## How Grain achieves determinism

Grain ensures determinism in data input pipelines by saving the pipeline's state, including dataset metadata and processed data indices, within a small JSON file in checkpoints (see [the checkpointing section in Grain DataLoader tutorial](https://google-grain.readthedocs.io/en/stable/tutorials/data_loader_tutorial.html#checkpointing) or [`grain.checkpoint` module](https://google-grain.readthedocs.io/en/stable/grain.checkpoint.html)). When a training run is resumed with the same dataset and shuffle seed, Grain restores the pipeline's exact state from the checkpoint. This enables fully deterministic, reproducible training that is resilient to disruptions.

## Cases where determinism is crucial

- **Model sensitive to repetition**: When models are sensitive to the frequency with which they encounter specific examples, precise control over the order and repetition of data during training is essential. All LLMs belong to this category.
- **Convergence comparison**: In sensitive convergence experiments like testing quantization techniques, maintaining identical data batches between runs (e.g., quantized vs. unquantized) is essential for comparison. Determinism ensures consistency even when the runs are long and undergo saving/resuming at different steps.
- **Debug training anomalies**: When troubleshooting training spikes or anomalies, the ability to replay the exact data sequence helps distinguish between bad data batches and underlying hardware or software issues.

## Data shuffling

- **Global shuffle**: [ArrayRecord](https://github.com/google/array_record) and direct Megatron `mmap` are random-access sources that can shuffle indices globally before reading elements. The `mmap_npy` mode instead consumes its precomputed Megatron-compatible document and sample shuffle indices.
- **Hierarchical shuffle**: For sequential access format [Parquet](https://arrow.apache.org/docs/python/parquet/index.html), shuffle is performed by these steps: file shuffling, interleave from files, and window shuffle using a fixed size buffer.
- **File and window shuffle**: For `grain_file_type=hf` (Hugging Face streaming), file order is shuffled once per run with `data_shuffle_seed`, and examples are then shuffled within a window of `grain_shuffle_buffer_size`, differently each epoch.

(using-grain)=

## Using Grain

1. MaxText's Grain pipeline supports [ArrayRecord](https://github.com/google/array_record) (random access), [Parquet](https://arrow.apache.org/docs/python/parquet/index.html) (partial random access through row groups), [TFRecord](https://www.tensorflow.org/tutorials/load_data/tfrecord) (sequential access), and [Megatron indexed datasets](data_input_megatron_mmap.md) (`.bin` / `.idx`). Megatron datasets use the `mmap` or `mmap_npy` file type; see their guide for the different ordering guarantees and configuration. ArrayRecord and direct `mmap` can use Grain's global MapDataset shuffle, while `mmap_npy` encodes Megatron-compatible document and sample shuffle in its indices. For converting a dataset into ArrayRecord, see [Apache Beam Integration for ArrayRecord](https://github.com/google/array_record/tree/main/beam). Additionally, other random access data sources can be supported via a custom [data source](https://google-grain.readthedocs.io/en/latest/data_sources/protocol.html) class.
   - **Community Resource**: The MaxText community has created a [ArrayRecord Documentation](https://array-record.readthedocs.io/). Note: we appreciate the contribution from the community, but as of now it has not been verified by the MaxText or ArrayRecord developers yet.
2. If the dataset is hosted on a Cloud Storage bucket, the path `gs://` can be provided directly. However, for the best performance, it's recommended to read the bucket through [Cloud Storage FUSE](https://cloud.google.com/storage/docs/gcs-fuse). This will significantly improve the perf for the ArrayRecord format as it allows meta data caching to speeds up random access. The installation of Cloud Storage FUSE is included in [setup.sh](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/dependencies/scripts/setup.sh). The user then needs to mount the Cloud Storage bucket to a local path for each worker, using the script [setup_gcsfuse.sh](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/dependencies/scripts/setup_gcsfuse.sh). The script configures some parameters for the mount.

```sh
bash src/dependencies/scripts/setup_gcsfuse.sh \
DATASET_GCS_BUCKET=${BUCKET_NAME?} \
MOUNT_PATH=${MOUNT_PATH?} \
[FILE_PATH=${MOUNT_PATH?}/my_dataset]
```

Note that `FILE_PATH` is optional; when provided, the script runs `ls -R` for pre-filling the metadata cache (see ["Performance tuning best practices" on the Google Cloud documentation](https://docs.cloud.google.com/storage/docs/cloud-storage-fuse/performance)).

ArrayRecord needs the record count of every file before the data is split between hosts. On multi-host jobs with `grain_file_type=arrayrecord`, the data-loading hosts each list the files, split the record counting among themselves and share the counts, so each file is opened once at startup to count its records however many hosts load data (for `grain_train_files`, and for `grain_eval_files` when `eval_interval > 0`; with `colocated_python_data_input=True`, the colocated hosts do the same). The loading hosts must list the same files, or startup fails with a `ValueError`. Hosts that do not load data take part in the exchange but do not read the dataset.

1. Set `dataset_type=grain`, `grain_file_type={arrayrecord|parquet|tfrecord|hf|mmap|mmap_npy}`, and `grain_train_files` in `src/maxtext/configs/base.yml` or through command line arguments. You can also stream datasets directly from Hugging Face by providing `hf://` prefix patterns in `grain_train_files` (e.g., `hf://datasets/dvruette/lm1b/**/*.parquet`), or simply specifying `hf_path` with `grain_file_type=parquet` to automatically construct the `hf://` pattern. To stream any other Hugging Face dataset (JSON/JSONL, `.gz`, CSV, text, Arrow, or a Hub repo in any format), use `grain_file_type=hf` (see below). For gated datasets, make sure to set the `hf_access_token` config. Megatron `mmap` modes require a local or mounted filesystem path; they do not accept a `gs://` or `hf://` URI directly.

2. **Hugging Face streaming (`grain_file_type=hf`)**: streams anything `datasets.load_dataset(hf_path, name=hf_name, data_dir=hf_data_dir, data_files=hf_train_files, split=train_split, streaming=True)` can read, i.e. the same sources as `dataset_type=hf`, using the same `hf_*` config fields. This includes Hub repos and the `json` (JSON lines or JSON arrays, optionally `.gz`), `csv`, `text`, `parquet` and `arrow` builders over local, `gs://` or `hf://` files. To migrate from `dataset_type=hf`, change only `dataset_type=grain grain_file_type=hf`. Pretraining, SFT, DPO, multimodal SFT and `training_objective=block_diffusion` are supported; SFT options such as `chat_template_path` and `formatting_func_path` work across all Grain formats with text columns (including `parquet`, `arrayrecord`, `tfrecord` and `hf`), not only `grain_file_type=hf`. Data is split across hosts by file when the number of files is divisible by the number of data-loading hosts (by example otherwise, which is slower), and further across Grain workers by file, so keep `grain_worker_count` at most the number of files per host. File order is shuffled once per run with `data_shuffle_seed`, and examples are then shuffled within a window of `grain_shuffle_buffer_size`, differently each epoch. Resume is exact with shuffling on. Requires `grain>=0.2.19`.

   ```sh
   python3 -m maxtext.trainers.pre_train.train ... dataset_type=grain grain_file_type=hf \
     hf_path=allenai/c4 hf_data_dir=en grain_worker_count=4
   python3 -m maxtext.trainers.pre_train.train ... dataset_type=grain grain_file_type=hf \
     hf_path=json hf_train_files='gs://my-bucket/data/*.jsonl.gz'
   ```

3. Tune `grain_worker_count` for performance. This parameter controls the number of child processes used by Grain (more details in [behind_the_scenes](https://google-grain.readthedocs.io/en/latest/behind_the_scenes.html)). If you use a large number of workers, check your config for gcsfuse in [setup_gcsfuse.sh](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/dependencies/scripts/setup_gcsfuse.sh) to avoid gcsfuse throttling.

4. ArrayRecord Only: For multi-source blending, you can specify multiple data sources with their respective weights using semicolon (;) as a separator and a comma (,) for weights. The weights will be automatically normalized to sum to 1.0. For example:

   ```
   # Blend two data sources with 30% from first source and 70% from second source
   grain_train_files=/tmp/gcsfuse/dataset1.array_record*,0.3;/tmp/gcsfuse/dataset2.array_record*,0.7

   # Blend three data sources with equal weights (will be normalized to 0.33 each)
   grain_train_files=/tmp/gcsfuse/dataset1.array_record*,1;/tmp/gcsfuse/dataset2.array_record*,1;/tmp/gcsfuse/dataset3.array_record*,1
   ```

   **Advanced usage**: updating the data mixture when resuming training from a checkpoint. To use this feature, define the data mixture and name the datasets in a JSON file, and set the `grain_train_mixture_config_path` flag to point to this file (a local, mounted, or `gs://` path). When resuming from a checkpoint, you can provide a new JSON file with an updated mixture. This allows for dynamic adjustment of data sources and their weights.

   For example, you can start a training run with a `grain_mixture.json` file:

   ```json
   {
     "ds1":
       {
         "path": "gs://path/to/dataset1.array_record*",
         "weight": 0.4
       },
     "ds2":
       {
         "path": "gs://path/to/dataset2.array_record*",
         "weight": 0.6
       }
   }
   ```

   Then, you can resume the training run with a different mixture in `grain_mixture2.json`, which adds a new dataset:

   ```json
   {
     "ds1":
       {
         "path": "gs://path/to/dataset1.array_record*",
         "weight": 0.5
       },
     "ds2":
       {
         "path": "gs://path/to/dataset2.array_record*",
         "weight": 0.3
       },
     "ds3":
       {
         "path": "gs://path/to/dataset3.array_record*",
         "weight": 0.2
       }
   }
   ```

   Similarly, you can remove datasets or change weights in the mixture. Grain will correctly handle the state of the data iterators.

   ```{note}
   Packing and multi-process prefetching (mp_prefetch) operations rely on buffers. When a data mixture is updated, these buffers cannot be recovered, leading to discarded unused elements and thus minor skipping in the training data.
   ```

5. Example command:

```sh
bash src/dependencies/scripts/setup_gcsfuse.sh \
DATASET_GCS_BUCKET=gs://<DATASET_PATH> \
MOUNT_PATH=/tmp/gcsfuse && \
python3 -m maxtext.trainers.pre_train.train \
run_name=<RUN_NAME> base_output_directory=gs://<GCS_BUCKET> \
dataset_type=grain \
grain_file_type=arrayrecord # or parquet \ 
grain_train_files=/tmp/gcsfuse/array-record/c4/en/3.0.1/c4-train.array_record* \
grain_worker_count=2
```

1. Using validation set for evaluation

When setting eval_interval > 0, evaluation will be run with a specified eval dataset. Example config (set in [`src/maxtext/configs/base.yml`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/base.yml) or through command line):

```yaml
eval_interval: 10000
eval_steps: 50
grain_eval_files: '/tmp/gcsfuse/array-record/c4/en/3.0.1/c4-validation.array_record*'
```

1. Experimental: resuming training with a different chip count

In Grain checkpoints, each data-loading host has a corresponding JSON file. For cases where a user wants to resume training with a different number of data-loading hosts, MaxText provides an experimental feature:

- **Scaling up**: For example, if you have a checkpoint from 64 data-loading hosts and want to resume training with 128. This is achieved by having a subset of the hosts load the real data, which is then sent to the other hosts. The flag `expansion_factor_real_data` (default is -1) controls this behavior. When set to a value greater than 1, the number of hosts loading real data is `total number of hosts // expansion_factor_real_data`. Each of these data-loading hosts will load `expansion_factor_real_data * per_host_batch_size_to_train`. For code integrity, the non-loading hosts use a `PlaceHolderDataIterator` to generate dummy data, which is later discarded. A user can optionally set `max_checkify=true` to enable additional checks that ensure dummy data is not used for training. In this example, you would set `expansion_factor_real_data=2` to scale from 64 to 128 hosts.
- **Scaling down**: For example, if you have a checkpoint from 128 data-loading hosts and want to resume with 64. This is achieved by restoring multiple data iterators on each host. Set flag `expansion_factor_real_data` to have each host restore `1 / expansion_factor_real_data` data iterators. We then alternate between these iterators to produce batches. In this example, you would set `expansion_factor_real_data=0.5` to scale from 128 down to 64 hosts.
- **Note**: In both scaling up and scaling down scenarios, the `per_device_batch_size` must remain consistent. This is because Grain records the number of iterations (batches) in the iterator's state, and changing the batch size will result in either skipping or duplicating data.

1. Resuming with a different number of data-loading hosts: Grain's `ElasticIterator`

Set `grain_use_elastic_iterator=true` (ArrayRecord only, with `use_truncation=true`) to read training data through Grain's `ElasticIterator` (see [`grain.experimental`](https://google-grain.readthedocs.io/en/latest/grain.experimental.html)). Its checkpoint restores with a different number of data-loading hosts, without `expansion_factor_real_data`. The eval iterator is not elastic.

- **Single source without packing**: the iterator reads the dataset by index and checkpoints one global example position.
- **Packing or a dataset mixture** (several `;`-separated `grain_train_files`, or `grain_train_mixture_config_path`): each data source is split into `grain_elastic_num_shards` (K) virtual shards, and each data-loading host checkpoints the virtual shards it holds, one `shard_state_<k>.json` file each. The checkpoint restores with any number of data-loading hosts up to K, and the mixture weights can be changed when resuming. Elements held in the packer when the checkpoint is saved are skipped on restore. This mode needs:
  - The same K across restarts: a restore with a different K raises an error. With `grain_elastic_num_shards=0` (the default), K is computed when the run starts: for Pathways elastic training with colocated Python data input, it is the number of data-loading hosts of the full JobSet, so it does not change when slices leave or come back. Otherwise it is the current number of data-loading hosts, which changes with the host count, so set K explicitly to at least the largest number of data-loading hosts of the run. Keep K close to that number, preferably a multiple of every host count you use so that finite epochs end evenly: each data-loading host runs one thread per virtual shard it holds, for every mixture component, and MaxText logs a warning above 256 such threads.
  - `grain_worker_count=0`. Grain does not run worker processes for this iterator yet, so parsing, tokenization and packing run in the training process.
  - With elastic training, `elastic_backup_kind=checkpoint`: snapshots need one global data position. Every `elastic_global_batch_size_mode` works. With a constant global batch mode, each data-loading host reads its share of the logical batch, rotating so that all hosts read the same number of rows over as many steps as there are data-loading hosts, and pads its batch with zero rows; the logical global batch must be at least the number of data-loading hosts.
  - `expansion_factor_real_data` of -1 or 1, and `num_data_replicas_per_process=1`.

Example config for a packed mixture that can resume on up to 32 data-loading hosts:

```yaml
grain_file_type: 'arrayrecord'
grain_train_mixture_config_path: '/tmp/gcsfuse/grain_mixture.json'
grain_use_elastic_iterator: true
grain_elastic_num_shards: 32
grain_worker_count: 0
packing: true
```
