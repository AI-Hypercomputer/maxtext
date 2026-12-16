# Copyright 2023–2026 Google LLC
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

"""Input pipeline using Huggingface datasets."""

from typing import Optional

import ml_collections

import jax

import transformers

import grain.python as grain

from maxtext.configs.types import resolve_tokenizer_path
from maxtext.input_pipeline import data_processing_utils
from maxtext.input_pipeline import dpo_utils
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import instruction_data_processing
from maxtext.input_pipeline import multihost_dataloading
from maxtext.multimodal import processor as mm_processor
from maxtext.utils import elastic_utils
from maxtext.utils import max_logging


def _get_pad_id(tokenizer):
  if tokenizer.pad_token_id is not None:
    pad_id = tokenizer.pad_token_id
  elif tokenizer.unk_token_id is not None:
    pad_id = tokenizer.unk_token_id
  else:
    pad_id = -1
  return pad_id


def _get_training_objective_transform(
    config: ml_collections.ConfigDict,
    *,
    shift: bool,
    use_dpo: bool,
    use_sft: bool,
    packing: bool,
    pad_id: int,
    bos_token_id: int | None,
) -> input_pipeline_utils.ShiftData | input_pipeline_utils.BlockDiffusionCorruption | None:
  """Selects target preparation for causal or block-diffusion training.

  Args:
    config: Training configuration containing the objective-specific settings.
    shift: Whether causal language-model targets should be shifted by one token.
    use_dpo: Whether the pipeline is preparing direct-preference data.
    use_sft: Whether the pipeline is preparing supervised fine-tuning data.
    packing: Whether multiple examples are packed into each sequence.
    pad_id: Token ID used to pad causal language-model examples.
    bos_token_id: Beginning-of-sequence token ID, or None when unavailable.

  Returns:
    The objective-specific Grain transform, or None when target shifting is disabled.

  Raises:
    ValueError: If the objective is unsupported or block diffusion is combined with
      DPO or packing.
  """
  objective = getattr(config, "training_objective", "causal_lm")
  if objective == "block_diffusion":
    completion_only = bool(use_sft and getattr(config, "sft_train_on_completion_only", False))
    if use_dpo:
      raise ValueError("Block-diffusion training is not compatible with DPO.")
    if packing:
      raise ValueError("Block-diffusion training requires packing=False.")
    return input_pipeline_utils.BlockDiffusionCorruption(
        block_size=config.causal_block_size,
        mask_id=config.block_diffusion_mask_id,
        min_noise=config.block_diffusion_min_noise,
        logit_alignment=config.block_diffusion_logit_alignment,
        canvas_policy=config.block_diffusion_canvas_policy,
        axis=1,
        completion_only=completion_only,
    )
  if objective != "causal_lm":
    raise ValueError(f"Unsupported training objective: {objective}")
  if shift and not use_dpo:
    # A BOS target only marks the next packed document, so it carries no loss. Pass bos_token_id=None when BOS is
    # also EOS (Olmo, GPT-2 style): ignoring it would also drop every EOS target, and the model never learns to stop.
    ignored = [pad_id] if bos_token_id is None else [pad_id, bos_token_id]
    return input_pipeline_utils.ShiftData(ignored_ids=ignored, axis=1)
  return None


def add_default_prompt_if_missing(dataset, text_columns, config):
  """Inject default prompt if prompt column is missing in dataset (e.g. COCO captioning)."""
  prompt_col = text_columns[0]
  # Check if features is None (e.g. streaming IterableDataset) or prompt column is absent
  features = getattr(dataset, "features", None) or getattr(dataset, "column_names", None)
  # If so, populate each example with default_prompt
  if features is None or prompt_col not in features:
    dataset = dataset.map(lambda ex: {**ex, prompt_col: config.default_prompt})
  return dataset


def format_sharegpt(example):
  """Convert a ShareGPT conversation into query and response fields."""
  query = ""
  response = ""
  conversations = example.get("conversations", [])
  if not isinstance(conversations, list):
    raise TypeError(f"Expected 'conversations' to be a list, got {type(conversations).__name__}.")
  for turn in conversations:
    if not isinstance(turn, dict):
      continue
    if turn.get("from") == "human":
      query = turn.get("value", "")
    elif turn.get("from") == "gpt":
      response = turn.get("value", "")
      break
  example["query"] = query
  example["response"] = [response]
  return example


def vision_sft_preprocessing_pipeline(
    dataset,
    config,
    dataloading_host_index,
    dataloading_host_count,
    global_mesh,
    text_columns,
    image_column,
    global_batch_size,
):
  """pipeline for multimodal SFT with HF dataset"""

  if (
      image_column == "video"
      and "conversations" in dataset.features
      and len(text_columns) == 2
      and text_columns[0] not in dataset.features
  ):
    dataset = dataset.map(format_sharegpt)

  assert len(text_columns) == 2, f"Need two text_columns for query and response, received {text_columns=}"
  # Tunix GA requires per-micro-batch slicing at the data level,
  # whereas Native GA processes the full batch and splits it internally.
  if config.elastic_enabled:
    local_batch_size = elastic_utils.get_local_batch_size(config)
  else:
    local_batch_size = global_batch_size // jax.process_count()
  if config.use_tunix_gradient_accumulation:
    batch_size = local_batch_size // config.gradient_accumulation_steps
  else:
    batch_size = local_batch_size

  # for multi-epoch with shuffle, shuffle each epoch with different seeds then concat
  import datasets  # pylint: disable=import-outside-toplevel

  if config.enable_data_shuffling and config.num_epoch > 1:
    epoch_datasets = [dataset.shuffle(seed=config.data_shuffle_seed + i) for i in range(config.num_epoch)]
    dataset = datasets.concatenate_datasets(epoch_datasets)
  elif config.enable_data_shuffling:
    dataset = dataset.shuffle(seed=config.data_shuffle_seed)
  elif config.num_epoch > 1:
    dataset = dataset.repeat(config.num_epoch)

  # If multiple image columns are provided, merge them into a single 'images' column.
  if isinstance(image_column, list):
    dataset = dataset.map(
        input_pipeline_utils.merge_image_columns,
        fn_kwargs={
            "image_columns": image_column,
            "max_num_images_per_example": config.max_num_images_per_example,
        },
        remove_columns=image_column,  # Drop the original image columns
    )
    image_column = "images"

  dataset = add_default_prompt_if_missing(dataset, text_columns, config)

  dataset = dataset.select_columns(text_columns + [image_column])
  if image_column != "images":
    dataset = dataset.rename_column(image_column, "images")

  dataset = dataset.map(
      input_pipeline_utils.reformat_prompt,
      fn_kwargs={
          "column": text_columns[0],
          "image_placeholder": config.image_placeholder,
          "model_name": config.model_name,
          "video_placeholder": getattr(config, "video_placeholder", "<|video|>"),
      },
  )
  dataset = dataset.map(
      input_pipeline_utils.reformat_response,
      fn_kwargs={"column": text_columns[1], "model_name": config.model_name},
  )

  dataset = dataset.map(
      input_pipeline_utils.pre_process_image_sft,
      fn_kwargs={"image_column": "images", "config": config},
  )

  tokenizer = transformers.AutoTokenizer.from_pretrained(
      resolve_tokenizer_path(config.tokenizer_path),
      add_bos_token=False,
      add_eos_token=False,
      legacy=False,
      token=config.hf_access_token,
      extra_special_tokens={},
      trust_remote_code=getattr(config, "tokenizer_trust_remote_code", False),
  )
  pad_id = _get_pad_id(tokenizer)

  dataset = dataset.map(
      input_pipeline_utils.tokenization,
      batched=True,
      batch_size=global_batch_size,
      fn_kwargs={
          "hf_tokenizer": tokenizer,
          "truncation": False,
          "max_length": config.max_target_length,
          "column_names": text_columns,
      },
  )
  # Formats that leave BOS to the token ids (Gemma 3) need it added back to the prompt.
  if mm_processor.reformatted_prompt_needs_bos(config.model_name):
    dataset = dataset.map(
        input_pipeline_utils.prepend_bos,
        fn_kwargs={"column_name": text_columns[0], "bos_id": tokenizer.bos_token_id},
    )
  dataset = dataset.map(
      input_pipeline_utils.prepare_text_for_image_fusion,
      fn_kwargs={"column_name": text_columns[0], "config": config},
  )

  dataset = input_pipeline_utils.HFDataSource(
      dataset=dataset,
      dataloading_host_index=dataloading_host_index,
      dataloading_host_count=dataloading_host_count,
      num_threads=1,
      max_target_length=config.max_target_length,
      data_column_names=text_columns,
  )
  operations = []
  operations.append(
      input_pipeline_utils.SFTPromptMaskingVision(
          query_column=text_columns[0],
          response_column=text_columns[1],
          max_target_length=config.max_target_length,
          pad_id=pad_id,
      )
  )
  # TODO(aireenmei, hengtaoguo): support packing
  operations.append(
      input_pipeline_utils.PadOrTrimToMaxLength(
          config.max_target_length,
          pad_id,
          config=config,
          max_num_images_per_example=config.max_num_images_per_example,
      )
  )
  operations.append(input_pipeline_utils.ExtractImagesAndMasks())
  operations.append(grain.Batch(batch_size=batch_size, drop_remainder=True))
  operations.append(input_pipeline_utils.FoldImagesIntoBatch(model_name=config.model_name, config=config))
  if config.use_mrope:
    operations.append(
        input_pipeline_utils.ComputeQwen3OmniPositions(
            data_column="inputs",
            spatial_merge_size=config.spatial_merge_size_for_vit,
            position_id_per_seconds=config.position_id_per_seconds,
            use_audio_in_video=getattr(config, "use_audio_in_video", False),
            config=config,
            keep_aux_fields=False,  # drop aux to match train shape
        )
    )
  operations.append(input_pipeline_utils.ShiftData(ignored_ids=[pad_id], axis=1))
  dummy_index_sampler = grain.IndexSampler(
      num_records=len(dataset),
      num_epochs=1,
      shard_options=grain.ShardOptions(
          shard_index=dataloading_host_index, shard_count=dataloading_host_count, drop_remainder=False
      ),
      shuffle=False,
      seed=0,
  )

  dataloader = grain.DataLoader(
      data_source=dataset,
      operations=operations,
      sampler=dummy_index_sampler,
      worker_count=config.grain_worker_count,
      worker_buffer_size=1,
      read_options=grain.ReadOptions(num_threads=1, prefetch_buffer_size=batch_size * 4),
  )

  multihost_gen = multihost_dataloading.MultiHostDataLoadIterator(dataloader, global_mesh)

  # Return multi-host jax.Array prep iterator
  return multihost_gen


def local_rows_trained(config, global_mesh, rows_per_batch, cutoff, max_target_length):
  """Which of this host's loaded rows the loss trains on, in local batch order; None if it trains on all of them.

  With per_device_batch_size < 1 every device still loads a row, but the loss keeps only the first `cutoff` rows of
  each global batch of `rows_per_batch` (pre_train/train.py loss_fn: micro_batch_size_to_train_on). A host that loads
  real data can own rows on both sides of that cutoff; the rows past it would be packed from the stream and then
  dropped, so the stream would be consumed faster than it is trained on. Local row i goes to
  global_mesh.local_devices[i // rows_per_device] (multihost_dataloading._form_global_array).
  """
  del config
  global_batch_size_to_load = rows_per_batch
  if cutoff >= global_batch_size_to_load:
    return None
  # The loaded global array is laid out on P(mesh.axis_names) (multihost_dataloading._build_global_shape_and_sharding),
  # whatever data_sharding is; DataLoader reshards to data_sharding afterwards, and the loss slices [:cutoff] of
  # this layout. Same rows as data_sharding when it lists the mesh axes in order (ep-as-cp, cp-as-ep).
  sharding = jax.sharding.NamedSharding(global_mesh, jax.sharding.PartitionSpec(global_mesh.axis_names))
  indices = sharding.devices_indices_map((global_batch_size_to_load, max_target_length))
  keep = []
  for d in global_mesh.local_devices:
    keep += [r < cutoff for r in range(*indices[d][0].indices(global_batch_size_to_load))]
  return None if all(keep) else keep


def preprocessing_pipeline(
    dataloading_host_index,
    dataloading_host_count,
    global_mesh,
    dataset,
    config,
    data_column_names,
    tokenize,
    tokenizer_path,
    hf_access_token,
    global_batch_size,
    max_target_length,
    shuffle,
    data_shuffle_seed,
    chat_template_path="",
    add_bos=True,
    add_eos=True,
    packing=True,
    shift=True,
    num_threads=1,
    drop_remainder=True,
    generate_padding_batch=False,
    use_dpo=False,
    use_sft=None,
    use_tunix_gradient_accumulation=False,
    num_microbatches=1,
    sft_train_on_completion_only=True,
    grain_worker_count=1,  # only support 0 or 1
    max_segments_per_seq=None,
    num_epoch=1,
    chat_template: Optional[str] = None,
    formatting_func_path: Optional[str] = None,
    formatting_func_kwargs: Optional[dict] = None,
):
  """pipeline for preprocessing HF dataset"""
  import datasets  # pylint: disable=import-outside-toplevel

  assert global_batch_size % global_mesh.size == 0, "Batch size should be divisible by number of global devices."
  # Tunix GA requires per-micro-batch slicing at the data level,
  # whereas Native GA processes the full batch and splits it internally.
  if config.elastic_enabled:
    local_batch_size = elastic_utils.get_local_batch_size(config)
  else:
    local_batch_size = global_batch_size // jax.process_count()
  if use_tunix_gradient_accumulation:
    batch_size = local_batch_size // num_microbatches
  else:
    batch_size = local_batch_size
  keep_rows = None
  # Each loaded batch is one microbatch under Tunix gradient accumulation, a full step otherwise; native accumulation
  # splits a loaded batch inside the step and is left alone.
  # Configs without micro_batch_size_to_train_on (e.g. test stubs) train on every loaded row.
  cutoff = getattr(config, "micro_batch_size_to_train_on", None)
  if cutoff is not None and not config.elastic_enabled and (use_tunix_gradient_accumulation or num_microbatches == 1):
    micro = num_microbatches if use_tunix_gradient_accumulation else 1
    keep_rows = local_rows_trained(config, global_mesh, global_batch_size // micro, cutoff, max_target_length)
    if keep_rows is not None:
      assert len(keep_rows) == batch_size, (len(keep_rows), batch_size)
      max_logging.log(f"Host loads {sum(keep_rows)} of its {batch_size} rows; the loss drops the others.")
      batch_size = sum(keep_rows)

  # for multi-epoch with shuffle, shuffle each epoch with different seeds then concat
  if shuffle and num_epoch > 1:
    epoch_datasets = [dataset.shuffle(seed=data_shuffle_seed + i) for i in range(num_epoch)]
    dataset = datasets.concatenate_datasets(epoch_datasets)
  elif shuffle:
    dataset = dataset.shuffle(seed=data_shuffle_seed)
  elif num_epoch > 1:
    dataset = dataset.repeat(num_epoch)

  tokenizer = transformers.AutoTokenizer.from_pretrained(
      resolve_tokenizer_path(tokenizer_path),
      add_bos_token=add_bos if not use_sft else False,
      add_eos_token=add_eos if not use_sft else False,
      legacy=False,
      token=hf_access_token,
      extra_special_tokens={},
      trust_remote_code=getattr(config, "tokenizer_trust_remote_code", False),
  )

  dataset = dataset.select_columns(data_column_names)

  if use_sft:
    input_pipeline_utils.fix_pad_token_if_needed(tokenizer)
    if not chat_template:
      chat_template = instruction_data_processing.load_chat_template_from_file(chat_template_path)

    data_processing_utils.validate_and_configure_sft_columns(data_column_names, tokenizer, chat_template)

    # convert instruction dataset to conversational format
    dataset, data_column_names = instruction_data_processing.convert_to_conversational_format(
        dataset=dataset,
        data_columns=data_column_names,
        formatting_func_path=formatting_func_path,
        formatting_func_kwargs=formatting_func_kwargs,
    )

    assert input_pipeline_utils.is_conversational(
        dataset.features, data_column_names
    ), "Dataset is not in conversational format."

    if len(data_column_names) > 1:
      combined_column_name = "messages"
      dataset_features = datasets.Features(
          {combined_column_name: [{"content": datasets.Value(dtype="string"), "role": datasets.Value(dtype="string")}]}
      )
      dataset = dataset.map(
          input_pipeline_utils.combine_columns,
          fn_kwargs={"columns": data_column_names, "data_column": combined_column_name},
          remove_columns=data_column_names,
          features=dataset_features,
      )

    data_column_names = list(dataset.features.keys())
    dataset = dataset.map(
        input_pipeline_utils.apply_chat_template,
        fn_kwargs={
            "tokenizer_model": tokenizer,
            "data_column_name": data_column_names[0],
            "model_name": getattr(config, "model_name", None),
        },
    )

  pad_id = _get_pad_id(tokenizer)

  if tokenize:
    dataset = dataset.map(
        input_pipeline_utils.tokenization,
        batched=True,
        fn_kwargs={
            "hf_tokenizer": tokenizer,
            "truncation": not use_sft,
            "max_length": max_target_length,
            "column_names": data_column_names,
        },
    )

  dataset = input_pipeline_utils.HFDataSource(
      dataset,
      dataloading_host_index,
      dataloading_host_count,
      num_threads,
      max_target_length,
      data_column_names,
  )
  operations = []
  if use_sft:
    operations.append(
        input_pipeline_utils.SFTPromptMasking(
            text_column_name=data_column_names[0],
            completion_only=sft_train_on_completion_only,
            max_target_length=max_target_length,
            unk_id=pad_id,
            training_objective=getattr(config, "training_objective", "causal_lm"),
        )
    )
    data_column_names = ("inputs", "targets")
  elif not use_dpo:
    assert len(data_column_names) == 1
    operations.append(input_pipeline_utils.HFNormalizeFeatures(data_column_names[0]))
    data_column_names = ("inputs", "targets")

  if packing:
    length_struct = {col: max_target_length for col in data_column_names}
    max_segments = max_segments_per_seq
    if max_segments is not None and max_segments <= 0:
      max_segments = None
    operations.append(
        grain.experimental.PackAndBatchOperation(
            batch_size=batch_size,
            length_struct=length_struct,
            max_sequences_per_bin=max_segments,
        )
    )
    operations.append(input_pipeline_utils.ReformatPacking(data_column_names))
  else:
    if use_dpo:
      # Renames arbitrary DPO columns and performs DPO-aware padding.
      max_prompt_length = config.dpo.max_prompt_length
      operations.append(dpo_utils.DPODataFormatting(pad_id, max_target_length, data_column_names, max_prompt_length))
    else:
      operations.append(input_pipeline_utils.PadOrTrimToMaxLength(max_target_length, pad_id, config=config))
    operations.append(grain.Batch(batch_size=batch_size, drop_remainder=drop_remainder))

  target_transform = _get_training_objective_transform(
      config,
      shift=shift,
      use_dpo=use_dpo,
      use_sft=use_sft,
      packing=packing,
      pad_id=pad_id,
      bos_token_id=(
          None if tokenizer.bos_token_id == getattr(tokenizer, "eos_token_id", None) else tokenizer.bos_token_id
      ),
  )
  if target_transform is not None:
    operations.append(target_transform)
  if keep_rows is not None:
    operations.append(input_pipeline_utils.ExpandToLoadedRows(keep_rows))

  # Since HuggingFace IterableDataset does not support access through index
  # Indexes generated by dummy_index_sampler is not used.
  # dummy_index_sampler is used as an input place holder for grain.Dataloader
  dummy_index_sampler = grain.IndexSampler(
      num_records=len(dataset),
      num_epochs=1,
      shard_options=grain.ShardOptions(
          shard_index=dataloading_host_index, shard_count=dataloading_host_count, drop_remainder=False
      ),
      shuffle=False,
      seed=0,
  )

  dataloader = grain.DataLoader(
      data_source=dataset,
      operations=operations,
      sampler=dummy_index_sampler,
      worker_count=grain_worker_count,  # only supports <=1 for now, more workers results in duplicated data
      worker_buffer_size=1,
      read_options=grain.ReadOptions(num_threads=num_threads, prefetch_buffer_size=128),
  )

  multihost_gen = multihost_dataloading.MultiHostDataLoadIterator(dataloader, global_mesh, generate_padding_batch)

  # Return multi-host jax.Array prep iterator
  return multihost_gen


def make_hf_train_iterator(
    config: ml_collections.ConfigDict,
    global_mesh,
    process_indices_train,
):
  """Load, preprocess dataset and return iterators"""
  import datasets  # pylint: disable=import-outside-toplevel

  train_ds = datasets.load_dataset(
      config.hf_path,
      name=config.hf_name,
      data_dir=config.hf_data_dir,
      data_files=config.hf_train_files,
      split=config.train_split,
      streaming=True,
      token=config.hf_access_token,
  )
  dataloading_host_index, dataloading_host_count = input_pipeline_utils.get_dataloading_shard(
      config, process_indices_train
  )
  if config.use_sft and config.use_multimodal:
    train_iter = vision_sft_preprocessing_pipeline(
        dataset=train_ds,
        config=config,
        dataloading_host_index=dataloading_host_index,
        dataloading_host_count=dataloading_host_count,
        global_mesh=global_mesh,
        text_columns=config.train_data_columns,
        image_column=config.train_image_column,
        global_batch_size=config.global_batch_size_to_load,
    )
  else:
    train_iter = preprocessing_pipeline(
        dataloading_host_index=dataloading_host_index,
        dataloading_host_count=dataloading_host_count,
        global_mesh=global_mesh,
        dataset=train_ds,
        config=config,
        data_column_names=config.train_data_columns,
        tokenize=config.tokenize_train_data,
        tokenizer_path=config.tokenizer_path,
        hf_access_token=config.hf_access_token,
        global_batch_size=config.global_batch_size_to_load,
        max_target_length=config.max_target_length,
        shuffle=config.enable_data_shuffling,
        data_shuffle_seed=config.data_shuffle_seed,
        add_bos=config.add_bos,
        add_eos=config.add_eos,
        packing=config.packing,
        generate_padding_batch=config.generate_padding_batch_train,
        use_dpo=config.use_dpo,
        use_sft=config.use_sft,
        use_tunix_gradient_accumulation=config.use_tunix_gradient_accumulation,
        num_microbatches=config.gradient_accumulation_steps,
        sft_train_on_completion_only=config.sft_train_on_completion_only,
        chat_template_path=config.chat_template_path,
        max_segments_per_seq=config.max_segments_per_seq,
        num_epoch=config.num_epoch,
        chat_template=config.chat_template,
        formatting_func_path=config.formatting_func_path,
        formatting_func_kwargs=config.formatting_func_kwargs,
        grain_worker_count=config.grain_worker_count,
    )
  return train_iter


def make_hf_eval_iterator(
    config: ml_collections.ConfigDict,
    global_mesh,
    process_indices_eval,
):
  """Make Hugging Face evaluation iterator. Load and preprocess eval dataset: and return iterator."""
  import datasets  # pylint: disable=import-outside-toplevel

  eval_ds = datasets.load_dataset(
      config.hf_path,
      name=config.hf_name,
      data_dir=config.hf_data_dir,
      data_files=config.hf_eval_files,
      split=config.hf_eval_split,
      streaming=True,
      token=config.hf_access_token,
  )
  dataloading_host_index, dataloading_host_count = input_pipeline_utils.get_dataloading_shard(
      config, process_indices_eval
  )
  if config.use_sft and config.use_multimodal:
    eval_iter = vision_sft_preprocessing_pipeline(
        dataset=eval_ds,
        config=config,
        dataloading_host_index=dataloading_host_index,
        dataloading_host_count=dataloading_host_count,
        global_mesh=global_mesh,
        text_columns=config.eval_data_columns,
        image_column=config.eval_image_column,
        global_batch_size=config.global_batch_size_to_load_eval,
    )
  else:
    eval_iter = preprocessing_pipeline(
        dataloading_host_index=dataloading_host_index,
        dataloading_host_count=dataloading_host_count,
        global_mesh=global_mesh,
        dataset=eval_ds,
        config=config,
        data_column_names=config.eval_data_columns,
        tokenize=config.tokenize_eval_data,
        tokenizer_path=config.tokenizer_path,
        hf_access_token=config.hf_access_token,
        global_batch_size=config.global_batch_size_to_load_eval,
        max_target_length=config.max_target_length,
        shuffle=False,
        data_shuffle_seed=config.data_shuffle_seed,
        add_bos=config.add_bos,
        add_eos=config.add_eos,
        packing=config.packing,
        generate_padding_batch=config.generate_padding_batch_eval,
        use_dpo=config.use_dpo,
        use_sft=config.use_sft,
        num_microbatches=config.gradient_accumulation_steps,
        sft_train_on_completion_only=config.sft_train_on_completion_only,
        chat_template_path=config.chat_template_path,
        max_segments_per_seq=config.max_segments_per_seq,
        chat_template=config.chat_template,
        formatting_func_path=config.formatting_func_path,
        formatting_func_kwargs=config.formatting_func_kwargs,
        grain_worker_count=config.grain_worker_count,
    )
  return eval_iter
