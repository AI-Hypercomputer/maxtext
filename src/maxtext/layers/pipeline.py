# Copyright 2023-2026 Google LLC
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

"""Pipeline layer wrapping a decoder layer(s). Supports circular pipelining."""

import functools
from typing import Any

import numpy as np

from jax import numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax
import jax.ad_checkpoint

from aqt.jax.v2 import aqt_tensor
from flax import linen as nn
from flax.core import lift as flax_lift
from flax.core import scope as flax_scope
from flax import nnx
from maxtext.layers.nnx_wrappers import is_linen_initializing

from maxtext.common.common_types import Config, MODEL_MODE_TRAIN, ShardMode
from maxtext.utils.sharding import (
    maybe_shard_with_logical,
    maybe_shard_with_name,
    create_sharding,
    logical_to_mesh_axes,
    logical_to_mesh,
    get_logical_axis_rules,
)
from maxtext.utils import jax_reduced_compat
from maxtext.utils import pipeline_utils


class PipelineBase(nnx.Module):
  """
  Base module that implements shared pipelining logic across stages.
  Contains pure JAX and mathematical utilities.
  """

  def _setup_pipeline_attributes(self):
    """Initializes the configuration, calculating num_stages, delay, axes, and partition specs."""
    self.num_stages = self.config.ici_pipeline_parallelism * self.config.dcn_pipeline_parallelism
    self.forwarding_delay = 2 if self.config.pipeline_delay_activation_forwarding else 1
    self.pipeline_microbatch_size = self.config.micro_batch_size_to_train_on // self.config.num_pipeline_microbatches
    self.microbatches_per_stage = self.config.num_pipeline_microbatches // self.num_stages
    self.use_circ_storage = self.need_circ_storage()

    self.batch_axis_name = "activation_batch"
    self.seq_len_axis_name = "activation_length"
    self.spmd_axis_name = "stage" if self.config.shard_mode == ShardMode.AUTO else None
    # The mesh the stage layers are built with and run under (see pipeline_utils.pipeline_stage_mesh).
    self.stage_mesh = pipeline_utils.pipeline_stage_mesh(self.mesh, self.config.shard_mode)

    self.stages_in_logical = (
        "activation_stage",
        self.batch_axis_name,
        self.seq_len_axis_name,
        "activation_embed",
    )
    self.stages_in_spec = logical_to_mesh_axes(self.stages_in_logical, self.mesh, rules=get_logical_axis_rules())
    self.stages_in_sharding = (
        NamedSharding(self.mesh, self.stages_in_spec) if self.config.shard_mode == ShardMode.EXPLICIT else None
    )

    self.state_io_logical = (
        "activation_stage",
        None,
        self.batch_axis_name,
        self.seq_len_axis_name,
        "activation_embed",
    )
    self.state_io_spec = logical_to_mesh_axes(self.state_io_logical, self.mesh, rules=get_logical_axis_rules())
    self.state_io_sharding = (
        NamedSharding(self.mesh, self.state_io_spec) if self.config.shard_mode == ShardMode.EXPLICIT else None
    )
    # [microbatches, micro_size, length, embed], the microbatches split over the stages as in state_io, so reshaping
    # into state_io is local; leaving them unsharded would all-gather the whole batch over 'stage'.
    self.input_sharding = (
        create_sharding(
            self.mesh,
            (
                "activation_stage",
                self.batch_axis_name,
                self.seq_len_axis_name,
                "activation_embed",
            ),
            rules=get_logical_axis_rules(),
        )
        if self.config.shard_mode == ShardMode.EXPLICIT
        else None
    )
    # The output stays split over 'stage', as data parallelism for the final norm and the logits (which shard their
    # batch over it too); the batch sharding without 'stage' would all-gather the whole output over 'stage'.
    self.output_sharding = (
        create_sharding(
            self.mesh,
            (
                "activation_embed_and_logits_batch",
                self.seq_len_axis_name,
                "activation_embed",
            ),
            rules=get_logical_axis_rules(),
        )
        if self.config.shard_mode == ShardMode.EXPLICIT
        else None
    )
    # pipeline_unreduced_weight_grads: the token axes the gathered stage weights are tagged `reduced` over, so their
    # per-microbatch gradients stay partial sums until the transpose of the weight prefetch (see
    # pipeline_utils.tag_weight_grad_reduced).
    self.weight_grad_reduced_axes = frozenset()
    if self.config.shard_mode == ShardMode.EXPLICIT and self.config.pipeline_unreduced_weight_grads:
      jax_reduced_compat.apply()
      self.weight_grad_reduced_axes = pipeline_utils.weight_grad_reduced_axes(self.mesh, get_logical_axis_rules())

  def need_circ_storage(self):
    return (
        self.config.num_pipeline_repeats > 1
        and self.config.num_pipeline_microbatches > self.num_stages * self.forwarding_delay
    )

  def iterations_to_complete_first_microbatch_one_repeat(self):
    # Return the number of iterations it takes for microbatch 0 to finish a repeat
    return self.forwarding_delay * (self.num_stages - 1)

  def iterations_to_complete_first_microbatch(self):
    # Return the number of iterations it takes for microbatch 0 to finish the last stage of the last repeat
    return (
        self.config.num_pipeline_microbatches * (self.config.num_pipeline_repeats - 1)
        + self.iterations_to_complete_first_microbatch_one_repeat()
    )

  def _maybe_shard_with_logical(self, inputs, logical_axes):
    """Wrapper of maybe_shard_with_logical"""
    return maybe_shard_with_logical(
        inputs,
        logical_axes,
        shard_mode=self.config.shard_mode,
        mesh=self.mesh,
        rules=get_logical_axis_rules(),
        debug_sharding=self.config.debug_sharding,
        extra_stack_level=1,
    )

  def _maybe_shard_with_name(self, inputs, sharding_name):
    """Wrapper of maybe_shard_with_name"""
    return maybe_shard_with_name(
        inputs,
        sharding_name,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
    )

  def get_iteration_inputs(self, loop_iteration, state_io, circ_storage, shift):
    """
    Construct stages_in: the global array that is operated on for this iteration, shape same as
    shift=[stages, micro_size, sequence, embed]
    This is almost a rotated version of the last outputs, except for the first stage which must grab a new batch from
    state_io or an old one from circ_storage
    """
    # Setup potential input from state_io, which has a rotating microbatch index (size of microbatches_per_stage)
    state_io_batch_idx = loop_iteration % self.microbatches_per_stage
    state_io_slice = state_io[:, state_io_batch_idx]
    shift = self._maybe_shard_with_logical(shift, self.stages_in_logical)

    if self.use_circ_storage:
      # Setup potential input from circ_storage, which also has a rotating index for microbatch,
      # size of num_microbatches
      circ_storage_batch_idx = loop_iteration % self.config.num_pipeline_microbatches
      circular_stage_in = circ_storage[:, circ_storage_batch_idx]
    else:
      # The last stage immediately flows into the first stage, use this rotated shift instead of circular storage
      circular_stage_in = shift

    # For early loop iterations we grab a new input for stage 0 from the state_io. Once each microbatch has left
    # state_io we instead grab from the last stage's output (possibly buffered when num_microbatches > num_stages, e.g.
    # from circ_storage).
    first_stage_in = jnp.where(
        loop_iteration < self.config.num_pipeline_microbatches,
        state_io_slice,
        circular_stage_in,
    )
    first_stage_in = self._maybe_shard_with_logical(first_stage_in, self.stages_in_logical)

    # Note that first_stage_in may correspond to bubble computation during the last few iterations.
    # However, these bubble computation results remain in the shift buffer (do not make it back to state_io) and are
    # thus discarded / not returned.
    # The final returned output is stored in the state_io, which has the appropriate total size of num_microbatches. The
    # state_io will not contain bubble results at the end of the last iteration.

    def select_state_or_input(first_stage_in, shift):
      # Selects input for stage 0, shift for other stages
      return jnp.where(
          jax.lax.broadcasted_iota("int32", shift.shape, 0, out_sharding=self.stages_in_sharding) == 0,
          first_stage_in,
          shift,
      )

    # Selects input (from stream_io) for stage 0, other stages get from shift (the rotated previous output)
    stages_in = select_state_or_input(first_stage_in, shift)
    return self._maybe_shard_with_logical(stages_in, self.stages_in_logical)

  def get_microbatch_and_repeat_ids(self, loop_iteration):
    """Gets the microbatch_ids and repeat_ids for all stages on this loop_iteration. Works for both circular and
    non-circular"""
    # Stage 0 has processed one microbatch every loop_iter, but Stage 1 is 1 behind due to bubble, etc for other stages
    microbatches_processed = jnp.maximum(loop_iteration - self.forwarding_delay * jnp.arange(self.num_stages), 0)
    microbatches_processed = self._maybe_shard_with_name(microbatches_processed, NamedSharding(self.mesh, P("stage")))
    microbatch_ids = microbatches_processed % self.config.num_pipeline_microbatches
    repeat_ids = microbatches_processed // self.config.num_pipeline_microbatches
    return microbatch_ids, repeat_ids

  def get_pipeline_remat_policy(self):
    """Returns the pipeline remat policy for this pipeline."""
    if self.config.remat_policy == "custom":
      return self.remat_policy
    if self.config.num_layers_per_pipeline_stage > 1:
      save_input_policy = jax.checkpoint_policies.save_only_these_names("iteration_input")
    else:
      save_input_policy = jax.checkpoint_policies.save_only_these_names("iteration_input", "decoder_layer_input")
    if self.remat_policy is not None:
      return jax.checkpoint_policies.save_from_both_policies(self.remat_policy, save_input_policy)
    return save_input_policy

  @staticmethod
  def _remove_fsdp_from_physical_partition_spec(physical_partition_spec):
    """Removes 'fsdp' and 'fsdp_transpose' from physical partition spec."""
    if isinstance(physical_partition_spec, P):
      new_spec = []
      # Iterate through each axis in the original PartitionSpec.
      for axis in physical_partition_spec:
        if axis is None:
          new_spec.append(None)
        elif isinstance(axis, str):
          # If the axis is 'fsdp', replace it with None to signify replication.
          if axis not in ("fsdp", "fsdp_transpose"):
            new_spec.append(axis)
          else:
            new_spec.append(None)
        elif isinstance(axis, (list, tuple)):
          # If the axis is a collection, filter out 'fsdp'.
          new_axis = [axis_element for axis_element in axis if axis_element not in ("fsdp", "fsdp_transpose")]
          new_spec.append(tuple(new_axis))
        else:
          raise ValueError(f"Unsupported_axis_type: {type(axis)}")
        # Return a new sharding object with the modified spec.
      return P(*new_spec)
    return physical_partition_spec

  def init_states(self, inputs):
    """Initialize components of state: state_io, shift, circular_storage and circular_storage_mover
    Assumes input has already been reshaped into microbatches: [num_micro_batches, micro_batch_size, sequence, embed]

    Returns a dictionary with properties
      shift: zeros shape [num_stages, micro_size, sequence, embed]
      prev_outputs: same shape as shift, only used when pipeline_delay_activation_forwarding is set to true, else None
      state_io: reshaped inputs [num_stages, microbatches/stages, micro_size, sequence, embed]
      circ_storage: zeros [num_stages, microbatches, micro_size, sequence, embed] when needed, else None
      circ_storage_mover: zeros[num_stages, micro_size, sequence, embed] when needed, else None
      loop_iteration: scalar set initially to 0
      bsw: pytree of identical structure as weights with leaf arrays leading dimension of num_repeats replaced by 2, e.g.
        a leaf of shape [num_repeats, stages, mlp, embed] is mapped to [2, num_stages, mlp, embed].
    """
    # Shift is used to rotate the output of each pipeline into the input of the next
    # shift has shape [num_stages, micro_size, sequence, embed]
    shift = jnp.zeros((self.num_stages,) + inputs.shape[1:], dtype=inputs.dtype)
    shift = self._maybe_shard_with_logical(shift, self.stages_in_logical)

    # Prev outputs has the same shape of the output (and shift)
    if self.config.pipeline_delay_activation_forwarding:
      prev_outputs = jnp.zeros((self.num_stages,) + inputs.shape[1:], dtype=inputs.dtype)
      prev_outputs = self._maybe_shard_with_logical(prev_outputs, self.stages_in_logical)
    else:
      prev_outputs = None

    # state_io (state input output) at first holds all of the input batches, but also will hold the outputs
    #   as the pipeline runs/finishes
    # state_io has shape [num_stages, microbatches/stages, micro_size, sequence, embed]
    state_io = jnp.reshape(
        inputs,
        (self.num_stages, self.microbatches_per_stage) + inputs.shape[1:],
        out_sharding=self.state_io_sharding,
    )

    # We shard the pipeline_microbatch_size axis by data/fsdp, not num_microbatches since those are looped over.
    state_io = self._maybe_shard_with_logical(state_io, self.state_io_logical)

    # circ_storage is used to hold the final pipeline stage outputs before it is used for the next repeat. It is only
    # needed when num_microbatches > num_stages, else instead the final stage will immediately pass to the first without
    # additional storage.
    # circ_storage has shape [num_stages, microbatches, micro_size, sequence, embed].
    # Note that this shape is a factor of num_stages larger than necessary - each stage holds the global batch, but only
    # stage 0 holds the real activations (since it will use them), the rest hold dummy ones. This amount of storage
    # [global_batch, sequence, embed] is fine as long as there is some amount of additional sharding axes, e.g. FSDP,
    # TP, DP (e.g. there are many devices that shard stage 0)
    # We may look into alternatives using less storage if this becomes an issue (ideas in b/347603101).
    # circ_storage_mover is used to push the microbatches from the pipeline into circ_storage with one buffer iteration
    # of delay circ_storage_mover shape is same as shift: [num_stages, micro_size, sequence, embed]
    if self.use_circ_storage:
      circ_storage = jnp.zeros(
          (self.num_stages,) + inputs.shape,
          dtype=inputs.dtype,
          out_sharding=self.state_io_sharding,
      )
      circ_storage_mover = shift
    else:
      circ_storage = None
      circ_storage_mover = None

    return {
        "state_io": state_io,
        "shift": shift,
        "circ_storage": circ_storage,
        "circ_storage_mover": circ_storage_mover,
        "loop_iteration": 0,
        "prev_outputs": prev_outputs,
    }

  def shard_dim_by_stages(
      self,
      x,
      dim: int,
      physical_partition_spec: P | None,
      is_stage_weight: bool = False,
  ):
    """Shards x using the provided partition_spec, but adds the "stage" mesh axis to the existing sharding at
    the specified dimension."""
    explicit = self.config.shard_mode == ShardMode.EXPLICIT
    placeholder = None if explicit else P.UNCONSTRAINED
    if physical_partition_spec is None:
      if explicit:
        # The EXPLICIT analog of P.UNCONSTRAINED: keep how the other dims are sharded. Replicating them would e.g.
        # all-gather the FSDP-sharded weights of every repeat on each iteration.
        dims_mapping = [pipeline_utils.remove_mesh_axis(p, "stage") for p in pipeline_utils.spec_partitions(x)]
      else:
        dims_mapping = [placeholder] * x.ndim
    else:
      physical_partition_spec = self._remove_fsdp_from_physical_partition_spec(physical_partition_spec)
      dims_mapping = list(physical_partition_spec)
      # If not a stage weight, we handle the repeat dimension offset
      if not is_stage_weight:
        dims_mapping = [placeholder] * (dim + 1) + dims_mapping[dim:]  # inflat one dimension for num_repeats
    dims_mapping[dim] = "stage"
    # No `reduced` mark on the gathered stage weights in EXPLICIT mode: they feed the stage vmap, and vmap reads the
    # mapped dim's spec with an index that rejects a PartitionSpec carrying reduced/unreduced axes.
    sharding = jax.sharding.NamedSharding(self.mesh, P(*dims_mapping))
    return self._maybe_shard_with_name(x, sharding)

  def shard_mutables_by_stage(self, mutables):
    """In EXPLICIT mode, shards the per-layer mutables (RNG state) by stage, the layout each iteration writes back.

    The initial RNG state carries no partition metadata (replicated), and a scan carry's type includes its sharding.
    """
    if self.config.shard_mode != ShardMode.EXPLICIT:
      return mutables
    stage_dim = 1 if self.config.num_pipeline_repeats > 1 else 0
    return jax.tree.map(
        lambda x: self.shard_dim_by_stages(x, stage_dim, physical_partition_spec=None),
        mutables,
    )

  def restore_mutables_sharding(self, mutables, like):
    """Undoes shard_mutables_by_stage: lays `mutables` out like `like`, the mutables the pipeline was called with.

    The module's state then keeps its type across the call, as e.g. the gradient-accumulation scan that carries it
    requires.
    """
    if self.config.shard_mode != ShardMode.EXPLICIT:
      return mutables
    return jax.tree.map(
        lambda x, ref: jax.sharding.reshard(x, jax.typeof(ref).sharding.spec),
        mutables,
        like,
    )

  def vmap_parallel_gather(
      self,
      weights,
      physical_partition_spec,
      repeat_ids,
      repeat_dim_in_weights,
      stages_dim_in_weights,
  ):
    """Use vmap to implement a sharded parallel gather.
    Parallel gather means each stage has its own weights, and gets one slice from it.
    Args:
      weights: Per-stage data to be gathered from.
      repeat_ids: Integer tensor of shape [num_stages], the repeats of the stages.
      repeat_dim_in_weights: The dimension in weights where repeat_ids are applied. The output will not
        have this dimension.
      stages_dim_in_weights: The dimension in weights that represents parallel stages.

    Returns:
      The per-stage gathered values. The shape is weights.shape but with repeat_dim_in_weights
        removed.
    """

    def _gather_one(x, repeat_id):
      return jnp.squeeze(
          jax.lax.dynamic_slice_in_dim(x, repeat_id, 1, repeat_dim_in_weights),
          repeat_dim_in_weights,
      )

    gathered_weights_stage_dim = 0
    repeat_ids = self.shard_dim_by_stages(repeat_ids, 0, physical_partition_spec=None)
    weights = self.shard_dim_by_stages(
        weights,
        stages_dim_in_weights,
        physical_partition_spec=physical_partition_spec,
        is_stage_weight=False,
    )
    stage_weights = jax.vmap(
        _gather_one,
        in_axes=(stages_dim_in_weights, 0),
        out_axes=gathered_weights_stage_dim,
    )(weights, repeat_ids)
    return self.shard_dim_by_stages(
        stage_weights,
        gathered_weights_stage_dim,
        physical_partition_spec=physical_partition_spec,
        is_stage_weight=True,
    )

  def vmap_gather(self, xs, ids, ids_dim):
    """Use vmap to implement a stage-wise sharded gather.

    The stages share the same input, but they have different offsets.

    Args:
      xs: Data shared by all stages, to be gathered from.
      ids: Integer tensor of shape [num_stages], the offsets of the stages.
      ids_dim: The dimension in xs where ids are applied. In the output, this
        dimension will be [num_stages], since each stage gets one slice.

    Returns:
      The per-stage gathered values. The shape is xs.shape but with ids_dim size
        replaced with [num_stages].
    """
    xs = jnp.asarray(xs)
    ndim = xs.ndim
    ids = self.shard_dim_by_stages(ids, 0, physical_partition_spec=None)
    if self.config.shard_mode == ShardMode.EXPLICIT:
      return self._explicit_stage_gather(xs, ids, ids_dim)

    def _gather_one(x, i):
      idx = tuple(i if d == ids_dim else slice(None) for d in range(ndim))
      replicated_sharding = NamedSharding(self.mesh, P())
      return x.at[idx].get(out_sharding=replicated_sharding)

    outs = jax.vmap(_gather_one, in_axes=(None, 0), out_axes=ids_dim)(xs, ids)
    return self.shard_dim_by_stages(outs, 0, physical_partition_spec=None)

  def _explicit_stage_gather(self, xs, ids, ids_dim):
    """Gathers `xs[..., ids, ...]` along `ids_dim` for stage-sharded `ids`, the result sharded by stage on `ids_dim`.

    Under explicit sharding a vmapped gather from an operand that is not batched (in_axes=None) has no output sharding
    JAX can resolve, so index with the stage-sharded ids directly and name the output sharding.
    """
    idx = tuple(ids if d == ids_dim else slice(None) for d in range(xs.ndim))
    out_spec = P(*("stage" if d == ids_dim else None for d in range(xs.ndim)))
    return xs.at[idx].get(out_sharding=NamedSharding(self.mesh, out_spec))

  def get_new_loop_state(self, output, loop_state):
    """
    Update the various buffers given the output of the most recent iteration
    * state_io: rotates left/up by 1 (the whole created in the last slot is filled with the most recent pipeline output)
       * Pushing inputs up from top of state_io into first stage of shift
       * Pulling outputs up from last stage of shift into bottom of state_io
    * shift: rotate output (or prev_outputs if using delay) right/down by 1 - we imagine the pipeline moves to
               right/down
    * circ_storage: pushes circ_storage_mover (the output of the previous iteration) into rotating index of circ_storage
    * circ_storage_mover: assigned to rotated output and pushed into circ_storage on the next iteration
    * prev_outputs: is set to the current output
    """
    old_state_io = loop_state["state_io"]
    old_circ_storage = loop_state["circ_storage"]
    old_circ_storage_mover = loop_state["circ_storage_mover"]
    loop_iteration = loop_state["loop_iteration"]
    old_prev_outputs = loop_state["prev_outputs"]

    @jax.shard_map(
        mesh=self.mesh,
        in_specs=self.stages_in_spec,
        out_specs=self.stages_in_spec,
        check_vma=True,
    )
    def _rotate_right(arr):
      # we use +1 for right shifting
      stage_size = jax.lax.axis_size("stage")
      perm = [(i, (i + 1) % stage_size) for i in range(stage_size)]
      return jax.lax.ppermute(arr, axis_name="stage", perm=perm)

    @jax.shard_map(
        mesh=self.mesh,
        in_specs=self.stages_in_spec,
        out_specs=self.stages_in_spec,
        check_vma=True,
    )
    def _shift_right(arr):
      stage_idx = jax.lax.axis_index("stage")
      stage_size = jax.lax.axis_size("stage")
      perm = [(i, (i + 1) % stage_size) for i in range(stage_size)]
      arr = jax.lax.ppermute(arr, axis_name="stage", perm=perm)
      return jnp.where(stage_idx == 0, jnp.zeros_like(arr), arr)

    # Shift either rotates or shifts depending on if the last stage immediately must send to first or not
    # For non-circular pipelines, the last stage does not need to send to first
    # For circular pipelines with #micro = #stages, last stage immediately sends to first
    # For circular pipelines with #micro > stages (circ_storage), last stage sends to circ storage
    def _update_shift(output_in):
      if self.config.num_pipeline_repeats == 1 or self.use_circ_storage:
        return _shift_right(output_in)  # last stage does not have to send to first immediately
      else:
        return _rotate_right(output_in)  # last stage must immediately send to first

    if self.config.pipeline_delay_activation_forwarding:
      new_shift = _update_shift(old_prev_outputs)
      new_prev_outputs = output
    else:
      new_shift = _update_shift(output)
      new_prev_outputs = None

    if self.use_circ_storage:
      # Insert the circ_storage_mover into new_circ_storage at a microbatch-rotating index.
      # circ_storage_mover still points to the output of PREVIOUS iteration, which should aid in allowing overlapped
      # compute/async transfers
      def _rotate_right_and_update(circ_storage_mover_in, circ_storage_in):
        rotated = jnp.expand_dims(_rotate_right(circ_storage_mover_in), 1)
        # We rotate the pushing index into circ storage, and ensure that microbatch 0 lands in index 0
        offset = (
            loop_iteration - self.iterations_to_complete_first_microbatch_one_repeat() - 1
        ) % self.config.num_pipeline_microbatches
        # previous output - using circ_storage_mover before it is updated
        return jax.lax.dynamic_update_slice_in_dim(circ_storage_in, rotated, offset, axis=1)

      new_circ_storage = _rotate_right_and_update(old_circ_storage_mover, old_circ_storage)
      new_circ_storage_mover = output
    else:
      new_circ_storage = None
      new_circ_storage_mover = None

    # Rotate stream_io left/up by 1 on rotating micro/stage index (stream_buf_idx), replacing the last/bottom with the
    # last stage output
    stream_buf_idx = loop_iteration % self.microbatches_per_stage
    stream_slice = old_state_io[:, stream_buf_idx]

    def _rotate_left(arr, stage_size):
      # we use -1 for left shifting
      perm = [(i, (i - 1) % stage_size) for i in range(stage_size)]
      return jax.lax.ppermute(arr, axis_name="stage", perm=perm)

    def _shift_left(arr, stage_size, output):
      stage_idx = jax.lax.axis_index("stage")
      arr = _rotate_left(arr, stage_size)
      return jnp.where(stage_idx == stage_size - 1, output, arr)

    @jax.shard_map(
        mesh=self.mesh,
        in_specs=(
            self.state_io_spec,
            self.stages_in_spec,
            self.stages_in_spec,
            P(),
        ),
        out_specs=self.state_io_spec,
    )
    def _update_state_io(state_in, stream_slice, output, stream_buf_idx):
      # Shift the current slice to the left, then fill the last stage with the final output.
      stage_size = jax.lax.axis_size("stage")
      stream_slice = _shift_left(stream_slice, stage_size, output)
      stream_slice = jnp.expand_dims(stream_slice, 1)
      return jax.lax.dynamic_update_slice_in_dim(state_in, stream_slice, stream_buf_idx, axis=1)

    new_state = _update_state_io(old_state_io, stream_slice, output, stream_buf_idx)

    return {
        "state_io": new_state,
        "shift": new_shift,
        "circ_storage": new_circ_storage,
        "circ_storage_mover": new_circ_storage_mover,
        "loop_iteration": loop_iteration + 1,
        "prev_outputs": new_prev_outputs,
    }

  def permute_output_micro_per_stage_dim(self, output):
    """
    Permutes the output microbatches to match the input order.

    The pipeline execution introduces a delay (bubble) for each stage.
    Consequently, the first microbatch (index 0) finishes after a certain number of iterations
    and lands at a shifted position in the output buffer (`state_io`).
    This function calculates the offset (`microbatch_0_idx`) and permutes the output
    along the microbatch dimension so that microbatch 0 is at index 0, microbatch 1 at index 1, etc.
    """
    # The first real output (microbatch 0) takes a certain amount of loop iterations to finish and be pushed to
    # state_io - it will land on a different index of state_io depending on the number of iterations.
    microbatch_0_idx = self.iterations_to_complete_first_microbatch() % self.microbatches_per_stage
    permutation = (np.arange(self.microbatches_per_stage) + microbatch_0_idx) % self.microbatches_per_stage
    return output[:, permutation]

  def realign_output_microbatches(self, output):
    """Reorders the output tensor to reverse the circular shifts applied during execution.

    Because the pipeline operates circularly, the output microbatches are shifted
    out of order by the time the final stage is completed. This rolls them back
    into their original sequential layout.
    """
    microbatch_0_idx = self.iterations_to_complete_first_microbatch() % self.microbatches_per_stage
    output = jnp.roll(output, shift=-microbatch_0_idx, axis=1)
    return self._maybe_shard_with_logical(output, self.state_io_logical)

  def get_weight_sharding(self, *init_args):
    """Returns a pytree of logical-name PartitionSpecs mirroring the params state."""

    state = nnx.state(self.layers, pipeline_utils.is_static_param)

    def get_spec(x):
      if not isinstance(x, nnx.Variable):
        # Non-VariableState leaf (e.g., nnx.Empty): treat as replicated.
        return P()
      # _overwrite_with_gradient variables (FP8 amax history / scales) carry no
      # partition metadata; return replicated to keep the tree aligned.
      if x.type.__name__ == "_overwrite_with_gradient":
        return P()
      # AQT QTensor values are a pytree wrapping quantized data; mirror the
      # skip-list in variable_to_logically_partitioned (initializers.py:81-83).
      if isinstance(x.value, aqt_tensor.QTensor):
        return P()
      if isinstance(x.value, nn.spmd.LogicallyPartitioned):
        # Dead in the NNX-first flow; retained as a forward-compat guard in
        # case a Linen-wrapped param is ever merged into this module.
        return x.value.partitions
      metadata = x.get_metadata()
      # Try each known metadata key in order; first hit wins.
      sharding = metadata.get("out_sharding")
      if sharding is None:
        sharding = metadata.get("sharding_names")
      if sharding is None:
        sharding = metadata.get("sharding")
      if isinstance(sharding, P):
        raw_axes = list(sharding)
      elif isinstance(sharding, (tuple, list)):
        raw_axes = list(sharding)
      elif sharding is not None and hasattr(sharding, "spec"):
        raw_axes = list(sharding.spec)
      else:
        raw_axes = []

      val = x.get_value()
      ndim = getattr(val, "ndim", 0)
      if ndim == 0:
        return P(*raw_axes)

      # Unpartitioned leaves (e.g. `out_sharding=()` on RMSNorm or bare `nnx.Param(jnp.ones(...))`)
      # do not receive `nnx.vmap`'s PARTITION_NAME metadata automatically, yet their array values
      # were still vmapped over `(circular_repeats, layers)` or `(layers,)`. Ensure those leading
      # axes and full rank padding are present so BSW `shard_map(check_vma=True)` and stage gathers
      # never see a rank-0 `P()` for a stage-varying array.
      expected_prefix = ("circular_repeats", "layers") if self.config.num_pipeline_repeats > 1 else ("layers",)
      if "layers" not in raw_axes:
        raw_axes = list(expected_prefix) + raw_axes
      elif self.config.num_pipeline_repeats > 1 and raw_axes[0] != "circular_repeats" and len(raw_axes) < ndim:
        raw_axes = ["circular_repeats"] + raw_axes
      if len(raw_axes) < ndim:
        raw_axes = raw_axes + [None] * (ndim - len(raw_axes))
      return P(*raw_axes[:ndim])

    return jax.tree.map(get_spec, state, is_leaf=lambda x: isinstance(x, nnx.Variable))

  def get_main_vmap_func_for_iterations(self):
    """Returns vmapped function that runs one pipeline iteration across stages."""

    def func_to_vmap(
        graph,
        state,
        stages_inputs,
        stages_segment_ids,
        stages_positions,
        deterministic,
        model_mode,
    ):
      module = nnx.merge(graph, state)
      out = module(
          stages_inputs,
          stages_segment_ids,
          stages_positions,
          deterministic,
          model_mode,
      )
      return out, nnx.state(module)

    # Use jax.vmap instead of nnx.vmap to avoid nnx.State threading overhead
    # that produces 6.3x more compile-time temp memory. nnx.vmap adds extra
    # dynamic-slice/dynamic-update-slice ops for State management that inflate
    # gradient buffers. jax.vmap produces identical HLO to nn.vmap.
    return self._vmap_over_stages(func_to_vmap, out_axes=(0, 0))

  def _vmap_over_stages(self, func_to_vmap, out_axes):
    """vmaps `func_to_vmap(graph, state, inputs, segment_ids, positions, deterministic, model_mode)` over stages.

    The stage axis is named by spmd_axis_name. Under EXPLICIT sharding the stages run with 'stage' an Auto mesh axis
    (pipeline_utils.pipeline_stage_mesh), so the vmap partitions the stages exactly as under AUTO while the layers keep
    every other axis Explicit.
    """

    def vmap_func(
        graph,
        state,
        stages_inputs,
        stages_segment_ids,
        stages_positions,
        deterministic,
        model_mode,
    ):
      vmapped = jax.vmap(
          functools.partial(func_to_vmap, deterministic=deterministic, model_mode=model_mode),
          in_axes=(None, 0, 0, 0, 0),
          out_axes=out_axes,
          spmd_axis_name="stage",
      )
      args = (graph, state, stages_inputs, stages_segment_ids, stages_positions)
      if self.config.shard_mode == ShardMode.EXPLICIT:
        return pipeline_utils.call_with_stage_axis_auto(vmapped, self.stage_mesh, *args)
      return vmapped(*args)

    return vmap_func

  @staticmethod
  def _stamp_at_current_trace(weights):
    """Pass each leaf through a no-op dynamic_slice so JAX creates new arrays
    at the *current* trace level.  This prevents trace-level mismatches when
    outer-trace values (e.g. closed-over by ``jax.lax.scan``) are later fed
    into ``nnx.merge`` inside the scan body.

    The operation is semantically an identity: ``x[0 : x.shape[0]]`` along
    axis 0, which XLA will optimise away.
    """

    def _identity_slice(x):
      if hasattr(x, "shape") and len(x.shape) > 0:
        return jax.lax.dynamic_slice_in_dim(x, 0, x.shape[0], axis=0)
      return x  # scalars / non-array leaves pass through unchanged

    return jax.tree.map(_identity_slice, weights)

  def get_current_stage_weights(self, pipeline_weights, loop_iteration, physical_partition_spec=None):
    """
    Gets the current weights used for one iteration. Outputs a pytree whose arrays have leading dimension of stages, e.g.
    {'mlp': 'wo': [stages, mlp, embed]}. Stage 0 will use the 0th index of this pytree, Stage 1 the 1st index, etc.
    For non-circular pipelines, this simply returns all weights - every weight is used in every iteraiton. However
    for circular pipelines each stage grabs only the weights corresponding to the current repeat.
    """
    if self.config.num_pipeline_repeats > 1:
      return self.get_current_repeat_from_stages(
          pipeline_weights,
          loop_iteration,
          physical_partition_spec=physical_partition_spec,
      )
    # Stamp weights at the current trace level so that nnx.merge inside
    # func_to_vmap does not hit a trace-level mismatch when running under
    # jax.lax.scan (the weights may originate from an outer trace).
    return self._stamp_at_current_trace(pipeline_weights)

  def all_gather_over_fsdp(self, variables, logical_partition_spec):
    """
    all-gathers the variables over fsdp (and non-routed-MoE expert/context axes) if present in the logical spec.
    """
    if logical_partition_spec is None:
      return variables

    def _gather_leaf(path, var, spec):
      if spec is None:
        return var
      physical = logical_to_mesh_axes(spec, self.mesh, rules=self.config.logical_axis_rules)
      no_fsdp = pipeline_utils.remove_gathered_mesh_axes(
          physical,
          pipeline_utils.is_routed_moe_path(path),
          axes_to_remove=["fsdp", "fsdp_transpose", "context"],
      )
      sharding = NamedSharding(self.mesh, no_fsdp)

      def _apply_shd(arr):
        if not isinstance(arr, jax.core.Tracer) and self.config.shard_mode == ShardMode.AUTO:
          return jax.device_put(arr, sharding)
        return self._maybe_shard_with_name(arr, sharding)

      if isinstance(var, nnx.Variable):
        return var.replace(value=_apply_shd(var.get_value()))
      return _apply_shd(var)

    # nnx.Variable and PartitionSpec are JAX pytree nodes — treat them as leaves
    # so the two trees align at the dict level. None must also be a leaf to avoid
    # being treated as an empty container (0 children) vs the Variable's 1 child.
    def is_leaf(x):
      return isinstance(x, (nnx.Variable, P)) or x is None

    return jax.tree_util.tree_map_with_path(_gather_leaf, variables, logical_partition_spec, is_leaf=is_leaf)

  def get_logical_spec_repeats_removed(self, full_logical):
    """Returns a new logical spec with 'circular_repeats' removed."""
    if full_logical is None or self.config.num_pipeline_repeats == 1:
      return full_logical

    def _remove_from_spec(spec):
      if not isinstance(spec, P):
        return spec
      if spec and (spec[0] == "circular_repeats" or spec[0] is None):
        return jax.sharding.PartitionSpec(*spec[1:])
      return jax.sharding.PartitionSpec(*[dim for dim in spec if dim != "circular_repeats"])

    return jax.tree.map(_remove_from_spec, full_logical, is_leaf=lambda x: isinstance(x, P))

  def __init__(
      self,
      config: Config,
      stage_factory: Any,
      mesh: Mesh,
      remat_policy: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    self.config = config
    self.mesh = mesh
    self.remat_policy = remat_policy
    self._setup_pipeline_attributes()

    def build_batched_rngs(shape):
      kwargs = {}
      rng_state = nnx.state(rngs, nnx.RngState)
      leaves, _ = jax.tree_util.tree_flatten_with_path(rng_state)
      for path, key in leaves:
        stream_name = getattr(path[0], "key", str(path[0]))
        if not jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
          key = jax.random.key(key)
        num_splits = int(np.prod(shape))
        flat_keys = jax.random.split(key, num_splits)
        kwargs[stream_name] = flat_keys.reshape(shape + key.shape)
      return nnx.Rngs(**kwargs)

    def create_stage_fn(r):
      stage = stage_factory(r)
      # Split into (GraphDef, Param State, Rest of State)
      return nnx.split(stage, nnx.Param, ...)

    vmap_stages = nnx.vmap(
        create_stage_fn,
        in_axes=0,
        out_axes=(None, 0, 0),
        spmd_axis_name=self.spmd_axis_name,
        transform_metadata={nnx.PARTITION_NAME: "layers"},
    )

    if self.config.num_pipeline_repeats > 1:
      vmap_repeats = nnx.vmap(
          vmap_stages,
          in_axes=0,
          out_axes=(None, 0, 0),
          transform_metadata={nnx.PARTITION_NAME: "circular_repeats"},
      )
      batched_rngs = build_batched_rngs((self.config.num_pipeline_repeats, self.num_stages))
      graphdef, params, rest = vmap_repeats(batched_rngs)
    else:
      batched_rngs = build_batched_rngs((self.num_stages,))
      graphdef, params, rest = vmap_stages(batched_rngs)

    # Merge the batched states back into the module
    self.layers = nnx.merge(graphdef, params, rest)

    real_pp = int(getattr(config, "real_pipeline_parallel_layers", -1))
    if real_pp > 0 and hasattr(self.layers, "last_layer_active"):
      r_cnt = int(config.num_pipeline_repeats)
      s_cnt = int(self.num_stages)
      l_max = int(config.num_layers_per_pipeline_stage)
      c_cnt = r_cnt * s_cnt
      n_inactive = c_cnt * l_max - real_pp
      if not 0 <= n_inactive < c_cnt:
        raise ValueError(
            f"Invalid masked tail count: num_chunks={c_cnt}, num_layers_per_pipeline_stage={l_max}, "
            f"real_pipeline_parallel_layers={real_pp} -> n_inactive={n_inactive} (must be in [0, {c_cnt}))."
        )
      # Store in standard `(R, S)` circular order here; `NNXVPipeline.__init__` swizzles
      # all `(2, S, ...)` variables (including `last_layer_active`) into V-storage `(k, s)`.
      seq_active = jnp.arange(c_cnt, dtype=jnp.int32) < (c_cnt - n_inactive)
      mask_arr = jnp.reshape(seq_active, (r_cnt, s_cnt)) if r_cnt > 1 else seq_active
      shd = NamedSharding(self.mesh, P(None, "stage") if r_cnt > 1 else P("stage"))
      cur_val = self.layers.last_layer_active.get_value()
      if isinstance(cur_val, jax.core.Tracer) or isinstance(mask_arr, jax.core.Tracer):
        sharded_mask = self._maybe_shard_with_name(mask_arr, shd)
      else:
        sharded_mask = jax.device_put(mask_arr, shd)
      logical_mask_axes = ("circular_repeats", "layers") if r_cnt > 1 else ("layers",)
      self.layers.last_layer_active.set_metadata(out_sharding=logical_mask_axes)
      self.layers.last_layer_active.set_value(sharded_mask)


class NNXPipeline(PipelineBase):
  """Original Pipeline implementation adapted for NNX."""

  def get_current_stage_weights(self, pipeline_weights, loop_iteration, physical_partition_spec=None):
    if self.config.num_pipeline_repeats > 1:
      return self.get_current_repeat_from_stages(
          pipeline_weights,
          loop_iteration,
          physical_partition_spec=physical_partition_spec,
      )
    return self._stamp_at_current_trace(pipeline_weights)

  def get_current_repeat_from_stages(self, weights, loop_iteration, physical_partition_spec=None):
    """Fetches the weights for the current repeat from the stages."""
    _, repeat_ids = self.get_microbatch_and_repeat_ids(loop_iteration)

    def gather_weights_for_stages_in(w, spec=None):
      if w is None:
        return None
      return self.vmap_parallel_gather(
          w,
          repeat_ids=repeat_ids,
          repeat_dim_in_weights=0,
          stages_dim_in_weights=1,
          physical_partition_spec=spec,
      )

    if physical_partition_spec is None:
      return jax.tree.map(gather_weights_for_stages_in, weights)

    if self.config.pipeline_fsdp_ag_once:
      physical_partition_spec = jax.tree_util.tree_map_with_path(
          lambda path, pps: pipeline_utils.remove_gathered_mesh_axes(
              pps,
              pipeline_utils.is_routed_moe_path(path),
              axes_to_remove=["fsdp", "fsdp_transpose", "context"],
          ),
          physical_partition_spec,
          is_leaf=pipeline_utils.is_spec_leaf,
      )

    _, weights_params, weights_rest = nnx.split(weights, pipeline_utils.is_static_param, ...)

    spec_leaves = jax.tree_util.tree_leaves(physical_partition_spec, is_leaf=pipeline_utils.is_spec_leaf)
    assert len(spec_leaves) == len(jax.tree_util.tree_leaves(weights_params)), (
        f"Spec tree leaf count ({len(spec_leaves)}) != weights tree leaf count "
        f"({len(jax.tree_util.tree_leaves(weights_params))}). "
        "The _is_static_param predicate may have diverged between get_weight_sharding and __call__."
    )
    spec_iter = iter(spec_leaves)
    gathered_params = jax.tree.map(
        lambda w: gather_weights_for_stages_in(w, next(spec_iter)),
        weights_params,
    )

    # Non-params gathered without sharding hints.
    gathered_rest = jax.tree.map(gather_weights_for_stages_in, weights_rest)

    return nnx.State.merge(gathered_params, gathered_rest)

  def run_one_iteration(
      self,
      loop_state,
      pipeline_weights_graph,
      pipeline_weights_state,
      positions,
      segment_ids,
      deterministic,
      model_mode,
      logical_partition_spec=None,
  ):
    """Executes the logic for a single microbatch iteration, including routing inputs and weights, and advancing buffers."""
    state_io = loop_state["state_io"]
    shift = loop_state["shift"]
    circ_storage = loop_state["circ_storage"]
    loop_iteration = loop_state["loop_iteration"]

    microbatch_ids, _ = self.get_microbatch_and_repeat_ids(loop_iteration)
    physical_partition_spec = logical_to_mesh(logical_partition_spec, self.mesh, rules=self.config.logical_axis_rules)

    stages_inputs = self.get_iteration_inputs(loop_iteration, state_io, circ_storage, shift)
    stages_inputs = jax.ad_checkpoint.checkpoint_name(stages_inputs, "iteration_input")
    stages_positions = self.vmap_gather(positions, microbatch_ids, 0) if positions is not None else None
    stages_segment_ids = self.vmap_gather(segment_ids, microbatch_ids, 0) if segment_ids is not None else None

    vmap_func = self.get_main_vmap_func_for_iterations()

    stage_weights_state = self.get_current_stage_weights(
        pipeline_weights_state,
        loop_iteration,
        physical_partition_spec=physical_partition_spec,
    )

    # Strip nnx.Variable wrappers to raw arrays before nnx.vmap.
    # When called inside jax.lax.scan, outer-scope Variables have
    # _can_update=False, causing check_consistent_aliasing to reject them.
    # nnx.merge inside func_to_vmap creates fresh Variables from raw values.
    stage_weights_state = jax.tree.map(
        lambda x: x.value if isinstance(x, nnx.Variable) else x,
        stage_weights_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )

    stages_output, updated_stage_weights_state = vmap_func(
        pipeline_weights_graph,
        stage_weights_state,
        stages_inputs,
        stages_segment_ids,
        stages_positions,
        deterministic,
        model_mode,
    )

    if isinstance(stages_output, tuple):
      stages_output = stages_output[0]

    if self.config.num_pipeline_repeats > 1:
      _, repeat_ids = self.get_microbatch_and_repeat_ids(loop_iteration)

      def _scatter_update(full_tree, updated_tree, spec=None):
        if full_tree is None or updated_tree is None:
          return full_tree

        def _update_one_stage(full_slice, updated_slice, repeat_id):
          return jax.lax.dynamic_update_slice_in_dim(full_slice, jnp.expand_dims(updated_slice, 0), repeat_id, axis=0)

        sharded_repeat_ids = self.shard_dim_by_stages(repeat_ids, 0, physical_partition_spec=None)
        scattered = jax.vmap(_update_one_stage, in_axes=(1, 0, 0), out_axes=1)(
            full_tree, updated_tree, sharded_repeat_ids
        )
        return self.shard_dim_by_stages(scattered, 1, physical_partition_spec=spec, is_stage_weight=False)

      # Only the loop-carried mutables (RNG state) need to be scattered back into the per-repeat buffers. Params are
      # loop-invariant and are dropped by the caller; metrics (nnx.Intermediate, e.g. MoE moe_has_overflow) are sown
      # fresh in every iteration, are absent from the input state and are stacked by the scan instead.
      _, _, updated_metrics, updated_mutables = nnx.split(
          updated_stage_weights_state,
          pipeline_utils.is_static_param,
          nnx.Intermediate,
          ...,
      )
      _, _, _, full_mutables = nnx.split(
          pipeline_weights_state,
          pipeline_utils.is_static_param,
          nnx.Intermediate,
          ...,
      )
      new_mutables = jax.tree.map(_scatter_update, full_mutables, updated_mutables)
      pipeline_weights_state = nnx.State.merge(updated_metrics, new_mutables)
    else:
      pipeline_weights_state = updated_stage_weights_state

    new_state = self.get_new_loop_state(stages_output, loop_state)
    return new_state, pipeline_weights_state

  def __call__(
      self,
      inputs: jnp.ndarray,
      segment_ids: jnp.ndarray,
      positions: jnp.ndarray,
      deterministic: bool,
      model_mode=MODEL_MODE_TRAIN,
      logical_partition_spec=None,  # Pytree of sharding specifications of the weights (aka self.layers.variables)
  ) -> jnp.ndarray:
    """The main method that maps the series of decoder layer inputs to final layer outputs.
    Has the same signature of a single decoder layer, and expects the same shapes, e.g. the inputs should have shape
    [global_batch], and internally this will be reshapped into microbatches.
    """
    inputs = inputs.reshape(
        (
            self.config.num_pipeline_microbatches,
            self.pipeline_microbatch_size,
            self.config.max_target_length,
            self.config.emb_dim,
        ),
        out_sharding=self.input_sharding,
    )
    ag_sharding = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None, None))
    if positions is not None:
      positions = self._maybe_shard_with_name(positions, ag_sharding).reshape(
          (
              self.config.num_pipeline_microbatches,
              self.pipeline_microbatch_size,
              self.config.max_target_length,
          )
      )
    if segment_ids is not None:
      segment_ids = self._maybe_shard_with_name(segment_ids, ag_sharding).reshape(
          (
              self.config.num_pipeline_microbatches,
              self.pipeline_microbatch_size,
              self.config.max_target_length,
          )
      )

    loop_state = self.init_states(inputs)

    # During Linen init, skip the pipeline compute
    # and return a zeros placeholder with the output shape.
    if is_linen_initializing():
      return jnp.zeros(
          (
              self.config.micro_batch_size_to_train_on,
              self.config.max_target_length,
              self.config.emb_dim,
          ),
          dtype=inputs.dtype,
      )

    # Each microbatch should go through each stage (with repeats) - so there is num_micro * (num_stages * repeats)
    # compute to perform
    # Each iteration is vmapped by num_stages, so the number of iterations should be
    # num_micro * num_stages * repeats / num_stages = num_micro * repeats
    # However due to the pipeline bubble some iterations process less than num_stages microbatches. It takes
    # num_micro * repeat iterations for the last microbatch to start the final repeat, then an additional
    # num_stages - 1 to finish the final repeat.
    # Thus the total iterations is num_micro * repeat + num_stages - 1, & we may consider the num_stages - 1 as bubble.
    # The bubble doubles when we use forwarding delay.
    bubble_iterations = self.forwarding_delay * (self.num_stages - 1)
    real_iterations = self.config.num_pipeline_microbatches * self.config.num_pipeline_repeats
    total_iterations = real_iterations + bubble_iterations

    full_logical_partition_spec = logical_partition_spec
    logical_partition_spec = self.get_logical_spec_repeats_removed(logical_partition_spec)

    layers_graph, layers_state = nnx.split(self.layers)

    def is_lp(x):
      return isinstance(x, nn.spmd.LogicallyPartitioned)

    def unbox_val(x):
      return x.value if is_lp(x) else x

    layers_state = jax.tree.map(unbox_val, layers_state, is_leaf=is_lp)

    # Split BEFORE all_gather_over_fsdp so the tree handed to it aligns with
    # logical_partition_spec. logical_partition_spec comes from get_weight_sharding
    # which filters to the same _is_static_param predicate (nnx.Param +
    # _overwrite_with_gradient), so layers_params and the spec tree are
    # structurally identical by construction. Passing the unfiltered layers_state
    # would include dropout/RNG state that the spec tree lacks, causing
    # jax.tree.map to raise "Mismatch custom node data". Mirrors Linen
    # where all_gather_over_fsdp operates on
    # self.layers.variables (the params collection only).
    _, layers_params, layers_metrics, layers_mutables = nnx.split(
        layers_state, pipeline_utils.is_static_param, nnx.Intermediate, ...
    )

    # layers_mutables catch-all should contain ONLY RngState variables (RngKey/RngCount).
    # If non_trainable state (e.g. BatchStat) appears here,
    # it is being carried through scan instead of broadcast.
    # NOTE: is_leaf stops jax.tree.leaves from traversing *into* Variable nodes,
    # so we see actual Variable instances (not raw arrays).
    assert all(
        isinstance(v, nnx.RngState)
        for v in jax.tree.leaves(layers_mutables, is_leaf=lambda x: isinstance(x, nnx.Variable))
        if isinstance(v, nnx.Variable)
    ), (
        "Non-RngState variable found in layers_mutables catch-all partition. "
        "Only RngState variables (RngKey/RngCount) should be present."
    )

    if self.config.pipeline_fsdp_ag_once:
      # The params still have the repeat dim: gather them with the spec that has it, or every dim shifts by one.
      layers_params = self.all_gather_over_fsdp(layers_params, full_logical_partition_spec)
    input_mutables = layers_mutables
    layers_mutables = self.shard_mutables_by_stage(layers_mutables)

    def scan_body(carry, _):
      current_loop_state, current_layer_mutables = carry
      iteration = current_loop_state["loop_iteration"]
      advanced_mutables = pipeline_utils.advance_rng_state(current_layer_mutables, iteration)
      current_layer_state = nnx.State.merge(layers_params, layers_metrics, advanced_mutables)

      new_loop_state, new_layer_state = self.run_one_iteration(
          current_loop_state,
          layers_graph,
          current_layer_state,
          positions,
          segment_ids,
          deterministic,
          model_mode,
          logical_partition_spec,
      )

      _, _, new_layer_metrics, new_layer_mutables = nnx.split(
          new_layer_state, pipeline_utils.is_static_param, nnx.Intermediate, ...
      )
      return (new_loop_state, new_layer_mutables), new_layer_metrics

    if self.config.set_remat_policy_on_pipeline_iterations:
      scan_body = jax.checkpoint(
          scan_body,
          policy=self.get_pipeline_remat_policy(),
          prevent_cse=not self.config.scan_pipeline_iterations,
      )

    if self.config.scan_pipeline_iterations:
      (loop_state, final_layer_mutables), stacked_metrics = jax.lax.scan(
          scan_body, (loop_state, layers_mutables), None, length=total_iterations
      )
    else:
      current_carry = (loop_state, layers_mutables)
      metrics_history = []
      for _ in range(total_iterations):
        current_carry, step_metrics = scan_body(current_carry, None)
        metrics_history.append(step_metrics)
      loop_state, final_layer_mutables = current_carry
      stacked_metrics = jax.tree.map(lambda *xs: jnp.stack(xs), *metrics_history) if metrics_history else layers_metrics

    # Sown metrics are stacked [iterations, num_stages, ...]; keep only the (iteration, stage) pairs that ran a real
    # microbatch and reduce them per layer, laid out like the stacked layer weights.
    metric_arrays, metric_treedef, metric_is_var, metric_var_types, metric_meta = pipeline_utils.flatten_nnx_state(
        stacked_metrics
    )
    if metric_arrays:
      per_layer_arrays = pipeline_utils.reduce_sown_metrics_per_layer(
          metric_arrays,
          metric_treedef,
          self.config.num_pipeline_repeats,
          self.config.num_pipeline_microbatches,
          self.num_stages,
          self.forwarding_delay,
          squeeze_repeats=self.config.num_pipeline_repeats == 1,
      )
      stacked_metrics = pipeline_utils.unflatten_nnx_state(
          per_layer_arrays,
          metric_treedef,
          metric_is_var,
          metric_var_types,
          metric_meta,
      )

    final_layer_mutables = self.restore_mutables_sharding(final_layer_mutables, input_mutables)
    final_layer_state = nnx.State.merge(layers_params, stacked_metrics, final_layer_mutables)
    nnx.update(self.layers, final_layer_state)

    final_output = self.permute_output_micro_per_stage_dim(loop_state["state_io"])
    return jnp.reshape(
        final_output,
        (
            self.config.micro_batch_size_to_train_on,
            self.config.max_target_length,
            self.config.emb_dim,
        ),
        out_sharding=self.output_sharding,
    )


class NNXCircularPipeline(PipelineBase):
  """Implements an circular pipeline schedule with asynchronous weight prefetching.

  Circular pipelining reduces the pipeline "bubble" by interleaving multiple pipeline
  stages on the same physical devices. To hide the communication overhead of Fully
  Sharded Data Parallelism (FSDP), this module utilizes a Buffer Sliding Window (BSW)
  to prefetch and all-gather the weights for the *next* pipeline repeat while the
  *current* repeat is executing.
  """

  def get_main_vmap_func_for_iterations(self):
    """
    Returns main stage function vmapped by number of stages.
    This becomes a vmap over a single layer instance if body_instance is a single layer,
    else a set of layers if body_instance is a set of layers.
    """

    def func_to_vmap(
        graph,
        state,
        stages_inputs,
        stages_segment_ids,
        stages_positions,
        deterministic,
        model_mode,
    ):
      module = nnx.merge(graph, state)
      out = module(
          stages_inputs,
          stages_segment_ids,
          stages_positions,
          deterministic,
          model_mode,
      )
      _, _, updated_metrics, updated_mutables = nnx.split(module, pipeline_utils.is_static_param, nnx.Intermediate, ...)
      return out, (updated_metrics, updated_mutables)

    return self._vmap_over_stages(func_to_vmap, out_axes=(0, (0, 0)))

  def gather_microbatch_inputs_vmap(self, xs, ids, ids_dim):
    """Slices out the specific sequence inputs (e.g., positions, segments) for the current microbatch."""

    if xs is None:
      return None

    xs = jnp.asarray(xs)
    ndim = xs.ndim
    if self.config.shard_mode == ShardMode.EXPLICIT:
      return self._explicit_stage_gather(xs, ids, ids_dim)

    def _gather_one(x, i):
      idx = tuple(i if d == ids_dim else slice(None) for d in range(ndim))
      return x.at[idx].get()

    return jax.vmap(_gather_one, in_axes=(None, 0), out_axes=ids_dim)(xs, ids)

  def gather_weights_across_stages_vmap(self, weights_state, repeat_ids, repeat_dim_in_weights, stages_dim_in_weights):
    """Uses jax.vmap to dynamically slice and gather weights for specific pipeline repeats."""

    def _gather_repeat_leaf(w_leaf, rep_id):
      if w_leaf is None:
        return None
      return jnp.squeeze(
          jax.lax.dynamic_slice_in_dim(w_leaf, rep_id, 1, axis=repeat_dim_in_weights),
          axis=repeat_dim_in_weights,
      )

    vmap_gather = jax.vmap(_gather_repeat_leaf, in_axes=(stages_dim_in_weights, 0), out_axes=0)
    return jax.tree.map(
        lambda w: vmap_gather(w, repeat_ids) if w is not None else None,
        weights_state,
    )

  def from_all_variables_to_repeat_weights(self, weights_state, loop_iteration):
    """Gathers weights corresponding to the repeat IDs for current iteration."""
    if self.config.num_pipeline_repeats == 1:
      return weights_state

    _, repeat_ids = self.get_microbatch_and_repeat_ids(loop_iteration)

    return self.gather_weights_across_stages_vmap(
        weights_state,
        repeat_ids=repeat_ids,
        repeat_dim_in_weights=0,
        stages_dim_in_weights=1,
    )

  def from_repeat_weights_to_bsw(
      self,
      repeat_weights,
      physical_partition_spec,
      axes_to_gather=("fsdp", "fsdp_transpose", "context", "expert"),
      # TODO (chengnuojin) set use_shardmap=true after JAX >= 10.0.0 and use all_gather(..., to='invarying')
      use_shardmap=False,  # using shardmap produces additional reduce-scatter in backward pass
  ):
    """Executes the FSDP-like all-gathers to fully materialize a block of weights for the BSW."""
    # Cast before the gather: halves the all-gather bytes, the BSW memory and its gradient accumulators.
    repeat_weights = self.cast_bsw_params(repeat_weights)
    axes_to_remove = ["fsdp", "fsdp_transpose", "context"]
    if physical_partition_spec is not None:
      bsw_partition_specs = pipeline_utils.derive_stage_weight_partition_specs(physical_partition_spec, axes_to_remove)
    else:
      bsw_partition_specs = None

    def _from_repeat_weights_to_bsw_shardmap(
        repeat_weights,
        physical_partition_spec,
        axes_to_gather,
    ):
      repeat_weights_partition_specs = jax.tree.map(
          lambda p: P(*p[1:]) if isinstance(p, P) else p,
          physical_partition_spec,
          is_leaf=pipeline_utils.is_spec_leaf,
      )

      # Dynamically gather the index pytrees for all specified axes
      axis_indices_dict = {
          axis: pipeline_utils.get_mesh_axis_dim_indices(physical_partition_spec, axis) for axis in axes_to_gather
      }

      axis_names = list(axis_indices_dict.keys())
      axis_pytrees = list(axis_indices_dict.values())

      def should_skip_gather(axis_name, path_keys):
        """Defines specific rule-based exceptions for gathering certain axes."""
        if axis_name == "expert" and any(name in path_keys for name in pipeline_utils.ROUTED_MOE_MODULE_NAMES):
          return True
        # Add more exclusion rules for other axes here if needed in the future
        return False

      weights_treedef = jax.tree.structure(repeat_weights)
      partition_spec_treedef = jax.tree.structure(repeat_weights_partition_specs, is_leaf=pipeline_utils.is_spec_leaf)
      weights_leaves = jax.tree.leaves(repeat_weights)
      assert partition_spec_treedef.num_leaves == len(weights_leaves), (
          f"repeat_weights/spec leaf count mismatch: specs={partition_spec_treedef.num_leaves}, "
          f"weights={len(weights_leaves)}"
      )
      raw_weights = partition_spec_treedef.unflatten(weights_leaves)

      @jax.shard_map(
          mesh=self.mesh,
          in_specs=(repeat_weights_partition_specs, None),
          out_specs=bsw_partition_specs,
          check_vma=False,
      )
      def _shard_map_gather_weights(sharded_weights, indices_pytrees_list):

        # Renamed to clarify we are gathering a single tensor iteratively along requested axes
        def _gather_tensor_along_axes(path, x, *indices):
          path_keys = [str(getattr(p, "key", getattr(p, "name", p))) for p in path]

          # Iterate through the provided axes and their corresponding indices
          for axis_name, axis_idx in zip(axis_names, indices):
            if axis_idx >= 0 and not should_skip_gather(axis_name, path_keys):
              x = jax.lax.all_gather(x, axis_name=axis_name, axis=axis_idx - 1, tiled=True)
          return x

        return jax.tree_util.tree_map_with_path(_gather_tensor_along_axes, sharded_weights, *indices_pytrees_list)

      raw_bsw = _shard_map_gather_weights(raw_weights, axis_pytrees)
      return weights_treedef.unflatten(jax.tree.leaves(raw_bsw))

    def _from_repeat_weights_to_bsw_hint(repeat_weights):
      def _apply_sharding_hint(weight, pspec):
        if pspec is None or weight is None:
          return weight
        sharding_name = NamedSharding(self.mesh, pspec)
        raw_arr = weight.get_value() if isinstance(weight, nnx.Variable) else weight
        if not isinstance(raw_arr, jax.core.Tracer) and self.config.shard_mode == ShardMode.AUTO:
          sharded_arr = jax.device_put(raw_arr, sharding_name)
          return weight.replace(value=sharded_arr) if isinstance(weight, nnx.Variable) else sharded_arr
        return maybe_shard_with_name(
            weight,
            sharding_name,
            shard_mode=self.config.shard_mode,
            debug_sharding=self.config.debug_sharding,
            extra_stack_level=0,
        )

      spec_leaves = jax.tree_util.tree_leaves(bsw_partition_specs, is_leaf=pipeline_utils.is_spec_leaf)
      spec_leaves = self._tag_bsw_specs(spec_leaves, repeat_weights)
      spec_iter = iter(spec_leaves)
      return jax.tree.map(lambda w: _apply_sharding_hint(w, next(spec_iter)), repeat_weights)

    if bsw_partition_specs is None:
      return repeat_weights

    if use_shardmap:
      return _from_repeat_weights_to_bsw_shardmap(repeat_weights, physical_partition_spec, axes_to_gather=axes_to_gather)
    return _from_repeat_weights_to_bsw_hint(repeat_weights)

  def _tag_bsw_specs(self, spec_leaves, repeat_weights):
    """With pipeline_unreduced_weight_grads, tags the BSW specs of the differentiable weights `reduced`.

    Only float nnx.Param leaves are tagged: the non-differentiated state staged alongside them (MoEBiasVar routing
    bias, FP8 amax history) mixes with activations in ways a reduced operand may not.
    """
    if not self.weight_grad_reduced_axes:
      return spec_leaves
    variables = jax.tree.leaves(repeat_weights, is_leaf=lambda x: isinstance(x, nnx.Variable))
    assert len(variables) == len(spec_leaves), (len(variables), len(spec_leaves))
    return [
        pipeline_utils.tag_weight_grad_reduced(pspec, self.weight_grad_reduced_axes)
        if isinstance(v, nnx.Param) and jnp.issubdtype(v.get_value().dtype, jnp.floating)
        else pspec
        for pspec, v in zip(spec_leaves, variables)
    ]

  def cast_bsw_params(self, weights):
    """With `pipeline_bsw_in_compute_dtype`, returns `weights` with float nnx.Param leaves cast to `config.dtype`.

    The layers cast their weights to the compute dtype anyway, so this mostly changes the precision of the BSW
    gradient accumulation (summed over the microbatches of a repeat in `config.dtype` instead of `weight_dtype`).
    Non-differentiated static state (MoEBiasVar routing bias, FP8 amax history) keeps its dtype.
    """
    if not self.config.pipeline_bsw_in_compute_dtype:
      return weights
    compute_dtype = jnp.dtype(self.config.dtype)

    def _cast(v):
      if isinstance(v, nnx.Param) and jnp.issubdtype(v.get_value().dtype, jnp.floating):
        return v.replace(v.get_value().astype(compute_dtype))
      return v

    return jax.tree.map(_cast, weights, is_leaf=lambda x: isinstance(x, nnx.Variable))

  def weight_prefetching(self, weights_state, physical_partition_spec, loop_iteration):
    """All-gathers (over FSDP) the weights of repeat `loop_iteration // num_microbatches` into a BSW slot.

    Called at the start of each repeat window; the gather is issued before the repeat's microbatch loop.
    """
    # The prefetched slot must hold repeat r = loop_iteration // num_microbatches for *every* stage: inside this
    # repeat window stage s switches to repeat r once its microbatch index reaches s (forwarding_delay is 1 with
    # weight prefetching). Gathering the per-stage repeat ids of iteration `loop_iteration + num_stages - 1` (the
    # first iteration at which the last stage is in repeat r) yields exactly r for all stages; `loop_iteration + 1`
    # would hand stages >= 2 repeat r - 1, so two layers would share weights.
    next_repeat_weights = self.from_all_variables_to_repeat_weights(
        weights_state,
        loop_iteration + self.iterations_to_complete_first_microbatch_one_repeat(),
    )
    return self.from_repeat_weights_to_bsw(next_repeat_weights, physical_partition_spec)

  def fetch_active_stage_weights(self, bsw, loop_iteration, physical_partition_spec=None):
    """The module fetches the actively prefetched weights
    from the Buffer Sliding Window to avoid mid-iteration FSDP all-gathers.
    """
    return self.get_current_weights_from_bsw(bsw, loop_iteration, physical_partition_spec)

  def get_current_weights_from_bsw(self, bsw, loop_iteration, physical_partition_spec):
    """Pulls the fully gathered parameters for the current repeat from the BSW dual-buffer."""

    if bsw[0] is bsw[1]:
      treedef = jax.tree.structure(bsw[0])
      leaves = jax.tree.leaves(bsw[0])
      return treedef.unflatten(leaves)

    # Must match the BSW layout produced by `from_repeat_weights_to_bsw` (same axes removed; `physical_partition_spec`
    # here already lacks the repeat dim), otherwise the select reshards every iteration (e.g. re-gathers non-MoE
    # weights over 'expert' and collective-permutes cp-as-ep expert weights).
    bsw_partition_specs = (
        jax.tree_util.tree_map_with_path(
            lambda path, pps: pipeline_utils.remove_gathered_mesh_axes(
                pps,
                pipeline_utils.is_routed_moe_path(path),
                axes_to_remove=["fsdp", "fsdp_transpose", "context"],
            ),
            physical_partition_spec,
        )
        if physical_partition_spec is not None
        else None
    )
    _, repeat_ids = self.get_microbatch_and_repeat_ids(loop_iteration)
    stage0_repeat_id = jnp.maximum(loop_iteration, 0) // self.config.num_pipeline_microbatches

    # With pipeline_unreduced_weight_grads the slots are tagged `reduced`, and the transpose of a select inside a
    # check_vma shard_map pairs the `unreduced` cotangent with untagged zeros, which JAX rejects; the plain vmapped
    # select below differentiates cleanly. Under explicit sharding it is just as local: both slots and the output
    # share one explicit sharding.
    if bsw_partition_specs is not None and not self.weight_grad_reduced_axes:
      bsw_treedef = jax.tree.structure(bsw[0])

      partition_spec_treedef = jax.tree.structure(bsw_partition_specs, is_leaf=pipeline_utils.is_spec_leaf)
      bsw0_leaves = jax.tree.leaves(bsw[0])
      bsw1_leaves = jax.tree.leaves(bsw[1])
      assert bsw_treedef == jax.tree.structure(
          bsw[1]
      ), "BSW half-tree structure mismatch: bsw[0] and bsw[1] must be structurally identical but differ."
      assert partition_spec_treedef.num_leaves == len(bsw0_leaves) == len(bsw1_leaves), (
          f"BSW/spec leaf count mismatch: specs={partition_spec_treedef.num_leaves}, "
          f"bsw0={len(bsw0_leaves)}, bsw1={len(bsw1_leaves)}"
      )
      raw_bsw_0 = partition_spec_treedef.unflatten(bsw0_leaves)
      raw_bsw_1 = partition_spec_treedef.unflatten(bsw1_leaves)

      # stage0_repeat_id is an argument, not a closure: shard_map cannot close over explicitly sharded values.
      @jax.shard_map(
          mesh=self.mesh,
          in_specs=((bsw_partition_specs, bsw_partition_specs), P(), P("stage")),
          out_specs=bsw_partition_specs,
          check_vma=True,
      )
      def select_weights_from_bsw(bsw_inner, stage0_repeat, repeat_id):
        return jax.tree.map(
            lambda first_slot, second_slot: jax.lax.select(repeat_id[0] == stage0_repeat, second_slot, first_slot),
            bsw_inner[0],
            bsw_inner[1],
        )

      raw_weights = select_weights_from_bsw((raw_bsw_0, raw_bsw_1), stage0_repeat_id, repeat_ids)
      weights = bsw_treedef.unflatten(jax.tree.leaves(raw_weights))
    else:

      def select_weights_from_bsw(bsw_inner, repeat_id):
        return jax.tree.map(
            lambda first_slot, second_slot: jax.lax.select(repeat_id == stage0_repeat_id, second_slot, first_slot)
            if first_slot is not None
            else None,
            bsw_inner[0],
            bsw_inner[1],
        )

      weights = jax.vmap(select_weights_from_bsw, in_axes=((0, 0), 0), out_axes=0)(bsw, repeat_ids)

    return weights

  def run_one_iteration(
      self,
      loop_state,
      bsw,
      pipeline_weights_graph,
      layers_metrics,
      current_layer_mutables,
      positions,
      segment_ids,
      deterministic,
      model_mode,
      logical_partition_spec=None,
  ):
    """Run one loop iteration - gets weights and inputs for each stage, run the stages in parallel,
    and update the loop state.

    Args:
      loop_state: Dictionary containing the current state of the pipeline (state_io, shift, etc.)
      positions: Positional encodings.
      segment_ids: Segment IDs for packed sequences.
      deterministic: Boolean indicating if execution should be deterministic (e.g. for dropout).
      model_mode: Current model mode (train/predict).
      logical_partition_spec: Logical partition specification for weights.
    """
    state_io = loop_state["state_io"]
    shift = loop_state["shift"]
    circ_storage = loop_state["circ_storage"]
    loop_iteration = loop_state["loop_iteration"]

    microbatch_ids, _ = self.get_microbatch_and_repeat_ids(loop_iteration)
    physical_partition_spec = logical_to_mesh(logical_partition_spec, self.mesh, rules=self.config.logical_axis_rules)

    stages_inputs = self.get_iteration_inputs(loop_iteration, state_io, circ_storage, shift)
    stages_inputs = jax.ad_checkpoint.checkpoint_name(stages_inputs, "iteration_input")

    stages_positions = self.gather_microbatch_inputs_vmap(positions, microbatch_ids, 0) if positions is not None else None
    stages_segment_ids = (
        self.gather_microbatch_inputs_vmap(segment_ids, microbatch_ids, 0) if segment_ids is not None else None
    )

    vmap_func = self.get_main_vmap_func_for_iterations()

    # 1. Fetch params from BSW (params-only, tree matches physical_partition_spec)
    stage_params = self.fetch_active_stage_weights(
        bsw,
        loop_iteration,
        physical_partition_spec=physical_partition_spec,
    )

    # 2. Gather non-params (metrics, mutables) for current repeat directly
    _, repeat_ids = self.get_microbatch_and_repeat_ids(loop_iteration)
    if self.config.num_pipeline_repeats > 1:
      stage_metrics = self.gather_weights_across_stages_vmap(
          layers_metrics,
          repeat_ids=repeat_ids,
          repeat_dim_in_weights=0,
          stages_dim_in_weights=1,
      )
      stage_mutables = self.gather_weights_across_stages_vmap(
          current_layer_mutables,
          repeat_ids=repeat_ids,
          repeat_dim_in_weights=0,
          stages_dim_in_weights=1,
      )
    else:
      stage_metrics = self._stamp_at_current_trace(layers_metrics)
      stage_mutables = current_layer_mutables

    # 3. Merge into full state for forward pass
    stage_weights_state = nnx.State.merge(stage_params, stage_metrics, stage_mutables)

    stages_output, (updated_stage_metrics, updated_stage_mutables) = vmap_func(
        pipeline_weights_graph,
        stage_weights_state,
        stages_inputs,
        stages_segment_ids,
        stages_positions,
        deterministic,
        model_mode,
    )

    if isinstance(stages_output, tuple):
      stages_output = stages_output[0]

    # Scatter-back: only update mutables (params handled by AD/gradient, metrics returned directly)
    if self.config.num_pipeline_repeats > 1:

      def _scatter_update_mutables(full_tree, updated_tree):
        if full_tree is None or updated_tree is None:
          return full_tree

        def _update_one_stage(full_slice, updated_slice, repeat_id):
          return jax.lax.dynamic_update_slice_in_dim(full_slice, jnp.expand_dims(updated_slice, 0), repeat_id, axis=0)

        sharded_repeat_ids = self.shard_dim_by_stages(repeat_ids, 0, physical_partition_spec=None)
        scattered = jax.vmap(_update_one_stage, in_axes=(1, 0, 0), out_axes=1)(
            full_tree, updated_tree, sharded_repeat_ids
        )
        return self.shard_dim_by_stages(scattered, 1, physical_partition_spec=None, is_stage_weight=False)

      new_mutables_state = jax.tree.map(_scatter_update_mutables, current_layer_mutables, updated_stage_mutables)
      new_layer_state = nnx.State.merge(updated_stage_metrics, new_mutables_state)
    else:
      new_layer_state = nnx.State.merge(updated_stage_metrics, updated_stage_mutables)

    new_state = self.get_new_loop_state(stages_output, loop_state)
    return new_state, new_layer_state

  def __call__(
      self,
      inputs: jnp.ndarray,
      segment_ids: jnp.ndarray,
      positions: jnp.ndarray,
      deterministic: bool,
      model_mode=MODEL_MODE_TRAIN,
      logical_partition_spec=None,
  ) -> jnp.ndarray:
    """Entry point for the Circular Pipeline Module. Sets up microbatch schedules and executes scans."""

    inputs = inputs.reshape(
        (
            self.config.num_pipeline_microbatches,
            self.pipeline_microbatch_size,
            self.config.max_target_length,
            self.config.emb_dim,
        ),
        out_sharding=self.input_sharding,
    )

    ag_sharding = jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec(None, None))
    if positions is not None:
      positions = self._maybe_shard_with_name(positions, ag_sharding).reshape(
          (
              self.config.num_pipeline_microbatches,
              self.pipeline_microbatch_size,
              self.config.max_target_length,
          )
      )
    if segment_ids is not None:
      segment_ids = self._maybe_shard_with_name(segment_ids, ag_sharding).reshape(
          (
              self.config.num_pipeline_microbatches,
              self.pipeline_microbatch_size,
              self.config.max_target_length,
          )
      )

    loop_state = self.init_states(inputs)

    if is_linen_initializing():
      return jnp.zeros(
          (
              self.config.micro_batch_size_to_train_on,
              self.config.max_target_length,
              self.config.emb_dim,
          ),
          dtype=inputs.dtype,
      )

    # Two spec variants needed:
    # - Full spec (with circular_repeats axis) -> BSW creation
    # - Stripped logical spec (circular_repeats removed) -> BSW consumption
    physical_partition_spec_full = logical_to_mesh(
        logical_partition_spec, mesh=self.mesh, rules=self.config.logical_axis_rules
    )
    logical_partition_spec_stripped = pipeline_utils.strip_pipeline_repeat_logical_axis(logical_partition_spec)

    bubble_iterations = self.forwarding_delay * (self.num_stages - 1)
    num_microbatches = self.config.num_pipeline_microbatches
    num_repeats = self.config.num_pipeline_repeats
    remat_policy = self.get_pipeline_remat_policy()

    layers_graph, layers_state = nnx.split(self.layers)

    def is_lp(x):
      return isinstance(x, nn.spmd.LogicallyPartitioned)

    def unbox_val(x):
      return x.value if is_lp(x) else x

    layers_state = jax.tree.map(unbox_val, layers_state, is_leaf=is_lp)

    _, layers_params, layers_metrics, layers_mutables = nnx.split(
        layers_state, pipeline_utils.is_static_param, nnx.Intermediate, ...
    )

    # Validate: layers_mutables should contain ONLY RngState variables
    assert all(
        isinstance(v, nnx.RngState)
        for v in jax.tree.leaves(layers_mutables, is_leaf=lambda x: isinstance(x, nnx.Variable))
        if isinstance(v, nnx.Variable)
    ), (
        "Non-RngState variable found in layers_mutables catch-all partition. "
        "Only RngState variables (RngKey/RngCount) should be present."
    )
    input_mutables = layers_mutables
    layers_mutables = self.shard_mutables_by_stage(layers_mutables)

    # Pre-capture Python config values needed inside the stage function.
    scan_pipeline_iterations_enabled = self.config.scan_pipeline_iterations
    # pipeline_bsw_phase_split: within a repeat window stage s reads BSW slot 0 (previous repeat) only while its
    # microbatch index j < forwarding_delay * s, so from j = bubble_iterations on every stage reads slot 1: run the
    # window as a mixed phase (per-iteration slot select) followed by a single-slot phase (no select copy of the
    # weights, one gradient accumulator). The bubble iterations (both slots = last repeat) are single-slot too.
    use_phase_split = self.config.pipeline_bsw_phase_split
    num_mixed_iterations = min(num_microbatches, bubble_iterations)
    use_shifted_bsw = use_phase_split and (0 < num_mixed_iterations < num_microbatches)
    # pipeline_bsw_no_carry: do not carry the gathered slot across repeats; re-gather the previous repeat's weights at
    # the start of each repeat instead. The repeat-scan carry is saved per repeat for the backward pass, i.e. the
    # carried BSW is stacked num_repeats times in HBM (7 x 2.8 GB of expert weights per device for DSv3); re-gathering
    # costs one extra FSDP all-gather per repeat (and a reduce-scatter in the backward pass).
    bsw_no_carry = self.config.pipeline_bsw_no_carry

    # ---- Flatten all NNX state into indexed arrays for Linen scope ----
    #
    # Each NNX state partition is flattened to (arrays[], keys[], treedef, metadata).
    # The arrays go into Linen collections; the metadata (treedef, is_var_flags, etc.)
    # stays as Python objects (never enters JAX trace).

    # Params -> 'params' collection (broadcast -- loop-invariant)
    param_arrays, param_treedef, param_is_var, param_var_types, param_meta = pipeline_utils.flatten_nnx_state(
        layers_params
    )
    param_keys = [f"p{i}" for i in range(len(param_arrays))]

    # Mutables -> 'carry_state' collection (carried through scan iterations)
    (
        mutables_arrays,
        mutables_treedef,
        mutables_is_var,
        mutables_var_types,
        mutables_meta,
    ) = pipeline_utils.flatten_nnx_state(layers_mutables)
    mutables_keys = [f"m{i}" for i in range(len(mutables_arrays))]

    # Metrics -> 'metrics_template' collection (broadcast -- template for output structure)
    (
        metrics_arrays,
        metrics_treedef,
        metrics_is_var,
        metrics_var_types,
        metrics_meta,
    ) = pipeline_utils.flatten_nnx_state(layers_metrics)
    metrics_keys = [f"k{i}" for i in range(len(metrics_arrays))]

    # Structure of the Intermediates sown by ONE pipeline iteration (all stages, vmapped), recorded while
    # tracing inner_body / bubble_body (Python-only metadata, never a tracer). The pre-call `layers_metrics`
    # cannot be used as the output template: train/eval steps pop Intermediates before the forward pass, so
    # it is empty, and zipping the sown values against its (empty) keys silently dropped every
    # moe_lb_loss / moe_bias_updates / moe_has_overflow sown inside the pipelined layers.
    # Every iteration body (mixed / single-slot BSW phase, bubble) runs the same stage module and must sow the same
    # structure, since their per-iteration outputs are concatenated into one (iterations, stages, ...) stack.
    sown_struct = {}

    def _record_sown(new_metrics):
      arrays, treedef, is_var, var_types, meta = pipeline_utils.flatten_nnx_state(new_metrics)
      if "treedef" in sown_struct:
        assert (
            sown_struct["treedef"] == treedef
        ), f"Iteration bodies sowed different: {sown_struct['treedef']} vs {treedef}"
      sown_struct.update(treedef=treedef, is_var=is_var, var_types=var_types, meta=meta)
      return pipeline_utils.arrays_to_linen_collection(arrays, [f"k{i}" for i in range(len(arrays))])

    # Input arrays -> 'broadcast_inputs' collection (broadcast -- loop-invariant)
    input_arrays = []
    input_keys = []
    if positions is not None:
      input_arrays.append(positions)
      input_keys.append("positions")
    if segment_ids is not None:
      input_arrays.append(segment_ids)
      input_keys.append("segment_ids")

    # ---- Non-pytree context: replaces `self` in closures ----
    # NNX modules are JAX pytrees. Capturing `self` in lift.scan body leaks
    # JIT-level tracers from self.layers. _PipelineContext holds bound methods
    # only — NOT a JAX pytree, invisible to JAX tracing.
    ctx = pipeline_utils.PipelineContext(self)

    # ---- BSW mutable ref (closure, NOT carry -- carry would OOM) ----
    bsw_ref = [None]

    # The carried w_curr is stop_gradient(w_next) of the previous repeat. Binding it back to the params applies the
    # VJP of its weight_prefetching where it is consumed (in place, as a reduce-scatter into d_params) instead of
    # propagating d_w_curr through the repeat-scan carry. Also used for the drain, which reads the final carry.
    @jax.custom_vjp
    def _bind_carried_w_curr(w_c, p, curr_iter_arg):
      del p, curr_iter_arg
      return w_c

    def _bind_carried_w_curr_fwd(w_c, p, curr_iter_arg):
      return w_c, (p, curr_iter_arg)

    def _bind_carried_w_curr_bwd(res, g):
      p, curr_iter_arg = res
      _, vjp_fn = jax.vjp(
          lambda p_in: ctx.weight_prefetching(p_in, physical_partition_spec_full, curr_iter_arg),
          p,
      )
      (d_p,) = vjp_fn(g)
      return None, d_p, None

    _bind_carried_w_curr.defvjp(_bind_carried_w_curr_fwd, _bind_carried_w_curr_bwd)

    def _stage_fn_for_scope(scope, carry):
      """One repeat: prefetch w_next, run microbatch scan, return updated carry.

      All JAX arrays read from scope. No NNX module accessed.
      """
      loop_state_carry, w_curr = carry

      # ---- Read ALL JAX arrays from scope ----

      # Read params from scope (broadcast -- isolated by _partial_pack)
      local_param_arrays = [scope.get_variable("params", key) for key in param_keys]
      local_layers_params = pipeline_utils.unflatten_nnx_state(
          local_param_arrays,
          param_treedef,
          param_is_var,
          param_var_types,
          param_meta,
      )

      # Read broadcast inputs from scope
      local_positions = scope.get_variable("broadcast_inputs", "positions") if "positions" in input_keys else None
      local_segment_ids = scope.get_variable("broadcast_inputs", "segment_ids") if "segment_ids" in input_keys else None

      # Read metrics template from scope (needed for gather_weights_across_stages_vmap)
      local_metrics_arrays = [scope.get_variable("metrics_template", key) for key in metrics_keys]
      local_layers_metrics = pipeline_utils.unflatten_nnx_state(
          local_metrics_arrays,
          metrics_treedef,
          metrics_is_var,
          metrics_var_types,
          metrics_meta,
      )

      # Read mutables from scope (carried across repeats by lift.scan)
      cur_mutables_arrays = [scope.get_variable("carry_state", key) for key in mutables_keys]
      current_layer_mutables = pipeline_utils.unflatten_nnx_state(
          cur_mutables_arrays,
          mutables_treedef,
          mutables_is_var,
          mutables_var_types,
          mutables_meta,
      )

      @jax.custom_vjp
      def _run_iter_local(
          loop_state_arg,
          bsw_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        return _run_iter_local_fwd(
            loop_state_arg,
            bsw_arg,
            mutables_arg,
            metrics_arg,
            positions_arg,
            segment_ids_arg,
        )[0]

      def _run_iter_local_fwd(
          loop_state_arg,
          bsw_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        def _run(loop_state, bsw):
          return ctx.run_one_iteration(
              loop_state,
              bsw,
              layers_graph,
              metrics_arg,
              mutables_arg,
              positions_arg,
              segment_ids_arg,
              deterministic,
              model_mode,
              logical_partition_spec_stripped,
          )

        _run_remat = jax.remat(_run, policy=remat_policy)
        (new_loop_state, new_layer_state), vjp_fn = jax.vjp(_run_remat, loop_state_arg, bsw_arg)
        return (new_loop_state, new_layer_state), vjp_fn

      def _run_iter_local_bwd(vjp_fn, output_grads):
        output_grad_loop_state, output_grad_layer_state = output_grads
        input_grad_loop_state, input_grad_bsw = vjp_fn((output_grad_loop_state, output_grad_layer_state))
        # Mutables, metrics, positions, segment_ids have no gradient (stop_gradient or non-differentiable).
        return input_grad_loop_state, input_grad_bsw, None, None, None, None

      _run_iter_local.defvjp(_run_iter_local_fwd, _run_iter_local_bwd)

      # Single-slot variant: every stage reads the same BSW slot, so run_one_iteration takes the `bsw[0] is bsw[1]`
      # fast path (no per-iteration select that materializes a copy of the weights) and the weight cotangent is
      # accumulated into one buffer instead of two select-masked ones.
      @jax.custom_vjp
      def _run_iter_single(
          loop_state_arg,
          w_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        return _run_iter_single_fwd(
            loop_state_arg,
            w_arg,
            mutables_arg,
            metrics_arg,
            positions_arg,
            segment_ids_arg,
        )[0]

      def _run_iter_single_fwd(
          loop_state_arg,
          w_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        def _run(loop_state, w):
          return ctx.run_one_iteration(
              loop_state,
              (w, w),
              layers_graph,
              metrics_arg,
              mutables_arg,
              positions_arg,
              segment_ids_arg,
              deterministic,
              model_mode,
              logical_partition_spec_stripped,
          )

        _run_remat = jax.remat(_run, policy=remat_policy)
        (new_loop_state, new_layer_state), vjp_fn = jax.vjp(_run_remat, loop_state_arg, w_arg)
        return (new_loop_state, new_layer_state), vjp_fn

      def _run_iter_single_bwd(vjp_fn, output_grads):
        input_grad_loop_state, input_grad_w = vjp_fn(output_grads)
        return input_grad_loop_state, input_grad_w, None, None, None, None

      _run_iter_single.defvjp(_run_iter_single_fwd, _run_iter_single_bwd)

      # ---- Level 2 custom_vjp: wraps the entire microbatch scan ----
      # Matches Linen's run_pipeline_microbatches_custom.
      # Purpose: explicit d+g gradient accumulation for BSW weights.
      # Without this, JAX keeps 3 copies (weights + grads + accumulators).
      # With this, gradients accumulate in-place (2 copies).
      #
      # All args are explicit (no closure captures of JAX arrays).

      @jax.custom_vjp
      def _run_microbatches(
          loop_state_arg,
          bsw_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        return _run_microbatches_fwd(
            loop_state_arg,
            bsw_arg,
            mutables_arg,
            metrics_arg,
            positions_arg,
            segment_ids_arg,
        )[0]

      def _run_microbatches_fwd(
          loop_state_arg,
          bsw_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        # vjp over the scan to get scan_vjp_fn
        def scan_fn(scan_loop_state, scan_bsw):
          # inner_body MUST use scan_bsw (positional arg), NOT bsw_arg (closure).
          # jax.vjp tracks gradients through positional args only.
          # Using bsw_arg (closure) would make d_bsw = 0 → lost gradients.
          def inner_body(inner_carry, _):
            loop_state, mutables = inner_carry
            mutables = jax.lax.stop_gradient(mutables)
            inner_microbatch_iteration = loop_state["loop_iteration"]
            advanced_mutables = pipeline_utils.advance_rng_state(mutables, inner_microbatch_iteration)
            new_loop_state, new_layer_state = _run_iter_local(
                loop_state,
                scan_bsw,
                advanced_mutables,
                metrics_arg,
                positions_arg,
                segment_ids_arg,
            )
            _, _, new_metrics, new_mutables = nnx.split(
                new_layer_state,
                pipeline_utils.is_static_param,
                nnx.Intermediate,
                ...,
            )
            return (new_loop_state, new_mutables), _record_sown(new_metrics)

          def single_slot_body(inner_carry, _):
            loop_state, mutables = inner_carry
            mutables = jax.lax.stop_gradient(mutables)
            advanced_mutables = pipeline_utils.advance_rng_state(mutables, loop_state["loop_iteration"])
            single_slot_w = scan_bsw[0] if use_shifted_bsw else scan_bsw[1]
            new_loop_state, new_layer_state = _run_iter_single(
                loop_state,
                single_slot_w,
                advanced_mutables,
                metrics_arg,
                positions_arg,
                segment_ids_arg,
            )
            _, _, new_metrics, new_mutables = nnx.split(
                new_layer_state,
                pipeline_utils.is_static_param,
                nnx.Intermediate,
                ...,
            )
            return (new_loop_state, new_mutables), _record_sown(new_metrics)

          # Iterations [0, num_mixed) of the window run the two-slot body, the
          # rest the single-slot body. When use_shifted_bsw is enabled, the 3
          # prologue iterations [0, num_mixed) run before the repeat scan, so
          # each repeat window starts at iteration 4*r + num_mixed and runs the
          # single-slot phase FIRST (on scan_bsw[0] = w_curr, independent of
          # w_next) followed by the two-slot phase (on (w_curr, w_next)),
          # allowing w_next's FSDP all-gather in fwd and d_w_next's
          # reduce-scatter in bwd to overlap with the single-slot phase compute.
          num_mixed = num_mixed_iterations if use_phase_split else num_microbatches
          num_single = num_microbatches - num_mixed
          if use_shifted_bsw:
            phases = (
                (single_slot_body, num_single),
                (inner_body, num_mixed),
            )
          else:
            phases = (
                (inner_body, num_mixed),
                (single_slot_body, num_single),
            )
          if scan_pipeline_iterations_enabled:
            carry = (scan_loop_state, mutables_arg)
            phase_metrics = []
            for body, length in phases:
              if length > 0:
                carry, phase_met = jax.lax.scan(body, carry, None, length=length)
                phase_metrics.append(phase_met)
            final_loop_state, final_mutables = carry
            if len(phase_metrics) == 1:
              metrics = phase_metrics[0]
            else:
              metrics = jax.tree.map(
                  lambda *xs: jnp.concatenate(xs, axis=0),
                  phase_metrics[0],
                  *phase_metrics[1:],
              )
          else:
            carry = (scan_loop_state, mutables_arg)
            metrics_list = []
            for j in range(num_microbatches):
              if use_shifted_bsw:
                step_fn = single_slot_body if j < num_single else inner_body
              else:
                step_fn = inner_body if j < num_mixed else single_slot_body
              carry, step_met = step_fn(carry, None)
              metrics_list.append(step_met)
            final_loop_state, final_mutables = carry
            metrics_arrays_local, _, _, _, _ = pipeline_utils.flatten_nnx_state(metrics_arg)
            fallback_met = pipeline_utils.arrays_to_linen_collection(metrics_arrays_local, metrics_keys)
            metrics = jax.tree.map(lambda *xs: jnp.stack(xs), *metrics_list) if metrics_list else fallback_met
          return (final_loop_state, final_mutables), metrics

        scan_output, scan_vjp_fn = jax.vjp(
            scan_fn,
            loop_state_arg,
            bsw_arg,
        )
        (final_loop_state, final_mutables), metrics = scan_output

        return (
            (final_loop_state, final_mutables, bsw_arg),
            metrics,
        ), scan_vjp_fn

      def _run_microbatches_bwd(scan_vjp_fn, output_grads):
        output_grad_loop_state_mutables_bubblesw, output_grad_metrics = output_grads
        output_grad_loop_state, output_grad_mutables, output_grad_bsw = output_grad_loop_state_mutables_bubblesw
        # Backprop through the microbatch scan.
        input_grad_loop_state, input_grad_bsw = scan_vjp_fn(
            (
                (output_grad_loop_state, output_grad_mutables),
                output_grad_metrics,
            )
        )
        # Accumulate the scan-computed BSW gradient onto the direct output gradient
        # (the "d + g" gradient-accumulation pattern: input_grad + output_grad).
        input_grad_bsw = jax.tree.map(
            lambda accumulated, incoming: accumulated + incoming if hasattr(accumulated, "shape") else accumulated,
            input_grad_bsw,
            output_grad_bsw,
        )
        return input_grad_loop_state, input_grad_bsw, None, None, None, None

      _run_microbatches.defvjp(_run_microbatches_fwd, _run_microbatches_bwd)

      # ---- Level 3 custom_vjp: wraps weight prefetching + microbatch scan ----
      # Matches Linen's execute_pipeline_stage_pure.
      # Purpose: use jax.linear_transpose for weight_prefetching backward
      # (reduce-scatter dual of all-gather), avoiding storing forward intermediates.

      @jax.custom_vjp
      def _execute_stage(
          loop_state_arg,
          w_curr_arg,
          params_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        return _execute_stage_fwd(
            loop_state_arg,
            w_curr_arg,
            params_arg,
            mutables_arg,
            metrics_arg,
            positions_arg,
            segment_ids_arg,
        )[0]

      def _execute_stage_fwd(
          loop_state_arg,
          w_curr_arg,
          params_arg,
          mutables_arg,
          metrics_arg,
          positions_arg,
          segment_ids_arg,
      ):
        # vjp over the FULL stage: weight_prefetching + microbatch scan.
        # Auto-diff handles weight_prefetching backward (reduce-scatter)
        # correctly — jax.linear_transpose is NOT needed.
        def _full_stage(loop_state, w_curr, params):
          iteration = loop_state["loop_iteration"]
          if use_shifted_bsw:
            curr_iter = iteration - num_mixed_iterations
            if w_curr is None:
              w_curr = ctx.weight_prefetching(params, physical_partition_spec_full, curr_iter)
            else:
              w_curr = _bind_carried_w_curr(w_curr, params, curr_iter)
            next_iter = jnp.minimum(
                iteration + num_microbatches - num_mixed_iterations,
                (num_repeats - 1) * num_microbatches,
            )
            w_next = ctx.weight_prefetching(params, physical_partition_spec_full, next_iter)
            if not bsw_no_carry:
              w_next = jax.tree.map(
                  lambda x: jax.ad_checkpoint.checkpoint_name(x, "__ residual"),
                  w_next,
              )
          else:
            w_next = ctx.weight_prefetching(params, physical_partition_spec_full, iteration)
            if w_curr is None:
              # Previous repeat's weights (repeat 0 for the first repeat, where
              # slot 0 is never selected).
              w_curr = ctx.weight_prefetching(
                  params,
                  physical_partition_spec_full,
                  iteration - num_microbatches,
              )
            else:
              w_curr = _bind_carried_w_curr(
                  w_curr,
                  params,
                  jnp.maximum(iteration - num_microbatches, 0),
              )
          bsw = (w_curr, w_next)
          (final_loop_state, final_mutables, _), metrics = _run_microbatches(
              loop_state,
              bsw,
              mutables_arg,
              metrics_arg,
              positions_arg,
              segment_ids_arg,
          )
          next_w_curr = None if bsw_no_carry else jax.lax.stop_gradient(w_next)
          return (final_loop_state, next_w_curr, final_mutables), metrics

        (result, metrics), stage_vjp_fn = jax.vjp(_full_stage, loop_state_arg, w_curr_arg, params_arg)

        return (result, metrics), stage_vjp_fn

      def _execute_stage_bwd(stage_vjp_fn, output_grads):
        # output_grads = (output_grad_stage, output_grad_metrics) where
        # output_grad_stage = (output_grad_loop_state, output_grad_w_next, output_grad_mutables).
        output_grad_stage, output_grad_metrics = output_grads

        input_grad_loop_state, input_grad_w_curr, input_grad_params = stage_vjp_fn(
            (output_grad_stage, output_grad_metrics)
        )

        return (
            input_grad_loop_state,
            input_grad_w_curr,
            input_grad_params,
            None,
            None,
            None,
            None,
        )

      _execute_stage.defvjp(_execute_stage_fwd, _execute_stage_bwd)

      # ---- Execute the stage ----
      (new_loop_state, w_next, new_layer_mutables), inner_metrics = _execute_stage(
          loop_state_carry,
          w_curr,
          local_layers_params,
          current_layer_mutables,
          local_layers_metrics,
          local_positions,
          local_segment_ids,
      )

      # ---- Write updated mutables back to scope ----
      new_mutables_arrays, _, _, _, _ = pipeline_utils.flatten_nnx_state(new_layer_mutables)
      for key, array in zip(mutables_keys, new_mutables_arrays):
        scope.put_variable("carry_state", key, array)

      # ---- Metrics returned as ys (NOT written to scope) ----
      # variable_axes has a DUMMY pass-through collection ('_pe_split_hint')
      # that is never written. Its outputs are KNOWN in partial eval, while
      # carry outputs are UNKNOWN (from custom_vjp). This known/unknown split
      # triggers _scan_partial_eval_custom to create 2 scan groups → 2 recomp pairs.
      # Metrics return as ys to avoid tainting the PE split.

      return (new_loop_state, w_next), inner_metrics

    # ---- Build lift.scan(lift.checkpoint(stage_fn)) over REPEATS ----
    if self.config.set_remat_policy_on_pipeline_iterations:
      # Matches the w_next tagged "__ residual" in _full_stage. The public policy, since jax.ad_checkpoint does not
      # export name_p.
      _save_w_next = jax.checkpoint_policies.save_only_these_names("__ residual")

      def _stage_remat_policy(prim, *args, **params):
        if _save_w_next(prim, *args, **params):
          return True
        if remat_policy is not None:
          return remat_policy(prim, *args, **params)
        return False

      checkpointed_stage = flax_lift.checkpoint(
          _stage_fn_for_scope,
          variables=True,
          rngs=True,
          prevent_cse=not self.config.scan_pipeline_iterations,
          policy=_stage_remat_policy,
      )
    else:
      checkpointed_stage = _stage_fn_for_scope

    scanned_stage = flax_lift.scan(
        checkpointed_stage,
        variable_broadcast=["params", "broadcast_inputs", "metrics_template"],
        variable_carry="carry_state",
        variable_axes={},
        split_rngs={},
        length=num_repeats,
    )

    # ---- Execute via flax.core.apply ----
    apply_fn = flax_scope.apply(
        scanned_stage,
        mutable=["carry_state"],
    )

    def _run_bubble_phase(loop_state_in, mutables_in, w_single, length):
      bsw_ref[0] = (w_single, w_single)

      @jax.custom_vjp
      def _run_iter_bubble(
          loop_state_bubble,
          bsw_bubble,
          mutables_bubble,
          metrics_bubble,
          positions_bubble,
          segment_ids_bubble,
      ):
        return _run_iter_bubble_fwd(
            loop_state_bubble,
            bsw_bubble,
            mutables_bubble,
            metrics_bubble,
            positions_bubble,
            segment_ids_bubble,
        )[0]

      def _run_iter_bubble_fwd(
          loop_state_bubble,
          bsw_bubble,
          mutables_bubble,
          metrics_bubble,
          positions_bubble,
          segment_ids_bubble,
      ):
        def _run(loop_state, bsw):
          return ctx.run_one_iteration(
              loop_state,
              bsw,
              layers_graph,
              metrics_bubble,
              mutables_bubble,
              positions_bubble,
              segment_ids_bubble,
              deterministic,
              model_mode,
              logical_partition_spec_stripped,
          )

        if use_phase_split:
          # Both slots hold the same repeat: differentiate w.r.t. one weight
          # tree and build the pair inside the rematerialized function (remat
          # flattens its arguments, so a pair passed in would arrive as two
          # distinct tracers), so run_one_iteration sees bsw[0] is bsw[1]: no
          # per-iteration select copy, one accumulator.
          def _run_single_slot(loop_state, w):
            return _run(loop_state, (w, w))

          (new_loop_state, new_layer_state), vjp_fn = jax.vjp(
              jax.remat(_run_single_slot, policy=remat_policy),
              loop_state_bubble,
              bsw_bubble,
          )
          return (new_loop_state, new_layer_state), vjp_fn
        _run_remat = jax.remat(_run, policy=remat_policy)
        (new_loop_state, new_layer_state), vjp_fn = jax.vjp(_run_remat, loop_state_bubble, bsw_bubble)
        return (new_loop_state, new_layer_state), vjp_fn

      def _run_iter_bubble_bwd(vjp_fn, output_grads):
        output_grad_loop_state, output_grad_layer_state = output_grads
        input_grad_loop_state, input_grad_bsw = vjp_fn((output_grad_loop_state, output_grad_layer_state))
        return input_grad_loop_state, input_grad_bsw, None, None, None, None

      _run_iter_bubble.defvjp(_run_iter_bubble_fwd, _run_iter_bubble_bwd)

      def bubble_body(inner_carry, _):
        loop_state, mutables = inner_carry
        mutables = jax.lax.stop_gradient(mutables)
        current_bubble_iteration = loop_state["loop_iteration"]
        advanced_mutables = pipeline_utils.advance_rng_state(mutables, current_bubble_iteration)
        new_loop_state, new_layer_state = _run_iter_bubble(
            loop_state,
            w_single if use_phase_split else bsw_ref[0],
            advanced_mutables,
            layers_metrics,
            positions,
            segment_ids,
        )
        _, _, new_metrics, new_mutables = nnx.split(
            new_layer_state,
            pipeline_utils.is_static_param,
            nnx.Intermediate,
            ...,
        )
        return (new_loop_state, new_mutables), _record_sown(new_metrics)

      if self.config.scan_pipeline_iterations:
        return jax.lax.scan(
            bubble_body,
            (loop_state_in, mutables_in),
            None,
            length=length,
        )
      bubble_carry = (loop_state_in, mutables_in)
      bubble_metrics_list = []
      for _ in range(length):
        bubble_carry, bubble_step_metrics = bubble_body(bubble_carry, None)
        bubble_metrics_list.append(bubble_step_metrics)
      stacked_bubble_metrics = jax.tree.map(
          lambda *xs: jnp.stack(xs),
          bubble_metrics_list[0],
          *bubble_metrics_list[1:],
      )
      return bubble_carry, stacked_bubble_metrics

    prologue_metrics_raw = None
    if use_shifted_bsw:
      w_0 = self.weight_prefetching(layers_params, physical_partition_spec_full, 0)
      (loop_state, layers_mutables), prologue_metrics_raw = _run_bubble_phase(
          loop_state, layers_mutables, w_0, num_mixed_iterations
      )
      initial_w_curr = None if bsw_no_carry else jax.lax.stop_gradient(w_0)
    else:
      # Initial repeat-scan carry (slot 0 is never selected in repeat 0); dtype
      # must match from_repeat_weights_to_bsw.
      zero_params = jax.tree.map(lambda x: jnp.zeros(x.shape[1:], dtype=x.dtype), layers_params)
      if bsw_no_carry:
        initial_w_curr = None
      elif self.config.shard_mode == ShardMode.EXPLICIT:
        # The carry's type includes its sharding: lay the zeros out like the gathered slot.
        initial_w_curr = self.from_repeat_weights_to_bsw(zero_params, physical_partition_spec_full)
      else:
        initial_w_curr = self.cast_bsw_params(zero_params)

    # Prepare initial Linen variables
    init_mutables_arrays, _, _, _, _ = pipeline_utils.flatten_nnx_state(layers_mutables)
    linen_variables = {
        "params": pipeline_utils.arrays_to_linen_collection(param_arrays, param_keys),
        "broadcast_inputs": pipeline_utils.arrays_to_linen_collection(input_arrays, input_keys),
        "metrics_template": pipeline_utils.arrays_to_linen_collection(metrics_arrays, metrics_keys),
        "carry_state": pipeline_utils.arrays_to_linen_collection(init_mutables_arrays, mutables_keys),
    }

    # Run the repeat scan
    scan_result, mutated_vars = apply_fn(
        linen_variables,
        (loop_state, initial_w_curr),
    )
    # scan_result = (final_carry, stacked_ys) from lift.scan
    (loop_state, final_w_curr), repeat_metrics_raw = scan_result

    # Extract final mutables from scope
    final_carry_state = mutated_vars["carry_state"]
    final_mutables_arrays = pipeline_utils.linen_collection_to_arrays(final_carry_state, mutables_keys)
    final_layer_mutables = pipeline_utils.unflatten_nnx_state(
        final_mutables_arrays,
        mutables_treedef,
        mutables_is_var,
        mutables_var_types,
        mutables_meta,
    )

    # Extract stacked metrics (stacked over repeats by lift.scan)
    # Each repeat produces (num_microbatches, num_stages, ...) metrics from
    # inner scan; lift.scan stacks these -> (num_repeats, num_microbatches,
    # num_stages, ...)
    sown_treedef, sown_is_var, sown_var_types, sown_meta = (
        sown_struct["treedef"],
        sown_struct["is_var"],
        sown_struct["var_types"],
        sown_struct["meta"],
    )
    sown_keys = [f"k{i}" for i in range(len(sown_is_var))]
    repeat_metrics_arrays = pipeline_utils.linen_collection_to_arrays(repeat_metrics_raw, sown_keys)
    # Reshape from (num_repeats, num_microbatches, ...) -> (total, ...)
    repeat_metrics_arrays = jax.tree.map(
        lambda x: x.reshape((num_repeats * num_microbatches,) + x.shape[2:]),
        repeat_metrics_arrays,
    )

    # ---- Bubble iterations (prologue when use_shifted_bsw, else drain) ----
    if use_shifted_bsw:
      prologue_metrics_arrays = pipeline_utils.linen_collection_to_arrays(prologue_metrics_raw, sown_keys)
      stacked_metrics_arrays = jax.tree.map(
          lambda prologue_leaf, repeat_leaf: jnp.concatenate([prologue_leaf, repeat_leaf], axis=0),
          prologue_metrics_arrays,
          repeat_metrics_arrays,
      )
    elif bubble_iterations > 0:
      last_repeat_iteration = (num_repeats - 1) * num_microbatches
      if bsw_no_carry:
        final_w_curr = self.weight_prefetching(
            layers_params,
            physical_partition_spec_full,
            last_repeat_iteration,
        )
      else:
        # The final carry is stop_gradient'ed: bind it so the drain's weight gradient reaches the params.
        final_w_curr = _bind_carried_w_curr(
            final_w_curr,
            layers_params,
            jnp.asarray(last_repeat_iteration, dtype=jnp.int32),
        )
      (loop_state, final_layer_mutables), bubble_metrics_raw = _run_bubble_phase(
          loop_state, final_layer_mutables, final_w_curr, bubble_iterations
      )
      bubble_metrics_arrays = pipeline_utils.linen_collection_to_arrays(bubble_metrics_raw, sown_keys)
      # (num_iterations, num_stages, ...), num_iterations = num_repeats * num_microbatches + bubble_iterations
      stacked_metrics_arrays = jax.tree.map(
          lambda repeat_leaf, bubble_leaf: jnp.concatenate([repeat_leaf, bubble_leaf], axis=0),
          repeat_metrics_arrays,
          bubble_metrics_arrays,
      )
    else:
      stacked_metrics_arrays = repeat_metrics_arrays

    # Map (iteration, stage) back to the layer that produced it, dropping bubble compute, so each sown leaf ends up
    # [num_repeats, num_stages, ...] like the stacked layer weights (e.g. the MoEBiasVar gate bias).
    per_layer_arrays = pipeline_utils.reduce_sown_metrics_per_layer(
        stacked_metrics_arrays,
        sown_treedef,
        num_repeats,
        num_microbatches,
        self.num_stages,
        self.forwarding_delay,
    )
    stacked_metrics = pipeline_utils.unflatten_nnx_state(
        per_layer_arrays, sown_treedef, sown_is_var, sown_var_types, sown_meta
    )

    final_layer_mutables = self.restore_mutables_sharding(final_layer_mutables, input_mutables)
    final_layer_state = nnx.State.merge(layers_params, stacked_metrics, final_layer_mutables)
    nnx.update(self.layers, final_layer_state)

    final_output = self.realign_output_microbatches(loop_state["state_io"])
    return jnp.reshape(
        final_output,
        (
            self.config.micro_batch_size_to_train_on,
            self.config.max_target_length,
            self.config.emb_dim,
        ),
        out_sharding=self.output_sharding,
    )


def create_nnx_pipeline(
    config: Config,
    stage_factory: Any,
    mesh: Mesh,
    remat_policy: Any = None,
    *,
    rngs: nnx.Rngs,
) -> NNXPipeline | NNXCircularPipeline | Any:
  """Factory function to instantiate the NNX Pipeline module."""
  sched = getattr(config, "pipeline_schedule", "gpipe")
  sched_val = getattr(sched, "value", sched)
  if sched_val in ("1f1b_v", "zb_v", "dualpipe_v"):
    from maxtext.layers.v_pipeline import NNXVPipeline  # pylint: disable=import-outside-toplevel

    return NNXVPipeline(
        config=config,
        stage_factory=stage_factory,
        mesh=mesh,
        remat_policy=remat_policy,
        rngs=rngs,
    )
  if config.pipeline_fsdp_ag_per_repeat:
    return NNXCircularPipeline(
        config=config,
        stage_factory=stage_factory,
        mesh=mesh,
        remat_policy=remat_policy,
        rngs=rngs,
    )
  return NNXPipeline(
      config=config,
      stage_factory=stage_factory,
      mesh=mesh,
      remat_policy=remat_policy,
      rngs=rngs,
  )
