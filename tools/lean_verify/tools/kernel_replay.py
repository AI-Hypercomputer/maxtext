#!/usr/bin/env python3
"""Replay helpers for kernel paths (kernel_dispatch cells): run Pallas kernels on CPU in interpret mode.

A kernel_dispatch cell asks whether a fused kernel that a shipped configuration selects (Pallas TPU kernels:
attention, ragged / paged decode, grouped matmul, ...) computes the function the transcription proved, with the
same mask, segment, position and offset arguments. Replay checks this by running the kernel itself, as shipped, on
CPU in Pallas interpret mode, beside the Lean model of that path, as one more probe of `replay_adapter.py`.

Two halves:

* Standard library only (for `generate`, `lean_data` and `probes`, which tools/replay.py runs in plain Python):
  `cases`, `case_name`, `block_len`, `boundary_rows`, `lean_nat_table`.
* ML environment (for `real`; imports jax lazily): `interpret`, `rows2d`.

Typical use in an adapter:

    import kernel_replay as kr                      # tools/ is on sys.path and PYTHONPATH during replay

    CASES = kr.cases({"seq": [kr.block_len(300, 128)], "segments": [1, 3]})   # the switches the cell enumerates

    def probes():
      return [{"name": "MT.attn_kernel[%s]" % kr.case_name(c), "module": "MT", "side": "MT",
               "shape": [len(ROWS[kr.case_name(c)]), H * D], "lean": "..."} for c in CASES]

    def real(data):
      with kr.interpret() as run:
        out = <call the kernel path named in the Kernel dispatch table, exactly as shipped>
      run.require_kernel()                          # fails if no Pallas kernel executed (a silent fallback)
      ... kr.rows2d(out, rows, ...)

What interpret mode checks and what it does not: the kernel's index arithmetic, block iteration, masking and
accumulation, on CPU in float32 (jax TPU interpret mode simulates the memory spaces, DMAs and semaphores). It does
not check on-chip numerics (MXU precision, bfloat16 accumulation order) or compiler behaviour; say so in the
hand-in.
"""
import contextlib
import itertools
import re


# ------------------------------------------------------------------------------------------- standard library
def cases(switches):
  """All combinations of the switch values, as a list of dicts (cartesian product, in a stable order).

  `switches` maps a switch name to the list of values the kernel_dispatch cell enumerates (for example sequence
  lengths that do and do not exceed a window or a block, numbers of segments in a packed row, chunk offsets,
  attention types).
  """
  keys = list(switches)
  return [dict(zip(keys, vals)) for vals in itertools.product(*(switches[k] for k in keys))]


def case_name(case):
  """Short, probe-name-safe label of a case: `k1=v1,k2=v2` with only [A-Za-z0-9_.=,-] kept."""
  return ",".join(f"{k}={re.sub(r'[^A-Za-z0-9_.-]', '_', str(v))}" for k, v in case.items())


def block_len(n, block):
  """Smallest multiple of `block` that is >= n (kernels typically require block-multiple sequence lengths)."""
  return max(block, -(-int(n) // int(block)) * int(block))


def boundary_rows(length, edges=(), blocks=(), width=1, extra=()):
  """Row indices worth probing in a long axis: both sides of every edge and block boundary.

  Probing every row of a long sequence makes the Lean evaluation slow; the places where kernel and reference can
  part are the block boundaries the kernel iterates over and the edges of masks (window ends, segment starts,
  chunk offsets). Returns the sorted rows r with 0 <= r < length among: 0, length - 1, e - width .. e + width - 1
  for every e in `edges` and every multiple of each size in `blocks`, plus `extra`.
  """
  rows = {0, length - 1}
  marks = list(edges)
  for b in blocks:
    marks += list(range(b, length, b))
  for e in marks:
    rows.update(range(e - width, e + width))
  rows.update(extra)
  return sorted(r for r in rows if 0 <= r < length)


def lean_nat_table(name, values):
  """Lean definition `def <name> (i : Nat) : Nat` returning values[i] (0 beyond the end), to map probe rows."""
  vals = ", ".join(str(int(v)) for v in values)
  return f"def {name} (i : Nat) : Nat := (#[{vals}] : Array Nat).getD i 0\n"


# ------------------------------------------------------------------------------------------- ML environment
class KernelRun:
  """What happened inside `interpret()`: the number of Pallas grid points executed in interpret mode."""

  def __init__(self):
    self.grid_points = 0

  def record(self, token, *_):
    """Interpreter callback, called once per grid point with (token, grid point, core id); passes the token on."""
    self.grid_points += 1
    return token

  def require_kernel(self, what="the kernel path"):
    """Raise if no Pallas kernel ran: the call fell back to a non-kernel path, so the probe would not test it."""
    if self.grid_points == 0:
      raise RuntimeError(
          f"{what} ran no Pallas kernel in interpret mode (0 grid points): it took a non-kernel path "
          "(for example a device-platform or sequence-length check); call the function that the "
          "Kernel dispatch table names for this configuration"
      )


@contextlib.contextmanager
def _batched_grid_semantics():
  """Interpret-mode support for vmapped kernels (jax 0.12 limitation, patched only inside `interpret()`).

  `jax.vmap` of a Pallas TPU call prepends batch dimensions to the kernel grid but leaves the kernel's
  `dimension_semantics` as written, and the interpreter then zips grid and semantics of different lengths
  (ValueError in `_get_randomized_grid_coordinates`). Treat the prepended batch dimensions as "parallel" (they are
  independent by construction; with one interpreted core they still run one after another). Kernels whose
  semantics already match their grid are unaffected.
  """
  try:
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc  # pylint: disable=import-outside-toplevel
  except ImportError:
    yield
    return
  orig = getattr(ipc, "_get_parallel_dim_semantics", None)
  if orig is None:
    yield
    return

  def padded(mosaic_params, num_dimensions_in_grid):
    res = orig(mosaic_params, num_dimensions_in_grid)
    if len(res) < num_dimensions_in_grid:
      res = (True,) * (num_dimensions_in_grid - len(res)) + tuple(res)
    return res

  ipc._get_parallel_dim_semantics = padded  # pylint: disable=protected-access
  try:
    yield
  finally:
    ipc._get_parallel_dim_semantics = orig  # pylint: disable=protected-access


@contextlib.contextmanager
def interpret(detect_races=False, uninitialized_memory="nan", out_of_bounds_reads="raise"):
  """Run every Pallas TPU kernel traced inside this context in TPU interpret mode on CPU.

  Uses jax's own mechanism (`pltpu.force_tpu_interpret_mode`), so the kernel code is the shipped one, unmodified.
  Uninitialised memory is filled with NaN and out-of-bounds reads raise, so a kernel that reads outside what it
  wrote shows up as NaN or an error rather than as plausible numbers. Yields a `KernelRun`; call
  `require_kernel()` after the computation to confirm a kernel actually executed. Functions jitted before entering
  the context keep their earlier trace: build and call the kernel path inside it.
  """
  from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

  run = KernelRun()

  def recorder(*args):
    return run.record(*args)

  params = pltpu.InterpretParams(
      detect_races=detect_races,
      uninitialized_memory=uninitialized_memory,
      out_of_bounds_reads=out_of_bounds_reads,
      grid_point_recorder=recorder,
  )
  try:
    with pltpu.force_tpu_interpret_mode(params), _batched_grid_semantics():
      yield run
  except Exception:
    pltpu.reset_tpu_interpret_mode_state()  # required before interpret mode is used again in this process
    raise


def rows2d(x, rows=None, row_axes=1):
  """Flatten an array to the (rows, cols) shape of a replay probe, as float64 nested lists.

  The first `row_axes` axes become the row index (C order) and the rest the column index; `rows` keeps only the
  given row indices (in that order), matching `boundary_rows` and a `lean_nat_table` on the Lean side.
  """
  import numpy as np  # pylint: disable=import-outside-toplevel

  a = np.asarray(x, dtype=np.float64)
  n_rows = int(np.prod(a.shape[:row_axes])) if row_axes else 1
  a = a.reshape(n_rows, -1)
  if rows is not None:
    a = a[list(rows)]
  return a.tolist()
