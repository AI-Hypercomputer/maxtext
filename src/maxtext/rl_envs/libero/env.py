# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The LIBERO environment family (Franka Panda in MuJoCo via robosuite), as a stateless env.

A call rebuilds the episode's scene from its task and initial state, replays the native-action history unrendered,
carries out one protocol action with the MotionController and renders the cameras. CPU rendering through Mesa
(EGL on the software device, llvmpipe); LIBERO / robosuite / mujoco are imported inside methods: this module runs in
the simulator worker's interpreter (the LIBERO venv) and is also imported, for its constants, on the trainer side.

Adapted from PEAR's LiberoEnv (github.com/mit-han-lab/pear, Apache-2.0).
"""

from __future__ import annotations

import functools
import io
import logging
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from maxtext.rl_envs.libero.controller import MotionController
from maxtext.rl_envs.libero.progress import ProgressTracker
from maxtext.rl_envs.sim.schemas import EnvResult

logger = logging.getLogger(__name__)


class LiberoEnv:
  """One LIBERO episode: ``suite`` (libero_spatial | libero_object | libero_goal | libero_10), ``task_id`` (0-9) and
  ``trial_id`` (0-49, LIBERO's initial states)."""

  FAMILY = "libero"
  ACTION_DIM = 7  # LIBERO's native action: end-effector deltas (xyz, axis-angle) + gripper
  FRAME_SIZE = 512  # LIBERO renders square frames at one size for every camera
  MIRRORED_SIDE_BY_SIDE = {"left": "right", "right": "left"}  # the frames are rotated 180 degrees
  MAX_STEP_N_BY_SUITE = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
  SEED = 7
  TRIALS_PER_TASK = 50
  STABILIZATION_STEP_N = 10
  STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
  RENDER_THREAD_N = 4  # llvmpipe threads per simulator process
  OBSERVATION_KEY_BY_CAMERA = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
  SCHEMA = MotionController.SCHEMA
  # the largest change of each quantity per action (larger ones are clipped): keeps exploration inside the workspace
  DELTA_LIMITS = {"x": 10.0, "y": 10.0, "z": 10.0, "roll": 0.5, "pitch": 0.5, "yaw": 0.5, "width": 100.0}
  CAMERAS = ("agentview", "wrist")
  ENVIRONMENT_PROMPT = (
      Path(__file__)
      .resolve()
      .parents[1]
      .joinpath("prompts", "libero_environment_prompt.md")
      .read_text(encoding="utf-8")
      .strip()
  )
  EXAMPLE_ACTION = (
      '{"arm": {"x": 5.0, "y": 0.0, "z": -2.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}'
  )
  ROLLOUT_TIMEOUT_S = 180.0  # a replay of the longest episode plus one action
  START_TIMEOUT_S = 600.0
  # privileged observation: the task's target position as a read-only part of the state (PEAR withholds it; a small
  # model cannot localize the target from the frames alone). MAXTEXT_RL_EXPOSE_TARGET=0 turns it off.
  EXPOSE_TARGET = os.environ.get("MAXTEXT_RL_EXPOSE_TARGET", "1") != "0"
  TARGET_PART = "target"

  _benchmark_by_suite: dict[str, Any] = {}

  def __init__(
      self, suite: str, task_id: int, trial_id: int, shift: str = "", bddl_file: str = "", instruction: str = ""
  ) -> None:
    """``shift``: optional out-of-distribution perturbation of the initial state, ``"<object>:<dx>,<dy>[;...]"`` in
    metres (world frame), applied after LIBERO's init state, e.g. ``"cream_cheese_1:0.08,0"``. ``bddl_file``: optional
    custom task definition (same scene/objects as ``(suite, task_id)``, whose init states are reused, different goal and
    language); ``instruction`` overrides the language of the task."""
    if suite not in self.MAX_STEP_N_BY_SUITE:
      raise ValueError(f"unknown suite {suite!r}; known: {sorted(self.MAX_STEP_N_BY_SUITE)}")
    if not 0 <= int(trial_id) < self.TRIALS_PER_TASK:
      raise ValueError(f"trial {trial_id} out of range (0..{self.TRIALS_PER_TASK - 1})")
    self.suite = suite
    self.task_id = int(task_id)
    self.trial_id = int(trial_id)
    self.shift = shift or ""
    self.bddl_file = bddl_file or ""
    self.instruction_override = instruction or ""
    self.scene: Any = None
    self.tracker: ProgressTracker | None = None
    self._render_cache: dict[tuple, Any] = {}
    self._scene_cls = self._bind_rendering()

  # ---- family facts (trainer side, no simulator imports) --------------------------------------------------------

  @classmethod
  def task_name(cls, env_args: dict[str, Any]) -> str:
    custom = env_args.get("bddl_file")
    suffix = f"/{os.path.splitext(os.path.basename(custom))[0]}" if custom else ""
    return f"{env_args['suite']}/task_{env_args['task_id']}{suffix}"

  @classmethod
  def worker_env(cls) -> dict[str, str]:
    """Environment variables for a simulator worker process: Mesa software rendering, one BLAS thread, no GPU."""
    return {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "GALLIUM_DRIVER": "llvmpipe",
        "LP_NUM_THREADS": str(cls.RENDER_THREAD_N),
        "CUDA_VISIBLE_DEVICES": "",
        "MUJOCO_EGL_DEVICE_ID": "0",  # robosuite picks the EGL device by this (else it parses CUDA_VISIBLE_DEVICES)
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "EGL_PLATFORM": "device",
        "__GL_SHADER_DISK_CACHE_PATH": f"/tmp/nvidia-glcache-{os.getuid()}",
    }

  @classmethod
  def process_setup(cls) -> None:
    """Called once in the worker process before any simulator import."""
    for key, value in cls.worker_env().items():
      os.environ.setdefault(key, value)
    os.makedirs(os.environ.setdefault("XDG_RUNTIME_DIR", f"/tmp/xdg_{os.getuid()}"), exist_ok=True)

  # ---- the stateless call ----------------------------------------------------------------------------------------

  def rollout(self, history: list[list[float]], action: dict[str, dict[str, float]] | None) -> EnvResult:
    """Replays ``history`` unrendered from the episode's initial state, carries out ``action`` (None: the initial
    observation) within the suite's step budget, and renders the cameras unless the episode ended."""
    max_step_n = self.MAX_STEP_N_BY_SUITE[self.suite]
    history_arr = np.asarray(history, dtype=np.float64).reshape(-1, self.ACTION_DIM)
    if len(history_arr) > max_step_n:
      raise ValueError(f"{len(history_arr)} history actions exceed the {self.suite} budget of {max_step_n} steps")
    try:
      observation = self._open_scene()
      for i, native_action in enumerate(history_arr):
        observation = self._step(native_action)
        if self.tracker is not None and i % 5 == 4:
          self.tracker.note()
      if self.tracker is not None:
        self.tracker.note()
      actions: list[list[float]] = []
      rewards: list[float] = []
      outcome = None
      done = len(history_arr) >= max_step_n
      if action is not None and not done:
        with self._no_render():
          observation, actions, rewards, done, outcome = MotionController(self.scene, observation, action).move(
              max_step_n - len(history_arr)
          )
      if self.tracker is not None:
        self.tracker.note()
      progress, details = self.tracker.progress() if self.tracker else (0.0, {})
      state = MotionController.state(self.scene, observation)
      if self.EXPOSE_TARGET and self.tracker is not None:
        target = self.tracker.target_position()
        if target is not None:
          base_pos, base_rot = MotionController._base(self.scene)  # pylint: disable=protected-access
          rel = base_rot.T @ (np.asarray(target, dtype=np.float64) - base_pos) * 100.0
          state[self.TARGET_PART] = {k: round(float(v), 1) + 0.0 for k, v in zip(("x", "y", "z"), rel)}
          if hasattr(self.tracker, "target_grip"):
            state[self.TARGET_PART]["grip"] = round(float(self.tracker.target_grip()), 1) + 0.0
      result: EnvResult = {
          "images": None,
          "state": state,
          "actions": actions,
          "rewards": rewards,
          "done": done,
          "executed": len(actions),
          "outcome": outcome,
          "instruction": self.instruction(),
          "progress": progress,
          "progress_details": details,
      }
      if not done:
        if len(history_arr) or actions:
          observation = self.scene.env._get_observations(force_update=True)  # pylint: disable=protected-access
        result["images"] = [
            self._png(np.ascontiguousarray(observation[self.OBSERVATION_KEY_BY_CAMERA[c]][::-1, ::-1], dtype=np.uint8))
            for c in self.CAMERAS
        ]
    finally:
      self._close_scene()
    return result

  def instruction(self) -> str:
    """The task's language instruction, left/right swapped for the rotated frames (as PEAR does)."""
    language = (
        self.instruction_override or self._bddl_language() or str(self._benchmark().get_task(self.task_id).language)
    )
    return re.sub(r"\b(left|right)\b", lambda m: self.MIRRORED_SIDE_BY_SIDE[m.group(1)], language)

  def _bddl_language(self) -> str:
    """The ``(:language ...)`` line of a custom BDDL file, if any."""
    if not self.bddl_file:
      return ""
    with open(self.bddl_file, encoding="utf-8") as f:
      m = re.search(r"\(:language\s+([^)]*)\)", f.read())
    return m.group(1).strip() if m else ""

  # ---- scene -----------------------------------------------------------------------------------------------------

  def _bind_rendering(self):
    self.process_setup()
    import mujoco  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    import robosuite.utils.binding_utils  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    from libero.libero.envs import OffScreenRenderEnv  # pylint: disable=import-outside-toplevel

    return OffScreenRenderEnv

  def _open_scene(self) -> dict[str, np.ndarray]:
    """Creates and resets the MuJoCo scene for this task and trial."""
    self._close_scene()
    bddl_file = self.bddl_file or self._benchmark().get_task_bddl_file_path(self.task_id)
    with self._permissive_torch_load():
      init_state = self._benchmark().get_task_init_states(self.task_id)[self.trial_id]
    self.scene = self._scene_cls(
        bddl_file_name=bddl_file, camera_heights=self.FRAME_SIZE, camera_widths=self.FRAME_SIZE, hard_reset=False
    )
    self.scene.seed(self.SEED)
    self.scene.reset()
    self.scene.set_init_state(init_state)
    self._apply_shift()
    for _ in range(self.STABILIZATION_STEP_N - 1):
      self._step(self.STABILIZATION_ACTION)
    observation, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
    self.tracker = ProgressTracker(self.scene.env)
    try:
      self.tracker.reset()
    except Exception as exc:  # pylint: disable=broad-exception-caught  (shaping must never fail an episode)
      logger.warning("progress tracker disabled for %s: %r", self.suite, exc)
      self.tracker = None
    return observation

  def _apply_shift(self) -> None:
    """Moves objects named in ``self.shift`` by (dx, dy) through their free joints (robosuite: ``<name>_joint0``)."""
    if not self.shift:
      return
    sim = self.scene.env.sim
    for item in self.shift.split(";"):
      name, xy = item.split(":")
      dx, dy = (float(v) for v in xy.split(","))
      joint = f"{name.strip()}_joint0"
      qpos = np.array(sim.data.get_joint_qpos(joint), dtype=np.float64)
      qpos[0] += dx
      qpos[1] += dy
      sim.data.set_joint_qpos(joint, qpos)
    sim.forward()

  @staticmethod
  @contextmanager
  def _permissive_torch_load():
    """Temporarily defaults torch.load weights_only=False for LIBERO init files."""
    import torch  # pylint: disable=import-outside-toplevel

    torch_load = torch.load

    @functools.wraps(torch_load)
    def permissive_load(*args, **kwargs):
      kwargs.setdefault("weights_only", False)
      return torch_load(*args, **kwargs)

    torch.load = permissive_load
    try:
      yield
    finally:
      torch.load = torch_load

  def _step(self, native_action: np.ndarray) -> dict[str, np.ndarray]:
    with self._no_render():
      observation, _, _, _ = self.scene.step(native_action)
    return observation

  def _close_scene(self) -> None:
    if self.scene is not None:
      self.scene.close()
      self.scene = None

  @contextmanager
  def _no_render(self):
    sim = self.scene.sim
    render = sim.render
    sim.render = self._noop_render
    try:
      yield
    finally:
      sim.render = render

  def _benchmark(self):
    benchmark = self._benchmark_by_suite.get(self.suite)
    if benchmark is None:
      from libero.libero.benchmark import get_benchmark_dict  # pylint: disable=import-outside-toplevel

      benchmark = self._benchmark_by_suite[self.suite] = get_benchmark_dict()[self.suite]()
      logger.info("LiberoEnv: suite %s, %d tasks", self.suite, benchmark.n_tasks)
    return benchmark

  def _noop_render(
      self, width=None, height=None, *, camera_name=None, depth=False, mode="offscreen", device_id=-1, segmentation=False
  ):  # pylint: disable=unused-argument
    """Placeholder renderer used while stepping between observation frames."""
    h, w = height or 1, width or 1
    key = (h, w, depth)
    result = self._render_cache.get(key)
    if result is None:
      frame = np.zeros((h, w, 3), dtype=np.uint8)
      result = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
      self._render_cache[key] = result
    return result

  @staticmethod
  def _png(rgb: np.ndarray) -> bytes:
    from PIL import Image  # pylint: disable=import-outside-toplevel

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()
