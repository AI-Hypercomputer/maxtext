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

"""Closed-loop motion controller for LIBERO's Franka Panda: one protocol action -> a sequence of robosuite OSC_POSE
native actions until the targets are reached at rest or the robot stops short of them.

Adapted from PEAR's LIBERO MotionController (github.com/mit-han-lab/pear, Apache-2.0): the same quantities, motion law
(a PD law per axis on the remaining error, decoupled through the OSC's task-space inertia), stall detection and
gripper semantics, so results are comparable to the paper's. robosuite is imported inside the methods: this module is
only ever executed in the simulator worker's interpreter.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class MotionController:
  """Moves the arm by an action's deltas (tool point pose in the robot base frame, cm / rad) and opens or closes the
  gripper all the way, stepping the scene on native actions."""

  SCHEMA: dict[str, tuple[str, ...]] = {"arm": ("x", "y", "z", "roll", "pitch", "yaw"), "gripper": ("width",)}
  DECIMAL_N_BY_QUANTITY = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
  POS_DELTA_M = 0.05  # the OSC's position change at offset 1.0 (robosuite osc_pose output_max)
  ROT_DELTA_RAD = 0.5  # its orientation change at offset 1.0
  GRIP_RATE = 0.25  # the gripper command's change per control step
  GRIP_SPAN_CM = 8.0  # the fingers' gap from closed to open
  LEAD_S = 0.04  # the PD law's lead: velocity counts against the error as this many seconds of motion
  SPAN_M = 0.015  # position error at which an axis's offset saturates
  SPAN_RAD = 0.15  # orientation error at which an axis's offset saturates
  DECOUPLE_DAMPING = 0.1
  DECOUPLE_MAX = 0.5
  DECOUPLE_JOINT_MARGIN_RAD = 0.2
  DECOUPLE_ROT_ERR_RAD = 0.1
  POS_TOL_M = 0.003
  ROT_TOL_RAD = 0.02
  REST_MPS = 0.03
  REST_RADPS = 0.15
  GRIP_STILL_M = 0.0005
  GRIP_TOL_CM = 0.5
  PROGRESS_M = 0.001
  PROGRESS_RAD = 0.005
  BLOCKED_STEP_N = 2  # at rest speed without progress for this many steps: something blocks the robot
  STALL_STEP_N = 6  # at any speed without progress for this many steps
  MAX_ACTION_STEP_N = 100  # native actions one protocol action may take
  GIMBAL_LOCK_TOL = 1e-9

  def __init__(self, scene: Any, observation: dict[str, np.ndarray], action: dict[str, dict[str, float]]) -> None:
    import robosuite.utils.transform_utils as T  # pylint: disable=import-outside-toplevel

    self.scene = scene
    self.gripper = scene.robots[0].gripper

    targets = self._measured_quantities(scene, observation)
    for quantity, change in action["arm"].items():
      targets[quantity] += float(change)

    base_pos, base_rot = self._base(scene)
    self.pos_target = base_pos + base_rot @ (np.array([targets["x"], targets["y"], targets["z"]]) / 100.0)
    self.quat_target = T.mat2quat(base_rot @ self._rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]]))

    width_change = float(action["gripper"]["width"])
    self.opening_target = float(np.sign(width_change)) if width_change != 0.0 else None
    self.width_target = None if self.opening_target is None else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0

    self.observation = observation
    self.pos, self.quat, self.gap = self._tool(observation)
    self.vel, self.ang_vel = self._velocity()
    self.least_pos_err = self.least_rot_err = math.inf
    self.stall_step_n = self.slow_stall_step_n = 0
    self.is_stopping = False

  def move(self, budget: int) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
    """Steps toward the targets: returns (last observation, native actions, rewards, done, outcome) where outcome is
    reached | stopped | done | budget | timeout."""
    actions: list[list[float]] = []
    rewards: list[float] = []
    for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
      native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
      self.observation, reward, done, _ = self.scene.step(native_action)
      actions.append(native_action.tolist())
      rewards.append(float(reward))
      if done:
        return self.observation, actions, rewards, True, "done"
      outcome = self._step_outcome()
      if outcome is not None:
        return self.observation, actions, rewards, False, outcome
    done = len(actions) >= budget
    return self.observation, actions, rewards, done, "budget" if done else "timeout"

  @classmethod
  def state(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """The quantities as the model reads them, rounded (+0.0: never -0.0)."""
    values = cls._measured_quantities(scene, observation)
    return {
        part: {q: round(float(values[q]), cls.DECIMAL_N_BY_QUANTITY[q]) + 0.0 for q in quantities}
        for part, quantities in cls.SCHEMA.items()
    }

  # ---- motion law ------------------------------------------------------------------------------------------------

  def _arm_offsets(self) -> np.ndarray:
    rot_err = self._rotation(self.quat_target, self.quat)
    twist = np.concatenate([self.vel, self.ang_vel])
    span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
    offsets = np.clip((np.concatenate([self.pos_target - self.pos, rot_err]) - self.LEAD_S * twist) / span, -1.0, 1.0)
    if np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD:
      return offsets
    return self._decouple(offsets, twist)

  def _joint_margin(self) -> float:
    robot = self.scene.robots[0]
    sim = self.scene.sim
    joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]  # pylint: disable=protected-access
    lower, upper = sim.model.jnt_range[robot._ref_joint_indexes].T  # pylint: disable=protected-access
    return float(np.min(np.minimum(joint_positions - lower, upper - joint_positions)))

  def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """Offsets that give robosuite's uncoupled OSC a decoupled response (a damped inverse of its coupling)."""
    from robosuite.utils.control_utils import opspace_matrices  # pylint: disable=import-outside-toplevel

    ctrl = self.scene.robots[0].controller
    if not getattr(ctrl, "uncoupling", False):
      return offsets
    lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
    block_inertia = np.zeros((6, 6))
    block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
    scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
    coupling = np.linalg.solve(lambda_full, block_inertia) * (scale[None, :] / scale[:, None])
    coupling_inverse = np.linalg.solve(coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T)
    decoupled = coupling_inverse @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (np.eye(6) - coupling_inverse) @ (
        twist / scale
    )
    correction = np.clip(decoupled - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
    return np.clip(offsets + correction, -1.0, 1.0)

  def _grip_direction(self) -> float:
    if self.opening_target is None:
      return 0.0
    opening = self._opening()
    if opening > self.opening_target + self.GRIP_RATE / 2:
      return 1.0  # close
    if opening < self.opening_target - self.GRIP_RATE / 2:
      return -1.0  # open
    return 0.0

  def _step_outcome(self) -> str | None:
    """Updates controller state and returns reached/stopped once done, else None."""
    previous_gap = self.gap
    self.pos, self.quat, self.gap = self._tool(self.observation)
    self.vel, self.ang_vel = self._velocity()
    pos_err = float(np.linalg.norm(self.pos_target - self.pos))
    rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
    is_slow = np.linalg.norm(self.vel) < self.REST_MPS and np.linalg.norm(self.ang_vel) < self.REST_RADPS
    fingers_done = (
        self.width_target is None
        or abs(self.gap - previous_gap) < self.GRIP_STILL_M
        or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
    )
    opening_reached = self.opening_target is None or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2
    is_at_rest = is_slow and fingers_done and opening_reached
    arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

    if is_at_rest and (arm_reached or self.is_stopping):
      return "stopped" if self.is_stopping else "reached"
    if self.is_stopping:
      return None
    if arm_reached or pos_err < self.least_pos_err - self.PROGRESS_M or rot_err < self.least_rot_err - self.PROGRESS_RAD:
      self.least_pos_err, self.least_rot_err = min(self.least_pos_err, pos_err), min(self.least_rot_err, rot_err)
      self.stall_step_n = self.slow_stall_step_n = 0
    else:
      self.stall_step_n += 1
      self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0
    if not arm_reached and (self.slow_stall_step_n >= self.BLOCKED_STEP_N or self.stall_step_n >= self.STALL_STEP_N):
      self.is_stopping = True  # stop pushing: come to rest where it is
      self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
      if is_at_rest:
        return "stopped"
    return None

  # ---- measurements ----------------------------------------------------------------------------------------------

  @classmethod
  def _measured_quantities(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, float]:
    """Extracts arm pose (cm, rad) and gripper width (cm) from an observation."""
    import robosuite.utils.transform_utils as T  # pylint: disable=import-outside-toplevel

    base_pos, base_rot = cls._base(scene)
    tool_pos, tool_quat, gap = cls._tool(observation)
    pos = base_rot.T @ (tool_pos - base_pos) * 100.0
    rpy = cls._matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
    values = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
    values["width"] = gap * 100.0
    return values

  @staticmethod
  def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
    sim = scene.sim
    body = sim.model.body_name2id("robot0_base")
    return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(3, 3).copy()

  def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
    sim = self.scene.sim
    site = self.scene.robots[0].controller.eef_name
    return (
        np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
        np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
    )

  def _opening(self) -> float:
    return float(self.gripper.current_action[0])

  @staticmethod
  def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    return (
        np.array(observation["robot0_eef_pos"], dtype=np.float64),
        np.array(observation["robot0_eef_quat"], dtype=np.float64),
        float(observation["robot0_gripper_qpos"][0] - observation["robot0_gripper_qpos"][1]),
    )

  @staticmethod
  def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
    import robosuite.utils.transform_utils as T  # pylint: disable=import-outside-toplevel

    quat = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
    if quat[3] < 0.0:
      quat = -quat
    return T.quat2axisangle(quat)

  @staticmethod
  def _rpy_to_matrix(rpy) -> np.ndarray:
    cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
    cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
    cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )

  @classmethod
  def _matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
    sp = min(1.0, max(-1.0, -float(rot[2, 0])))
    if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
      return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])
    return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])
