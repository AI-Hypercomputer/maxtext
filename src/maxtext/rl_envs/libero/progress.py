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

"""Dense task progress for LIBERO episodes, from the simulator's privileged state (reward shaping).

LIBERO's success is the conjunction of the BDDL goal predicates. Each predicate gets a continuous progress in [0, 1]
that reaches 1 when the predicate holds, and the task's progress is their mean:

  Open(region)  / Turnon(obj): half for reaching it (gripper-site distance, from its initial value), half for the
                               articulated joint's travel from its closed value toward the open/on threshold
  On(obj, target) / In(obj, target): half for reaching the object (gripper-object distance, from its initial value),
                                     half for bringing the object to the target (object-target distance, from initial)

Only used for shaping: the episode's reward stays success-dominated (trainer side: success + weight * max progress).
Runs in the simulator worker (robosuite / LIBERO objects); numpy only here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

REACH_SCALE_M = 0.60  # fallback reach scale when no initial distance was recorded
WAYPOINT_OFFSET_M = (
    0.10  # the pre-grasp waypoint: this far in front of a drawer's handle (along its slide axis) / above an object
)
HANDLE_OFFSET_M = 0.03  # a drawer's handle: this far beyond the drawer's front face along the slide axis
WAYPOINT_TOL_M = 0.03  # the waypoint counts as reached within this; the target then becomes the handle / object
GRASP_HEIGHT_M = 0.03  # highest tool point for a grasp, above the object's body center (a bowl's rim height)
GRASP_BELOW_TOP_M = 0.012  # the tool point goes this far below the object's top face (fingertips wrap the object)
GRASP_MIN_HEIGHT_M = 0.005  # ... but never below this above the body center (a flat box's center is near the table)
LIFT_M = 0.02  # an object this far above its initial height counts as carried
CARRY_HEIGHT_M = 0.12  # carrying height above the destination before lowering
PLACE_HEIGHT_M = 0.04  # target height above the destination when lowering
GRASP_TOL_M = 0.03  # the tool point counts as at the grasp point within this (grasp credit, close hint)
RELEASE_TOL_M = 0.04  # the held object counts as at the place point within this (open hint)
OPEN_GAP_M = 0.08  # the Panda fingers fully open
CLOSED_GAP_M = 0.006  # fingers closed on nothing
HOLD_MARGIN_M = 0.015  # fingers stopped within this of the object's width: holding it


@dataclass
class ProgressTracker:
  """Measures goal progress of one LIBERO scene; ``reset`` right after the episode's initial state."""

  env: Any  # the BDDL env (scene.env)
  goal: list[list[str]] = field(default_factory=list)
  initial: dict[str, float] = field(default_factory=dict)  # reference distances at the start of the episode

  def reset(self) -> None:
    """Records initial object/gripper reference distances for the current scene."""
    self.goal = [list(map(str, s)) for s in self.env.parsed_problem["goal_state"]]
    self.initial = {}
    for state in self.goal:
      if len(state) == 3:
        _, obj, target = state
        self.initial[f"grip:{obj}"] = max(1e-3, self._gripper_object_distance(obj))
        self.initial[f"obj:{obj}:{target}"] = max(1e-3, self._object_target_distance(obj, target))
        self.initial[f"z0:{obj}"] = float(self._position(obj)[2])
      elif len(state) == 2:
        self.initial[f"grip:{state[1]}"] = max(1e-3, self._gripper_object_distance(state[1]))
      try:
        waypoint = self._waypoint(state)
        if waypoint is not None:
          self.initial[f"wp:{state[1]}"] = max(1e-3, float(np.linalg.norm(self._gripper_position() - waypoint)))
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  def note(self) -> None:
    """Updates the sticky markers (best waypoint distance per object) from the current scene state; called along the
    replay of an episode's native actions, so stage switches that happened mid-episode are remembered."""
    for state in self.goal:
      if len(state) < 2:
        continue
      try:
        waypoint = self._waypoint(state)
        if waypoint is not None:
          key = f"best_wp:{state[1]}"
          d_wp = float(np.linalg.norm(self._gripper_position() - waypoint))
          self.initial[key] = min(self.initial.get(key, float("inf")), d_wp)
        if len(state) == 3 and self._is_carried(state[1]):
          self.initial[f"carried:{state[1]}"] = 1.0
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  def progress(self) -> tuple[float, dict[str, float]]:
    """Returns (task progress, per-predicate details)."""
    details: dict[str, float] = {}
    values: list[float] = []
    for state in self.goal:
      name = state[0].lower()
      try:
        if len(state) == 2 and name in ("open", "turnon"):
          p = self._articulation_progress(state[1], name)
        elif len(state) == 2 and name in ("close", "turnoff"):
          p = 1.0 if self.env._eval_predicate(state) else 0.0  # pylint: disable=protected-access
        elif len(state) == 3:
          p = self._placement_progress(state[1], state[2], state)
        else:
          p = 1.0 if self.env._eval_predicate(state) else 0.0  # pylint: disable=protected-access
      except Exception:  # pylint: disable=broad-exception-caught  (shaping must never fail an episode)
        p = 0.0
      details["_".join(state)] = round(float(p), 4)
      try:
        details["dist_" + state[1]] = round(self._gripper_object_distance(state[1]), 4)
        details["radius_" + state[1]] = round(self._horizontal_radius(state[1]), 4)
        details["best_wp_" + state[1]] = round(self.initial.get(f"best_wp:{state[1]}", -1.0), 4)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
      values.append(float(p))
    return (float(np.mean(values)) if values else 0.0), details

  def target_position(self) -> np.ndarray | None:
    """World position the gripper should go to next (privileged observation, a staged curriculum): the pre-grasp
    waypoint of the first goal predicate's object until the gripper is within WAYPOINT_TOL_M of it, then the object /
    handle itself; for placement tasks, once the object is carried, above the destination, then lower onto it."""
    for state in self.goal:
      if len(state) < 2:
        continue
      try:
        if len(state) == 3 and (
            self._is_carried(state[1]) or self.initial.get(f"carried:{state[1]}") or self._is_held(state[1])
        ):
          dst = self._position(state[2])
          grip = self._gripper_position()
          if np.linalg.norm(grip[:2] - dst[:2]) > WAYPOINT_TOL_M:
            return dst + np.array([0.0, 0.0, CARRY_HEIGHT_M])
          return dst + np.array([0.0, 0.0, PLACE_HEIGHT_M])
        goal = self._grasp_point(state)
        waypoint = self._waypoint(state)
        if waypoint is not None:
          d_wp = float(np.linalg.norm(self._gripper_position() - waypoint))
          key = f"best_wp:{state[1]}"
          self.initial[key] = min(self.initial.get(key, float("inf")), d_wp)
          if self.initial[key] > WAYPOINT_TOL_M:  # the waypoint has not been reached yet (sticky once it has)
            return waypoint
        return goal
      except Exception:  # pylint: disable=broad-exception-caught
        continue
    return None

  def _is_carried(self, obj: str) -> bool:
    z0 = self.initial.get(f"z0:{obj}")
    if z0 is None:
      return False
    pos = self._position(obj)
    return float(pos[2]) > z0 + LIFT_M and float(np.linalg.norm(self._gripper_position() - pos)) < 0.08

  def _grasp_point(self, state: list[str]) -> np.ndarray:
    """What the gripper should finally reach: a drawer's handle (the region's front face along the slide axis plus
    HANDLE_OFFSET_M; LIBERO's drawer regions are the drawers' interiors), else just above the object's center."""
    name = state[1]
    center = self._position(name)
    if state[0].lower() in ("open", "close"):
      axis = self._opening_axis(name)
      if axis is not None:
        return center + (self._half_extent_along(name, axis) + HANDLE_OFFSET_M) * axis
      return center
    # a top-down pinch: the fingers close along their axis, so an object narrower than the gripper's opening along
    # that axis is taken at its center; a wider one (a bowl) at its rim, where the fingers close ACROSS the rim, i.e.
    # the rim point whose radial direction is the fingers' axis (of the two such points, the one nearer the robot)
    radial = self._finger_axis()
    half_width = self._body_extent_along(name, radial)
    height = self._body_extent_along(name, np.array([0.0, 0.0, 1.0]), signed=True)  # top above the body center
    grasp_z = float(np.clip(height - GRASP_BELOW_TOP_M, GRASP_MIN_HEIGHT_M, GRASP_HEIGHT_M))
    if half_width > 0.035:
      # of the two rim points along the finger axis, take the one with more clearance from the other objects / fixtures
      # (the 20-cm-wide hand otherwise hits the cabinet or the wine rack on the far side of the bowl)
      others = [self._position(n) for n in self.env.obj_body_id if n != name]
      best, best_clear = None, -1.0
      for sign in (1.0, -1.0):
        point = center + sign * radial * (half_width - 0.01)
        hand = center + sign * radial * (half_width - 0.01 + 0.10)  # roughly where the hand body extends to
        clear = min((float(np.linalg.norm((hand - o)[:2])) for o in others), default=1.0)
        if clear > best_clear:
          best, best_clear = point, clear
      return best + np.array([0.0, 0.0, grasp_z])
    return center + np.array([0.0, 0.0, grasp_z])

  def _body_extent_along(self, name: str, axis: np.ndarray, signed: bool = False) -> float:
    """How far the object's collision geoms reach from its body center along a world direction (m): boxes by their
    rotated half-sizes, other primitives/meshes by their bounding radius. ``signed``: only the +axis side."""
    sim = self.env.sim
    body = self.env.obj_body_id[name]
    center = np.asarray(sim.data.body_xpos[body], dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    extent = 0.0
    for gid in range(sim.model.ngeom):
      if sim.model.geom_bodyid[gid] != body or sim.model.geom_contype[gid] == 0:
        continue
      offset = float(np.dot(np.asarray(sim.data.geom_xpos[gid]) - center, axis))
      if sim.model.geom_type[gid] == 6:  # box
        rot = np.asarray(sim.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        size = np.asarray(sim.model.geom_size[gid], dtype=np.float64)
        half = float(np.sum(np.abs(rot.T @ axis) * size))
      else:
        half = float(sim.model.geom_rbound[gid])
      extent = max(extent, offset + half if signed else abs(offset) + half)
    return extent

  def _finger_axis(self) -> np.ndarray:
    """Horizontal unit vector along which the gripper's fingers close (left finger -> right finger), falling back to
    the robot base's +y axis."""
    sim = self.env.sim
    try:
      left = np.asarray(sim.data.body_xpos[sim.model.body_name2id("gripper0_leftfinger")], dtype=np.float64)
      right = np.asarray(sim.data.body_xpos[sim.model.body_name2id("gripper0_rightfinger")], dtype=np.float64)
      axis = right[:2] - left[:2]
      norm = float(np.linalg.norm(axis))
      if norm > 1e-4:
        return np.array([axis[0] / norm, axis[1] / norm, 0.0])
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    body = sim.model.body_name2id("robot0_base")
    axis = np.asarray(sim.data.body_xmat[body], dtype=np.float64).reshape(3, 3)[:, 1]
    return np.array([axis[0], axis[1], 0.0]) / max(float(np.linalg.norm(axis[:2])), 1e-6)

  def _horizontal_radius(self, name: str) -> float:
    """The object's horizontal radius (m): the largest bounding-sphere radius of its collision geoms around the body
    center (a bowl's mesh geom bounds its rim), or robosuite's horizontal_radius if larger."""
    radius = 0.0
    try:
      obj = self.env.get_object(name)
      radius = float(getattr(obj, "horizontal_radius", 0.0) or 0.0)
      sim = self.env.sim
      body = self.env.obj_body_id[name]
      center = np.asarray(sim.data.body_xpos[body])
      for gid in range(sim.model.ngeom):
        if sim.model.geom_bodyid[gid] == body and sim.model.geom_contype[gid] != 0:
          r = float(np.linalg.norm(sim.data.geom_xpos[gid][:2] - center[:2])) + float(sim.model.geom_rbound[gid])
          radius = max(radius, r)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    return radius

  def _base_x_axis(self) -> np.ndarray:
    sim = self.env.sim
    body = sim.model.body_name2id("robot0_base")
    return np.asarray(sim.data.body_xmat[body], dtype=np.float64).reshape(3, 3)[:, 0]

  def _waypoint(self, state: list[str]) -> np.ndarray | None:
    """The pre-grasp point: WAYPOINT_OFFSET_M in front of a drawer's handle along the slide axis (the direction the
    drawer opens), WAYPOINT_OFFSET_M above anything else."""
    name = state[1]
    if state[0].lower() in ("open", "close"):
      axis = self._opening_axis(name)
      if axis is None:
        return None  # hinged doors: no simple pre-grasp point
      return self._grasp_point(state) + WAYPOINT_OFFSET_M * axis
    return self._grasp_point(state) + np.array([0.0, 0.0, WAYPOINT_OFFSET_M])

  def _half_extent_along(self, name: str, axis: np.ndarray) -> float:
    """Half-extent of a region site's box along a world direction (0 for non-site objects)."""
    state = self.env.object_states_dict[name]
    if getattr(state, "object_state_type", "") != "site":
      return 0.0
    site = self.env.object_sites_dict[name]
    size = np.asarray(site.size, dtype=np.float64).reshape(-1)
    if size.size < 3:
      return float(size.max()) if size.size else 0.0
    rot = np.asarray(self.env.sim.data.get_site_xmat(name), dtype=np.float64).reshape(3, 3)
    return float(sum(abs(float(np.dot(axis, rot[:, i]))) * size[i] for i in range(3)))

  def _opening_axis(self, name: str) -> np.ndarray | None:
    """World direction a slide joint moves in when its qpos increases toward 'open' (None for hinges)."""
    sim = self.env.sim
    state = self.env.object_states_dict[name]
    if getattr(state, "object_state_type", "") == "site":
      joints = self.env.object_sites_dict[name].joints
      parent = self.env.get_object(state.parent_name)
    else:
      parent = self.env.get_object(name)
      joints = parent.joints
    props = parent.object_properties["articulation"]
    open_ranges = props.get("default_open_ranges") or []
    close_ranges = props.get("default_close_ranges") or []
    closed = float(np.mean(close_ranges)) if close_ranges else 0.0
    sign = 1.0 if (open_ranges and min(open_ranges) > closed) else -1.0
    for joint in joints:
      jid = sim.model.joint_name2id(joint)
      if sim.model.jnt_type[jid] != 2:  # mjJNT_SLIDE
        continue
      body = sim.model.jnt_bodyid[jid]
      rot = np.asarray(sim.data.body_xmat[body], dtype=np.float64).reshape(3, 3)
      axis = rot @ np.asarray(sim.model.jnt_axis[jid], dtype=np.float64)
      norm = np.linalg.norm(axis)
      if norm > 0:
        return sign * axis / norm
    return None

  # ---- predicates --------------------------------------------------------------------------------------------------

  def _articulation_progress(self, name: str, kind: str) -> float:
    """Returns normalized [0, 1] progress for an articulated open/turnon goal."""
    state = self.env.object_states_dict[name]
    if getattr(state, "object_state_type", "") == "site":
      joints = self.env.object_sites_dict[name].joints
      parent = self.env.get_object(state.parent_name)
    else:
      parent = self.env.get_object(name)
      joints = parent.joints
    props = parent.object_properties["articulation"]
    open_ranges = props["default_open_ranges" if kind == "open" else "default_turnon_ranges"]
    close_ranges = props["default_close_ranges" if kind == "open" else "default_turnoff_ranges"]
    if not open_ranges:
      return 1.0 if state.is_open() else 0.0
    closed = float(np.mean(close_ranges)) if close_ranges else 0.0
    increasing = min(open_ranges) > closed
    threshold = min(open_ranges) if increasing else max(open_ranges)
    best = 0.0
    for joint in joints:
      qpos = float(self.env.sim.data.qpos[self.env.sim.model.get_joint_qpos_addr(joint)])
      frac = (qpos - closed) / (threshold - closed) if threshold != closed else 0.0
      best = max(best, float(np.clip(frac, 0.0, 1.0)))
    if best >= 1.0:
      return 1.0
    reach = self._reach(name, [kind, name])
    return float(0.5 * reach + 0.5 * best)

  def _reach(self, name: str, state: list[str] | None = None) -> float:
    """Staged reach in [0, 1]: the first half for getting to the pre-grasp waypoint (from the initial distance), the
    second half for closing from the waypoint to the object / handle; without a waypoint, plain distance progress."""
    scale = self.initial.get(f"grip:{name}", REACH_SCALE_M)
    waypoint = self._waypoint(state) if state is not None else None
    if waypoint is None:
      return float(1.0 - np.clip(self._gripper_object_distance(name) / scale, 0.0, 1.0))
    grip = self._gripper_position()
    d_wp = float(np.linalg.norm(grip - waypoint))
    best_wp = self.initial.get(f"best_wp:{name}", float("inf"))
    if d_wp < best_wp:
      self.initial[f"best_wp:{name}"] = d_wp
    if min(d_wp, best_wp) > WAYPOINT_TOL_M:  # still approaching the waypoint
      scale_wp = self.initial.get(f"wp:{name}", scale)
      return float(0.5 * (1.0 - np.clip(d_wp / scale_wp, 0.0, 1.0)))
    d_goal = float(np.linalg.norm(grip - self._grasp_point(state)))
    return float(0.5 + 0.5 * (1.0 - np.clip(d_goal / (WAYPOINT_OFFSET_M + WAYPOINT_TOL_M), 0.0, 1.0)))

  def _placement_progress(self, obj: str, target: str, state: list[str]) -> float:
    if self.env._eval_predicate(state):  # pylint: disable=protected-access
      return 1.0
    reach = self._reach(obj, state)
    grasp = self._grasp_progress(obj, state)
    place = 1.0 - np.clip(self._object_target_distance(obj, target) / self.initial[f"obj:{obj}:{target}"], 0.0, 1.0)
    return float(0.4 * reach + 0.2 * grasp + 0.4 * place)

  def _grasp_progress(self, obj: str, state: list[str]) -> float:
    """Staged grasp in [0, 1] (sticky best): with the tool point at the grasp point, credit for closing the fingers
    toward the object's width (up to 0.8), 1.0 once the object is held (fingers stopped on it) or carried, 0.3 for
    closing on nothing."""
    key = f"grasped:{obj}"
    best = self.initial.get(key, 0.0)
    if best >= 1.0:
      return 1.0
    if self._is_carried(obj) or self._is_held(obj):
      self.initial[key] = 1.0
      return 1.0
    if float(np.linalg.norm(self._gripper_position() - self._grasp_point(state))) > GRASP_TOL_M:
      return best
    gap = self._gripper_gap()
    width = 2.0 * self._body_extent_along(obj, self._finger_axis())
    if gap < CLOSED_GAP_M:
      value = 0.3
    else:
      value = 0.8 * float(np.clip((OPEN_GAP_M - gap) / max(OPEN_GAP_M - width, 0.01), 0.0, 1.0))
    self.initial[key] = max(best, value)
    return self.initial[key]

  def _is_held(self, obj: str) -> bool:
    """The fingers are closed on the object: the tool point at its grasp point, the gap about the object's width."""
    try:
      goal = self._grasp_point(["pick", obj])
    except Exception:  # pylint: disable=broad-exception-caught
      return False
    if float(np.linalg.norm(self._gripper_position() - goal)) > GRASP_TOL_M:
      return False
    gap = self._gripper_gap()
    width = 2.0 * self._body_extent_along(obj, self._finger_axis())
    return CLOSED_GAP_M <= gap <= min(width, OPEN_GAP_M - 0.005) + HOLD_MARGIN_M

  def target_grip(self) -> float:
    """Privileged hint for the fingers: -1 close (at the object, not holding it), +1 open (holding it at the
    destination), 0 otherwise."""
    for state in self.goal:
      if len(state) != 3:
        continue
      try:
        obj, dst_name = state[1], state[2]
        holding = self._is_carried(obj) or self._is_held(obj) or bool(self.initial.get(f"carried:{obj}"))
        grip = self._gripper_position()
        if holding:
          dst = self._position(dst_name) + np.array([0.0, 0.0, PLACE_HEIGHT_M])
          return 1.0 if float(np.linalg.norm(grip - dst)) < RELEASE_TOL_M else 0.0
        if self.env._eval_predicate(state):  # pylint: disable=protected-access
          return 0.0
        if float(np.linalg.norm(grip - self._grasp_point(state))) < GRASP_TOL_M and self._gripper_gap() > CLOSED_GAP_M:
          return -1.0
        return 0.0
      except Exception:  # pylint: disable=broad-exception-caught
        continue
    return 0.0

  def _gripper_gap(self) -> float:
    """Distance between the fingers (m), from the gripper joints (the Panda's two prismatic finger joints)."""
    robot = self.env.robots[0]
    sim = self.env.sim
    try:
      qpos = sim.data.qpos[robot._ref_gripper_joint_pos_indexes]  # pylint: disable=protected-access
      return float(abs(float(qpos[0]) - float(qpos[1])))
    except Exception:  # pylint: disable=broad-exception-caught
      left = np.asarray(sim.data.body_xpos[sim.model.body_name2id("gripper0_leftfinger")])
      right = np.asarray(sim.data.body_xpos[sim.model.body_name2id("gripper0_rightfinger")])
      return float(np.linalg.norm(right - left))

  # ---- geometry --------------------------------------------------------------------------------------------------

  def _position(self, name: str) -> np.ndarray:
    state = self.env.object_states_dict[name]
    return np.asarray(state.get_geom_state()["pos"], dtype=np.float64)

  def _gripper_position(self) -> np.ndarray:
    robot = self.env.robots[0]
    return np.asarray(self.env.sim.data.site_xpos[robot.eef_site_id], dtype=np.float64)

  def _gripper_object_distance(self, obj: str) -> float:
    return float(np.linalg.norm(self._gripper_position() - self._position(obj)))

  def _object_target_distance(self, obj: str, target: str) -> float:
    return float(np.linalg.norm(self._position(obj) - self._position(target)))
