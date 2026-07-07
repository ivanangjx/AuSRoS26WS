#!/usr/bin/env python3

"""Experimental PPO-in-the-loop rollout helpers for the AusROS workshop.

This module is intentionally separate from the lightweight kinematic planner.
It snapshots the current Spot articulation/policy state, evaluates hypothetical
command sequences by stepping the real PPO controller in Isaac physics, and then
restores the live state. This is slower and more fragile than the kinematic
planner, but it is a first controller-aware proof of concept.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
from typing import Callable

import numpy as np

from mcts_command_planner import (
    DEFAULT_ACTIONS,
    DEFAULT_MCTS_CLEARANCE_WEIGHT,
    DEFAULT_MCTS_GOAL_WEIGHT,
    DEFAULT_MCTS_PATH_WEIGHT,
    run_ucb_mcts,
)
from rrt_planner import RectObstacle, inflate_obstacles
from utils.geometry import point_to_polyline_distance


Point2D = tuple[float, float]
Command = tuple[float, float, float]
_ROOT_VELOCITY_GET_WARNING_EMITTED = False
_ROOT_VELOCITY_SET_WARNING_EMITTED = False
_JOINT_STATE_GET_WARNING_EMITTED = False
_JOINT_STATE_SET_WARNING_EMITTED = False
_JOINT_TARGET_SET_WARNING_EMITTED = False
_POLICY_STATE_WARNING_EMITTED = False


@dataclass(frozen=True)
class PoseSample:
    x: float
    y: float
    z: float
    yaw: float


@dataclass(frozen=True)
class PoseError:
    dx: float
    dy: float
    dz: float
    dyaw: float

    @property
    def planar_error(self) -> float:
        return math.hypot(self.dx, self.dy)


@dataclass(frozen=True)
class PolicyStateSnapshot:
    root_position: tuple[float, float, float]
    root_orientation: tuple[float, float, float, float]
    root_linear_velocity: tuple[float, float, float]
    root_angular_velocity: tuple[float, float, float]
    dof_positions: tuple[float, ...]
    dof_velocities: tuple[float, ...]
    dof_position_targets: tuple[float, ...] | None
    previous_action: object | None
    current_action: object | None
    policy_counter: int


@dataclass(frozen=True)
class PpoRolloutResult:
    score: float
    commands: tuple[Command, ...]
    trajectory: tuple[PoseSample, ...]
    collided: bool
    out_of_bounds: bool
    final_distance: float
    min_clearance: float
    restore_error: PoseError
    planning_failed: bool
    goal_progress_reward: float = 0.0
    goal_bonus: float = 0.0
    collision_penalty: float = 0.0
    out_of_bounds_penalty: float = 0.0
    obstacle_proximity_penalty: float = 0.0
    yaw_rate_penalty: float = 0.0
    command_change_penalty: float = 0.0
    final_path_distance: float = float("inf")
    path_target_distance: float = float("inf")
    path_progress_reward: float = 0.0
    path_tracking_penalty: float = 0.0

    @property
    def first_command(self) -> Command:
        return self.commands[0] if self.commands else (0.0, 0.0, 0.0)

    @property
    def final_pose(self) -> PoseSample | None:
        return self.trajectory[-1] if self.trajectory else None


def _warn_missing_root_velocity_get(robot: object) -> None:
    global _ROOT_VELOCITY_GET_WARNING_EMITTED
    if _ROOT_VELOCITY_GET_WARNING_EMITTED:
        return
    _ROOT_VELOCITY_GET_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not read root velocities from "
        f"{type(robot).__name__}; snapshotting zero linear/angular velocity for Isaac 5.1 compatibility."
    )


def _warn_missing_root_velocity_set(robot: object) -> None:
    global _ROOT_VELOCITY_SET_WARNING_EMITTED
    if _ROOT_VELOCITY_SET_WARNING_EMITTED:
        return
    _ROOT_VELOCITY_SET_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not restore root velocities on "
        f"{type(robot).__name__}; skipping linear/angular velocity restore for Isaac 5.1 compatibility."
    )


def _warn_missing_joint_state_get(robot: object) -> None:
    global _JOINT_STATE_GET_WARNING_EMITTED
    if _JOINT_STATE_GET_WARNING_EMITTED:
        return
    _JOINT_STATE_GET_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not read articulation joint state from "
        f"{type(robot).__name__}; snapshotting empty DOF state for Isaac 5.1 compatibility."
    )


def _warn_missing_joint_state_set(robot: object) -> None:
    global _JOINT_STATE_SET_WARNING_EMITTED
    if _JOINT_STATE_SET_WARNING_EMITTED:
        return
    _JOINT_STATE_SET_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not restore articulation joint state on "
        f"{type(robot).__name__}; skipping DOF state restore for Isaac 5.1 compatibility."
    )


def _warn_missing_joint_target_set(robot: object) -> None:
    global _JOINT_TARGET_SET_WARNING_EMITTED
    if _JOINT_TARGET_SET_WARNING_EMITTED:
        return
    _JOINT_TARGET_SET_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not restore articulation joint position targets on "
        f"{type(robot).__name__}; skipping DOF target restore for Isaac 5.1 compatibility."
    )


def _warn_missing_policy_state_attr(policy: object, attr_name: str) -> None:
    global _POLICY_STATE_WARNING_EMITTED
    if _POLICY_STATE_WARNING_EMITTED:
        return
    _POLICY_STATE_WARNING_EMITTED = True
    print(
        "Warning: ppo_rollout_planner could not access optional policy history attribute "
        f"{attr_name!r} on {type(policy).__name__}; skipping unavailable policy-state snapshot/restore fields."
    )


def _to_numpy_array(value: object) -> np.ndarray:
    array_like = value
    if hasattr(array_like, "detach"):
        array_like = array_like.detach()
    if hasattr(array_like, "cpu"):
        array_like = array_like.cpu()
    if hasattr(array_like, "numpy"):
        try:
            array_like = array_like.numpy()
        except TypeError:
            pass
    return np.asarray(array_like, dtype=np.float32)


def _copy_policy_state_value(value: object) -> object:
    if value is None:
        return None
    if hasattr(value, "clone"):
        return value.clone()
    if hasattr(value, "copy"):
        return value.copy()
    return copy.deepcopy(value)


def _restore_policy_state_value(value: object) -> object:
    return _copy_policy_state_value(value)


def _get_optional_policy_state_attr(policy: object, attr_name: str, default: object = None) -> object:
    if hasattr(policy, attr_name):
        return getattr(policy, attr_name)
    _warn_missing_policy_state_attr(policy, attr_name)
    return default


def _restore_optional_policy_state_attr(policy: object, attr_name: str, value: object) -> None:
    if not hasattr(policy, attr_name):
        _warn_missing_policy_state_attr(policy, attr_name)
        return
    setattr(policy, attr_name, _restore_policy_state_value(value))


def _as_float_tuple(value: object, expected_len: int = 3) -> tuple[float, ...]:
    array = _to_numpy_array(value)
    if array.size == 0:
        return tuple(0.0 for _ in range(expected_len))

    if array.ndim > 1 and array.shape[-1] == expected_len:
        flat = array.reshape(-1, expected_len)[0]
    else:
        flat = array.reshape(-1)

    if flat.size < expected_len:
        padded = np.zeros(expected_len, dtype=np.float32)
        padded[: flat.size] = flat
        flat = padded
    else:
        flat = flat[:expected_len]
    return tuple(float(component) for component in flat.tolist())


def _as_float_sequence(value: object) -> tuple[float, ...]:
    array = _to_numpy_array(value)
    if array.size == 0:
        return tuple()

    if array.ndim > 1:
        flat = array.reshape(array.shape[0], -1)[0]
    else:
        flat = array.reshape(-1)
    return tuple(float(component) for component in flat.tolist())


def _get_articulation_joint_state(robot: object) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if hasattr(robot, "get_dof_positions") and hasattr(robot, "get_dof_velocities"):
        return _as_float_sequence(robot.get_dof_positions()), _as_float_sequence(robot.get_dof_velocities())

    if hasattr(robot, "get_joint_positions") and hasattr(robot, "get_joint_velocities"):
        return _as_float_sequence(robot.get_joint_positions()), _as_float_sequence(robot.get_joint_velocities())

    _warn_missing_joint_state_get(robot)
    return tuple(), tuple()


def _set_articulation_joint_state(
    robot: object,
    dof_positions: tuple[float, ...],
    dof_velocities: tuple[float, ...],
) -> None:
    if not dof_positions and not dof_velocities:
        _warn_missing_joint_state_set(robot)
        return

    if hasattr(robot, "set_dof_positions") and hasattr(robot, "set_dof_velocities"):
        robot.set_dof_positions(np.asarray([dof_positions], dtype=np.float32))
        robot.set_dof_velocities(np.asarray([dof_velocities], dtype=np.float32))
        return

    if hasattr(robot, "set_joint_positions") and hasattr(robot, "set_joint_velocities"):
        robot.set_joint_positions(np.asarray(dof_positions, dtype=np.float32))
        robot.set_joint_velocities(np.asarray(dof_velocities, dtype=np.float32))
        return

    _warn_missing_joint_state_set(robot)


def _get_articulation_joint_position_targets(robot: object) -> tuple[float, ...] | None:
    if hasattr(robot, "get_dof_position_targets"):
        return _as_float_sequence(robot.get_dof_position_targets())

    if hasattr(robot, "get_joint_position_targets"):
        return _as_float_sequence(robot.get_joint_position_targets())

    return None


def _set_articulation_joint_position_targets(robot: object, dof_position_targets: tuple[float, ...]) -> None:
    if not dof_position_targets:
        return

    if hasattr(robot, "set_dof_position_targets"):
        robot.set_dof_position_targets(np.asarray([dof_position_targets], dtype=np.float32))
        return

    if hasattr(robot, "set_joint_position_targets"):
        robot.set_joint_position_targets(np.asarray(dof_position_targets, dtype=np.float32))
        return

    _warn_missing_joint_target_set(robot)


def _get_articulation_root_velocities(robot: object) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if hasattr(robot, "get_velocities"):
        velocities = robot.get_velocities()
        if isinstance(velocities, (tuple, list)) and len(velocities) >= 2:
            linear_velocity, angular_velocity = velocities[0], velocities[1]
        else:
            velocity_array = _to_numpy_array(velocities)
            linear_velocity = velocity_array[..., :3]
            angular_velocity = velocity_array[..., 3:6]
        return _as_float_tuple(linear_velocity), _as_float_tuple(angular_velocity)

    if hasattr(robot, "get_linear_velocity") and hasattr(robot, "get_angular_velocity"):
        return _as_float_tuple(robot.get_linear_velocity()), _as_float_tuple(robot.get_angular_velocity())

    _warn_missing_root_velocity_get(robot)
    zero_velocity = (0.0, 0.0, 0.0)
    return zero_velocity, zero_velocity


def _set_articulation_root_velocities(
    robot: object,
    linear_velocity: object,
    angular_velocity: object,
) -> None:
    linear_velocity_tuple = _as_float_tuple(linear_velocity)
    angular_velocity_tuple = _as_float_tuple(angular_velocity)

    if hasattr(robot, "set_velocities"):
        robot.set_velocities(
            linear_velocities=np.asarray([linear_velocity_tuple], dtype=np.float32),
            angular_velocities=np.asarray([angular_velocity_tuple], dtype=np.float32),
        )
        return

    if hasattr(robot, "set_linear_velocity") and hasattr(robot, "set_angular_velocity"):
        robot.set_linear_velocity(np.asarray(linear_velocity_tuple, dtype=np.float32))
        robot.set_angular_velocity(np.asarray(angular_velocity_tuple, dtype=np.float32))
        return

    _warn_missing_root_velocity_set(robot)


def quaternion_wxyz_to_yaw(quaternion: tuple[float, float, float, float]) -> float:
    w, x, y, z = quaternion
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def measure_pose_error(reference_pose: PoseSample, restored_pose: PoseSample) -> PoseError:
    return PoseError(
        dx=restored_pose.x - reference_pose.x,
        dy=restored_pose.y - reference_pose.y,
        dz=restored_pose.z - reference_pose.z,
        dyaw=wrap_to_pi(restored_pose.yaw - reference_pose.yaw),
    )


def snapshot_spot_policy_state(spot_policy: object) -> PolicyStateSnapshot:
    """Capture articulation root state, DOF state, and Spot policy history."""
    position_wp, orientation_wp = spot_policy.robot.get_world_pose()
    linear_velocity, angular_velocity = _get_articulation_root_velocities(spot_policy.robot)
    dof_positions, dof_velocities = _get_articulation_joint_state(spot_policy.robot)

    dof_position_targets: tuple[float, ...] | None = None
    try:
        dof_position_targets = _get_articulation_joint_position_targets(spot_policy.robot)
    except Exception:
        dof_position_targets = None

    return PolicyStateSnapshot(
        root_position=tuple(float(value) for value in np.asarray(position_wp, dtype=np.float32).tolist()),
        root_orientation=tuple(float(value) for value in np.asarray(orientation_wp, dtype=np.float32).tolist()),
        root_linear_velocity=linear_velocity,
        root_angular_velocity=angular_velocity,
        dof_positions=dof_positions,
        dof_velocities=dof_velocities,
        dof_position_targets=dof_position_targets,
        previous_action=_copy_policy_state_value(_get_optional_policy_state_attr(spot_policy, "_previous_action")),
        current_action=_copy_policy_state_value(_get_optional_policy_state_attr(spot_policy, "_current_action")),
        policy_counter=int(_get_optional_policy_state_attr(spot_policy, "_policy_counter", 0)),
    )


def restore_spot_policy_state(spot_policy: object, snapshot: PolicyStateSnapshot) -> None:
    """Restore articulation root state, DOF state, and Spot policy history."""
    spot_policy.robot.set_world_pose(
        position=np.asarray(snapshot.root_position, dtype=np.float32),
        orientation=np.asarray(snapshot.root_orientation, dtype=np.float32),
    )
    _set_articulation_joint_state(
        spot_policy.robot,
        snapshot.dof_positions,
        snapshot.dof_velocities,
    )
    _set_articulation_root_velocities(
        spot_policy.robot,
        snapshot.root_linear_velocity,
        snapshot.root_angular_velocity,
    )
    if snapshot.dof_position_targets is not None:
        _set_articulation_joint_position_targets(spot_policy.robot, snapshot.dof_position_targets)

    _restore_optional_policy_state_attr(spot_policy, "_previous_action", snapshot.previous_action)
    _restore_optional_policy_state_attr(spot_policy, "_current_action", snapshot.current_action)
    _restore_optional_policy_state_attr(spot_policy, "_policy_counter", int(snapshot.policy_counter))


class PpoRolloutEvaluator:
    """Scores hypothetical command sequences executed by the real Spot PPO policy."""

    def __init__(
        self,
        *,
        world_size: Point2D,
        obstacle_inflation: float = 0.6,
        goal_radius: float = 0.5,
        goal_weight: float = DEFAULT_MCTS_GOAL_WEIGHT,
        clearance_weight: float = DEFAULT_MCTS_CLEARANCE_WEIGHT,
        path_weight: float = DEFAULT_MCTS_PATH_WEIGHT,
    ) -> None:
        self.world_size = world_size
        self.obstacle_inflation = obstacle_inflation
        self.goal_radius = goal_radius
        self.goal_weight = goal_weight
        self.clearance_weight = clearance_weight
        self.path_weight = path_weight

    def _bounds_margin(self) -> float:
        return max(0.0, self.obstacle_inflation)

    def _valid_bounds(self) -> tuple[float, float, float, float]:
        margin = self._bounds_margin()
        return (
            margin,
            self.world_size[0] - margin,
            margin,
            self.world_size[1] - margin,
        )

    def _is_in_bounds(self, point: Point2D) -> bool:
        min_x, max_x, min_y, max_y = self._valid_bounds()
        return min_x <= max_x and min_y <= max_y and min_x <= point[0] <= max_x and min_y <= point[1] <= max_y

    def _clearance_to_obstacle(self, point: Point2D, obstacle: RectObstacle) -> float:
        hx, hy = obstacle.half_extents
        dx = abs(point[0] - obstacle.center[0]) - hx
        dy = abs(point[1] - obstacle.center[1]) - hy
        outside_dx = max(dx, 0.0)
        outside_dy = max(dy, 0.0)
        if dx <= 0.0 and dy <= 0.0:
            return -min(-dx, -dy)
        return math.hypot(outside_dx, outside_dy)

    def _clearance_to_world_bounds(self, point: Point2D) -> float:
        min_x, max_x, min_y, max_y = self._valid_bounds()
        if not self._is_in_bounds(point):
            over_x = max(min_x - point[0], point[0] - max_x, 0.0)
            over_y = max(min_y - point[1], point[1] - max_y, 0.0)
            return -math.hypot(over_x, over_y)
        return min(point[0] - min_x, max_x - point[0], point[1] - min_y, max_y - point[1])

    def _score_trajectory(
        self,
        trajectory: tuple[PoseSample, ...],
        commands: tuple[Command, ...],
        goal_xy: Point2D,
        obstacles: list[RectObstacle],
        previous_command: Command | None,
        path_points: tuple[Point2D, ...] | None,
        path_target_xy: Point2D | None,
    ) -> tuple[object, ...]:
        if not trajectory:
            return (
                -1e9,
                True,
                True,
                float("inf"),
                -1.0,
                0.0,
                0.0,
                500.0,
                250.0,
                0.0,
                0.0,
                0.0,
                float("inf"),
                float("inf"),
                0.0,
                0.0,
            )

        inflated_obstacles = inflate_obstacles(obstacles, self.obstacle_inflation)
        start_distance = math.hypot(goal_xy[0] - trajectory[0].x, goal_xy[1] - trajectory[0].y)
        final_distance = math.hypot(goal_xy[0] - trajectory[-1].x, goal_xy[1] - trajectory[-1].y)
        collided = False
        out_of_bounds = False
        min_clearance = float("inf")
        obstacle_proximity_penalty = 0.0
        yaw_rate_penalty = 0.0
        command_change_penalty = 0.0
        final_path_distance = float("inf")
        path_target_distance = float("inf")
        last_command = previous_command

        for pose_sample in trajectory:
            bounds_clearance = self._clearance_to_world_bounds((pose_sample.x, pose_sample.y))
            min_clearance = min(min_clearance, bounds_clearance)
            if bounds_clearance < 0.0:
                out_of_bounds = True

            for obstacle in inflated_obstacles:
                clearance = self._clearance_to_obstacle((pose_sample.x, pose_sample.y), obstacle)
                min_clearance = min(min_clearance, clearance)
                if clearance < 0.0:
                    collided = True
                elif clearance < 0.75:
                    obstacle_proximity_penalty += (0.75 - clearance) ** 2

        for command in commands:
            yaw_rate_penalty += abs(command[2])
            if last_command is not None:
                command_change_penalty += abs(command[0] - last_command[0]) + 0.5 * abs(command[2] - last_command[2])
            last_command = command

        if path_points:
            final_path_distance = point_to_polyline_distance((trajectory[-1].x, trajectory[-1].y), path_points)
        if path_target_xy is not None:
            start_path_target_distance = math.hypot(path_target_xy[0] - trajectory[0].x, path_target_xy[1] - trajectory[0].y)
            path_target_distance = math.hypot(path_target_xy[0] - trajectory[-1].x, path_target_xy[1] - trajectory[-1].y)
            path_progress_reward = self.path_weight * (start_path_target_distance - path_target_distance)
        else:
            path_progress_reward = 0.0
        path_tracking_penalty = self.path_weight * final_path_distance if math.isfinite(final_path_distance) else 0.0

        progress_reward = self.goal_weight * (start_distance - final_distance)
        goal_bonus = 100.0 if final_distance <= self.goal_radius else 0.0
        collision_penalty = 500.0 if collided else 0.0
        out_of_bounds_penalty = 250.0 if out_of_bounds else 0.0
        score = (
            progress_reward
            + goal_bonus
            - 0.5 * self.goal_weight * final_distance
            - collision_penalty
            - out_of_bounds_penalty
            - self.clearance_weight * obstacle_proximity_penalty
            - 0.35 * yaw_rate_penalty
            - 0.50 * command_change_penalty
            + path_progress_reward
            - path_tracking_penalty
        )
        return (
            score,
            collided,
            out_of_bounds,
            final_distance,
            min_clearance,
            progress_reward,
            goal_bonus,
            collision_penalty,
            out_of_bounds_penalty,
            obstacle_proximity_penalty,
            yaw_rate_penalty,
            command_change_penalty,
            final_path_distance,
            path_target_distance,
            path_progress_reward,
            path_tracking_penalty,
        )

    def evaluate_rollout(
        self,
        *,
        snapshot: PolicyStateSnapshot,
        command_sequence: tuple[Command, ...],
        command_duration: float,
        goal_xy: Point2D,
        obstacles: list[RectObstacle],
        previous_command: Command | None,
        path_points: tuple[Point2D, ...] | None,
        path_target_xy: Point2D | None,
        restore_fn: Callable[[PolicyStateSnapshot], None],
        step_command_fn: Callable[[Command, float], tuple[PoseSample, ...]],
        get_pose_fn: Callable[[], PoseSample],
    ) -> PpoRolloutResult:
        try:
            restore_fn(snapshot)
            reference_pose = get_pose_fn()
            trajectory: list[PoseSample] = [reference_pose]
            for command in command_sequence:
                trajectory.extend(step_command_fn(command, command_duration))

            (
                score,
                collided,
                out_of_bounds,
                final_distance,
                min_clearance,
                progress_reward,
                goal_bonus,
                collision_penalty,
                out_of_bounds_penalty,
                obstacle_proximity_penalty,
                yaw_rate_penalty,
                command_change_penalty,
                final_path_distance,
                path_target_distance,
                path_progress_reward,
                path_tracking_penalty,
            ) = self._score_trajectory(
                tuple(trajectory), command_sequence, goal_xy, obstacles, previous_command, path_points, path_target_xy
            )
            restore_fn(snapshot)
            restored_pose = get_pose_fn()
            restore_error = measure_pose_error(reference_pose, restored_pose)
            return PpoRolloutResult(
                score=score,
                commands=command_sequence,
                trajectory=tuple(trajectory),
                collided=collided,
                out_of_bounds=out_of_bounds,
                final_distance=final_distance,
                min_clearance=min_clearance,
                restore_error=restore_error,
                planning_failed=False,
                goal_progress_reward=progress_reward,
                goal_bonus=goal_bonus,
                collision_penalty=collision_penalty,
                out_of_bounds_penalty=out_of_bounds_penalty,
                obstacle_proximity_penalty=obstacle_proximity_penalty,
                yaw_rate_penalty=yaw_rate_penalty,
                command_change_penalty=command_change_penalty,
                final_path_distance=final_path_distance,
                path_target_distance=path_target_distance,
                path_progress_reward=path_progress_reward,
                path_tracking_penalty=path_tracking_penalty,
            )
        except Exception:
            return PpoRolloutResult(
                score=-1e9,
                commands=command_sequence,
                trajectory=tuple(),
                collided=True,
                out_of_bounds=True,
                final_distance=float("inf"),
                min_clearance=-1.0,
                restore_error=PoseError(dx=float("inf"), dy=float("inf"), dz=float("inf"), dyaw=float("inf")),
                planning_failed=True,
                collision_penalty=500.0,
                out_of_bounds_penalty=250.0,
            )


class PpoRolloutPlanner:
    """Experimental UCB-style MCTS planner using real PPO rollouts for scoring.

    `num_rollouts` is the total command-sequence evaluation budget per planning
    call, including the zero-command baseline when the budget is positive.
    """

    def __init__(
        self,
        *,
        num_rollouts: int = 8,
        horizon_steps: int = 4,
        seed: int = 7,
        actions: tuple[Command, ...] = DEFAULT_ACTIONS,
    ) -> None:
        self.num_rollouts = num_rollouts
        self.horizon_steps = horizon_steps
        self.actions = actions
        self.seed = seed
        self._rng = random.Random(seed)

    def plan(
        self,
        *,
        previous_command: Command | None = None,
        evaluate_sequence: Callable[[tuple[Command, ...]], PpoRolloutResult],
    ) -> PpoRolloutResult:
        evaluation_cache: dict[tuple[Command, ...], PpoRolloutResult] = {}

        def cached_evaluate_sequence(command_sequence: tuple[Command, ...]) -> PpoRolloutResult:
            cached_result = evaluation_cache.get(command_sequence)
            if cached_result is not None:
                return cached_result
            result = evaluate_sequence(command_sequence)
            evaluation_cache[command_sequence] = result
            return result

        best_result, _ = run_ucb_mcts(
            actions=self.actions,
            horizon_steps=self.horizon_steps,
            num_simulations=self.num_rollouts,
            previous_command=previous_command,
            rng=self._rng,
            evaluate_sequence=cached_evaluate_sequence,
            score_fn=lambda result: result.score,
            zero_budget_result=PpoRolloutResult(
                score=-1e9,
                commands=tuple(),
                trajectory=tuple(),
                collided=False,
                out_of_bounds=False,
                final_distance=float("inf"),
                min_clearance=float("inf"),
                restore_error=PoseError(dx=0.0, dy=0.0, dz=0.0, dyaw=0.0),
                planning_failed=True,
            ),
        )
        return best_result


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
