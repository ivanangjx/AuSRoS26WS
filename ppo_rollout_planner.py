#!/usr/bin/env python3

"""Experimental PPO-in-the-loop rollout helpers for the AusROS workshop.

This module is intentionally separate from the lightweight kinematic planner.
It snapshots the current Spot articulation/policy state, evaluates hypothetical
command sequences by stepping the real PPO controller in Isaac physics, and then
restores the live state. This is slower and more fragile than the kinematic
planner, but it is a first controller-aware proof of concept.
"""

from __future__ import annotations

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
)
from rrt_planner import RectObstacle, inflate_obstacles
from utils.geometry import point_to_polyline_distance


Point2D = tuple[float, float]
Command = tuple[float, float, float]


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
    linear_vel_wp, angular_vel_wp = spot_policy.robot.get_velocities()
    dof_positions_wp = spot_policy.robot.get_dof_positions()
    dof_velocities_wp = spot_policy.robot.get_dof_velocities()

    dof_position_targets: tuple[float, ...] | None = None
    try:
        dof_position_targets_wp = spot_policy.robot.get_dof_position_targets()
        dof_position_targets = tuple(float(value) for value in dof_position_targets_wp.numpy()[0].tolist())
    except Exception:
        dof_position_targets = None

    return PolicyStateSnapshot(
        root_position=tuple(float(value) for value in np.asarray(position_wp, dtype=np.float32).tolist()),
        root_orientation=tuple(float(value) for value in np.asarray(orientation_wp, dtype=np.float32).tolist()),
        root_linear_velocity=tuple(float(value) for value in linear_vel_wp.numpy()[0].tolist()),
        root_angular_velocity=tuple(float(value) for value in angular_vel_wp.numpy()[0].tolist()),
        dof_positions=tuple(float(value) for value in dof_positions_wp.numpy()[0].tolist()),
        dof_velocities=tuple(float(value) for value in dof_velocities_wp.numpy()[0].tolist()),
        dof_position_targets=dof_position_targets,
        previous_action=spot_policy._previous_action.clone() if spot_policy._previous_action is not None else None,
        current_action=spot_policy._current_action.clone() if spot_policy._current_action is not None else None,
        policy_counter=int(spot_policy._policy_counter),
    )


def restore_spot_policy_state(spot_policy: object, snapshot: PolicyStateSnapshot) -> None:
    """Restore articulation root state, DOF state, and Spot policy history."""
    spot_policy.robot.set_world_pose(
        position=np.asarray(snapshot.root_position, dtype=np.float32),
        orientation=np.asarray(snapshot.root_orientation, dtype=np.float32),
    )
    spot_policy.robot.set_dof_positions(np.asarray([snapshot.dof_positions], dtype=np.float32))
    spot_policy.robot.set_dof_velocities(np.asarray([snapshot.dof_velocities], dtype=np.float32))
    spot_policy.robot.set_velocities(
        linear_velocities=np.asarray([snapshot.root_linear_velocity], dtype=np.float32),
        angular_velocities=np.asarray([snapshot.root_angular_velocity], dtype=np.float32),
    )
    if snapshot.dof_position_targets is not None:
        spot_policy.robot.set_dof_position_targets(np.asarray([snapshot.dof_position_targets], dtype=np.float32))

    spot_policy._previous_action = snapshot.previous_action.clone() if snapshot.previous_action is not None else None
    spot_policy._current_action = snapshot.current_action.clone() if snapshot.current_action is not None else None
    spot_policy._policy_counter = int(snapshot.policy_counter)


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

    def _is_in_bounds(self, point: Point2D) -> bool:
        return 0.0 <= point[0] <= self.world_size[0] and 0.0 <= point[1] <= self.world_size[1]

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
        if not self._is_in_bounds(point):
            over_x = max(-point[0], point[0] - self.world_size[0], 0.0)
            over_y = max(-point[1], point[1] - self.world_size[1], 0.0)
            return -math.hypot(over_x, over_y)
        return min(point[0], self.world_size[0] - point[0], point[1], self.world_size[1] - point[1])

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
    """Experimental command planner using real PPO rollouts for scoring."""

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

    def _sample_command_sequence(self, previous_command: Command | None) -> tuple[Command, ...]:
        commands: list[Command] = []
        current_command = previous_command if previous_command is not None else self._rng.choice(self.actions)
        for _ in range(self.horizon_steps):
            if commands and self._rng.random() < 0.65:
                current_command = commands[-1]
            elif previous_command is not None and not commands and self._rng.random() < 0.30:
                current_command = previous_command
            else:
                current_command = self._rng.choice(self.actions)
            commands.append(current_command)
        return tuple(commands)

    def plan(
        self,
        *,
        previous_command: Command | None = None,
        evaluate_sequence: Callable[[tuple[Command, ...]], PpoRolloutResult],
    ) -> PpoRolloutResult:
        best_result = evaluate_sequence(tuple((0.0, 0.0, 0.0) for _ in range(self.horizon_steps)))

        for action in self.actions:
            repeated_command_sequence = tuple(action for _ in range(self.horizon_steps))
            result = evaluate_sequence(repeated_command_sequence)
            if result.score > best_result.score:
                best_result = result

        for _ in range(max(0, self.num_rollouts - len(self.actions) - 1)):
            result = evaluate_sequence(self._sample_command_sequence(previous_command=previous_command))
            if result.score > best_result.score:
                best_result = result

        return best_result


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
