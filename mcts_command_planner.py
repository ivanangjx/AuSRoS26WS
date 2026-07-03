#!/usr/bin/env python3

"""Lightweight command-space online planner for workshop Spot demos.

Despite the class name, this first version uses a random-shooting MPC-style
search over discrete commands rather than full UCT tree search. That keeps the
implementation short and robust while still planning in the same command space
that the Spot PPO controller consumes: [vx, vy, yaw_rate].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from rrt_planner import RectObstacle, inflate_obstacles
from utils.geometry import point_to_polyline_distance


Point2D = tuple[float, float]
Command = tuple[float, float, float]
DEFAULT_MCTS_GOAL_WEIGHT = 6.0
DEFAULT_MCTS_CLEARANCE_WEIGHT = 10.0
DEFAULT_MCTS_PATH_WEIGHT = 4.0

DEFAULT_ACTIONS: tuple[Command, ...] = (
    (0.40, 0.0, 0.00),
    (0.35, 0.0, 0.35),
    (0.35, 0.0, -0.35),
    (0.20, 0.0, 0.65),
    (0.20, 0.0, -0.65),
    (0.00, 0.0, 0.75),
    (0.00, 0.0, -0.75),
    (0.00, 0.0, 0.00),
)


@dataclass(frozen=True)
class KinematicState:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class RolloutResult:
    score: float
    commands: tuple[Command, ...]
    trajectory: tuple[KinematicState, ...]
    collided: bool
    out_of_bounds: bool
    final_distance: float
    min_clearance: float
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
    candidate_rollouts: tuple["RolloutVisualization", ...] = ()

    @property
    def first_command(self) -> Command:
        return self.commands[0] if self.commands else (0.0, 0.0, 0.0)

    @property
    def final_state(self) -> KinematicState | None:
        return self.trajectory[-1] if self.trajectory else None


@dataclass(frozen=True)
class RolloutVisualization:
    trajectory: tuple[KinematicState, ...]
    score: float
    collided: bool
    out_of_bounds: bool


class CommandMCTSPlanner:
    """Workshop-friendly command planner using random-shooting MPC rollouts."""

    def __init__(
        self,
        *,
        world_size: Point2D,
        obstacles: list[RectObstacle],
        obstacle_inflation: float = 0.6,
        goal_radius: float = 0.5,
        num_rollouts: int = 200,
        horizon_steps: int = 12,
        rollout_dt: float = 0.25,
        seed: int = 7,
        actions: tuple[Command, ...] = DEFAULT_ACTIONS,
        goal_weight: float = DEFAULT_MCTS_GOAL_WEIGHT,
        clearance_weight: float = DEFAULT_MCTS_CLEARANCE_WEIGHT,
        path_weight: float = DEFAULT_MCTS_PATH_WEIGHT,
    ) -> None:
        self.world_size = world_size
        self.original_obstacles = list(obstacles)
        self.obstacle_inflation = obstacle_inflation
        self.inflated_obstacles = inflate_obstacles(obstacles, obstacle_inflation)
        self.goal_radius = goal_radius
        self.num_rollouts = num_rollouts
        self.horizon_steps = horizon_steps
        self.rollout_dt = rollout_dt
        self.actions = actions
        self.goal_weight = goal_weight
        self.clearance_weight = clearance_weight
        self.path_weight = path_weight
        self.seed = seed
        self._rng = random.Random(seed)

    def update_obstacles(self, obstacles: list[RectObstacle], *, obstacle_inflation: float | None = None) -> None:
        """Update known obstacle positions for online planning.

        This is for known obstacles whose USD transforms may move during runtime.
        It is not a perception system; callers must provide the current obstacle list.
        """
        self.original_obstacles = list(obstacles)
        inflation = obstacle_inflation if obstacle_inflation is not None else self.obstacle_inflation
        self.obstacle_inflation = inflation
        self.inflated_obstacles = inflate_obstacles(self.original_obstacles, inflation)

    def _is_in_bounds(self, point: Point2D) -> bool:
        return 0.0 <= point[0] <= self.world_size[0] and 0.0 <= point[1] <= self.world_size[1]

    def _step(self, state: KinematicState, command: Command) -> KinematicState:
        yaw_next = wrap_to_pi(state.yaw + command[2] * self.rollout_dt)
        x_next = state.x + command[0] * math.cos(state.yaw) * self.rollout_dt
        y_next = state.y + command[0] * math.sin(state.yaw) * self.rollout_dt
        return KinematicState(x=x_next, y=y_next, yaw=yaw_next)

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

    def _sample_rollout_commands(self, previous_command: Command | None) -> tuple[Command, ...]:
        commands: list[Command] = []
        current_command = previous_command if previous_command is not None else self._rng.choice(self.actions)
        for _ in range(self.horizon_steps):
            if commands and self._rng.random() < 0.65:
                current_command = commands[-1]
            elif previous_command is not None and not commands and self._rng.random() < 0.25:
                current_command = previous_command
            else:
                current_command = self._rng.choice(self.actions)
            commands.append(current_command)
        return tuple(commands)

    def _score_rollout(
        self,
        start_state: KinematicState,
        goal_xy: Point2D,
        commands: tuple[Command, ...],
        previous_command: Command | None,
        path_points: tuple[Point2D, ...] | None,
        path_target_xy: Point2D | None,
    ) -> RolloutResult:
        trajectory: list[KinematicState] = [start_state]
        state = start_state
        start_distance = math.hypot(goal_xy[0] - start_state.x, goal_xy[1] - start_state.y)
        collided = False
        out_of_bounds = False
        min_clearance = float("inf")
        obstacle_proximity_penalty = 0.0
        yaw_rate_penalty = 0.0
        command_change_penalty = 0.0
        final_path_distance = float("inf")
        path_target_distance = float("inf")
        last_command = previous_command

        for command in commands:
            state = self._step(state, command)
            trajectory.append(state)

            bounds_clearance = self._clearance_to_world_bounds((state.x, state.y))
            min_clearance = min(min_clearance, bounds_clearance)
            if bounds_clearance < 0.0:
                out_of_bounds = True

            for obstacle in self.inflated_obstacles:
                clearance = self._clearance_to_obstacle((state.x, state.y), obstacle)
                min_clearance = min(min_clearance, clearance)
                if clearance < 0.0:
                    collided = True
                elif clearance < 0.75:
                    obstacle_proximity_penalty += (0.75 - clearance) ** 2

            yaw_rate_penalty += abs(command[2])
            if last_command is not None:
                command_change_penalty += abs(command[0] - last_command[0]) + 0.5 * abs(command[2] - last_command[2])
            last_command = command

        if path_points:
            final_path_distance = point_to_polyline_distance((state.x, state.y), path_points)
        if path_target_xy is not None:
            start_path_target_distance = math.hypot(path_target_xy[0] - start_state.x, path_target_xy[1] - start_state.y)
            path_target_distance = math.hypot(path_target_xy[0] - state.x, path_target_xy[1] - state.y)
            path_progress_reward = self.path_weight * (start_path_target_distance - path_target_distance)
        else:
            path_progress_reward = 0.0
        path_tracking_penalty = self.path_weight * final_path_distance if math.isfinite(final_path_distance) else 0.0
        final_distance = math.hypot(goal_xy[0] - state.x, goal_xy[1] - state.y)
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
        return RolloutResult(
            score=score,
            commands=commands,
            trajectory=tuple(trajectory),
            collided=collided,
            out_of_bounds=out_of_bounds,
            final_distance=final_distance,
            min_clearance=min_clearance,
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

    def _to_rollout_visualization(self, rollout_result: RolloutResult) -> RolloutVisualization:
        return RolloutVisualization(
            trajectory=rollout_result.trajectory,
            score=rollout_result.score,
            collided=rollout_result.collided,
            out_of_bounds=rollout_result.out_of_bounds,
        )

    def plan(
        self,
        *,
        start_pose: tuple[float, float, float],
        goal_xy: Point2D,
        previous_command: Command | None = None,
        path_points: tuple[Point2D, ...] | None = None,
        path_target_xy: Point2D | None = None,
    ) -> RolloutResult:
        start_state = KinematicState(x=start_pose[0], y=start_pose[1], yaw=start_pose[2])
        candidate_results: list[RolloutResult] = []
        best_result = self._score_rollout(
            start_state,
            goal_xy,
            tuple((0.0, 0.0, 0.0) for _ in range(self.horizon_steps)),
            previous_command,
            path_points,
            path_target_xy,
        )
        candidate_results.append(best_result)

        for action in self.actions:
            warm_start_commands = tuple(action for _ in range(self.horizon_steps))
            result = self._score_rollout(start_state, goal_xy, warm_start_commands, previous_command, path_points, path_target_xy)
            candidate_results.append(result)
            if result.score > best_result.score:
                best_result = result

        for _ in range(max(0, self.num_rollouts - len(self.actions) - 1)):
            commands = self._sample_rollout_commands(previous_command)
            result = self._score_rollout(start_state, goal_xy, commands, previous_command, path_points, path_target_xy)
            candidate_results.append(result)
            if result.score > best_result.score:
                best_result = result

        return RolloutResult(
            score=best_result.score,
            commands=best_result.commands,
            trajectory=best_result.trajectory,
            collided=best_result.collided,
            out_of_bounds=best_result.out_of_bounds,
            final_distance=best_result.final_distance,
            min_clearance=best_result.min_clearance,
            goal_progress_reward=best_result.goal_progress_reward,
            goal_bonus=best_result.goal_bonus,
            collision_penalty=best_result.collision_penalty,
            out_of_bounds_penalty=best_result.out_of_bounds_penalty,
            obstacle_proximity_penalty=best_result.obstacle_proximity_penalty,
            yaw_rate_penalty=best_result.yaw_rate_penalty,
            command_change_penalty=best_result.command_change_penalty,
            final_path_distance=best_result.final_path_distance,
            path_target_distance=best_result.path_target_distance,
            path_progress_reward=best_result.path_progress_reward,
            path_tracking_penalty=best_result.path_tracking_penalty,
            candidate_rollouts=tuple(self._to_rollout_visualization(result) for result in candidate_results),
        )


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
