#!/usr/bin/env python3

"""Lightweight UCB-style command-space MCTS for workshop Spot demos."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable, TypeVar

from rrt_planner import RectObstacle, inflate_obstacles
from utils.geometry import point_to_polyline_distance


Point2D = tuple[float, float]
Command = tuple[float, float, float]
DEFAULT_MCTS_GOAL_WEIGHT = 6.0
DEFAULT_MCTS_CLEARANCE_WEIGHT = 10.0
DEFAULT_MCTS_PATH_WEIGHT = 4.0
DEFAULT_MCTS_UCB_EXPLORATION = 1.4
DEFAULT_MCTS_SCORE_NORMALIZATION = 100.0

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


ResultT = TypeVar("ResultT")


@dataclass
class _SequenceSearchNode:
    prefix_commands: tuple[Command, ...]
    parent: "_SequenceSearchNode | None"
    visits: int = 0
    total_value: float = 0.0
    children: dict[Command, "_SequenceSearchNode"] = field(default_factory=dict)
    untried_actions: list[Command] = field(default_factory=list)
    best_result: object | None = None
    best_score: float = -float("inf")

    @property
    def depth(self) -> int:
        return len(self.prefix_commands)

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0


def _initial_action_order(actions: tuple[Command, ...], *, rng: random.Random) -> list[Command]:
    ordered_actions = list(actions)
    rng.shuffle(ordered_actions)
    return ordered_actions


def _rollout_completion(
    *,
    prefix_commands: tuple[Command, ...],
    actions: tuple[Command, ...],
    horizon_steps: int,
    previous_command: Command | None,
    rng: random.Random,
) -> tuple[Command, ...]:
    commands = list(prefix_commands)
    while len(commands) < horizon_steps:
        if commands and rng.random() < 0.65:
            next_command = commands[-1]
        elif not commands and previous_command is not None and rng.random() < 0.25:
            next_command = previous_command
        else:
            next_command = rng.choice(actions)
        commands.append(next_command)
    return tuple(commands)


def _normalized_rollout_value(score: float) -> float:
    return math.tanh(score / DEFAULT_MCTS_SCORE_NORMALIZATION)


def _ucb_score(parent: _SequenceSearchNode, child: _SequenceSearchNode, *, exploration_constant: float) -> float:
    if child.visits == 0:
        return float("inf")
    exploration = exploration_constant * math.sqrt(math.log(max(1, parent.visits)) / child.visits)
    return child.mean_value + exploration


def run_ucb_mcts(
    *,
    actions: tuple[Command, ...],
    horizon_steps: int,
    num_simulations: int,
    previous_command: Command | None,
    rng: random.Random,
    evaluate_sequence: Callable[[tuple[Command, ...]], ResultT],
    score_fn: Callable[[ResultT], float],
    exploration_constant: float = DEFAULT_MCTS_UCB_EXPLORATION,
    zero_budget_result: ResultT | None = None,
) -> tuple[ResultT, tuple[ResultT, ...]]:
    """Search over discrete command sequences with UCB-guided tree expansion.

    `num_simulations` is the total evaluation budget. When the budget is at least
    one, the first evaluation is always the zero-command baseline. Remaining
    budget, if any, is spent on UCB-guided simulations.
    """

    if num_simulations <= 0 and zero_budget_result is not None:
        return zero_budget_result, tuple()

    root = _SequenceSearchNode(
        prefix_commands=tuple(),
        parent=None,
        untried_actions=_initial_action_order(actions, rng=rng) if horizon_steps > 0 else [],
    )
    candidate_results: list[ResultT] = []

    zero_sequence = tuple((0.0, 0.0, 0.0) for _ in range(horizon_steps))
    best_result = evaluate_sequence(zero_sequence)
    best_score = score_fn(best_result)
    candidate_results.append(best_result)
    root.visits = 1
    root.total_value = _normalized_rollout_value(best_score)
    root.best_result = best_result
    root.best_score = best_score

    if num_simulations <= 0:
        return best_result, tuple(candidate_results)

    simulation_budget = max(0, num_simulations - 1)
    for _ in range(simulation_budget):
        node = root
        while node.depth < horizon_steps and not node.untried_actions and node.children:
            node = max(
                node.children.values(),
                key=lambda child: _ucb_score(node, child, exploration_constant=exploration_constant),
            )

        if node.depth < horizon_steps and node.untried_actions:
            action = node.untried_actions.pop()
            node = node.children.setdefault(
                action,
                _SequenceSearchNode(
                    prefix_commands=node.prefix_commands + (action,),
                    parent=node,
                    untried_actions=_initial_action_order(actions, rng=rng)
                    if len(node.prefix_commands) + 1 < horizon_steps
                    else [],
                ),
            )

        full_sequence = _rollout_completion(
            prefix_commands=node.prefix_commands,
            actions=actions,
            horizon_steps=horizon_steps,
            previous_command=previous_command,
            rng=rng,
        )
        result = evaluate_sequence(full_sequence)
        score = score_fn(result)
        candidate_results.append(result)
        if score > best_score:
            best_result = result
            best_score = score

        normalized_value = _normalized_rollout_value(score)
        current: _SequenceSearchNode | None = node
        while current is not None:
            current.visits += 1
            current.total_value += normalized_value
            if score > current.best_score:
                current.best_result = result
                current.best_score = score
            current = current.parent

    if root.children:
        selected_child = max(
            root.children.values(),
            key=lambda child: (child.visits, child.mean_value),
        )
        selected_result = selected_child.best_result if selected_child.best_result is not None else best_result
    else:
        selected_result = best_result

    return selected_result, tuple(candidate_results)


class CommandMCTSPlanner:
    """Workshop-friendly command planner using UCB-guided MCTS rollouts."""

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
        min_x, max_x, min_y, max_y = self._valid_bounds()
        return min_x <= max_x and min_y <= max_y and min_x <= point[0] <= max_x and min_y <= point[1] <= max_y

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
        min_x, max_x, min_y, max_y = self._valid_bounds()
        if not self._is_in_bounds(point):
            over_x = max(min_x - point[0], point[0] - max_x, 0.0)
            over_y = max(min_y - point[1], point[1] - max_y, 0.0)
            return -math.hypot(over_x, over_y)
        return min(point[0] - min_x, max_x - point[0], point[1] - min_y, max_y - point[1])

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

    def _zero_budget_result(
        self,
        *,
        start_state: KinematicState,
        goal_xy: Point2D,
        path_points: tuple[Point2D, ...] | None,
        path_target_xy: Point2D | None,
    ) -> RolloutResult:
        min_clearance = self._clearance_to_world_bounds((start_state.x, start_state.y))
        collided = False
        out_of_bounds = min_clearance < 0.0
        obstacle_proximity_penalty = 0.0
        for obstacle in self.inflated_obstacles:
            clearance = self._clearance_to_obstacle((start_state.x, start_state.y), obstacle)
            min_clearance = min(min_clearance, clearance)
            if clearance < 0.0:
                collided = True
            elif clearance < 0.75:
                obstacle_proximity_penalty += (0.75 - clearance) ** 2

        final_path_distance = point_to_polyline_distance((start_state.x, start_state.y), path_points) if path_points else float("inf")
        path_target_distance = (
            math.hypot(path_target_xy[0] - start_state.x, path_target_xy[1] - start_state.y)
            if path_target_xy is not None
            else float("inf")
        )
        path_tracking_penalty = self.path_weight * final_path_distance if math.isfinite(final_path_distance) else 0.0
        final_distance = math.hypot(goal_xy[0] - start_state.x, goal_xy[1] - start_state.y)
        goal_bonus = 100.0 if final_distance <= self.goal_radius else 0.0
        collision_penalty = 500.0 if collided else 0.0
        out_of_bounds_penalty = 250.0 if out_of_bounds else 0.0
        score = (
            goal_bonus
            - 0.5 * self.goal_weight * final_distance
            - collision_penalty
            - out_of_bounds_penalty
            - self.clearance_weight * obstacle_proximity_penalty
            - path_tracking_penalty
        )
        return RolloutResult(
            score=score,
            commands=tuple(),
            trajectory=(start_state,),
            collided=collided,
            out_of_bounds=out_of_bounds,
            final_distance=final_distance,
            min_clearance=min_clearance,
            goal_bonus=goal_bonus,
            collision_penalty=collision_penalty,
            out_of_bounds_penalty=out_of_bounds_penalty,
            obstacle_proximity_penalty=obstacle_proximity_penalty,
            final_path_distance=final_path_distance,
            path_target_distance=path_target_distance,
            path_tracking_penalty=path_tracking_penalty,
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
        selected_result, candidate_results = run_ucb_mcts(
            actions=self.actions,
            horizon_steps=self.horizon_steps,
            num_simulations=self.num_rollouts,
            previous_command=previous_command,
            rng=self._rng,
            evaluate_sequence=lambda commands: self._score_rollout(
                start_state,
                goal_xy,
                commands,
                previous_command,
                path_points,
                path_target_xy,
            ),
            score_fn=lambda result: result.score,
            zero_budget_result=self._zero_budget_result(
                start_state=start_state,
                goal_xy=goal_xy,
                path_points=path_points,
                path_target_xy=path_target_xy,
            ),
        )
        unique_candidate_results: dict[tuple[Command, ...], RolloutResult] = {}
        for result in candidate_results:
            existing_result = unique_candidate_results.get(result.commands)
            if existing_result is None or result.score > existing_result.score:
                unique_candidate_results[result.commands] = result
        ranked_candidates = tuple(
            self._to_rollout_visualization(result)
            for result in sorted(unique_candidate_results.values(), key=lambda result: result.score, reverse=True)
        )

        return RolloutResult(
            score=selected_result.score,
            commands=selected_result.commands,
            trajectory=selected_result.trajectory,
            collided=selected_result.collided,
            out_of_bounds=selected_result.out_of_bounds,
            final_distance=selected_result.final_distance,
            min_clearance=selected_result.min_clearance,
            goal_progress_reward=selected_result.goal_progress_reward,
            goal_bonus=selected_result.goal_bonus,
            collision_penalty=selected_result.collision_penalty,
            out_of_bounds_penalty=selected_result.out_of_bounds_penalty,
            obstacle_proximity_penalty=selected_result.obstacle_proximity_penalty,
            yaw_rate_penalty=selected_result.yaw_rate_penalty,
            command_change_penalty=selected_result.command_change_penalty,
            final_path_distance=selected_result.final_path_distance,
            path_target_distance=selected_result.path_target_distance,
            path_progress_reward=selected_result.path_progress_reward,
            path_tracking_penalty=selected_result.path_tracking_penalty,
            candidate_rollouts=ranked_candidates,
        )


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
