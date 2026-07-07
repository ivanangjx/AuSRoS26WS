#!/usr/bin/env python3

"""Standalone kinodynamic RRT helpers for workshop command-space planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Callable

from rrt_planner import RectObstacle, inflate_obstacles
from utils.geometry import clamp, point_to_polyline_distance, wrap_to_pi


Point2D = tuple[float, float]
Command = tuple[float, float, float]
PolicyRolloutScorer = Callable[
    ["KinoState", Command | None, Command, tuple["KinoState", ...], Point2D],
    float,
]


@dataclass(frozen=True)
class KinoState:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class KinoPolicyWeights:
    smoothness_weight: float = 1.0
    limit_weight: float = 0.5
    lateral_weight: float = 0.5
    yawrate_weight: float = 0.3


@dataclass(frozen=True)
class KinoCommandCalibration:
    model: str = "scaled_command_v1"
    vx_scale: float = 1.0
    vy_scale: float = 1.0
    yaw_rate_scale: float = 1.0

    def apply(self, command: Command) -> Command:
        return (
            self.vx_scale * command[0],
            self.vy_scale * command[1],
            self.yaw_rate_scale * command[2],
        )

    def to_metadata(self, *, path: str | None = None) -> dict[str, object]:
        metadata: dict[str, object] = {
            "model": self.model,
            "vx_scale": self.vx_scale,
            "vy_scale": self.vy_scale,
            "yaw_rate_scale": self.yaw_rate_scale,
        }
        if path:
            metadata["path"] = path
        return metadata


@dataclass(frozen=True)
class KinoPlannerParameters:
    max_iters: int
    step_duration: float
    dt: float
    goal_radius: float
    goal_bias: float
    action_samples: int
    obstacle_inflation: float
    robot_radius: float
    edge_resolution: float
    debug_every: int
    seed: int
    command_limits: Command
    action_primitive_count: int
    guide_waypoint_count: int
    guide_weight: float
    guide_sample_rate: float
    policy_weights: KinoPolicyWeights


@dataclass(frozen=True)
class KinoRrtNode:
    x: float
    y: float
    yaw: float
    parent_index: int
    command_from_parent: Command | None
    trajectory_from_parent: tuple[KinoState, ...]
    cost: float
    depth: int
    score: float
    min_clearance: float

    @property
    def state(self) -> KinoState:
        return KinoState(self.x, self.y, self.yaw)


@dataclass(frozen=True)
class KinoRrtResult:
    success: bool
    reason: str
    nodes: list[KinoRrtNode]
    parents: list[int]
    states: list[KinoState]
    commands: list[Command]
    command_dt: float
    step_duration: float
    path_length: float
    planning_time: float
    mode: str
    parameters: KinoPlannerParameters

    @property
    def node_count(self) -> int:
        return len(self.nodes)


def build_kinodynamic_action_primitives(
    *,
    max_vx: float,
    max_vy: float,
    max_yaw_rate: float,
    supports_lateral_velocity: bool,
    action_set: str = "default",
    sanitize_command: Callable[[float, float, float], Command] | None = None,
) -> tuple[Command, ...]:
    """Build a compact, workshop-friendly command library."""

    def sanitize(vx: float, vy: float, yaw_rate: float) -> Command:
        if sanitize_command is not None:
            return sanitize_command(vx, vy, yaw_rate)
        return (
            clamp(vx, -max_vx, max_vx),
            clamp(vy, -max_vy, max_vy) if supports_lateral_velocity else 0.0,
            clamp(yaw_rate, -max_yaw_rate, max_yaw_rate),
        )

    if action_set == "simple3":
        raw_actions = (
            (max_vx, 0.0, 0.0),
            (0.0, 0.0, max_yaw_rate),
            (0.0, 0.0, -max_yaw_rate),
        )
    elif action_set == "default":
        lateral_scale = 0.60 if supports_lateral_velocity and max_vy > 0.0 else 0.0
        raw_actions = (
            (max_vx, 0.0, 0.0),
            (0.55 * max_vx, 0.0, 0.0),
            (0.70 * max_vx, 0.0, 0.60 * max_yaw_rate),
            (0.70 * max_vx, 0.0, -0.60 * max_yaw_rate),
            (0.35 * max_vx, 0.0, max_yaw_rate),
            (0.35 * max_vx, 0.0, -max_yaw_rate),
            (0.0, 0.0, max_yaw_rate),
            (0.0, 0.0, -max_yaw_rate),
            (0.20 * max_vx, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        if lateral_scale > 0.0:
            raw_actions += (
                (0.60 * max_vx, lateral_scale * max_vy, 0.0),
                (0.60 * max_vx, -lateral_scale * max_vy, 0.0),
                (0.50 * max_vx, lateral_scale * max_vy, 0.40 * max_yaw_rate),
                (0.50 * max_vx, -lateral_scale * max_vy, -0.40 * max_yaw_rate),
            )
    else:
        raise ValueError(f"Unsupported kinodynamic action set: {action_set}")

    unique_actions: list[Command] = []
    seen: set[Command] = set()
    for raw_action in raw_actions:
        action = sanitize(*raw_action)
        rounded_action = tuple(round(value, 6) for value in action)
        if rounded_action in seen:
            continue
        seen.add(rounded_action)
        unique_actions.append(action)
    return tuple(unique_actions)


def save_kinodynamic_plan(
    *,
    result: KinoRrtResult,
    save_path: Path | str,
    planner_name: str,
    environment_name: str | None,
    environment_path: str | None,
    start: KinoState,
    goal: Point2D,
    executed_trajectory: list[dict[str, object]] | None = None,
    robot_name: str | None = None,
    calibration: KinoCommandCalibration | None = None,
    calibration_path: str | None = None,
) -> None:
    payload = {
        "planner": planner_name,
        "mode": result.mode,
        "environment_name": environment_name,
        "environment_path": environment_path,
        "start": asdict(start),
        "goal": {"x": goal[0], "y": goal[1]},
        "states": [asdict(state) for state in result.states],
        "commands": [list(command) for command in result.commands],
        "parameters": asdict(result.parameters),
        "success": result.success,
        "reason": result.reason,
        "planning_time": result.planning_time,
        "path_length": result.path_length,
        "nodes": [
            {
                **asdict(node),
                "trajectory_from_parent": [asdict(state) for state in node.trajectory_from_parent],
            }
            for node in result.nodes
        ],
    }
    if robot_name is not None:
        payload["robot"] = robot_name
    if calibration is not None:
        payload["calibration"] = calibration.to_metadata(path=calibration_path)
    if executed_trajectory is not None:
        payload["executed_trajectory"] = executed_trajectory
    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_kino_command_calibration(path: Path | str) -> KinoCommandCalibration:
    calibration_path = Path(path)
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Calibration file '{calibration_path}' must contain a JSON object")
    model = str(payload.get("model", "scaled_command_v1"))
    if model != "scaled_command_v1":
        raise ValueError(
            f"Calibration file '{calibration_path}' uses unsupported model '{model}'; expected 'scaled_command_v1'"
        )

    def read_scale(name: str) -> float:
        if name not in payload:
            raise ValueError(f"Calibration file '{calibration_path}' is missing '{name}'")
        value = float(payload[name])
        if not math.isfinite(value):
            raise ValueError(f"Calibration file '{calibration_path}' has non-finite '{name}'={payload[name]!r}")
        return value

    return KinoCommandCalibration(
        model=model,
        vx_scale=read_scale("vx_scale"),
        vy_scale=read_scale("vy_scale"),
        yaw_rate_scale=read_scale("yaw_rate_scale"),
    )


class KinodynamicRrtPlanner:
    """Command-space kinodynamic RRT with analytic rollout and optional policy-aware scoring."""

    def __init__(
        self,
        *,
        world_size: Point2D,
        obstacles: list[RectObstacle],
        command_limits: Command,
        action_primitives: tuple[Command, ...],
        mode: str,
        max_iters: int = 4000,
        step_duration: float = 0.6,
        dt: float = 0.1,
        goal_radius: float = 0.5,
        goal_bias: float = 0.12,
        action_samples: int = 0,
        obstacle_inflation: float = 0.35,
        robot_radius: float = 0.25,
        edge_resolution: float = 0.1,
        debug_every: int = 200,
        seed: int = 7,
        guide_path: tuple[Point2D, ...] | None = None,
        guide_weight: float = 0.0,
        guide_sample_rate: float = 0.0,
        policy_weights: KinoPolicyWeights | None = None,
        policy_rollout_scorer: PolicyRolloutScorer | None = None,
        calibration: KinoCommandCalibration | None = None,
    ) -> None:
        if mode not in {"lite", "policy"}:
            raise ValueError(f"Unsupported kinodynamic RRT mode: {mode}")
        self.world_size = world_size
        self.original_obstacles = list(obstacles)
        self.command_limits = command_limits
        self.action_primitives = action_primitives
        self.mode = mode
        self.max_iters = max_iters
        self.step_duration = step_duration
        self.dt = dt
        self.goal_radius = goal_radius
        self.goal_bias = goal_bias
        self.action_samples = action_samples
        self.obstacle_inflation = obstacle_inflation
        self.robot_radius = robot_radius
        self.edge_resolution = edge_resolution
        self.debug_every = debug_every
        self.seed = seed
        self.guide_path = tuple(guide_path or ())
        self.guide_weight = max(0.0, guide_weight)
        self.guide_sample_rate = clamp(guide_sample_rate, 0.0, 1.0) if len(self.guide_path) >= 2 else 0.0
        self.policy_weights = policy_weights or KinoPolicyWeights()
        self.policy_rollout_scorer = policy_rollout_scorer
        self.command_calibration = calibration if mode == "lite" and calibration is not None else KinoCommandCalibration()
        self.inflated_obstacles = inflate_obstacles(
            self.original_obstacles,
            self.obstacle_inflation * 0.5,
        )
        self._guide_segment_lengths = tuple(
            math.dist(start_xy, end_xy) for start_xy, end_xy in zip(self.guide_path[:-1], self.guide_path[1:])
        )
        self._guide_total_length = sum(self._guide_segment_lengths)
        self._rng = random.Random(seed)

    def _world_bounds_margin(self) -> float:
        return max(0.0, self.robot_radius + 0.5 * self.obstacle_inflation)

    def _valid_world_bounds(self) -> tuple[float, float, float, float]:
        margin = self._world_bounds_margin()
        return (
            margin,
            self.world_size[0] - margin,
            margin,
            self.world_size[1] - margin,
        )

    @property
    def uses_policy_rollout_hook(self) -> bool:
        return self.policy_rollout_scorer is not None

    @property
    def parameters(self) -> KinoPlannerParameters:
        return KinoPlannerParameters(
            max_iters=self.max_iters,
            step_duration=self.step_duration,
            dt=self.dt,
            goal_radius=self.goal_radius,
            goal_bias=self.goal_bias,
            action_samples=self.action_samples,
            obstacle_inflation=self.obstacle_inflation,
            robot_radius=self.robot_radius,
            edge_resolution=self.edge_resolution,
            debug_every=self.debug_every,
            seed=self.seed,
            command_limits=self.command_limits,
            action_primitive_count=len(self.action_primitives),
            guide_waypoint_count=len(self.guide_path),
            guide_weight=self.guide_weight,
            guide_sample_rate=self.guide_sample_rate,
            policy_weights=self.policy_weights,
        )

    def _distance_xy(self, left: KinoState, right_xy: Point2D) -> float:
        return math.hypot(right_xy[0] - left.x, right_xy[1] - left.y)

    def _sample_target(self, goal_xy: Point2D) -> KinoState:
        if self._rng.random() < self.goal_bias:
            return KinoState(x=goal_xy[0], y=goal_xy[1], yaw=self._rng.uniform(-math.pi, math.pi))
        if self._guide_total_length > 1e-6 and self.guide_sample_rate > 0.0 and self._rng.random() < self.guide_sample_rate:
            return self._sample_guide_target()
        min_x, max_x, min_y, max_y = self._valid_world_bounds()
        if min_x > max_x or min_y > max_y:
            center_x = self.world_size[0] * 0.5
            center_y = self.world_size[1] * 0.5
            return KinoState(x=center_x, y=center_y, yaw=self._rng.uniform(-math.pi, math.pi))
        return KinoState(
            x=self._rng.uniform(min_x, max_x),
            y=self._rng.uniform(min_y, max_y),
            yaw=self._rng.uniform(-math.pi, math.pi),
        )

    def _sample_guide_target(self) -> KinoState:
        if len(self.guide_path) < 2 or self._guide_total_length <= 1e-6:
            waypoint = self.guide_path[0] if self.guide_path else (0.0, 0.0)
            return KinoState(x=waypoint[0], y=waypoint[1], yaw=self._rng.uniform(-math.pi, math.pi))

        target_distance = self._rng.uniform(0.0, self._guide_total_length)
        traversed_distance = 0.0
        segment_index = len(self._guide_segment_lengths) - 1
        for index, segment_length in enumerate(self._guide_segment_lengths):
            if traversed_distance + segment_length >= target_distance:
                segment_index = index
                break
            traversed_distance += segment_length

        start_xy = self.guide_path[segment_index]
        end_xy = self.guide_path[segment_index + 1]
        segment_dx = end_xy[0] - start_xy[0]
        segment_dy = end_xy[1] - start_xy[1]
        segment_length = max(self._guide_segment_lengths[segment_index], 1e-6)
        alpha = clamp((target_distance - traversed_distance) / segment_length, 0.0, 1.0)
        base_x = start_xy[0] + alpha * segment_dx
        base_y = start_xy[1] + alpha * segment_dy

        normal_x = -segment_dy / segment_length
        normal_y = segment_dx / segment_length
        lateral_offset = self._rng.uniform(-0.35, 0.35)
        yaw = math.atan2(segment_dy, segment_dx) + self._rng.uniform(-0.35 * math.pi, 0.35 * math.pi)
        min_x, max_x, min_y, max_y = self._valid_world_bounds()
        if min_x > max_x or min_y > max_y:
            min_x = max_x = self.world_size[0] * 0.5
            min_y = max_y = self.world_size[1] * 0.5
        return KinoState(
            x=clamp(base_x + lateral_offset * normal_x, min_x, max_x),
            y=clamp(base_y + lateral_offset * normal_y, min_y, max_y),
            yaw=wrap_to_pi(yaw),
        )

    def _state_distance(self, state: KinoState, target: KinoState) -> float:
        heading_error = wrap_to_pi(target.yaw - state.yaw)
        return math.hypot(target.x - state.x, target.y - state.y) + 0.30 * abs(heading_error)

    def _nearest_node_indices(self, nodes: list[KinoRrtNode], target: KinoState, *, limit: int = 8) -> list[int]:
        indexed_distances = sorted(
            ((index, self._state_distance(node.state, target)) for index, node in enumerate(nodes)),
            key=lambda item: item[1],
        )
        return [index for index, _ in indexed_distances[: max(1, min(limit, len(indexed_distances)))]]

    def _random_action(self) -> Command:
        max_vx, max_vy, max_yaw_rate = self.command_limits
        return (
            self._rng.uniform(-max_vx, max_vx),
            self._rng.uniform(-max_vy, max_vy) if max_vy > 0.0 else 0.0,
            self._rng.uniform(-max_yaw_rate, max_yaw_rate),
        )

    def _candidate_actions(self) -> tuple[Command, ...]:
        sampled_actions = list(self.action_primitives)
        for _ in range(self.action_samples):
            sampled_actions.append(self._random_action())
        return tuple(sampled_actions)

    def is_state_in_collision(self, state: KinoState) -> bool:
        return self.clearance_to_world(state) < 0.0 or any(
            self.clearance_to_obstacle((state.x, state.y), obstacle) < 0.0 for obstacle in self.inflated_obstacles
        )

    def clearance_to_world(self, state: KinoState) -> float:
        min_x, max_x, min_y, max_y = self._valid_world_bounds()
        if min_x <= state.x <= max_x and min_y <= state.y <= max_y:
            return min(state.x - min_x, max_x - state.x, state.y - min_y, max_y - state.y)
        over_x = max(min_x - state.x, state.x - max_x, 0.0)
        over_y = max(min_y - state.y, state.y - max_y, 0.0)
        return -math.hypot(over_x, over_y)

    def clearance_to_obstacle(self, point: Point2D, obstacle: RectObstacle) -> float:
        hx, hy = obstacle.half_extents
        dx = abs(point[0] - obstacle.center[0]) - hx
        dy = abs(point[1] - obstacle.center[1]) - hy
        outside_dx = max(dx, 0.0)
        outside_dy = max(dy, 0.0)
        if dx <= 0.0 and dy <= 0.0:
            return -min(-dx, -dy)
        return math.hypot(outside_dx, outside_dy)

    def _state_min_clearance(self, state: KinoState) -> float:
        clearances = [self.clearance_to_world(state)]
        clearances.extend(
            self.clearance_to_obstacle((state.x, state.y), obstacle) for obstacle in self.inflated_obstacles
        )
        return min(clearances) if clearances else float("inf")

    def _rollout_command(self, start_state: KinoState, command: Command) -> tuple[KinoState, ...]:
        trajectory = [start_state]
        state = start_state
        elapsed_s = 0.0
        effective_command = self.command_calibration.apply(command)
        while elapsed_s < self.step_duration - 1e-9:
            step_dt = min(self.dt, self.step_duration - elapsed_s)
            world_vx = effective_command[0] * math.cos(state.yaw) - effective_command[1] * math.sin(state.yaw)
            world_vy = effective_command[0] * math.sin(state.yaw) + effective_command[1] * math.cos(state.yaw)
            state = KinoState(
                x=state.x + world_vx * step_dt,
                y=state.y + world_vy * step_dt,
                yaw=wrap_to_pi(state.yaw + effective_command[2] * step_dt),
            )
            trajectory.append(state)
            elapsed_s += step_dt
        return tuple(trajectory)

    def _interpolate_segment(self, start: KinoState, end: KinoState) -> tuple[KinoState, ...]:
        distance = math.dist((start.x, start.y), (end.x, end.y))
        sample_count = max(1, int(math.ceil(distance / max(self.edge_resolution, 1e-6))))
        samples: list[KinoState] = []
        for step in range(1, sample_count + 1):
            alpha = step / sample_count
            samples.append(
                KinoState(
                    x=start.x + alpha * (end.x - start.x),
                    y=start.y + alpha * (end.y - start.y),
                    yaw=wrap_to_pi(start.yaw + alpha * wrap_to_pi(end.yaw - start.yaw)),
                )
            )
        return tuple(samples)

    def _trajectory_collision_free(self, trajectory: tuple[KinoState, ...]) -> tuple[bool, float]:
        min_clearance = float("inf")
        for start_state, end_state in zip(trajectory[:-1], trajectory[1:]):
            for sample_state in self._interpolate_segment(start_state, end_state):
                world_clearance = self.clearance_to_world(sample_state)
                min_clearance = min(min_clearance, world_clearance)
                if world_clearance < 0.0:
                    return False, min_clearance
                for obstacle in self.inflated_obstacles:
                    obstacle_clearance = self.clearance_to_obstacle((sample_state.x, sample_state.y), obstacle)
                    min_clearance = min(min_clearance, obstacle_clearance)
                    if obstacle_clearance < 0.0:
                        return False, min_clearance
        return True, min_clearance

    def _trajectory_length(self, trajectory: tuple[KinoState, ...]) -> float:
        return sum(
            math.dist((start_state.x, start_state.y), (end_state.x, end_state.y))
            for start_state, end_state in zip(trajectory[:-1], trajectory[1:])
        )

    def _guide_progress_distance(self, point_xy: Point2D) -> tuple[float, float]:
        if len(self.guide_path) < 2:
            return 0.0, float("inf")

        best_distance = float("inf")
        best_progress = 0.0
        traversed_distance = 0.0
        for start_xy, end_xy, segment_length in zip(self.guide_path[:-1], self.guide_path[1:], self._guide_segment_lengths):
            if segment_length <= 1e-9:
                traversed_distance += segment_length
                continue
            segment_dx = end_xy[0] - start_xy[0]
            segment_dy = end_xy[1] - start_xy[1]
            projection_alpha = (
                ((point_xy[0] - start_xy[0]) * segment_dx + (point_xy[1] - start_xy[1]) * segment_dy)
                / (segment_length * segment_length)
            )
            projection_alpha = clamp(projection_alpha, 0.0, 1.0)
            projected_point = (
                start_xy[0] + projection_alpha * segment_dx,
                start_xy[1] + projection_alpha * segment_dy,
            )
            distance = math.dist(point_xy, projected_point)
            if distance < best_distance:
                best_distance = distance
                best_progress = traversed_distance + projection_alpha * segment_length
            traversed_distance += segment_length
        return best_progress, best_distance

    def _policy_penalty(
        self,
        *,
        previous_command: Command | None,
        command: Command,
    ) -> float:
        max_vx, max_vy, max_yaw_rate = self.command_limits
        normalized_vx = abs(command[0]) / max(max_vx, 1e-6)
        normalized_yaw = abs(command[2]) / max(max_yaw_rate, 1e-6)
        normalized_vy = abs(command[1]) / max(max_vy, 1e-6) if max_vy > 0.0 else 0.0
        limit_penalty = normalized_vx * normalized_vx + normalized_yaw * normalized_yaw + normalized_vy * normalized_vy
        lateral_penalty = normalized_vy
        yawrate_penalty = normalized_yaw
        smoothness_penalty = 0.0
        if previous_command is not None:
            smoothness_penalty = (
                abs(command[0] - previous_command[0]) / max(max_vx, 1e-6)
                + abs(command[1] - previous_command[1]) / max(max_vy, 1e-6)
                + abs(command[2] - previous_command[2]) / max(max_yaw_rate, 1e-6)
            )
        return (
            self.policy_weights.smoothness_weight * smoothness_penalty
            + self.policy_weights.limit_weight * limit_penalty
            + self.policy_weights.lateral_weight * lateral_penalty
            + self.policy_weights.yawrate_weight * yawrate_penalty
        )

    def _edge_score(
        self,
        *,
        parent_node: KinoRrtNode,
        child_state: KinoState,
        sample_state: KinoState,
        goal_xy: Point2D,
        command: Command,
        trajectory: tuple[KinoState, ...],
    ) -> float:
        parent_state = parent_node.state
        target_progress = self._state_distance(parent_state, sample_state) - self._state_distance(child_state, sample_state)
        goal_progress = self._distance_xy(parent_state, goal_xy) - self._distance_xy(child_state, goal_xy)
        heading_to_goal = math.atan2(goal_xy[1] - child_state.y, goal_xy[0] - child_state.x)
        heading_error = abs(wrap_to_pi(heading_to_goal - child_state.yaw))
        trajectory_length = self._trajectory_length(trajectory)
        score = 1.8 * target_progress + 2.4 * goal_progress - 0.08 * trajectory_length - 0.05 * heading_error
        if self.guide_weight > 0.0 and len(self.guide_path) >= 2:
            parent_progress, parent_guide_distance = self._guide_progress_distance((parent_state.x, parent_state.y))
            child_progress, child_guide_distance = self._guide_progress_distance((child_state.x, child_state.y))
            guide_progress_reward = child_progress - parent_progress
            guide_distance_reward = parent_guide_distance - child_guide_distance
            guide_distance_penalty = point_to_polyline_distance((child_state.x, child_state.y), self.guide_path)
            score += self.guide_weight * (
                guide_progress_reward + 0.35 * guide_distance_reward - 0.50 * guide_distance_penalty
            )
        if self.mode == "policy":
            score -= 0.10 * self._policy_penalty(previous_command=parent_node.command_from_parent, command=command)
            if self.policy_rollout_scorer is not None:
                score += self.policy_rollout_scorer(
                    parent_state,
                    parent_node.command_from_parent,
                    command,
                    trajectory,
                    goal_xy,
                )
        return score

    def _reconstruct_path(self, nodes: list[KinoRrtNode], node_index: int) -> tuple[list[KinoState], list[Command], float]:
        states: list[KinoState] = []
        commands: list[Command] = []
        path_length = 0.0
        current_index = node_index
        while current_index != -1:
            node = nodes[current_index]
            states.append(node.state)
            if node.command_from_parent is not None:
                commands.append(node.command_from_parent)
                path_length += self._trajectory_length(node.trajectory_from_parent)
            current_index = node.parent_index
        states.reverse()
        commands.reverse()
        return states, commands, path_length

    def _build_result(
        self,
        *,
        success: bool,
        reason: str,
        nodes: list[KinoRrtNode],
        best_index: int,
        planning_time: float,
    ) -> KinoRrtResult:
        states, commands, path_length = self._reconstruct_path(nodes, best_index)
        return KinoRrtResult(
            success=success,
            reason=reason,
            nodes=nodes,
            parents=[node.parent_index for node in nodes],
            states=states,
            commands=commands,
            command_dt=self.dt,
            step_duration=self.step_duration,
            path_length=path_length,
            planning_time=planning_time,
            mode=self.mode,
            parameters=self.parameters,
        )

    def plan(self, *, start: KinoState, goal_xy: Point2D) -> KinoRrtResult:
        planning_started = time.perf_counter()
        if self.is_state_in_collision(start):
            return self._build_result(
                success=False,
                reason="start_in_collision",
                nodes=[
                    KinoRrtNode(
                        x=start.x,
                        y=start.y,
                        yaw=start.yaw,
                        parent_index=-1,
                        command_from_parent=None,
                        trajectory_from_parent=(start,),
                        cost=0.0,
                        depth=0,
                        score=0.0,
                        min_clearance=self._state_min_clearance(start),
                    )
                ],
                best_index=0,
                planning_time=time.perf_counter() - planning_started,
            )
        goal_state = KinoState(goal_xy[0], goal_xy[1], start.yaw)
        if self.is_state_in_collision(goal_state):
            return self._build_result(
                success=False,
                reason="goal_in_collision",
                nodes=[
                    KinoRrtNode(
                        x=start.x,
                        y=start.y,
                        yaw=start.yaw,
                        parent_index=-1,
                        command_from_parent=None,
                        trajectory_from_parent=(start,),
                        cost=0.0,
                        depth=0,
                        score=0.0,
                        min_clearance=self._state_min_clearance(start),
                    )
                ],
                best_index=0,
                planning_time=time.perf_counter() - planning_started,
            )
        if self._distance_xy(start, goal_xy) <= self.goal_radius:
            return self._build_result(
                success=True,
                reason="already_at_goal",
                nodes=[
                    KinoRrtNode(
                        x=start.x,
                        y=start.y,
                        yaw=start.yaw,
                        parent_index=-1,
                        command_from_parent=None,
                        trajectory_from_parent=(start,),
                        cost=0.0,
                        depth=0,
                        score=0.0,
                        min_clearance=self._state_min_clearance(start),
                    )
                ],
                best_index=0,
                planning_time=time.perf_counter() - planning_started,
            )

        root_node = KinoRrtNode(
            x=start.x,
            y=start.y,
            yaw=start.yaw,
            parent_index=-1,
            command_from_parent=None,
            trajectory_from_parent=(start,),
            cost=0.0,
            depth=0,
            score=0.0,
            min_clearance=self._state_min_clearance(start),
        )
        nodes: list[KinoRrtNode] = [root_node]
        best_index = 0
        best_goal_distance = self._distance_xy(start, goal_xy)
        for iteration in range(1, self.max_iters + 1):
            sample_state = self._sample_target(goal_xy)
            best_candidate: KinoRrtNode | None = None
            best_candidate_total_score = -float("inf")
            nearest_indices = self._nearest_node_indices(nodes, sample_state)
            action_candidates = self._candidate_actions()

            for parent_index in nearest_indices:
                parent_node = nodes[parent_index]
                for command in action_candidates:
                    trajectory = self._rollout_command(parent_node.state, command)
                    child_state = trajectory[-1]
                    collision_free, min_clearance = self._trajectory_collision_free(trajectory)
                    if not collision_free:
                        continue
                    edge_score = self._edge_score(
                        parent_node=parent_node,
                        child_state=child_state,
                        sample_state=sample_state,
                        goal_xy=goal_xy,
                        command=command,
                        trajectory=trajectory,
                    )
                    trajectory_length = self._trajectory_length(trajectory)
                    candidate = KinoRrtNode(
                        x=child_state.x,
                        y=child_state.y,
                        yaw=child_state.yaw,
                        parent_index=parent_index,
                        command_from_parent=command,
                        trajectory_from_parent=trajectory,
                        cost=parent_node.cost + trajectory_length,
                        depth=parent_node.depth + 1,
                        score=parent_node.score + edge_score,
                        min_clearance=min_clearance,
                    )
                    total_score = candidate.score - 0.02 * candidate.cost
                    if total_score > best_candidate_total_score:
                        best_candidate = candidate
                        best_candidate_total_score = total_score

            if best_candidate is None:
                if self.debug_every > 0 and iteration % self.debug_every == 0:
                    print(
                        f"kino_rrt_{self.mode}: iter={iteration} nodes={len(nodes)} "
                        f"best_goal_dist={best_goal_distance:.2f} status=no_valid_expansion"
                    )
                continue

            nodes.append(best_candidate)
            new_index = len(nodes) - 1
            goal_distance = self._distance_xy(best_candidate.state, goal_xy)
            if goal_distance < best_goal_distance:
                best_goal_distance = goal_distance
                best_index = new_index

            if self.debug_every > 0 and iteration % self.debug_every == 0:
                print(
                    f"kino_rrt_{self.mode}: iter={iteration} nodes={len(nodes)} "
                    f"best_goal_dist={best_goal_distance:.2f} latest_goal_dist={goal_distance:.2f}"
                )

            if goal_distance <= self.goal_radius:
                return self._build_result(
                    success=True,
                    reason="reached_goal",
                    nodes=nodes,
                    best_index=new_index,
                    planning_time=time.perf_counter() - planning_started,
                )

        return self._build_result(
            success=False,
            reason="max_iters_exhausted",
            nodes=nodes,
            best_index=best_index,
            planning_time=time.perf_counter() - planning_started,
        )
