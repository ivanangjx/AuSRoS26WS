#!/usr/bin/env python3

"""Non-Isaac smoke test for the workshop kinodynamic RRT planners."""

from __future__ import annotations

import math
from pathlib import Path

from kinodynamic_rrt_planner import (
    KinoPolicyWeights,
    KinoState,
    KinodynamicRrtPlanner,
    build_kinodynamic_action_primitives,
)
from rrt_planner import RectObstacle
from utils.path_io import load_environment_config


def assert_commands_within_limits(commands: list[tuple[float, float, float]], limits: tuple[float, float, float]) -> None:
    for command in commands:
        assert len(command) == 3, f"Expected command triples, got {command!r}"
        assert abs(command[0]) <= limits[0] + 1e-6, f"vx exceeds limit: {command!r}"
        assert abs(command[1]) <= limits[1] + 1e-6, f"vy exceeds limit: {command!r}"
        assert abs(command[2]) <= limits[2] + 1e-6, f"yaw_rate exceeds limit: {command!r}"


def build_planner(*, mode: str, supports_lateral_velocity: bool, limits: tuple[float, float, float]) -> KinodynamicRrtPlanner:
    env = load_environment_config(Path("envs/narrow_passage.json"))
    actions = build_kinodynamic_action_primitives(
        max_vx=limits[0],
        max_vy=limits[1],
        max_yaw_rate=limits[2],
        supports_lateral_velocity=supports_lateral_velocity,
    )
    return KinodynamicRrtPlanner(
        world_size=env.world_size,
        obstacles=[RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in env.obstacles],
        command_limits=limits,
        action_primitives=actions,
        mode=mode,
        max_iters=4000,
        step_duration=0.6,
        dt=0.1,
        goal_radius=0.5,
        goal_bias=0.12,
        action_samples=0,
        obstacle_inflation=0.35,
        robot_radius=0.25,
        edge_resolution=0.1,
        debug_every=0,
        seed=7,
        policy_weights=KinoPolicyWeights(),
    )


def main() -> int:
    env = load_environment_config(Path("envs/narrow_passage.json"))
    start_state = KinoState(x=env.start_xy[0], y=env.start_xy[1], yaw=0.0)
    goal_xy = env.goal_xy
    spot_limits = (0.70, 0.40, 0.45)

    lite_planner = build_planner(mode="lite", supports_lateral_velocity=True, limits=spot_limits)
    lite_result = lite_planner.plan(start=start_state, goal_xy=goal_xy)
    print(
        f"kino_rrt_lite smoke: success={lite_result.success} reason={lite_result.reason} "
        f"nodes={lite_result.node_count} commands={len(lite_result.commands)}"
    )
    assert lite_result.success, f"kino_rrt_lite failed unexpectedly: {lite_result.reason}"
    assert_commands_within_limits(lite_result.commands, spot_limits)
    assert math.dist((lite_result.states[-1].x, lite_result.states[-1].y), goal_xy) <= 0.5 + 1e-6

    policy_planner = build_planner(mode="policy", supports_lateral_velocity=True, limits=spot_limits)
    policy_result = policy_planner.plan(start=start_state, goal_xy=goal_xy)
    print(
        f"kino_rrt_policy smoke: success={policy_result.success} reason={policy_result.reason} "
        f"nodes={policy_result.node_count} commands={len(policy_result.commands)}"
    )
    assert policy_result.success, f"kino_rrt_policy failed unexpectedly: {policy_result.reason}"
    assert_commands_within_limits(policy_result.commands, spot_limits)
    assert math.dist((policy_result.states[-1].x, policy_result.states[-1].y), goal_xy) <= 0.5 + 1e-6

    h1_limits = (0.35, 0.0, 0.35)
    h1_actions = build_kinodynamic_action_primitives(
        max_vx=h1_limits[0],
        max_vy=h1_limits[1],
        max_yaw_rate=h1_limits[2],
        supports_lateral_velocity=False,
    )
    assert h1_actions, "Expected non-empty H1 action primitives"
    for action in h1_actions:
        assert action[1] == 0.0, f"H1 lateral velocity must remain clamped to 0.0, got {action!r}"
    print(f"h1 smoke: action_primitives={len(h1_actions)} lateral_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
