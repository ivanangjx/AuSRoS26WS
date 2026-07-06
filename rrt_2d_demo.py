#!/usr/bin/env python3

"""Thin CLI wrapper around the reusable 2D RRT planner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from rrt_planner import RectObstacle, RRTPlanner, inflate_obstacles, path_length
from utils.path_io import EnvironmentConfig, load_environment_config


DEFAULT_ENV_PATH = Path("envs/default_room.json")
DEFAULT_SAVE_PATH = Path("paths/latest_rrt_path.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D RRT demo for the AusROS workshop scene.")
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV_PATH, help="Environment JSON describing the room and obstacles.")
    parser.add_argument("--seed", type=int, default=7, help="Deterministic random seed.")
    parser.add_argument("--show", dest="show", action="store_true", help="Show the matplotlib figure (default).")
    parser.add_argument("--no-show", dest="show", action="store_false", help="Skip showing the matplotlib figure for headless or validation runs.")
    parser.set_defaults(show=True)
    parser.add_argument("--save", type=Path, default=DEFAULT_SAVE_PATH, help="Output JSON path.")
    parser.add_argument(
        "--inflation",
        type=float,
        default=None,
        help="Obstacle inflation radius in meters. Overrides the environment value when provided.",
    )
    parser.add_argument("--step-size", type=float, default=0.5, help="RRT extension step size.")
    parser.add_argument("--goal-bias", type=float, default=0.10, help="Probability of sampling the goal directly.")
    parser.add_argument("--max-iters", type=int, default=3000, help="Maximum planning iterations.")
    parser.add_argument("--smooth-iters", type=int, default=100, help="Shortcut smoothing iterations.")
    return parser.parse_args()


def _planner_obstacles(environment: EnvironmentConfig) -> list[RectObstacle]:
    return [RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in environment.obstacles]


def _obstacle_to_json(obstacle: RectObstacle) -> dict[str, list[float]]:
    return {
        "center": [float(obstacle.center[0]), float(obstacle.center[1])],
        "size": [float(obstacle.size[0]), float(obstacle.size[1])],
    }


def _point_list_to_json(path: list[tuple[float, float]]) -> list[list[float]]:
    return [[float(point[0]), float(point[1])] for point in path]


def save_path_json(
    output_path: Path,
    *,
    environment: EnvironmentConfig,
    obstacle_inflation: float,
    raw_path: list[tuple[float, float]],
    smoothed_path: list[tuple[float, float]],
) -> None:
    payload = {
        "environment_name": environment.name,
        "environment_path": environment.metadata_path,
        "world_size": [float(environment.world_size[0]), float(environment.world_size[1])],
        "start": [float(environment.start_xy[0]), float(environment.start_xy[1])],
        "goal": [float(environment.goal_xy[0]), float(environment.goal_xy[1])],
        "goal_radius": float(environment.goal_radius),
        "obstacles": [_obstacle_to_json(RectObstacle(center=obstacle.center, size=obstacle.size)) for obstacle in environment.obstacles],
        "obstacle_inflation": float(obstacle_inflation),
        "raw_path": _point_list_to_json(raw_path),
        "smoothed_path": _point_list_to_json(smoothed_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def plot_result(
    planner_result,
    planner: RRTPlanner,
    environment: EnvironmentConfig,
    raw_path: list[tuple[float, float]],
    smoothed_path: list[tuple[float, float]],
) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle
    except ImportError as exc:
        print(f"Warning: matplotlib is unavailable, skipping plot: {exc}")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title("2D RRT Planning Demo")
    ax.set_xlim(0.0, environment.world_size[0])
    ax.set_ylim(0.0, environment.world_size[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True, linestyle="--", alpha=0.25)

    planner_obstacles = _planner_obstacles(environment)
    for obstacle in planner_obstacles:
        min_x, max_x, min_y, max_y = obstacle.bounds
        ax.add_patch(
            Rectangle(
                (min_x, min_y),
                max_x - min_x,
                max_y - min_y,
                facecolor="#d08733",
                edgecolor="#7a3a00",
                alpha=0.55,
                label="obstacle" if obstacle is planner_obstacles[0] else None,
            )
        )

    inflated_obstacles = inflate_obstacles(planner_obstacles, planner.obstacle_inflation)
    for obstacle in inflated_obstacles:
        min_x, max_x, min_y, max_y = obstacle.bounds
        ax.add_patch(
            Rectangle(
                (min_x, min_y),
                max_x - min_x,
                max_y - min_y,
                facecolor="none",
                edgecolor="#c53030",
                linestyle="--",
                linewidth=1.2,
                label="inflated obstacle" if obstacle is inflated_obstacles[0] else None,
            )
        )

    for node_index, node in enumerate(planner_result.nodes[1:], start=1):
        parent_index = planner_result.parents[node_index]
        parent = planner_result.nodes[parent_index]
        ax.plot([parent[0], node[0]], [parent[1], node[1]], color="#b8c2cc", linewidth=0.6, alpha=0.45)

    if raw_path:
        ax.plot(
            [point[0] for point in raw_path],
            [point[1] for point in raw_path],
            color="#dd6b20",
            linewidth=2.0,
            linestyle="--",
            label="raw path",
        )

    if smoothed_path:
        ax.plot(
            [point[0] for point in smoothed_path],
            [point[1] for point in smoothed_path],
            color="#2563eb",
            linewidth=2.5,
            label="smoothed path",
        )

    ax.scatter([environment.start_xy[0]], [environment.start_xy[1]], color="#16a34a", s=70, label="start", zorder=5)
    ax.scatter([environment.goal_xy[0]], [environment.goal_xy[1]], color="#dc2626", s=70, label="goal", zorder=5)
    ax.add_patch(
        Circle(
            environment.goal_xy,
            environment.goal_radius,
            fill=False,
            edgecolor="#dc2626",
            linestyle=":",
            linewidth=1.6,
            label="goal region",
        )
    )
    ax.legend(loc="upper left")
    plt.show()


def main() -> int:
    args = parse_args()
    try:
        environment = load_environment_config(args.env)
    except Exception as exc:
        print(f"Planning failed: could not load environment '{args.env}': {exc}", file=sys.stderr)
        return 1

    obstacle_inflation = environment.obstacle_inflation if args.inflation is None else args.inflation
    planner = RRTPlanner(
        world_size=environment.world_size,
        obstacles=_planner_obstacles(environment),
        obstacle_inflation=obstacle_inflation,
        step_size=args.step_size,
        goal_bias=args.goal_bias,
        goal_radius=environment.goal_radius,
        max_iters=args.max_iters,
        seed=args.seed,
    )
    planner_result = planner.plan(environment.start_xy, environment.goal_xy, smooth_iterations=args.smooth_iters)

    print(f"environment_name: {environment.name}")
    print(f"environment_path: {environment.metadata_path}")
    print(f"seed: {args.seed}")
    print(f"obstacle_inflation: {obstacle_inflation}")
    print(f"node_count: {planner_result.node_count}")
    print(f"planning_success: {planner_result.success}")

    if not planner_result.success:
        print("Planning failed. No path JSON was written.", file=sys.stderr)
        return 1

    raw_length = path_length(planner_result.raw_path)
    smoothed_length = path_length(planner_result.smoothed_path)
    print(f"raw_path_waypoints: {len(planner_result.raw_path)}")
    print(f"raw_path_length: {raw_length:.3f}")
    print(f"smoothed_path_waypoints: {len(planner_result.smoothed_path)}")
    print(f"smoothed_path_length: {smoothed_length:.3f}")

    save_path_json(
        args.save,
        environment=environment,
        obstacle_inflation=obstacle_inflation,
        raw_path=planner_result.raw_path,
        smoothed_path=planner_result.smoothed_path,
    )
    print(f"output_json: {args.save}")

    if args.show:
        plot_result(
            planner_result,
            planner,
            environment,
            planner_result.raw_path,
            planner_result.smoothed_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
