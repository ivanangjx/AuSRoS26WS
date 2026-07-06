#!/usr/bin/env python3

"""Plot planned geometric RRT paths against executed follower trajectories."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rrt_planner import RectObstacle
from utils.path_io import EnvironmentConfig, ObstacleSpec, SceneDefaults, load_environment_config, load_saved_path_for_guidance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot geometric RRT planned versus executed trajectories.")
    parser.add_argument("--env", type=Path, required=True, help="Environment JSON describing world bounds and obstacles.")
    parser.add_argument("--path", type=Path, required=True, help="Saved geometric RRT path JSON.")
    parser.add_argument("--execution-log", type=Path, default=None, help="Optional execution log JSON from geometric RRT waypoint following.")
    parser.add_argument("--save", type=Path, default=None, help="Optional image path to save the plot.")
    parser.add_argument("--show", action="store_true", help="Display the plot interactively.")
    return parser.parse_args(argv)


def scene_defaults_from_environment(environment: EnvironmentConfig) -> SceneDefaults:
    return SceneDefaults(
        default_waypoints=(environment.start_xy, environment.goal_xy),
        default_world_size=environment.world_size,
        default_start_xy=environment.start_xy,
        default_goal_xy=environment.goal_xy,
        default_goal_radius=environment.goal_radius,
        default_obstacle_inflation=environment.obstacle_inflation,
        default_obstacles=tuple(
            ObstacleSpec(center=obstacle.center, size=obstacle.size) for obstacle in environment.obstacles
        ),
    )


def load_execution_log(execution_log_path: Path | None) -> dict[str, object] | None:
    if execution_log_path is None:
        return None
    if not execution_log_path.exists():
        print(f"Warning: execution log '{execution_log_path}' was not found; plotting planned path only.")
        return None
    return json.loads(execution_log_path.read_text(encoding="utf-8"))


def extract_xy_series(entries: list[dict[str, object]]) -> tuple[list[float], list[float]]:
    return ([float(entry["x"]) for entry in entries], [float(entry["y"]) for entry in entries])


def draw_rectangles(ax, obstacles: list[RectObstacle], *, edgecolor: str, facecolor: str, alpha: float, label: str | None) -> None:
    from matplotlib.patches import Rectangle

    for index, obstacle in enumerate(obstacles):
        hx, hy = obstacle.half_extents
        ax.add_patch(
            Rectangle(
                (obstacle.center[0] - hx, obstacle.center[1] - hy),
                2.0 * hx,
                2.0 * hy,
                linewidth=1.5,
                edgecolor=edgecolor,
                facecolor=facecolor,
                alpha=alpha,
                label=label if index == 0 else None,
            )
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib"))
    if args.save is not None and not args.show:
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    environment = load_environment_config(args.env)
    scene_defaults = scene_defaults_from_environment(environment)
    planned_path = load_saved_path_for_guidance(args.path, defaults=scene_defaults)
    execution_log = load_execution_log(args.execution_log)

    world_obstacles = [RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in environment.obstacles]
    fig, ax = plt.subplots(figsize=(8.5, 8.5))

    title = "geometric RRT execution"
    if execution_log is not None:
        planner = execution_log.get("planner", "rrt")
        follower = execution_log.get("follower", "unknown")
        title = f"{planner} {follower} planned vs executed"
    ax.set_title(title)

    world_x, world_y = environment.world_size
    ax.plot([0.0, world_x, world_x, 0.0, 0.0], [0.0, 0.0, world_y, world_y, 0.0], color="black", linewidth=1.5, label="world bounds")
    draw_rectangles(ax, world_obstacles, edgecolor="#3f3f46", facecolor="#a1a1aa", alpha=0.45, label="obstacles")

    planned_x = [point[0] for point in planned_path.waypoints]
    planned_y = [point[1] for point in planned_path.waypoints]
    ax.plot(planned_x, planned_y, color="#2563eb", linewidth=2.4, label="planned RRT path")
    ax.scatter(planned_x, planned_y, color="#2563eb", s=24, alpha=0.8, label="waypoints")

    if execution_log is not None:
        dense_path = execution_log.get("dense_path")
        if isinstance(dense_path, list) and dense_path:
            dense_x = [float(point[0]) for point in dense_path]
            dense_y = [float(point[1]) for point in dense_path]
            ax.plot(dense_x, dense_y, color="#0f766e", linewidth=1.6, linestyle="--", alpha=0.9, label="dense path")

        executed_trajectory = execution_log.get("executed_trajectory")
        if isinstance(executed_trajectory, list) and executed_trajectory:
            executed_x, executed_y = extract_xy_series(executed_trajectory)
            ax.plot(executed_x, executed_y, color="#f97316", linewidth=2.2, label="executed trajectory")

    start_entry = execution_log.get("start") if isinstance(execution_log, dict) else None
    goal_entry = execution_log.get("goal") if isinstance(execution_log, dict) else None
    start_x = float(start_entry["x"]) if isinstance(start_entry, dict) and "x" in start_entry else environment.start_xy[0]
    start_y = float(start_entry["y"]) if isinstance(start_entry, dict) and "y" in start_entry else environment.start_xy[1]
    goal_x = float(goal_entry["x"]) if isinstance(goal_entry, dict) and "x" in goal_entry else environment.goal_xy[0]
    goal_y = float(goal_entry["y"]) if isinstance(goal_entry, dict) and "y" in goal_entry else environment.goal_xy[1]

    ax.scatter([start_x], [start_y], color="#16a34a", s=80, marker="o", label="start", zorder=5)
    ax.scatter([goal_x], [goal_y], color="#dc2626", s=110, marker="*", label="goal", zorder=5)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.25, world_x + 0.25)
    ax.set_ylim(-0.25, world_y + 0.25)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=160)
        print(f"saved_plot={args.save}")
    if args.show or args.save is None:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
