#!/usr/bin/env python3

"""Plot planned and executed kinodynamic RRT trajectories for workshop diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from rrt_planner import RectObstacle, inflate_obstacles
from utils.path_io import EnvironmentConfig, ObstacleSpec, SceneDefaults, load_environment_config, load_saved_path_for_guidance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot kino-RRT planned versus executed trajectories.")
    parser.add_argument("--env", type=Path, required=True, help="Environment JSON describing world bounds and obstacles.")
    parser.add_argument("--plan", type=Path, required=True, help="Saved kinodynamic RRT plan JSON.")
    parser.add_argument("--guide", type=Path, default=None, help="Optional saved geometric path JSON to overlay as soft guidance.")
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


def load_plan_payload(plan_path: Path) -> dict[str, object]:
    return json.loads(plan_path.read_text(encoding="utf-8"))


def extract_xy_series(entries: list[dict[str, object]]) -> tuple[list[float], list[float]]:
    return ([float(entry["x"]) for entry in entries], [float(entry["y"]) for entry in entries])


def draw_rectangles(ax, obstacles: list[RectObstacle], *, edgecolor: str, facecolor: str, alpha: float, linestyle: str, label: str | None) -> None:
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
                linestyle=linestyle,
                label=label if index == 0 else None,
            )
        )


def plot_command_arrows(ax, states: list[dict[str, object]], commands: list[list[float]], step_duration: float) -> None:
    if not states or not commands:
        return
    stride = max(1, math.ceil(len(commands) / 24))
    arrow_x: list[float] = []
    arrow_y: list[float] = []
    arrow_dx: list[float] = []
    arrow_dy: list[float] = []
    for index in range(0, min(len(states) - 1, len(commands)), stride):
        state = states[index]
        command = commands[index]
        yaw = float(state["yaw"])
        vx = float(command[0])
        vy = float(command[1])
        world_dx = (vx * math.cos(yaw) - vy * math.sin(yaw)) * step_duration
        world_dy = (vx * math.sin(yaw) + vy * math.cos(yaw)) * step_duration
        arrow_x.append(float(state["x"]))
        arrow_y.append(float(state["y"]))
        arrow_dx.append(world_dx)
        arrow_dy.append(world_dy)
    if arrow_x:
        ax.quiver(
            arrow_x,
            arrow_y,
            arrow_dx,
            arrow_dy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.003,
            color="#2b6cb0",
            alpha=0.75,
            label="planned commands",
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
    payload = load_plan_payload(args.plan)

    states = payload.get("states")
    if not isinstance(states, list) or not states:
        raise ValueError(f"Plan file '{args.plan}' does not contain a non-empty 'states' list")
    commands = payload.get("commands")
    commands_list = commands if isinstance(commands, list) else []
    executed_trajectory = payload.get("executed_trajectory")
    executed_list = executed_trajectory if isinstance(executed_trajectory, list) else []

    guide_waypoints: tuple[tuple[float, float], ...] = tuple()
    if args.guide is not None:
        guide_waypoints = load_saved_path_for_guidance(args.guide, defaults=scene_defaults).waypoints

    world_obstacles = [RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in environment.obstacles]
    inflated_obstacles: list[RectObstacle] = []
    parameters = payload.get("parameters")
    if isinstance(parameters, dict) and "obstacle_inflation" in parameters:
        inflated_obstacles = inflate_obstacles(world_obstacles, float(parameters["obstacle_inflation"]) * 0.5)
    step_duration = 0.6
    if isinstance(parameters, dict) and "step_duration" in parameters:
        step_duration = float(parameters["step_duration"])
    elif "step_duration" in payload:
        step_duration = float(payload["step_duration"])

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.set_title(f"{payload.get('planner', 'kino_rrt')} planned vs executed trajectory")

    world_x, world_y = environment.world_size
    ax.plot([0.0, world_x, world_x, 0.0, 0.0], [0.0, 0.0, world_y, world_y, 0.0], color="black", linewidth=1.5, label="world bounds")
    draw_rectangles(ax, world_obstacles, edgecolor="#3f3f46", facecolor="#a1a1aa", alpha=0.45, linestyle="-", label="obstacles")
    if inflated_obstacles:
        draw_rectangles(
            ax,
            inflated_obstacles,
            edgecolor="#ef4444",
            facecolor="#fca5a5",
            alpha=0.20,
            linestyle="--",
            label="inflated obstacles",
        )

    if guide_waypoints:
        guide_x = [point[0] for point in guide_waypoints]
        guide_y = [point[1] for point in guide_waypoints]
        ax.plot(guide_x, guide_y, linestyle="--", linewidth=2.0, color="#0f766e", label="guide path")

    planned_x, planned_y = extract_xy_series(states)
    ax.plot(planned_x, planned_y, color="#2563eb", linewidth=2.4, label="planned kino path")
    plot_command_arrows(ax, states, commands_list, step_duration)

    if executed_list:
        executed_x, executed_y = extract_xy_series(executed_list)
        ax.plot(executed_x, executed_y, color="#f97316", linewidth=2.2, label="executed trajectory")

    start_entry = payload.get("start")
    goal_entry = payload.get("goal")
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
