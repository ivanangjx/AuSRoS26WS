"""Sparse waypoint follower used as the intentionally naive workshop baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math

from utils.geometry import clamp, point_to_polyline_distance, smooth_command, wrap_to_pi


Point2D = tuple[float, float]
RobotPose = tuple[float, float, float, float]


@dataclass(frozen=True)
class SparseFollowerConfig:
    """Tuning values for the sparse waypoint follower."""

    waypoint_tolerance_m: float
    goal_slowdown_radius_m: float
    following_ramp_duration_s: float
    command_filter_tau_s: float
    kp_yaw: float
    turn_in_place_heading_deg: float
    slow_translation_heading_deg: float


@dataclass(frozen=True)
class SparseFollowerResult:
    """Follower output plus debug values that the workshop script already prints."""

    robot_x: float
    robot_y: float
    robot_z: float
    robot_yaw: float
    goal_distance: float
    vx: float
    vy: float
    yaw_rate: float
    waypoint_index: int
    deviation_m: float
    goal_reached: bool


def _remaining_sparse_polyline(waypoints: tuple[Point2D, ...], current_waypoint_index: int) -> tuple[Point2D, ...]:
    start_index = max(0, min(current_waypoint_index - 1, len(waypoints) - 1))
    return waypoints[start_index:]


def compute_sparse_command(
    *,
    robot_pose: RobotPose,
    goal_xy: Point2D,
    goal_radius: float,
    waypoints: tuple[Point2D, ...],
    current_waypoint_index: int,
    following_elapsed_s: float,
    dt: float,
    max_vx: float,
    max_yaw_rate: float,
    last_command_values: tuple[float, float, float],
    config: SparseFollowerConfig,
) -> SparseFollowerResult:
    """Chase the next sparse waypoint directly.

    This follower is intentionally simple for teaching: it can cut corners, oscillate,
    or collide in a narrow passage because it reasons only about the next waypoint.
    """
    robot_x, robot_y, robot_z, robot_yaw = robot_pose
    goal_distance = math.hypot(goal_xy[0] - robot_x, goal_xy[1] - robot_y)
    if goal_distance < goal_radius:
        return SparseFollowerResult(
            robot_x=robot_x,
            robot_y=robot_y,
            robot_z=robot_z,
            robot_yaw=robot_yaw,
            goal_distance=goal_distance,
            vx=0.0,
            vy=0.0,
            yaw_rate=0.0,
            waypoint_index=current_waypoint_index,
            deviation_m=0.0,
            goal_reached=True,
        )

    next_waypoint_index = current_waypoint_index
    while next_waypoint_index < len(waypoints) - 1:
        active_waypoint = waypoints[next_waypoint_index]
        waypoint_distance = math.hypot(active_waypoint[0] - robot_x, active_waypoint[1] - robot_y)
        if waypoint_distance >= config.waypoint_tolerance_m:
            break
        next_waypoint_index += 1

    target_xy = waypoints[min(next_waypoint_index, len(waypoints) - 1)]
    dx_world = target_xy[0] - robot_x
    dy_world = target_xy[1] - robot_y
    target_distance = math.hypot(dx_world, dy_world)
    target_yaw = math.atan2(dy_world, dx_world)
    yaw_error = wrap_to_pi(target_yaw - robot_yaw)

    heading_abs = abs(yaw_error)
    yaw_rate = clamp(config.kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)
    forward_speed = clamp(0.70 * target_distance, 0.0, max_vx)
    if heading_abs > math.radians(config.turn_in_place_heading_deg):
        forward_speed = 0.0
    elif heading_abs > math.radians(config.slow_translation_heading_deg):
        forward_speed *= 0.35

    goal_scale = clamp(goal_distance / config.goal_slowdown_radius_m, 0.25, 1.0)
    ramp = clamp(following_elapsed_s / config.following_ramp_duration_s, 0.20, 1.0)
    desired_command = (forward_speed * goal_scale * ramp, 0.0, yaw_rate)
    vx, vy, yaw_rate = smooth_command(
        last_command_values,
        desired_command,
        dt=dt,
        tau_s=config.command_filter_tau_s,
    )
    deviation_m = point_to_polyline_distance((robot_x, robot_y), _remaining_sparse_polyline(waypoints, next_waypoint_index))
    return SparseFollowerResult(
        robot_x=robot_x,
        robot_y=robot_y,
        robot_z=robot_z,
        robot_yaw=robot_yaw,
        goal_distance=goal_distance,
        vx=vx,
        vy=vy,
        yaw_rate=yaw_rate,
        waypoint_index=next_waypoint_index,
        deviation_m=deviation_m,
        goal_reached=False,
    )

