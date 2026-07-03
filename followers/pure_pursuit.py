"""Pure-pursuit follower for the denser workshop tracking path."""

from __future__ import annotations

from dataclasses import dataclass
import math

from utils.geometry import clamp, closest_path_index, lookahead_index, smooth_command, wrap_to_pi


Point2D = tuple[float, float]
RobotPose = tuple[float, float, float, float]


@dataclass(frozen=True)
class PurePursuitFollowerConfig:
    """Tuning values for the pure-pursuit follower."""

    lookahead_distance_m: float
    goal_slowdown_radius_m: float
    following_ramp_duration_s: float
    command_filter_tau_s: float
    kp_yaw: float
    turn_in_place_heading_deg: float
    slow_translation_heading_deg: float


@dataclass(frozen=True)
class PurePursuitFollowerResult:
    """Follower output plus the lookahead/cross-track debug values used in the demo."""

    robot_x: float
    robot_y: float
    robot_z: float
    robot_yaw: float
    goal_distance: float
    vx: float
    vy: float
    yaw_rate: float
    path_index: int
    lookahead_xy: Point2D
    cross_track_error: float
    goal_reached: bool


def compute_pure_pursuit_command(
    *,
    robot_pose: RobotPose,
    goal_xy: Point2D,
    goal_radius: float,
    dense_waypoints: tuple[Point2D, ...],
    current_path_index: int,
    following_elapsed_s: float,
    dt: float,
    max_vx: float,
    max_yaw_rate: float,
    last_command_values: tuple[float, float, float],
    config: PurePursuitFollowerConfig,
) -> PurePursuitFollowerResult:
    """Track a lookahead point on a dense path.

    Pure pursuit usually produces smoother local execution than sparse waypoint chasing,
    but it still depends on the geometric path having enough clearance to be executable.
    """
    robot_x, robot_y, robot_z, robot_yaw = robot_pose
    goal_distance = math.hypot(goal_xy[0] - robot_x, goal_xy[1] - robot_y)
    if goal_distance < goal_radius:
        return PurePursuitFollowerResult(
            robot_x=robot_x,
            robot_y=robot_y,
            robot_z=robot_z,
            robot_yaw=robot_yaw,
            goal_distance=goal_distance,
            vx=0.0,
            vy=0.0,
            yaw_rate=0.0,
            path_index=current_path_index,
            lookahead_xy=goal_xy,
            cross_track_error=0.0,
            goal_reached=True,
        )

    closest_index = closest_path_index((robot_x, robot_y), dense_waypoints, start_index=current_path_index)
    next_path_index = max(current_path_index, closest_index)
    next_lookahead_index = lookahead_index(
        dense_waypoints,
        start_index=next_path_index,
        lookahead_distance_m=config.lookahead_distance_m,
    )
    lookahead_xy = dense_waypoints[next_lookahead_index]
    cross_track_error = math.hypot(
        dense_waypoints[next_path_index][0] - robot_x,
        dense_waypoints[next_path_index][1] - robot_y,
    )

    dx_world = lookahead_xy[0] - robot_x
    dy_world = lookahead_xy[1] - robot_y
    lookahead_distance = math.hypot(dx_world, dy_world)
    target_yaw = math.atan2(dy_world, dx_world)
    yaw_error = wrap_to_pi(target_yaw - robot_yaw)

    heading_abs = abs(yaw_error)
    yaw_rate = clamp(config.kp_yaw * yaw_error, -max_yaw_rate, max_yaw_rate)
    forward_speed = clamp(0.75 * lookahead_distance, 0.0, max_vx)
    if heading_abs > math.radians(config.turn_in_place_heading_deg):
        forward_speed = 0.0
    elif heading_abs > math.radians(config.slow_translation_heading_deg):
        heading_scale = clamp(
            1.0 - (heading_abs - math.radians(config.slow_translation_heading_deg))
            / max(1e-6, math.radians(config.turn_in_place_heading_deg - config.slow_translation_heading_deg)),
            0.15,
            0.65,
        )
        forward_speed *= heading_scale

    goal_scale = clamp(goal_distance / config.goal_slowdown_radius_m, 0.25, 1.0)
    ramp = clamp(following_elapsed_s / config.following_ramp_duration_s, 0.20, 1.0)
    desired_command = (forward_speed * goal_scale * ramp, 0.0, yaw_rate)
    vx, vy, yaw_rate = smooth_command(
        last_command_values,
        desired_command,
        dt=dt,
        tau_s=config.command_filter_tau_s,
    )
    return PurePursuitFollowerResult(
        robot_x=robot_x,
        robot_y=robot_y,
        robot_z=robot_z,
        robot_yaw=robot_yaw,
        goal_distance=goal_distance,
        vx=vx,
        vy=vy,
        yaw_rate=yaw_rate,
        path_index=next_path_index,
        lookahead_xy=lookahead_xy,
        cross_track_error=cross_track_error,
        goal_reached=False,
    )
