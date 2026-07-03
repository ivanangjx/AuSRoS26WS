"""Small geometry helpers shared by the workshop planning demos."""

from __future__ import annotations

import math


Point2D = tuple[float, float]
BodyCommand = tuple[float, float, float]


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a scalar into an inclusive range."""
    return max(lower, min(upper, value))


def wrap_to_pi(angle: float) -> float:
    """Wrap a heading error into [-pi, pi] for stable yaw control."""
    return math.atan2(math.sin(angle), math.cos(angle))


def path_length(points: tuple[Point2D, ...]) -> float:
    """Measure the total length of a polyline."""
    return sum(math.dist(start_xy, end_xy) for start_xy, end_xy in zip(points[:-1], points[1:]))


def resample_path(points: tuple[Point2D, ...], spacing_m: float) -> tuple[Point2D, ...]:
    """Create a denser tracking path while preserving the original sparse waypoints."""
    if len(points) < 2:
        return points

    dense_points: list[Point2D] = [points[0]]
    for start_xy, end_xy in zip(points[:-1], points[1:]):
        segment_length = math.dist(start_xy, end_xy)
        if segment_length < 1e-6:
            continue
        step_count = max(1, math.ceil(segment_length / spacing_m))
        for step_index in range(1, step_count + 1):
            alpha = step_index / step_count
            dense_points.append(
                (
                    (1.0 - alpha) * start_xy[0] + alpha * end_xy[0],
                    (1.0 - alpha) * start_xy[1] + alpha * end_xy[1],
                )
            )
    return tuple(dense_points)


def point_to_segment_distance(point: Point2D, start: Point2D, end: Point2D) -> float:
    """Return the shortest distance from a point to a line segment."""
    segment_dx = end[0] - start[0]
    segment_dy = end[1] - start[1]
    segment_length_sq = segment_dx * segment_dx + segment_dy * segment_dy
    if segment_length_sq < 1e-9:
        return math.dist(point, start)
    projection = ((point[0] - start[0]) * segment_dx + (point[1] - start[1]) * segment_dy) / segment_length_sq
    projection = clamp(projection, 0.0, 1.0)
    closest_point = (start[0] + projection * segment_dx, start[1] + projection * segment_dy)
    return math.dist(point, closest_point)


def point_to_polyline_distance(point: Point2D, polyline: tuple[Point2D, ...]) -> float:
    """Return the shortest distance from a point to a polyline."""
    if not polyline:
        return float("inf")
    if len(polyline) == 1:
        return math.dist(point, polyline[0])
    return min(
        point_to_segment_distance(point, start_xy, end_xy)
        for start_xy, end_xy in zip(polyline[:-1], polyline[1:])
    )


def initial_progress_index(start_xy: Point2D, path: tuple[Point2D, ...], *, close_threshold_m: float = 0.25) -> int:
    """Skip the first entry when the robot already starts near it."""
    if len(path) <= 1:
        return 0
    if math.dist(start_xy, path[0]) < close_threshold_m:
        return 1
    return 0


def closest_path_index(point: Point2D, path: tuple[Point2D, ...], *, start_index: int = 0) -> int:
    """Find the nearest dense-path index while only searching forward."""
    if not path:
        return 0
    bounded_start = min(max(start_index, 0), len(path) - 1)
    closest_index = bounded_start
    closest_distance = float("inf")
    for index in range(bounded_start, len(path)):
        distance = math.hypot(path[index][0] - point[0], path[index][1] - point[1])
        if distance < closest_distance:
            closest_distance = distance
            closest_index = index
    return closest_index


def lookahead_index(path: tuple[Point2D, ...], *, start_index: int, lookahead_distance_m: float) -> int:
    """Walk forward along a dense path until the lookahead distance is reached."""
    if not path:
        return 0
    travelled_m = 0.0
    for index in range(start_index, len(path) - 1):
        travelled_m += math.dist(path[index], path[index + 1])
        if travelled_m >= lookahead_distance_m:
            return index + 1
    return len(path) - 1


def smooth_command(previous_command: BodyCommand, desired_command: BodyCommand, *, dt: float, tau_s: float) -> BodyCommand:
    """Low-pass filter commands so follower outputs are easier for the policy to track."""
    alpha = clamp(dt / tau_s, 0.0, 1.0)
    return (
        previous_command[0] + alpha * (desired_command[0] - previous_command[0]),
        previous_command[1] + alpha * (desired_command[1] - previous_command[1]),
        previous_command[2] + alpha * (desired_command[2] - previous_command[2]),
    )

