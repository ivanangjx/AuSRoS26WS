#!/usr/bin/env python3

"""Reusable 2D RRT planner for workshop demos."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random


Point2D = tuple[float, float]


@dataclass(frozen=True)
class RectObstacle:
    """Axis-aligned rectangular obstacle represented by center and size."""

    center: Point2D
    size: Point2D

    @property
    def half_extents(self) -> Point2D:
        return (self.size[0] * 0.5, self.size[1] * 0.5)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        hx, hy = self.half_extents
        return (
            self.center[0] - hx,
            self.center[0] + hx,
            self.center[1] - hy,
            self.center[1] + hy,
        )


@dataclass
class RRTResult:
    success: bool
    nodes: list[Point2D]
    parents: list[int]
    raw_path: list[Point2D]
    smoothed_path: list[Point2D]

    @property
    def node_count(self) -> int:
        return len(self.nodes)


def inflate_obstacles(obstacles: list[RectObstacle], inflation: float) -> list[RectObstacle]:
    """Return inflated rectangular obstacles."""
    if inflation <= 0.0:
        return list(obstacles)
    return [
        RectObstacle(center=obstacle.center, size=(obstacle.size[0] + 2.0 * inflation, obstacle.size[1] + 2.0 * inflation))
        for obstacle in obstacles
    ]


def path_length(path: list[Point2D]) -> float:
    """Compute the total Euclidean length of a polyline path."""
    if len(path) < 2:
        return 0.0
    return sum(math.dist(path[index], path[index + 1]) for index in range(len(path) - 1))


class RRTPlanner:
    """Simple deterministic 2D RRT planner with obstacle inflation and path smoothing."""

    def __init__(
        self,
        *,
        world_size: Point2D,
        obstacles: list[RectObstacle],
        obstacle_inflation: float = 0.45,
        step_size: float = 0.5,
        goal_bias: float = 0.10,
        goal_radius: float = 0.5,
        max_iters: int = 3000,
        edge_resolution: float = 0.10,
        seed: int = 7,
    ) -> None:
        self.world_size = world_size
        self.original_obstacles = list(obstacles)
        self.obstacle_inflation = obstacle_inflation
        self.inflated_obstacles = inflate_obstacles(obstacles, obstacle_inflation)
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.goal_radius = goal_radius
        self.max_iters = max_iters
        self.edge_resolution = edge_resolution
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

    def is_point_in_bounds(self, point: Point2D) -> bool:
        min_x, max_x, min_y, max_y = self._valid_bounds()
        return min_x <= max_x and min_y <= max_y and min_x <= point[0] <= max_x and min_y <= point[1] <= max_y

    def is_point_in_collision(self, point: Point2D) -> bool:
        if not self.is_point_in_bounds(point):
            return True
        for obstacle in self.inflated_obstacles:
            min_x, max_x, min_y, max_y = obstacle.bounds
            if min_x <= point[0] <= max_x and min_y <= point[1] <= max_y:
                return True
        return False

    def is_edge_collision_free(self, start: Point2D, end: Point2D) -> bool:
        distance = math.dist(start, end)
        if distance == 0.0:
            return not self.is_point_in_collision(start)

        sample_count = max(1, int(math.ceil(distance / max(self.edge_resolution, 1e-6))))
        for step in range(sample_count + 1):
            t = step / sample_count
            sample = (
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
            )
            if self.is_point_in_collision(sample):
                return False
        return True

    def _sample_free(self, goal: Point2D) -> Point2D:
        if self._rng.random() < self.goal_bias:
            return goal
        min_x, max_x, min_y, max_y = self._valid_bounds()
        if min_x > max_x or min_y > max_y:
            return (self.world_size[0] * 0.5, self.world_size[1] * 0.5)
        return (
            self._rng.uniform(min_x, max_x),
            self._rng.uniform(min_y, max_y),
        )

    def _nearest_index(self, nodes: list[Point2D], sample: Point2D) -> int:
        return min(range(len(nodes)), key=lambda index: (nodes[index][0] - sample[0]) ** 2 + (nodes[index][1] - sample[1]) ** 2)

    def _steer(self, start: Point2D, target: Point2D) -> Point2D:
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        distance = math.hypot(dx, dy)
        if distance <= self.step_size:
            return target
        scale = self.step_size / distance
        return (start[0] + dx * scale, start[1] + dy * scale)

    def extract_path(self, nodes: list[Point2D], parents: list[int], node_index: int) -> list[Point2D]:
        path: list[Point2D] = []
        current_index = node_index
        while current_index != -1:
            path.append(nodes[current_index])
            current_index = parents[current_index]
        path.reverse()
        return path

    def shortcut_smooth(self, path: list[Point2D], *, iterations: int = 100) -> list[Point2D]:
        if len(path) < 3:
            return list(path)

        smoothed = list(path)
        for _ in range(iterations):
            if len(smoothed) < 3:
                break
            first = self._rng.randrange(0, len(smoothed) - 2)
            second = self._rng.randrange(first + 2, len(smoothed))
            if self.is_edge_collision_free(smoothed[first], smoothed[second]):
                smoothed = smoothed[: first + 1] + smoothed[second:]
        return smoothed

    def plan(self, start: Point2D, goal: Point2D, *, smooth_iterations: int = 100) -> RRTResult:
        if self.is_point_in_collision(start):
            return RRTResult(False, [start], [-1], [], [])
        if self.is_point_in_collision(goal):
            return RRTResult(False, [start], [-1], [], [])

        nodes: list[Point2D] = [start]
        parents: list[int] = [-1]

        for _ in range(self.max_iters):
            sample = self._sample_free(goal)
            nearest_index = self._nearest_index(nodes, sample)
            new_point = self._steer(nodes[nearest_index], sample)

            if self.is_point_in_collision(new_point):
                continue
            if not self.is_edge_collision_free(nodes[nearest_index], new_point):
                continue

            nodes.append(new_point)
            parents.append(nearest_index)
            new_index = len(nodes) - 1

            if math.dist(new_point, goal) <= self.goal_radius and self.is_edge_collision_free(new_point, goal):
                nodes.append(goal)
                parents.append(new_index)
                raw_path = self.extract_path(nodes, parents, len(nodes) - 1)
                smoothed_path = self.shortcut_smooth(raw_path, iterations=smooth_iterations)
                return RRTResult(True, nodes, parents, raw_path, smoothed_path)

        return RRTResult(False, nodes, parents, [], [])
