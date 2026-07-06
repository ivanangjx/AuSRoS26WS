"""JSON loading helpers for workshop environments and saved RRT paths."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


Point2D = tuple[float, float]


@dataclass(frozen=True)
class ObstacleSpec:
    center: Point2D
    size: Point2D


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    world_size: Point2D
    start_xy: Point2D
    goal_xy: Point2D
    goal_radius: float
    obstacle_inflation: float
    obstacles: tuple[ObstacleSpec, ...]
    source_path: Path | None
    metadata_path: str | None


@dataclass(frozen=True)
class SceneConfig:
    world_size: Point2D
    start_xy: Point2D
    goal_xy: Point2D
    goal_radius: float
    obstacle_inflation: float
    obstacles: tuple[ObstacleSpec, ...]
    waypoints: tuple[Point2D, ...]
    path_source: str
    loaded_path_file: Path | None
    fallback_used: bool
    environment_name: str
    environment_path: str | None
    environment_source: str
    planning_problem_source: str
    guide_path_file: Path | None
    guide_path_source: str


@dataclass(frozen=True)
class SavedPathConfig:
    waypoints: tuple[Point2D, ...]
    path_file: Path
    environment: EnvironmentConfig | None


@dataclass(frozen=True)
class SceneDefaults:
    default_waypoints: tuple[Point2D, ...]
    default_world_size: Point2D
    default_start_xy: Point2D
    default_goal_xy: Point2D
    default_goal_radius: float
    default_obstacle_inflation: float
    default_obstacles: tuple[ObstacleSpec, ...]


def env_arg_was_explicit(argv: list[str]) -> bool:
    """Detect whether the caller explicitly requested an environment file."""
    return any(argument == "--env" or argument.startswith("--env=") for argument in argv)


def _point_from_sequence(value: object, *, name: str) -> Point2D:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element list or tuple")
    return (float(value[0]), float(value[1]))


def _point_list_from_sequence(value: object, *, name: str) -> tuple[Point2D, ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{name} must contain at least two waypoints")
    return tuple(_point_from_sequence(point, name=f"{name} entry") for point in value)


def _obstacle_specs_from_sequence(value: object, *, name: str) -> tuple[ObstacleSpec, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")

    obstacles: list[ObstacleSpec] = []
    for obstacle_index, raw_obstacle in enumerate(value):
        if not isinstance(raw_obstacle, dict):
            raise ValueError(f"{name}[{obstacle_index}] must be an object")
        obstacles.append(
            ObstacleSpec(
                center=_point_from_sequence(raw_obstacle.get("center"), name=f"{name}[{obstacle_index}].center"),
                size=_point_from_sequence(raw_obstacle.get("size"), name=f"{name}[{obstacle_index}].size"),
            )
        )
    return tuple(obstacles)


def _points_close(left: Point2D, right: Point2D, *, tol: float = 1e-6) -> bool:
    return abs(left[0] - right[0]) <= tol and abs(left[1] - right[1]) <= tol


def _obstacles_close(left: tuple[ObstacleSpec, ...], right: tuple[ObstacleSpec, ...], *, tol: float = 1e-6) -> bool:
    if len(left) != len(right):
        return False
    return all(
        _points_close(left_obstacle.center, right_obstacle.center, tol=tol)
        and _points_close(left_obstacle.size, right_obstacle.size, tol=tol)
        for left_obstacle, right_obstacle in zip(left, right)
    )


def describe_environment_differences(reference: EnvironmentConfig, other: EnvironmentConfig) -> list[str]:
    """Report which pieces of a requested environment disagree with a saved path file."""
    differences: list[str] = []
    if not _points_close(reference.world_size, other.world_size):
        differences.append(f"world_size path={reference.world_size} requested={other.world_size}")
    if not _points_close(reference.start_xy, other.start_xy):
        differences.append(f"start path={reference.start_xy} requested={other.start_xy}")
    if not _points_close(reference.goal_xy, other.goal_xy):
        differences.append(f"goal path={reference.goal_xy} requested={other.goal_xy}")
    if not _obstacles_close(reference.obstacles, other.obstacles):
        differences.append(
            f"obstacles path={[(ob.center, ob.size) for ob in reference.obstacles]} "
            f"requested={[(ob.center, ob.size) for ob in other.obstacles]}"
        )
    return differences


def default_environment_config(defaults: SceneDefaults) -> EnvironmentConfig:
    """Build the hardcoded fallback environment used by the original workshop demo."""
    return EnvironmentConfig(
        name="default_room",
        world_size=defaults.default_world_size,
        start_xy=defaults.default_start_xy,
        goal_xy=defaults.default_goal_xy,
        goal_radius=defaults.default_goal_radius,
        obstacle_inflation=defaults.default_obstacle_inflation,
        obstacles=defaults.default_obstacles,
        source_path=None,
        metadata_path=None,
    )


def load_environment_config(env_path: Path) -> EnvironmentConfig:
    """Load an environment JSON file that defines the workshop room and obstacles."""
    resolved_env_path = env_path.resolve()
    payload = json.loads(resolved_env_path.read_text(encoding="utf-8"))
    return EnvironmentConfig(
        name=str(payload.get("name") or resolved_env_path.stem),
        world_size=_point_from_sequence(payload.get("world_size"), name="world_size"),
        start_xy=_point_from_sequence(payload.get("start"), name="start"),
        goal_xy=_point_from_sequence(payload.get("goal"), name="goal"),
        goal_radius=float(payload.get("goal_radius")),
        obstacle_inflation=float(payload.get("obstacle_inflation")),
        obstacles=_obstacle_specs_from_sequence(payload.get("obstacles"), name="obstacles"),
        source_path=resolved_env_path,
        metadata_path=str(env_path),
    )


def load_requested_environment(env_path: Path, *, defaults: SceneDefaults) -> EnvironmentConfig:
    """Load the requested environment, or fall back to the built-in workshop default."""
    try:
        return load_environment_config(env_path)
    except Exception as exc:
        print(f"Warning: failed to load environment file '{env_path}': {exc}")
        print("Warning: falling back to the built-in default environment.")
        return default_environment_config(defaults)


def environment_from_path_payload(payload: dict[str, object], path_file: Path, *, defaults: SceneDefaults) -> EnvironmentConfig | None:
    """Reconstruct the environment metadata embedded in a saved path JSON file."""
    required_fields = ("world_size", "start", "goal", "obstacles")
    if any(field not in payload for field in required_fields):
        return None
    try:
        metadata_path = payload.get("environment_path")
        return EnvironmentConfig(
            name=str(payload.get("environment_name") or path_file.stem),
            world_size=_point_from_sequence(payload.get("world_size"), name="world_size"),
            start_xy=_point_from_sequence(payload.get("start"), name="start"),
            goal_xy=_point_from_sequence(payload.get("goal"), name="goal"),
            goal_radius=float(payload.get("goal_radius", defaults.default_goal_radius)),
            obstacle_inflation=float(payload.get("obstacle_inflation", defaults.default_obstacle_inflation)),
            obstacles=_obstacle_specs_from_sequence(payload.get("obstacles"), name="obstacles"),
            source_path=path_file.resolve(),
            metadata_path=str(metadata_path) if metadata_path is not None else str(path_file),
        )
    except Exception as exc:
        print(f"Warning: path file '{path_file}' contains unusable environment metadata: {exc}")
        return None


def default_scene_config(
    environment_config: EnvironmentConfig,
    *,
    path_source: str,
    defaults: SceneDefaults,
    fallback_used: bool = False,
    loaded_path_file: Path | None = None,
) -> SceneConfig:
    """Build a scene config that uses the hardcoded workshop path."""
    return SceneConfig(
        world_size=environment_config.world_size,
        start_xy=environment_config.start_xy,
        goal_xy=environment_config.goal_xy,
        goal_radius=environment_config.goal_radius,
        obstacle_inflation=environment_config.obstacle_inflation,
        obstacles=environment_config.obstacles,
        waypoints=defaults.default_waypoints,
        path_source=path_source,
        loaded_path_file=loaded_path_file,
        fallback_used=fallback_used,
        environment_name=environment_config.name,
        environment_path=environment_config.metadata_path,
        environment_source="env_file",
        planning_problem_source="env_file",
        guide_path_file=None,
        guide_path_source="none",
    )


def scene_config_from_environment(
    environment_config: EnvironmentConfig,
    *,
    waypoints: tuple[Point2D, ...],
    path_source: str,
    loaded_path_file: Path | None,
    fallback_used: bool,
    environment_source: str,
    planning_problem_source: str,
    guide_path_file: Path | None = None,
    guide_path_source: str = "none",
) -> SceneConfig:
    """Build a scene config from an environment plus optional waypoints."""
    return SceneConfig(
        world_size=environment_config.world_size,
        start_xy=environment_config.start_xy,
        goal_xy=environment_config.goal_xy,
        goal_radius=environment_config.goal_radius,
        obstacle_inflation=environment_config.obstacle_inflation,
        obstacles=environment_config.obstacles,
        waypoints=waypoints,
        path_source=path_source,
        loaded_path_file=loaded_path_file,
        fallback_used=fallback_used,
        environment_name=environment_config.name,
        environment_path=environment_config.metadata_path,
        environment_source=environment_source,
        planning_problem_source=planning_problem_source,
        guide_path_file=guide_path_file,
        guide_path_source=guide_path_source,
    )


def load_saved_path(path_file: Path, *, defaults: SceneDefaults) -> SavedPathConfig:
    """Load a saved RRT path plus any embedded environment metadata."""
    resolved_path_file = path_file.resolve()
    payload = json.loads(resolved_path_file.read_text(encoding="utf-8"))
    return SavedPathConfig(
        waypoints=_point_list_from_sequence(payload.get("smoothed_path"), name="smoothed_path"),
        path_file=resolved_path_file,
        environment=environment_from_path_payload(payload, resolved_path_file, defaults=defaults),
    )


def load_saved_path_for_guidance(path_file: Path, *, defaults: SceneDefaults) -> SavedPathConfig:
    """Load a saved RRT path for soft guidance, preferring smoothed_path and falling back to raw_path."""
    resolved_path_file = path_file.resolve()
    payload = json.loads(resolved_path_file.read_text(encoding="utf-8"))

    last_error: Exception | None = None
    for field_name in ("smoothed_path", "raw_path"):
        raw_waypoints = payload.get(field_name)
        if raw_waypoints is None:
            continue
        try:
            waypoints = _point_list_from_sequence(raw_waypoints, name=field_name)
            return SavedPathConfig(
                waypoints=waypoints,
                path_file=resolved_path_file,
                environment=environment_from_path_payload(payload, resolved_path_file, defaults=defaults),
            )
        except ValueError as exc:
            last_error = exc

    if last_error is not None:
        raise ValueError(f"path file '{path_file}' does not contain a usable guide path: {last_error}") from last_error
    raise ValueError(f"path file '{path_file}' does not contain smoothed_path or raw_path")


def _warn_if_requested_environment_conflicts(
    requested_environment: EnvironmentConfig,
    path_environment: EnvironmentConfig,
    *,
    requested_env_explicit: bool,
) -> None:
    if not requested_env_explicit:
        return
    differences = describe_environment_differences(path_environment, requested_environment)
    if not differences:
        return
    print(
        "Warning: requested environment differs from the environment metadata stored in the path file. "
        "Using the path file environment for the Isaac scene."
    )
    print(f"  requested_env={requested_environment.metadata_path}")
    print(f"  path_env={path_environment.metadata_path}")
    for difference in differences:
        print(f"  {difference}")


def load_scene_config(
    *,
    path_source: str,
    path_file: Path,
    requested_environment: EnvironmentConfig,
    requested_env_explicit: bool,
    defaults: SceneDefaults,
) -> SceneConfig:
    """Load the workshop scene path, or fall back to the hardcoded teaching path."""
    if path_source == "hardcoded":
        return default_scene_config(
            requested_environment,
            path_source="hardcoded",
            defaults=defaults,
            fallback_used=False,
            loaded_path_file=None,
        )

    try:
        saved_path = load_saved_path(path_file, defaults=defaults)
        waypoints = saved_path.waypoints
        path_environment = saved_path.environment
        if path_environment is None:
            active_environment = requested_environment
            environment_source = "env_file"
        else:
            _warn_if_requested_environment_conflicts(
                requested_environment,
                path_environment,
                requested_env_explicit=requested_env_explicit,
            )
            active_environment = path_environment
            environment_source = "path_file"

        return scene_config_from_environment(
            active_environment,
            waypoints=waypoints,
            path_source="file",
            loaded_path_file=saved_path.path_file,
            fallback_used=False,
            environment_source=environment_source,
            planning_problem_source=environment_source,
        )
    except Exception as exc:
        print(f"Warning: failed to load path file '{path_file}': {exc}")
        print("Warning: falling back to the hardcoded workshop path.")
        return default_scene_config(
            requested_environment,
            path_source="file",
            defaults=defaults,
            fallback_used=True,
            loaded_path_file=path_file,
        )
