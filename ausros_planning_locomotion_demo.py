#!/usr/bin/env python3

"""AusROS planning + locomotion workshop demo for Isaac Sim."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from enum import Enum
from pathlib import Path
import sys
import time
import numpy as np

from followers.pure_pursuit import (
    PurePursuitFollowerConfig,
    PurePursuitFollowerResult,
    compute_pure_pursuit_command,
)
from followers.sparse import SparseFollowerConfig, SparseFollowerResult, compute_sparse_command
from kinodynamic_rrt_planner import (
    KinoCommandCalibration,
    KinoPolicyWeights,
    KinoRrtResult,
    KinoState,
    KinodynamicRrtPlanner,
    build_kinodynamic_action_primitives,
    load_kino_command_calibration,
    save_kinodynamic_plan,
)
from mcts_command_planner import (
    CommandMCTSPlanner,
    DEFAULT_ACTIONS,
    DEFAULT_MCTS_CLEARANCE_WEIGHT,
    DEFAULT_MCTS_GOAL_WEIGHT,
    DEFAULT_MCTS_PATH_WEIGHT,
    KinematicState,
    RolloutResult,
    RolloutVisualization,
)
from ppo_rollout_planner import (
    PoseSample,
    PpoRolloutEvaluator,
    PpoRolloutPlanner,
    PpoRolloutResult,
    measure_pose_error,
    restore_spot_policy_state,
    snapshot_spot_policy_state,
)
from robot_policy_factory import ACTIVE_ROBOT_CHOICES, MotionLimits, RobotName, create_robot_policy, get_robot_defaults
from rrt_planner import RectObstacle, RRTPlanner
from utils.geometry import clamp, closest_path_index, initial_progress_index, lookahead_index, path_length, resample_path
from utils.path_io import (
    EnvironmentConfig,
    ObstacleSpec,
    SavedPathConfig,
    SceneConfig,
    SceneDefaults,
    describe_environment_differences,
    env_arg_was_explicit,
    load_saved_path,
    load_saved_path_for_guidance,
    load_requested_environment,
    load_scene_config,
    scene_config_from_environment,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WAYPOINTS = (
    (1.0, 1.0),
    (2.0, 1.0),
    (2.0, 4.0),
    (5.5, 4.0),
    (8.5, 8.5),
)
DEFAULT_WORLD_SIZE_M = (10.0, 10.0)
DEFAULT_START_XY = (1.0, 1.0)
DEFAULT_GOAL_XY = (8.5, 8.5)
DEFAULT_GOAL_RADIUS_M = 0.5
DEFAULT_OBSTACLES = (
    ObstacleSpec(center=(3.6, 2.6), size=(0.9, 1.1)),
    ObstacleSpec(center=(6.8, 6.0), size=(1.0, 0.8)),
)
DEFAULT_ENV_FILE = PROJECT_ROOT / "envs" / "default_room.json"
DEFAULT_PATH_FILE = PROJECT_ROOT / "paths" / "latest_rrt_path.json"
DEFAULT_OBSTACLE_INFLATION_M = 0.6
DEFAULT_RRT_STEP_SIZE_M = 0.5
DEFAULT_RRT_GOAL_BIAS = 0.10
DEFAULT_RRT_MAX_ITERS = 3000
DEFAULT_RRT_SMOOTH_ITERS = 100
DEFAULT_KINO_MAX_ITERS = 4000
DEFAULT_KINO_STEP_DURATION_S = 0.6
DEFAULT_KINO_DT_S = 0.1
DEFAULT_KINO_GOAL_RADIUS_M = 0.5
DEFAULT_KINO_GOAL_BIAS = 0.12
DEFAULT_KINO_ACTION_SAMPLES = 0
DEFAULT_KINO_OBSTACLE_INFLATION_M = 0.35
DEFAULT_KINO_ROBOT_RADIUS_M = 0.25
DEFAULT_KINO_EDGE_RESOLUTION_M = 0.1
DEFAULT_KINO_DEBUG_EVERY = 200
DEFAULT_KINO_SEED = 7
DEFAULT_KINO_SAVE_PLAN = PROJECT_ROOT / "paths" / "latest_kino_rrt_plan.json"
DEFAULT_EXECUTION_LOG = PROJECT_ROOT / "paths" / "latest_execution_log.json"
DEFAULT_KINO_GUIDE_WEIGHT = 4.0
DEFAULT_KINO_GUIDE_SAMPLE_RATE = 0.35
DEFAULT_KINO_ACTION_SET = "default"
DEFAULT_KINO_POLICY_SMOOTHNESS_WEIGHT = 1.0
DEFAULT_KINO_POLICY_LIMIT_WEIGHT = 0.5
DEFAULT_KINO_POLICY_LATERAL_WEIGHT = 0.5
DEFAULT_KINO_POLICY_YAWRATE_WEIGHT = 0.3
FOLLOWER_ALIAS_MAP = {"dense": "pure_pursuit"}
MCTS_NUM_ROLLOUTS = 200
MCTS_HORIZON_STEPS = 12
MCTS_ROLLOUT_DT = 0.25
MCTS_COMMAND_DURATION = 0.20
MCTS_GOAL_RADIUS = 0.5
MCTS_OBSTACLE_INFLATION = 0.6
MCTS_MAX_RENDERED_ROLLOUTS = 30
MCTS_GOAL_WEIGHT = DEFAULT_MCTS_GOAL_WEIGHT
MCTS_CLEARANCE_WEIGHT = DEFAULT_MCTS_CLEARANCE_WEIGHT
MCTS_PATH_WEIGHT = DEFAULT_MCTS_PATH_WEIGHT
PPO_MCTS_ROLLOUTS = 8
PPO_MCTS_HORIZON = 4
PPO_MCTS_COMMAND_DURATION = 0.25
PPO_RESTORE_WARN_PLANAR_M = 0.05
PPO_RESTORE_WARN_YAW_RAD = 0.20

PHYSICS_DT = 1.0 / 500.0
DEFAULT_MAX_STEPS = 5000

SETTLING_DURATION_S = 2.5
DEFAULT_WARMUP_STEPS = 120
SMOKE_FORWARD_COMMAND = (0.25, 0.0, 0.0)
SMOKE_FORWARD_DURATION_S = 2.0
FOLLOWING_RAMP_DURATION_S = 1.2
WAYPOINT_TOLERANCE_M = 0.35
DENSE_PATH_SPACING_M = 0.28
LOOKAHEAD_DISTANCE_M = 0.85
GOAL_SLOWDOWN_RADIUS_M = 1.2
COMMAND_FILTER_TAU_S = 0.20

KP_YAW = 1.00
TURN_IN_PLACE_HEADING_DEG = 42.0
SLOW_TRANSLATION_HEADING_DEG = 20.0
DEBUG_EVERY_N_STEPS = 100
DEFAULT_CAMERA_PRIM_PATH = "/OmniverseKit_Persp"
WORKSHOP_OBSTACLE_COLOR = (0.80, 0.05, 0.05)
WORKSHOP_VISUAL_OBSTACLE_HEIGHT_M = 0.7
KINODYNAMIC_PLANNER_CHOICES = ("kino_rrt", "kino_rrt_lite", "kino_rrt_policy")
ALL_PLANNER_CHOICES = ("rrt", "mcts") + KINODYNAMIC_PLANNER_CHOICES
KINODYNAMIC_PLANNER_ALIAS_MAP = {"kino_rrt": "kino_rrt_lite"}

ARGS: argparse.Namespace | None = None
SELECTED_ROBOT: RobotName = "spot"
ROBOT_DEFAULTS = get_robot_defaults(SELECTED_ROBOT)
ROBOT_LIMITS = ROBOT_DEFAULTS.default_motion_limits
REQUESTED_ENVIRONMENT: EnvironmentConfig | None = None
SCENE_CONFIG: SceneConfig | None = None
SIMULATION_APP = None
WORLD = None
stage_utils = None
prims_utils = None
omni = None
World = None
quat_to_rot_matrix = None
set_camera_view = None
get_assets_root_path = None
Gf = None
Usd = None
UsdGeom = None
UsdLux = None
UsdPhysics = None
UsdShade = None
torch = None


@dataclass(frozen=True)
class StageObstacleSpec:
    prim_path: str
    size: tuple[float, float]


def is_kinodynamic_planner(planner_name: str) -> bool:
    return planner_name in KINODYNAMIC_PLANNER_CHOICES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AusROS planning + locomotion workshop demo for Isaac Sim 5.1.")
    robot_group = parser.add_mutually_exclusive_group()
    robot_group.add_argument("--robot", choices=ACTIVE_ROBOT_CHOICES, default="spot", help="Robot policy to load.")
    robot_group.add_argument("--spot", action="store_true", help=argparse.SUPPRESS)
    robot_group.add_argument("--h1", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--headless", action="store_true", help="Run without the Isaac Sim UI.")
    parser.add_argument("--disable-default-camera", action="store_true", help="Do not set the workshop debug camera view.")
    parser.add_argument(
        "--mode",
        choices=("smoke", "waypoint"),
        default="waypoint",
        help="Run a smoke test or the waypoint follower.",
    )
    parser.add_argument(
        "--path-source",
        choices=("hardcoded", "file"),
        default="file",
        help="Path source for workshop path following; defaults to `file`, so `--path-file` normally works without spelling this out. MCTS prefers `--env` unless using legacy path fallback.",
    )
    parser.add_argument(
        "--path-file",
        type=Path,
        default=DEFAULT_PATH_FILE,
        help="Saved RRT path JSON for path following or the legacy MCTS path-file workflow.",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Environment JSON describing world, start, goal, and obstacles. MCTS plans directly from this problem definition.",
    )
    parser.add_argument(
        "--follower",
        choices=("sparse", "dense", "pure_pursuit"),
        default="sparse",
        help="Choose the simple sparse waypoint baseline or the improved dense follower (`dense`, with legacy alias `pure_pursuit`) for path-following modes.",
    )
    parser.add_argument(
        "--lookahead-distance",
        type=positive_float,
        default=LOOKAHEAD_DISTANCE_M,
        help="Pure-pursuit lookahead distance in meters.",
    )
    parser.add_argument(
        "--dense-spacing",
        type=positive_float,
        default=DENSE_PATH_SPACING_M,
        help="Dense-path resampling spacing in meters for pure pursuit.",
    )
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS, help="Zero-command warm-up physics steps before planning starts.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum number of post-warmup control-loop simulation steps.",
    )
    parser.add_argument(
        "--execution-log",
        type=str,
        default=str(DEFAULT_EXECUTION_LOG),
        help="JSON file for geometric RRT planned-vs-executed trajectory diagnostics.",
    )
    parser.add_argument("--max-vx", type=positive_float, default=None, help="Maximum forward velocity command in m/s.")
    parser.add_argument("--max-vy", type=nonnegative_float, default=None, help="Maximum lateral velocity command in m/s.")
    parser.add_argument("--max-yaw-rate", type=positive_float, default=None, help="Maximum yaw-rate command in rad/s.")
    parser.add_argument(
        "--planner",
        choices=ALL_PLANNER_CHOICES,
        default="rrt",
        help="Use geometric RRT path following, kinodynamic RRT command planning, or online MCTS command planning.",
    )
    parser.add_argument("--kino-max-iters", type=int, default=DEFAULT_KINO_MAX_ITERS, help="Maximum kinodynamic RRT expansion attempts.")
    parser.add_argument(
        "--kino-step-duration",
        type=positive_float,
        default=DEFAULT_KINO_STEP_DURATION_S,
        help="How long to hold each kinodynamic RRT command during planning and execution.",
    )
    parser.add_argument("--kino-dt", type=positive_float, default=DEFAULT_KINO_DT_S, help="Analytic kinodynamic rollout timestep in seconds.")
    parser.add_argument("--kino-goal-radius", type=positive_float, default=DEFAULT_KINO_GOAL_RADIUS_M, help="Goal radius for kinodynamic RRT success.")
    parser.add_argument("--kino-goal-bias", type=float, default=DEFAULT_KINO_GOAL_BIAS, help="Goal sampling bias for kinodynamic RRT in [0, 1].")
    parser.add_argument(
        "--kino-model-calibration",
        type=Path,
        default=None,
        help="Optional scaled-command calibration JSON applied only to kino_rrt_lite analytic rollouts.",
    )
    parser.add_argument(
        "--kino-action-set",
        choices=("default", "simple3"),
        default=DEFAULT_KINO_ACTION_SET,
        help="Choose the kinodynamic action primitive library; simple3 is a teaching-only option for kino_rrt_lite.",
    )
    parser.add_argument("--kino-action-samples", type=int, default=DEFAULT_KINO_ACTION_SAMPLES, help="Extra random command samples per kinodynamic RRT iteration.")
    parser.add_argument(
        "--kino-obstacle-inflation",
        type=nonnegative_float,
        default=DEFAULT_KINO_OBSTACLE_INFLATION_M,
        help="Obstacle inflation used by kinodynamic RRT collision checks.",
    )
    parser.add_argument(
        "--kino-robot-radius",
        type=nonnegative_float,
        default=DEFAULT_KINO_ROBOT_RADIUS_M,
        help="Robot radius used by kinodynamic RRT collision checks.",
    )
    parser.add_argument(
        "--kino-edge-resolution",
        type=positive_float,
        default=DEFAULT_KINO_EDGE_RESOLUTION_M,
        help="Spatial resolution for kinodynamic RRT edge collision sampling.",
    )
    parser.add_argument("--kino-debug-every", type=int, default=DEFAULT_KINO_DEBUG_EVERY, help="Print kinodynamic RRT planning/execution updates every N iterations or control steps; 0 disables them.")
    parser.add_argument("--kino-seed", type=int, default=DEFAULT_KINO_SEED, help="Deterministic seed for kinodynamic RRT planning.")
    parser.add_argument(
        "--kino-save-plan",
        type=str,
        default=str(DEFAULT_KINO_SAVE_PLAN),
        help="Optional JSON file for the latest kinodynamic RRT plan; pass an empty string to disable saving.",
    )
    parser.add_argument(
        "--kino-guide-path",
        type=Path,
        default=None,
        help="Optional saved geometric RRT path used only as a soft guide for kino_rrt_lite; the planning problem still comes from `--env`.",
    )
    parser.add_argument(
        "--kino-guide-weight",
        type=nonnegative_float,
        default=0.0,
        help="Weight on optional kino_rrt_lite guide-path scoring; 0 picks an automatic value when a guide path is provided.",
    )
    parser.add_argument(
        "--kino-guide-sample-rate",
        type=float,
        default=DEFAULT_KINO_GUIDE_SAMPLE_RATE,
        help="Fraction of kino_rrt_lite samples to bias near the guide path in [0, 1]; only active when a guide path is provided.",
    )
    parser.add_argument(
        "--kino-policy-smoothness-weight",
        type=nonnegative_float,
        default=DEFAULT_KINO_POLICY_SMOOTHNESS_WEIGHT,
        help="Smoothness penalty weight for kino_rrt_policy only.",
    )
    parser.add_argument(
        "--kino-policy-limit-weight",
        type=nonnegative_float,
        default=DEFAULT_KINO_POLICY_LIMIT_WEIGHT,
        help="Command-limit penalty weight for kino_rrt_policy only.",
    )
    parser.add_argument(
        "--kino-policy-lateral-weight",
        type=nonnegative_float,
        default=DEFAULT_KINO_POLICY_LATERAL_WEIGHT,
        help="Lateral-velocity penalty weight for kino_rrt_policy only.",
    )
    parser.add_argument(
        "--kino-policy-yawrate-weight",
        type=nonnegative_float,
        default=DEFAULT_KINO_POLICY_YAWRATE_WEIGHT,
        help="Yaw-rate penalty weight for kino_rrt_policy only.",
    )
    parser.add_argument(
        "--mcts-rollout-model",
        choices=("kinematic", "ppo"),
        default="kinematic",
        help="Use the lightweight kinematic rollout model or experimental PPO-in-the-loop rollouts.",
    )
    parser.add_argument("--enable-replanning", action="store_true", help="Enable online RRT replanning during waypoint mode.")
    parser.add_argument("--replan-threshold", type=float, default=1.0, help="Deviation threshold in meters before replanning.")
    parser.add_argument("--replan-cooldown", type=float, default=3.0, help="Minimum simulated seconds between replans.")
    parser.add_argument("--max-replans", type=int, default=5, help="Maximum number of online replans per run.")
    parser.add_argument("--mcts-rollouts", type=int, default=MCTS_NUM_ROLLOUTS, help="Number of command rollouts per MCTS update.")
    parser.add_argument("--mcts-horizon", type=int, default=MCTS_HORIZON_STEPS, help="Horizon length in rollout steps.")
    parser.add_argument("--mcts-dt", type=float, default=MCTS_ROLLOUT_DT, help="Kinematic rollout timestep in seconds.")
    parser.add_argument(
        "--mcts-command-duration",
        type=float,
        default=MCTS_COMMAND_DURATION,
        help="How long to hold each selected command before replanning.",
    )
    parser.add_argument("--mcts-seed", type=int, default=7, help="Deterministic seed for command-space planning.")
    parser.add_argument(
        "--mcts-obstacle-inflation",
        type=float,
        default=MCTS_OBSTACLE_INFLATION,
        help="Obstacle inflation used by the command-space planner.",
    )
    parser.add_argument(
        "--mcts-goal-weight",
        type=nonnegative_float,
        default=MCTS_GOAL_WEIGHT,
        help="Weight on progress toward the final goal in MCTS scoring.",
    )
    parser.add_argument(
        "--mcts-clearance-weight",
        type=nonnegative_float,
        default=MCTS_CLEARANCE_WEIGHT,
        help="Weight on obstacle proximity penalties in MCTS scoring.",
    )
    parser.add_argument(
        "--mcts-path-weight",
        type=nonnegative_float,
        default=MCTS_PATH_WEIGHT,
        help="Weight on optional RRT-path guidance in MCTS scoring; 0 disables it.",
    )
    parser.add_argument(
        "--mcts-guide-path",
        type=Path,
        default=None,
        help="Optional saved RRT path used only as a soft guide for MCTS; the planning problem still comes from `--env`.",
    )
    parser.add_argument(
        "--mcts-debug-every",
        type=int,
        default=DEBUG_EVERY_N_STEPS,
        help="Print an MCTS status summary every N control steps; 0 disables periodic summaries.",
    )
    parser.add_argument(
        "--mcts-render-rollouts",
        action="store_true",
        help="Render lightweight kinematic MCTS rollout candidates in the viewport for teaching/debugging.",
    )
    parser.add_argument(
        "--mcts-max-rendered-rollouts",
        type=int,
        default=MCTS_MAX_RENDERED_ROLLOUTS,
        help="Maximum number of kinematic MCTS candidate rollouts to draw per planning update.",
    )
    parser.add_argument("--ppo-rollouts", type=int, default=PPO_MCTS_ROLLOUTS, help="Number of PPO rollout sequences to evaluate per planning update.")
    parser.add_argument("--ppo-horizon", type=int, default=PPO_MCTS_HORIZON, help="PPO rollout horizon in command steps.")
    parser.add_argument(
        "--ppo-command-duration",
        type=float,
        default=PPO_MCTS_COMMAND_DURATION,
        help="How long to hold each PPO-selected command before replanning.",
    )
    parser.add_argument(
        "--ppo-render-rollouts",
        action="store_true",
        help="Render all hypothetical PPO rollout candidates in the viewport during planning.",
    )
    parser.add_argument("--dynamic-obstacles", action="store_true", help="Read current obstacle transforms from the Isaac stage in MCTS mode.")
    return parser.parse_args(argv)


def positive_float(value: str) -> float:
    parsed_value = float(value)
    if parsed_value <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed_value


def nonnegative_float(value: str) -> float:
    parsed_value = float(value)
    if parsed_value < 0.0:
        raise argparse.ArgumentTypeError("must be greater than or equal to 0")
    return parsed_value


def cli_arg_was_explicit(argv: list[str], flag: str) -> bool:
    """Detect whether a specific CLI flag was explicitly provided."""
    return any(argument == flag or argument.startswith(f"{flag}=") for argument in argv)


def build_scene_defaults() -> SceneDefaults:
    """Collect the hardcoded fallback scene values in one place."""
    return SceneDefaults(
        default_waypoints=tuple(DEFAULT_WAYPOINTS),
        default_world_size=DEFAULT_WORLD_SIZE_M,
        default_start_xy=DEFAULT_START_XY,
        default_goal_xy=DEFAULT_GOAL_XY,
        default_goal_radius=DEFAULT_GOAL_RADIUS_M,
        default_obstacle_inflation=DEFAULT_OBSTACLE_INFLATION_M,
        default_obstacles=tuple(DEFAULT_OBSTACLES),
    )


def _warn_if_mcts_guide_path_conflicts(
    requested_environment: EnvironmentConfig,
    guide_path: SavedPathConfig,
    *,
    requested_env_explicit: bool,
) -> None:
    if not requested_env_explicit or guide_path.environment is None:
        return
    differences = describe_environment_differences(guide_path.environment, requested_environment)
    if not differences:
        return
    print(
        "Warning: requested environment differs from the environment metadata stored in the MCTS guide path. "
        "Using the requested environment for the planning problem and the guide path only for soft MCTS guidance."
    )
    print(f"  requested_env={requested_environment.metadata_path}")
    print(f"  guide_path={guide_path.path_file}")
    for difference in differences:
        print(f"  {difference}")


def _load_mcts_scene_config(
    *,
    args: argparse.Namespace,
    requested_environment: EnvironmentConfig,
    scene_defaults: SceneDefaults,
) -> SceneConfig:
    if args.mcts_legacy_path_fallback:
        try:
            saved_path = load_saved_path(args.path_file, defaults=scene_defaults)
        except Exception as exc:
            print(f"Warning: failed to load legacy MCTS path file '{args.path_file}': {exc}")
            print("Warning: falling back to the requested/default environment without MCTS path guidance.")
            return scene_config_from_environment(
                requested_environment,
                waypoints=tuple(),
                path_source="none",
                loaded_path_file=None,
                fallback_used=True,
                environment_source="env_file",
                planning_problem_source="env_file",
                guide_path_file=None,
                guide_path_source="none",
            )
        active_environment = saved_path.environment if saved_path.environment is not None else requested_environment
        environment_source = "path_file" if saved_path.environment is not None else "env_file"
        planning_problem_source = "legacy_path_file" if saved_path.environment is not None else "env_file"
        if saved_path.environment is None:
            print(
                "Warning: legacy MCTS path file does not contain usable environment metadata; "
                "using the requested/default environment and the path only for soft guidance."
            )
        print(
            "mcts: loaded problem from legacy path file; prefer --env envs/<name>.json and optional "
            "--mcts-guide-path paths/<path>.json."
        )
        return scene_config_from_environment(
            active_environment,
            waypoints=saved_path.waypoints,
            path_source="legacy_file",
            loaded_path_file=saved_path.path_file,
            fallback_used=False,
            environment_source=environment_source,
            planning_problem_source=planning_problem_source,
            guide_path_file=saved_path.path_file,
            guide_path_source="legacy_path_file",
        )

    if args.mcts_guide_path is not None:
        try:
            saved_path = load_saved_path(args.mcts_guide_path, defaults=scene_defaults)
        except Exception as exc:
            print(f"Warning: failed to load MCTS guide path '{args.mcts_guide_path}': {exc}")
            print("Warning: continuing with the requested environment and no MCTS path guidance.")
            return scene_config_from_environment(
                requested_environment,
                waypoints=tuple(),
                path_source="none",
                loaded_path_file=None,
                fallback_used=True,
                environment_source="env_file",
                planning_problem_source="env_file",
                guide_path_file=None,
                guide_path_source="none",
            )
        _warn_if_mcts_guide_path_conflicts(
            requested_environment,
            saved_path,
            requested_env_explicit=args.env_explicit,
        )
        return scene_config_from_environment(
            requested_environment,
            waypoints=saved_path.waypoints,
            path_source="mcts_guide_path",
            loaded_path_file=None,
            fallback_used=False,
            environment_source="env_file",
            planning_problem_source="env_file",
            guide_path_file=saved_path.path_file,
            guide_path_source="mcts_guide_path",
        )

    return scene_config_from_environment(
        requested_environment,
        waypoints=tuple(),
        path_source="none",
        loaded_path_file=None,
        fallback_used=False,
        environment_source="env_file",
        planning_problem_source="env_file",
        guide_path_file=None,
        guide_path_source="none",
    )


def configure_demo(args: argparse.Namespace, argv: list[str]) -> None:
    """Resolve CLI choices into the global config used by the Isaac callback loop."""
    global ARGS, SELECTED_ROBOT, ROBOT_DEFAULTS, ROBOT_LIMITS, REQUESTED_ENVIRONMENT, SCENE_CONFIG

    args.env_explicit = env_arg_was_explicit(argv)
    args.path_source_explicit = cli_arg_was_explicit(argv, "--path-source")
    args.path_file_explicit = cli_arg_was_explicit(argv, "--path-file")
    args.follower_explicit = cli_arg_was_explicit(argv, "--follower")
    args.follower_requested = args.follower
    if args.spot:
        args.robot = "spot"
    elif args.h1:
        args.robot = "h1"
    if args.planner in KINODYNAMIC_PLANNER_ALIAS_MAP:
        aliased_planner = KINODYNAMIC_PLANNER_ALIAS_MAP[args.planner]
        print(f"{args.planner}: using backwards-compatible alias for {aliased_planner}.")
        args.planner = aliased_planner
    if args.follower in FOLLOWER_ALIAS_MAP:
        aliased_follower = FOLLOWER_ALIAS_MAP[args.follower]
        print(f"{args.follower}: using participant-facing alias for {aliased_follower}.")
        args.follower = aliased_follower

    if args.warmup_steps < 0:
        raise SystemExit("--warmup-steps must be greater than or equal to 0.")
    if args.max_steps < 0:
        raise SystemExit("--max-steps must be greater than or equal to 0.")
    if args.mcts_debug_every < 0:
        raise SystemExit("--mcts-debug-every must be greater than or equal to 0.")
    if args.kino_max_iters < 0:
        raise SystemExit("--kino-max-iters must be greater than or equal to 0.")
    if args.kino_action_samples < 0:
        raise SystemExit("--kino-action-samples must be greater than or equal to 0.")
    if args.kino_debug_every < 0:
        raise SystemExit("--kino-debug-every must be greater than or equal to 0.")
    if not 0.0 <= args.kino_goal_bias <= 1.0:
        raise SystemExit("--kino-goal-bias must be in [0, 1].")
    if not 0.0 <= args.kino_guide_sample_rate <= 1.0:
        raise SystemExit("--kino-guide-sample-rate must be in [0, 1].")
    if args.robot != "spot" and args.mcts_rollout_model == "ppo":
        raise SystemExit("PPO rollout planning is currently supported only for --robot spot.")

    scene_defaults = build_scene_defaults()
    selected_robot: RobotName = args.robot
    robot_defaults = get_robot_defaults(selected_robot)
    robot_limits = MotionLimits(
        max_vx=args.max_vx if args.max_vx is not None else robot_defaults.default_motion_limits.max_vx,
        max_vy=args.max_vy if args.max_vy is not None else robot_defaults.default_motion_limits.max_vy,
        max_yaw_rate=args.max_yaw_rate if args.max_yaw_rate is not None else robot_defaults.default_motion_limits.max_yaw_rate,
    )
    requested_environment = load_requested_environment(args.env, defaults=scene_defaults)
    args.mcts_legacy_path_fallback = bool(
        args.planner == "mcts"
        and args.mcts_guide_path is None
        and not args.env_explicit
        and args.path_file_explicit
    )
    if args.planner == "mcts":
        scene_config = _load_mcts_scene_config(
            args=args,
            requested_environment=requested_environment,
            scene_defaults=scene_defaults,
        )
        if args.follower_explicit:
            print(
                f"mcts: --follower {args.follower_requested} is ignored for command generation; "
                "MCTS plans velocity commands online."
            )
        if (
            args.env_explicit
            and args.mcts_guide_path is None
            and (args.path_source_explicit or args.path_file_explicit)
        ):
            print(
                "mcts: ignoring --path-source/--path-file for command generation; "
                "use --mcts-guide-path for optional soft path guidance."
            )
    elif is_kinodynamic_planner(args.planner):
        scene_config = scene_config_from_environment(
            requested_environment,
            waypoints=tuple(),
            path_source="none",
            loaded_path_file=None,
            fallback_used=False,
            environment_source="env_file",
            planning_problem_source="env_file",
            guide_path_file=None,
            guide_path_source="none",
        )
        if args.follower_explicit:
            print(
                f"{args.planner}: --follower {args.follower_requested} is ignored for command generation; "
                "kinodynamic RRT planners directly execute command plans and bypass follower command generation."
            )
        if args.path_source_explicit or args.path_file_explicit:
            print(
                f"{args.planner}: ignoring --path-source/--path-file for command generation; "
                "these planners use the environment problem from --env and do not require --path-file."
            )
    else:
        scene_config = load_scene_config(
            path_source=args.path_source,
            path_file=args.path_file,
            requested_environment=requested_environment,
            requested_env_explicit=args.env_explicit,
            defaults=scene_defaults,
        )

    ARGS = args
    SELECTED_ROBOT = selected_robot
    ROBOT_DEFAULTS = robot_defaults
    ROBOT_LIMITS = robot_limits
    REQUESTED_ENVIRONMENT = requested_environment
    SCENE_CONFIG = scene_config


def print_run_configuration(args: argparse.Namespace, scene_config: SceneConfig) -> None:
    """Print the same startup summary the original demo used for workshop debugging."""
    print(f"planning_problem_source: {scene_config.planning_problem_source}")
    print(f"path_source: {scene_config.path_source}")
    print(f"loaded_path_file: {scene_config.loaded_path_file}")
    print(f"guide_path_source: {scene_config.guide_path_source}")
    print(f"guide_path_file: {scene_config.guide_path_file}")
    print(f"fallback_used: {scene_config.fallback_used}")
    print(f"environment_name: {scene_config.environment_name}")
    print(f"environment_path: {scene_config.environment_path}")
    print(f"environment_source: {scene_config.environment_source}")
    print(f"waypoint_count: {len(scene_config.waypoints)}")
    print(f"waypoints: {list(scene_config.waypoints)}")
    print(f"robot: {SELECTED_ROBOT}")
    print(f"robot_spawn_z: {ROBOT_DEFAULTS.spawn_z:.2f}")
    print(f"robot_supports_lateral_velocity: {ROBOT_DEFAULTS.supports_lateral_velocity}")
    print(
        f"robot_motion_limits: max_vx={ROBOT_LIMITS.max_vx:.2f} "
        f"max_vy={ROBOT_LIMITS.max_vy:.2f} max_yaw_rate={ROBOT_LIMITS.max_yaw_rate:.2f}"
    )
    print(f"warmup_steps: {args.warmup_steps}")
    print(f"runtime_max_steps: {args.max_steps}")
    print(f"planner: {args.planner}")
    if is_kinodynamic_planner(args.planner):
        print(f"planner={args.planner}")
        print(f"planning_problem_source={scene_config.planning_problem_source}")
        print(f"env_file={scene_config.environment_path}")
        if args.planner == "kino_rrt_policy":
            print("kino_rrt_policy: policy-aware command-space planner")
            print("kino_rrt_policy: using policy-aware command penalties; no simulator reset rollout is used.")
        else:
            print("kino_rrt_lite: command-space one-shot planner using analytic SE(2) rollouts")
        print(
            f"kino_active: max_iters={args.kino_max_iters} step_duration={args.kino_step_duration:.2f} "
            f"dt={args.kino_dt:.2f} goal_radius={args.kino_goal_radius:.2f} goal_bias={args.kino_goal_bias:.2f} "
            f"calibration={str(args.kino_model_calibration) if args.kino_model_calibration is not None else 'none'} "
            f"action_set={args.kino_action_set} action_samples={args.kino_action_samples} obstacle_inflation={args.kino_obstacle_inflation:.2f} "
            f"robot_radius={args.kino_robot_radius:.2f} edge_resolution={args.kino_edge_resolution:.2f} "
            f"debug_every={args.kino_debug_every} seed={args.kino_seed} save_plan={args.kino_save_plan!r}"
        )
        print(
            f"kino_policy_weights: smoothness={args.kino_policy_smoothness_weight:.2f} "
            f"limit={args.kino_policy_limit_weight:.2f} lateral={args.kino_policy_lateral_weight:.2f} "
            f"yawrate={args.kino_policy_yawrate_weight:.2f}"
        )
    print(f"mcts_rollout_model: {args.mcts_rollout_model}")
    print(
        f"mcts_defaults: rollouts={MCTS_NUM_ROLLOUTS} horizon={MCTS_HORIZON_STEPS} "
        f"dt={MCTS_ROLLOUT_DT} command_duration={MCTS_COMMAND_DURATION} "
        f"goal_weight={MCTS_GOAL_WEIGHT} clearance_weight={MCTS_CLEARANCE_WEIGHT} path_weight={MCTS_PATH_WEIGHT}"
    )
    print(
        f"mcts_active: rollouts={args.mcts_rollouts} horizon={args.mcts_horizon} "
        f"dt={args.mcts_dt} command_duration={args.mcts_command_duration} "
        f"goal_weight={args.mcts_goal_weight} clearance_weight={args.mcts_clearance_weight} "
        f"path_weight={args.mcts_path_weight} debug_every={args.mcts_debug_every}"
    )
    if args.mcts_render_rollouts:
        print(f"Kinematic MCTS rollout rendering: enabled, max_rendered_rollouts={args.mcts_max_rendered_rollouts}")
    else:
        print("Kinematic MCTS rollout rendering: disabled")
    print(f"PPO rollout rendering: {'enabled' if args.ppo_render_rollouts else 'disabled'}")
    print(f"follower: {args.follower_requested}")
    print(f"replanning_enabled: {args.enable_replanning}")
    print(f"dynamic_obstacles: {args.dynamic_obstacles}")
    if args.planner == "mcts":
        print(
            "mcts_command_source: online planner "
            f"(path_guidance={'enabled' if scene_config.guide_path_file is not None else 'disabled'})"
        )
    if args.mcts_render_rollouts and args.mcts_rollout_model != "kinematic":
        print("Warning: --mcts-render-rollouts only applies to --mcts-rollout-model kinematic.")


def advance_simulation_app(steps: int) -> None:
    """Step the SimulationApp a few frames during bootstrap and startup."""
    if SIMULATION_APP is None:
        raise RuntimeError("SimulationApp is not available.")
    from isaac51_compat import advance_app

    advance_app(steps)


def initialize_isaac_app(args: argparse.Namespace) -> None:
    """Create the SimulationApp and import Isaac modules that require it."""
    global SIMULATION_APP, stage_utils, prims_utils, omni, World
    global quat_to_rot_matrix, set_camera_view, get_assets_root_path
    global Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, torch

    from isaac51_compat import create_simulation_app, enable_extension

    print("DEBUG: creating SimulationApp")
    SIMULATION_APP = create_simulation_app(headless=args.headless)
    print("DEBUG: SimulationApp created")

    print("DEBUG: importing Isaac modules")
    from isaacsim.core.api import World as loaded_world
    import isaacsim.core.utils.prims as loaded_prims_utils
    import isaacsim.core.utils.stage as loaded_stage_utils
    import isaacsim.core.utils.viewports as loaded_viewports_utils
    import omni as loaded_omni
    import omni.timeline  # noqa: F401  # Imported for side effects used through loaded_omni.
    from isaacsim.core.utils.rotations import quat_to_rot_matrix as loaded_quat_to_rot_matrix
    from isaacsim.storage.native import get_assets_root_path as loaded_get_assets_root_path
    from pxr import Gf as loaded_gf, Usd as loaded_usd, UsdGeom as loaded_usd_geom, UsdLux as loaded_usd_lux
    from pxr import UsdPhysics as loaded_usd_physics, UsdShade as loaded_usd_shade

    World = loaded_world
    stage_utils = loaded_stage_utils
    prims_utils = loaded_prims_utils
    omni = loaded_omni
    quat_to_rot_matrix = loaded_quat_to_rot_matrix
    set_camera_view = loaded_viewports_utils.set_camera_view
    get_assets_root_path = loaded_get_assets_root_path
    Gf = loaded_gf
    Usd = loaded_usd
    UsdGeom = loaded_usd_geom
    UsdLux = loaded_usd_lux
    UsdPhysics = loaded_usd_physics
    UsdShade = loaded_usd_shade

    print("DEBUG: enabling robot policy extension")
    enable_extension("isaacsim.robot.policy.examples")
    advance_simulation_app(2)
    import torch as loaded_torch

    torch = loaded_torch


def step_world(world, *, render: bool) -> None:
    world.step(render=render)


class Phase(Enum):
    INITIALIZING = "initializing"
    SETTLING = "settling"
    WARMUP = "warmup"
    SMOKE_FORWARD = "smoke_forward"
    WAYPOINT_FOLLOWING = "waypoint_following"
    GOAL_REACHED = "goal_reached"


def get_current_obstacles_from_stage(stage, obstacle_specs: tuple[StageObstacleSpec, ...]) -> list[RectObstacle]:
    """Read obstacle centers from USD prim transforms while preserving configured box sizes.

    Static obstacles come from config/JSON once at startup. Dynamic obstacles are the same
    known boxes, but their current transforms are read from the Isaac stage at planning time.
    This is online known-obstacle planning, not perception-based obstacle detection.
    """
    current_obstacles: list[RectObstacle] = []
    for obstacle_spec in obstacle_specs:
        prim = stage.GetPrimAtPath(obstacle_spec.prim_path)
        if not prim.IsValid():
            continue
        world_transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        translation = world_transform.ExtractTranslation()
        current_obstacles.append(
            RectObstacle(
                center=(float(translation[0]), float(translation[1])),
                size=obstacle_spec.size,
            )
        )
    return current_obstacles


def set_default_workshop_camera_view(world_size: tuple[float, float]) -> None:
    if ARGS.headless or ARGS.disable_default_camera:
        return

    if set_camera_view is None:
        print("Warning: camera utility is not available; default camera view was not applied.")
        return

    center_x = world_size[0] * 0.5
    center_y = world_size[1] * 0.5
    max_dimension = max(world_size)
    eye = [center_x, center_y - 0.20 * max_dimension, 1.70 * max_dimension]
    target = [center_x, center_y, 0.0]

    try:
        set_camera_view(eye=eye, target=target, camera_prim_path=DEFAULT_CAMERA_PRIM_PATH)
        print(
            f"default_camera_view: eye=({eye[0]:.2f}, {eye[1]:.2f}, {eye[2]:.2f}) "
            f"target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}) "
            f"camera={DEFAULT_CAMERA_PRIM_PATH}"
        )
    except Exception as exc:
        print(f"Warning: failed to set the default workshop camera view: {exc}")


class WorkshopWorld:
    """Creates the workshop scene while keeping physics stable for the selected robot."""

    def __init__(self, scene_config: SceneConfig, dense_tracking_path: tuple[tuple[float, float], ...]) -> None:
        self.scene_config = scene_config
        self.dense_tracking_path = dense_tracking_path
        self.obstacle_runtime_specs = tuple(
            StageObstacleSpec(
                prim_path=f"/World/Workshop/Obstacle_{index}",
                size=obstacle.size,
            )
            for index, obstacle in enumerate(self.scene_config.obstacles)
        )

    def _prepare_stage_for_workshop(self):
        if ARGS.headless:
            print("DEBUG: stage/environment pre-world step 1: clear current stage for headless setup")
            stage_utils.clear_stage()
            print("DEBUG: stage/environment pre-world step 1b: get current stage")
            stage = stage_utils.get_current_stage()
        else:
            print("DEBUG: stage/environment pre-world step 1: create new stage for GUI setup")
            stage_utils.create_new_stage()
            print("DEBUG: stage/environment pre-world step 1b: get current stage")
            stage = stage_utils.get_current_stage()

        print(f"DEBUG: stage type: {type(stage)}")
        if stage is None or isinstance(stage, bool):
            print("DEBUG: exiting before World creation reason=stage preparation returned None")
            raise RuntimeError(f"Failed to obtain valid USD stage after stage setup: {stage!r}")
        return stage

    def build(self, *, add_path_visuals: bool, show_dense_path_markers: bool) -> None:
        print("DEBUG: creating stage/environment: begin")
        try:
            stage = self._prepare_stage_for_workshop()
            print("DEBUG: stage/environment pre-world step 2: configure stage metadata")
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            print("DEBUG: stage/environment pre-world step 3: define /World prim")
            stage.SetDefaultPrim(prims_utils.define_prim("/World", "Xform"))
            print("DEBUG: stage/environment pre-world step 4: define physics scene")
            UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
            print("DEBUG: stage/environment pre-world step 5: create lighting")
            self._create_light(stage)

            print("DEBUG: stage/environment pre-world step 6: resolve assets root")
            assets_root_path = get_assets_root_path()
            if assets_root_path is None:
                print("DEBUG: exiting before World creation reason=missing_assets_root")
                raise RuntimeError("Could not find Isaac Sim assets folder.")

            print("DEBUG: stage/environment pre-world step 7: add ground reference")
            stage_utils.add_reference_to_stage(
                usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
                prim_path="/World/ground",
            )

            print("DEBUG: stage/environment pre-world step 8: apply ground material")
            self._apply_ground_material(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
            print("DEBUG: stage/environment pre-world step 9: create floor visuals")
            self._create_visual_floor(stage)
            print("DEBUG: stage/environment pre-world step 10: create boundary visuals")
            self._create_visual_boundary(stage)
            print("DEBUG: stage/environment pre-world step 11: create obstacle visuals")
            self._create_visual_obstacles(stage)
            print("DEBUG: stage/environment pre-world step 12: create start/goal markers")
            self._create_start_goal_markers(stage)
            if add_path_visuals:
                print("DEBUG: stage/environment pre-world step 13: create waypoint markers")
                self._create_waypoint_markers(stage, show_dense_path_markers=show_dense_path_markers)
            print("DEBUG: creating stage/environment: done")
        except SystemExit as exc:
            print(f"DEBUG: exiting before World creation reason=SystemExit during stage/environment build code={exc.code!r}")
            raise
        except Exception:
            print("DEBUG: exiting before World creation reason=exception during stage/environment build")
            raise

    def _create_light(self, stage) -> None:
        light = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
        light.CreateIntensityAttr(1000.0)
        self._reduce_workshop_shadows(light)
        xform = UsdGeom.XformCommonAPI(light)
        xform.SetRotate((315.0, 0.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    def _reduce_workshop_shadows(self, light) -> None:
        try:
            light_api = UsdLux.LightAPI(light.GetPrim())
            if hasattr(light_api, "CreateShadowEnableAttr"):
                light_api.CreateShadowEnableAttr().Set(False)
        except Exception as exc:
            print(f"Warning: could not reduce workshop shadows: {exc}")

    def _apply_ground_material(self, static_friction: float, dynamic_friction: float, restitution: float) -> None:
        stage = omni.usd.get_context().get_stage()
        material_path = "/World/ground/Looks/PhysicsMaterial"

        material = UsdShade.Material.Define(stage, material_path)
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr().Set(static_friction)
        physics_material.CreateDynamicFrictionAttr().Set(dynamic_friction)
        physics_material.CreateRestitutionAttr().Set(restitution)

        ground_geom = stage.GetPrimAtPath("/World/ground/GroundPlane/CollisionPlane")
        if ground_geom.IsValid():
            UsdShade.MaterialBindingAPI.Apply(ground_geom).Bind(material)

    def _create_visual_box(
        self,
        stage,
        path: str,
        center_xyz: tuple[float, float, float],
        size_xyz: tuple[float, float, float],
        color_rgb: tuple[float, float, float],
    ) -> None:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
        xform = UsdGeom.XformCommonAPI(cube)
        xform.SetTranslate(Gf.Vec3d(*center_xyz))
        xform.SetScale(Gf.Vec3f(*(dim / 2.0 for dim in size_xyz)))

    def _create_visual_disc(
        self,
        stage,
        path: str,
        xy: tuple[float, float],
        color_rgb: tuple[float, float, float],
        *,
        radius: float = 0.18,
        z: float = 0.01,
    ) -> None:
        marker = UsdGeom.Cylinder.Define(stage, path)
        marker.CreateRadiusAttr(radius)
        marker.CreateHeightAttr(0.02)
        marker.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
        xform = UsdGeom.XformCommonAPI(marker)
        xform.SetTranslate(Gf.Vec3d(xy[0], xy[1], z))

    def _create_path_segment(
        self,
        stage,
        path: str,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        color_rgb: tuple[float, float, float],
        *,
        z: float = 0.015,
        half_width: float = 0.02,
        half_height: float = 0.01,
    ) -> None:
        center_x = 0.5 * (start_xy[0] + end_xy[0])
        center_y = 0.5 * (start_xy[1] + end_xy[1])
        dx = end_xy[0] - start_xy[0]
        dy = end_xy[1] - start_xy[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        yaw_deg = math.degrees(math.atan2(dy, dx))

        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
        xform = UsdGeom.XformCommonAPI(cube)
        xform.SetTranslate(Gf.Vec3d(center_x, center_y, z))
        xform.SetRotate((0.0, 0.0, yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        xform.SetScale(Gf.Vec3f(length / 2.0, half_width, half_height))

    def _create_visual_floor(self, stage) -> None:
        world_x, world_y = self.scene_config.world_size
        self._create_visual_box(
            stage,
            "/World/Workshop/FloorVisual",
            center_xyz=(world_x * 0.5, world_y * 0.5, 0.005),
            size_xyz=(world_x, world_y, 0.01),
            color_rgb=(0.80, 0.80, 0.78),
        )

    def _create_visual_boundary(self, stage) -> None:
        world_x, world_y = self.scene_config.world_size
        wall_thickness = 0.08
        wall_height = 0.8
        wall_color = (0.18, 0.22, 0.28)
        specs = (
            ("/World/Workshop/Boundary/West", (0.0, world_y * 0.5, wall_height * 0.5), (wall_thickness, world_y, wall_height)),
            ("/World/Workshop/Boundary/East", (world_x, world_y * 0.5, wall_height * 0.5), (wall_thickness, world_y, wall_height)),
            ("/World/Workshop/Boundary/South", (world_x * 0.5, 0.0, wall_height * 0.5), (world_x, wall_thickness, wall_height)),
            ("/World/Workshop/Boundary/North", (world_x * 0.5, world_y, wall_height * 0.5), (world_x, wall_thickness, wall_height)),
        )
        for path, center_xyz, size_xyz in specs:
            self._create_visual_box(stage, path, center_xyz, size_xyz, wall_color)

    def _create_visual_obstacles(self, stage) -> None:
        for index, obstacle in enumerate(self.scene_config.obstacles):
            self._create_visual_box(
                stage,
                self.obstacle_runtime_specs[index].prim_path,
                center_xyz=(obstacle.center[0], obstacle.center[1], WORKSHOP_VISUAL_OBSTACLE_HEIGHT_M * 0.5),
                size_xyz=(obstacle.size[0], obstacle.size[1], WORKSHOP_VISUAL_OBSTACLE_HEIGHT_M),
                color_rgb=WORKSHOP_OBSTACLE_COLOR,
            )

    def _create_start_goal_markers(self, stage) -> None:
        self._create_visual_disc(
            stage,
            "/World/Workshop/Markers/Start",
            self.scene_config.start_xy,
            (0.10, 0.82, 0.18),
            radius=0.22,
        )
        self._create_visual_disc(
            stage,
            "/World/Workshop/Markers/Goal",
            self.scene_config.goal_xy,
            (0.88, 0.15, 0.12),
            radius=0.22,
        )

    def _create_waypoint_markers(self, stage, *, show_dense_path_markers: bool) -> None:
        waypoint_color = (0.12, 0.52, 0.90)
        for index, waypoint in enumerate(self.scene_config.waypoints):
            self._create_visual_disc(
                stage,
                f"/World/Workshop/Markers/Waypoint{index}",
                waypoint,
                waypoint_color,
                radius=0.12,
                z=0.012,
            )
        for index, (start_xy, end_xy) in enumerate(zip(self.scene_config.waypoints[:-1], self.scene_config.waypoints[1:])):
            self._create_path_segment(
                stage,
                f"/World/Workshop/Path/Segment{index}",
                start_xy,
                end_xy,
                (0.20, 0.60, 0.88),
            )
        if show_dense_path_markers:
            dense_path_color = (0.52, 0.78, 0.98)
            for index, waypoint in enumerate(self.dense_tracking_path):
                self._create_visual_disc(
                    stage,
                    f"/World/Workshop/Markers/DensePath{index}",
                    waypoint,
                    dense_path_color,
                    radius=0.04,
                    z=0.014,
                )

    def clear_mcts_rollout_visuals(self) -> None:
        stage = omni.usd.get_context().get_stage()
        rollout_root_path = "/World/Workshop/MCTS_Rollouts"
        if stage.GetPrimAtPath(rollout_root_path).IsValid():
            stage.RemovePrim(rollout_root_path)

    def _draw_rollout_polyline(
        self,
        stage,
        *,
        root_path: str,
        trajectory: tuple[KinematicState, ...],
        color_rgb: tuple[float, float, float],
        segment_z: float,
        half_width: float,
        half_height: float,
        endpoint_radius: float,
    ) -> None:
        for index, (start_state, end_state) in enumerate(zip(trajectory[:-1], trajectory[1:])):
            self._create_path_segment(
                stage,
                f"{root_path}/Segment{index}",
                (start_state.x, start_state.y),
                (end_state.x, end_state.y),
                color_rgb,
                z=segment_z,
                half_width=half_width,
                half_height=half_height,
            )
        if trajectory:
            final_state = trajectory[-1]
            self._create_visual_disc(
                stage,
                f"{root_path}/Endpoint",
                (final_state.x, final_state.y),
                color_rgb,
                radius=endpoint_radius,
                z=segment_z + 0.002,
            )

    def draw_mcts_rollout_visuals(
        self,
        *,
        candidate_rollouts: tuple[RolloutVisualization, ...],
        best_trajectory: tuple[KinematicState, ...],
        best_rollout_unsafe: bool,
    ) -> None:
        stage = omni.usd.get_context().get_stage()
        self.clear_mcts_rollout_visuals()
        prims_utils.define_prim("/World/Workshop/MCTS_Rollouts", "Xform")
        prims_utils.define_prim("/World/Workshop/MCTS_Rollouts/Candidates", "Xform")
        prims_utils.define_prim("/World/Workshop/MCTS_Rollouts/Best", "Xform")

        for index, rollout in enumerate(candidate_rollouts):
            color_rgb = (0.92, 0.52, 0.24) if (rollout.collided or rollout.out_of_bounds) else (0.42, 0.72, 0.92)
            self._draw_rollout_polyline(
                stage,
                root_path=f"/World/Workshop/MCTS_Rollouts/Candidates/Rollout{index:03d}",
                trajectory=rollout.trajectory,
                color_rgb=color_rgb,
                segment_z=0.018,
                half_width=0.006,
                half_height=0.003,
                endpoint_radius=0.02,
            )

        best_color = (0.92, 0.28, 0.18) if best_rollout_unsafe else (0.12, 0.80, 0.34)
        self._draw_rollout_polyline(
            stage,
            root_path="/World/Workshop/MCTS_Rollouts/Best/Selected",
            trajectory=best_trajectory,
            color_rgb=best_color,
            segment_z=0.024,
            half_width=0.014,
            half_height=0.004,
            endpoint_radius=0.05,
        )


class RobotPolicyController:
    """Manages the selected locomotion policy lifecycle and workshop path following."""

    def __init__(self, mode: str, planner_mode: str, follower: str, scene_config: SceneConfig) -> None:
        self.mode = mode
        self.planner_mode = planner_mode
        self.follower = follower
        self.scene_config = scene_config
        self.timeline = omni.timeline.get_timeline_interface()
        self.world = None
        self.robot_name: RobotName = SELECTED_ROBOT
        self.policy = None
        self.policy_config = None
        self.physics_callback_name = "policy_step"
        self.physics_ready = False
        self.command = None
        self.phase = Phase.INITIALIZING
        self.phase_elapsed_s = 0.0
        self.following_elapsed_s = 0.0
        self.warmup_step_count = 0
        self.sim_time_s = 0.0
        self.replan_count = 0
        self.last_replan_time_s = -1e9
        self.path_visuals_stale = False
        self.active_waypoints = tuple(scene_config.waypoints)
        self.planning_start_pose: PoseSample | None = None
        self.kino_planner = None
        self.kino_plan_result: KinoRrtResult | None = None
        self.kino_command_elapsed_s = 0.0
        self.kino_command_index = 0
        self.kino_stop_reason: str | None = None
        self.kino_plan_saved_to: str | None = None
        self.kino_model_calibration: KinoCommandCalibration | None = None
        self.kino_model_calibration_path: str | None = None
        self.kino_executed_trajectory: list[dict[str, object]] = []
        self.rrt_executed_trajectory: list[dict[str, object]] = []
        self.mcts_planner = None
        self.mcts_rollout_model = ARGS.mcts_rollout_model
        self.ppo_rollout_planner = None
        self.ppo_rollout_evaluator = None
        self.mcts_command_elapsed_s = 0.0
        self.mcts_held_command = (0.0, 0.0, 0.0)
        self.mcts_last_score = 0.0
        self.mcts_last_collided = False
        self.mcts_last_plan_ms = 0.0
        self.mcts_plan_count = 0
        self.mcts_last_predicted_final_pose: PoseSample | None = None
        self.mcts_last_predicted_goal_distance = float("inf")
        self.mcts_last_min_clearance = float("inf")
        self.mcts_last_obstacle_penalty = 0.0
        self.mcts_last_path_distance = float("inf")
        self.mcts_last_path_target_distance = float("inf")
        self.mcts_last_path_progress_reward = 0.0
        self.last_ppo_restore_error = None
        self.in_hypothetical_rollout = False
        self.rollout_command = (0.0, 0.0, 0.0)
        # Sparse following is the naive teaching baseline: chase each RRT waypoint directly.
        # Pure pursuit adds a denser local tracking layer to show that RRT alone is not enough.
        # Command-space MCTS/MPC is the next workshop step: plan directly over PPO
        # velocity commands. The kinematic version uses an approximate unicycle-like
        # model. The PPO rollout version is slower and more fragile, but scores
        # candidate commands with the live locomotion controller and Isaac physics.
        self.lookahead_distance = ARGS.lookahead_distance
        self.dense_spacing = ARGS.dense_spacing
        self.max_vx = ROBOT_LIMITS.max_vx
        self.max_vy = ROBOT_LIMITS.max_vy
        self.max_yaw_rate = ROBOT_LIMITS.max_yaw_rate
        self.supports_lateral_velocity = ROBOT_DEFAULTS.supports_lateral_velocity
        if is_kinodynamic_planner(self.planner_mode):
            self.kino_planner = self._build_kinodynamic_planner()
        elif self.planner_mode == "mcts":
            self.mcts_planner = self._build_mcts_command_planner()
            if self.mcts_rollout_model == "ppo" and self.robot_name == "spot":
                self.ppo_rollout_planner = self._build_ppo_rollout_planner()
                self.ppo_rollout_evaluator = self._build_ppo_rollout_evaluator()
        self.sparse_follower_config = SparseFollowerConfig(
            waypoint_tolerance_m=WAYPOINT_TOLERANCE_M,
            goal_slowdown_radius_m=GOAL_SLOWDOWN_RADIUS_M,
            following_ramp_duration_s=FOLLOWING_RAMP_DURATION_S,
            command_filter_tau_s=COMMAND_FILTER_TAU_S,
            kp_yaw=KP_YAW,
            turn_in_place_heading_deg=TURN_IN_PLACE_HEADING_DEG,
            slow_translation_heading_deg=SLOW_TRANSLATION_HEADING_DEG,
        )
        self.pure_pursuit_config = PurePursuitFollowerConfig(
            lookahead_distance_m=self.lookahead_distance,
            goal_slowdown_radius_m=GOAL_SLOWDOWN_RADIUS_M,
            following_ramp_duration_s=FOLLOWING_RAMP_DURATION_S,
            command_filter_tau_s=COMMAND_FILTER_TAU_S,
            kp_yaw=KP_YAW,
            turn_in_place_heading_deg=TURN_IN_PLACE_HEADING_DEG,
            slow_translation_heading_deg=SLOW_TRANSLATION_HEADING_DEG,
        )
        self.current_waypoint_index = self._initial_waypoint_index(self.scene_config.start_xy)
        self.dense_waypoints = resample_path(self.active_waypoints, self.dense_spacing)
        self.current_path_index = self._initial_path_index(self.scene_config.start_xy)
        self.physics_step_count = 0
        self.last_phase_announced = None
        self.last_command_values = (0.0, 0.0, 0.0)
        self.physics_callback_failure_reason: str | None = None
        self.workshop_world = WorkshopWorld(scene_config, self.dense_waypoints)
        if self.planner_mode == "rrt" and self.follower == "pure_pursuit":
            print(f"dense_waypoint_count: {len(self.dense_waypoints)}")
            print(f"dense_path_length_m: {path_length(self.dense_waypoints):.2f}")
            print(f"pure_pursuit_tuning: lookahead_distance={self.lookahead_distance:.2f} dense_spacing={self.dense_spacing:.2f}")
        print(
            f"follower_limits: max_vx={self.max_vx:.2f} "
            f"max_vy={self.max_vy:.2f} max_yaw_rate={self.max_yaw_rate:.2f}"
        )
        if ARGS.dynamic_obstacles and self.planner_mode == "rrt":
            print("Warning: dynamic obstacle updates currently affect only --planner mcts. RRT mode remains static.")

    def _initial_waypoint_index(self, start_xy: tuple[float, float]) -> int:
        return initial_progress_index(start_xy, self.active_waypoints)

    def _initial_path_index(self, start_xy: tuple[float, float]) -> int:
        return initial_progress_index(start_xy, self.dense_waypoints)

    def setup(self) -> None:
        try:
            self.workshop_world.build(
                add_path_visuals=self.planner_mode == "rrt",
                show_dense_path_markers=self.planner_mode == "rrt" and self.follower == "pure_pursuit",
            )
        except SystemExit as exc:
            print(f"DEBUG: exiting before World creation reason=SystemExit in setup code={exc.code!r}")
            raise
        except Exception:
            print("DEBUG: exiting before World creation reason=exception in setup before World")
            raise
        print("DEBUG: creating World: begin")
        World.clear_instance()
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=PHYSICS_DT,
            rendering_dt=1.0 / 60.0,
        )
        print("DEBUG: creating World: done")
        print("DEBUG: creating robot policy: begin")
        self.policy_config = create_robot_policy(self.robot_name, start_xy=self.scene_config.start_xy)
        self.policy = self.policy_config.policy
        print("DEBUG: creating robot policy: done")
        # Reset once so the 5.1 simulation context owns the populated stage.
        print("DEBUG: resetting world: begin")
        self.world.reset()
        print("DEBUG: resetting world: done")
        set_default_workshop_camera_view(self.scene_config.world_size)
        self.workshop_world.clear_mcts_rollout_visuals()
        print(
            f"Loaded robot policy: robot={self.robot_name} prim_path={self.policy_config.prim_path} "
            f"spawn={self.policy_config.default_spawn_position}"
        )

    def _ensure_command_tensor(self) -> None:
        if self.policy is None:
            raise RuntimeError(f"{self.robot_name} policy controller is not available.")
        if self.command is None:
            device = torch.device(str(self.policy.robot._device))
            self.command = torch.zeros(3, dtype=torch.float32, device=device)

    def _sanitize_command(self, vx: float, vy: float, yaw_rate: float) -> tuple[float, float, float]:
        vx = clamp(vx, -self.max_vx, self.max_vx)
        if self.supports_lateral_velocity:
            vy = clamp(vy, -self.max_vy, self.max_vy)
        else:
            vy = 0.0
        yaw_rate = clamp(yaw_rate, -self.max_yaw_rate, self.max_yaw_rate)
        return vx, vy, yaw_rate

    def _set_command(self, vx: float, vy: float, yaw_rate: float) -> None:
        self._ensure_command_tensor()
        vx, vy, yaw_rate = self._sanitize_command(vx, vy, yaw_rate)
        self.command[:] = torch.tensor([vx, vy, yaw_rate], dtype=torch.float32, device=self.command.device)
        self.last_command_values = (vx, vy, yaw_rate)

    def _get_base_pose(self) -> tuple[float, float, float, float]:
        if self.policy is None:
            raise RuntimeError(f"{self.robot_name} policy controller is not available.")
        position_wp, orientation_wp = self.policy.robot.get_world_pose()
        position = np.asarray(position_wp, dtype=float)
        orientation = np.asarray(orientation_wp, dtype=float)
        rotation = quat_to_rot_matrix(orientation)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        return float(position[0]), float(position[1]), float(position[2]), float(yaw)

    def _announce_phase(self, message: str) -> None:
        if self.last_phase_announced != self.phase:
            print(message)
            self.last_phase_announced = self.phase

    def _planner_actions(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(self._sanitize_command(*command) for command in DEFAULT_ACTIONS)

    def _record_planning_start_pose(self) -> None:
        robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
        current_xy = (robot_x, robot_y)
        self.planning_start_pose = PoseSample(x=robot_x, y=robot_y, z=robot_z, yaw=robot_yaw)
        if not self.active_waypoints:
            updated_waypoints = tuple()
        elif math.dist(current_xy, self.active_waypoints[0]) < 0.05:
            updated_waypoints = (current_xy,) + self.active_waypoints[1:]
        else:
            updated_waypoints = (current_xy,) + tuple(
                waypoint for waypoint in self.active_waypoints if math.dist(current_xy, waypoint) > 0.05
            )
        self.active_waypoints = updated_waypoints
        self.dense_waypoints = resample_path(self.active_waypoints, self.dense_spacing)
        self.current_waypoint_index = self._initial_waypoint_index(current_xy)
        self.current_path_index = self._initial_path_index(current_xy)
        self.workshop_world.dense_tracking_path = self.dense_waypoints
        print(
            f"planning_start_pose: x={robot_x:.2f} y={robot_y:.2f} z={robot_z:.2f} yaw={robot_yaw:.2f} "
            f"warmup_steps={self.warmup_step_count}"
        )

    def _compute_sparse_command(self, dt: float) -> SparseFollowerResult:
        result = compute_sparse_command(
            robot_pose=self._get_base_pose(),
            goal_xy=self.scene_config.goal_xy,
            goal_radius=self.scene_config.goal_radius,
            waypoints=self.active_waypoints,
            current_waypoint_index=self.current_waypoint_index,
            following_elapsed_s=self.following_elapsed_s,
            dt=dt,
            max_vx=self.max_vx,
            max_yaw_rate=self.max_yaw_rate,
            last_command_values=self.last_command_values,
            config=self.sparse_follower_config,
        )
        self.current_waypoint_index = result.waypoint_index
        if result.goal_reached:
            self.phase = Phase.GOAL_REACHED
        return result

    def _compute_pure_pursuit_command(self, dt: float) -> PurePursuitFollowerResult:
        result = compute_pure_pursuit_command(
            robot_pose=self._get_base_pose(),
            goal_xy=self.scene_config.goal_xy,
            goal_radius=self.scene_config.goal_radius,
            dense_waypoints=self.dense_waypoints,
            current_path_index=self.current_path_index,
            following_elapsed_s=self.following_elapsed_s,
            dt=dt,
            max_vx=self.max_vx,
            max_yaw_rate=self.max_yaw_rate,
            last_command_values=self.last_command_values,
            config=self.pure_pursuit_config,
        )
        self.current_path_index = result.path_index
        if result.goal_reached:
            self.phase = Phase.GOAL_REACHED
        return result

    def _build_planner(self) -> RRTPlanner:
        return RRTPlanner(
            world_size=self.scene_config.world_size,
            obstacles=[RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in self.scene_config.obstacles],
            obstacle_inflation=self.scene_config.obstacle_inflation,
            step_size=DEFAULT_RRT_STEP_SIZE_M,
            goal_bias=DEFAULT_RRT_GOAL_BIAS,
            goal_radius=self.scene_config.goal_radius,
            max_iters=DEFAULT_RRT_MAX_ITERS,
            seed=7 + self.replan_count + 1,
        )

    def _build_kinodynamic_planner(self) -> KinodynamicRrtPlanner:
        mode = "policy" if self.planner_mode == "kino_rrt_policy" else "lite"
        action_set = ARGS.kino_action_set if mode == "lite" else "default"
        calibration: KinoCommandCalibration | None = None
        calibration_path: str | None = None
        if mode == "policy" and ARGS.kino_action_set != "default":
            print(
                f"{self.planner_mode}: ignoring --kino-action-set {ARGS.kino_action_set}; "
                "simple3 is supported only for kino_rrt_lite."
            )
        if ARGS.kino_model_calibration is not None:
            if mode == "lite":
                calibration = load_kino_command_calibration(ARGS.kino_model_calibration)
                calibration_path = str(ARGS.kino_model_calibration)
                print(
                    f"kino_rrt_lite: loaded calibration {calibration_path} "
                    f"(vx_scale={calibration.vx_scale:.3f}, vy_scale={calibration.vy_scale:.3f}, "
                    f"yaw_rate_scale={calibration.yaw_rate_scale:.3f})"
                )
            else:
                print(
                    f"{self.planner_mode}: ignoring --kino-model-calibration {ARGS.kino_model_calibration}; "
                    "calibration currently applies only to kino_rrt_lite."
                )
        self.kino_model_calibration = calibration
        self.kino_model_calibration_path = calibration_path
        actions = build_kinodynamic_action_primitives(
            max_vx=self.max_vx,
            max_vy=self.max_vy,
            max_yaw_rate=self.max_yaw_rate,
            supports_lateral_velocity=self.supports_lateral_velocity,
            action_set=action_set,
            sanitize_command=self._sanitize_command,
        )
        guide_path_waypoints: tuple[tuple[float, float], ...] = tuple()
        guide_weight = 0.0
        guide_sample_rate = 0.0
        if mode == "lite" and ARGS.kino_guide_path is not None:
            try:
                saved_guide_path = load_saved_path_for_guidance(ARGS.kino_guide_path, defaults=build_scene_defaults())
                guide_path_waypoints = saved_guide_path.waypoints
                guide_weight = ARGS.kino_guide_weight
                if guide_weight == 0.0:
                    guide_weight = DEFAULT_KINO_GUIDE_WEIGHT
                    print(
                        f"kino_rrt_lite: --kino-guide-weight left at 0.0; "
                        f"using automatic guide_weight={guide_weight:.2f}"
                    )
                guide_sample_rate = ARGS.kino_guide_sample_rate
                print(
                    f"kino_rrt_lite: guide_path={ARGS.kino_guide_path} guide_waypoints={len(guide_path_waypoints)} "
                    f"guide_weight={guide_weight:.2f} guide_sample_rate={guide_sample_rate:.2f}"
                )
            except Exception as exc:
                print(f"Warning: failed to load kino_rrt_lite guide path '{ARGS.kino_guide_path}': {exc}")
                print("Warning: continuing with unguided kino_rrt_lite planning.")
        planner = KinodynamicRrtPlanner(
            world_size=self.scene_config.world_size,
            obstacles=[RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in self.scene_config.obstacles],
            command_limits=(self.max_vx, self.max_vy, self.max_yaw_rate),
            action_primitives=actions,
            mode=mode,
            max_iters=ARGS.kino_max_iters,
            step_duration=ARGS.kino_step_duration,
            dt=ARGS.kino_dt,
            goal_radius=ARGS.kino_goal_radius,
            goal_bias=ARGS.kino_goal_bias,
            action_samples=ARGS.kino_action_samples,
            obstacle_inflation=ARGS.kino_obstacle_inflation,
            robot_radius=ARGS.kino_robot_radius,
            edge_resolution=ARGS.kino_edge_resolution,
            debug_every=ARGS.kino_debug_every,
            seed=ARGS.kino_seed,
            guide_path=guide_path_waypoints,
            guide_weight=guide_weight,
            guide_sample_rate=guide_sample_rate,
            policy_weights=KinoPolicyWeights(
                smoothness_weight=ARGS.kino_policy_smoothness_weight,
                limit_weight=ARGS.kino_policy_limit_weight,
                lateral_weight=ARGS.kino_policy_lateral_weight,
                yawrate_weight=ARGS.kino_policy_yawrate_weight,
            ),
            policy_rollout_scorer=None,
            calibration=calibration,
        )
        print(
            f"{self.planner_mode}: action_set={action_set} action_primitives={len(actions)} "
            f"step_duration={ARGS.kino_step_duration:.2f} dt={ARGS.kino_dt:.2f} "
            f"goal_radius={ARGS.kino_goal_radius:.2f}"
        )
        return planner

    def _current_kino_state(self) -> KinoState:
        robot_x, robot_y, _, robot_yaw = self._get_base_pose()
        return KinoState(x=robot_x, y=robot_y, yaw=robot_yaw)

    def _plan_kinodynamic_commands(self) -> None:
        if self.kino_planner is None:
            raise RuntimeError("Kinodynamic planner mode was requested but the planner was not initialized.")
        if self.kino_plan_result is not None or self.kino_stop_reason is not None:
            return

        start_state = self._current_kino_state()
        goal_xy = self.scene_config.goal_xy
        if self.planner_mode == "kino_rrt_policy" and not self.kino_planner.uses_policy_rollout_hook:
            print("kino_rrt_policy: using policy-aware command penalties; no simulator reset rollout is used.")
        print(
            f"{self.planner_mode}: start=({start_state.x:.2f},{start_state.y:.2f},{start_state.yaw:.2f}) "
            f"goal=({goal_xy[0]:.2f},{goal_xy[1]:.2f})"
        )
        self.kino_executed_trajectory = []
        self.kino_plan_result = self.kino_planner.plan(start=start_state, goal_xy=goal_xy)
        print(f"{self.planner_mode}: success={str(self.kino_plan_result.success).lower()} reason={self.kino_plan_result.reason}")
        print(
            f"{self.planner_mode}: nodes={self.kino_plan_result.node_count} commands={len(self.kino_plan_result.commands)} "
            f"path_length={self.kino_plan_result.path_length:.2f} planning_time={self.kino_plan_result.planning_time:.3f}s"
        )
        if ARGS.kino_save_plan:
            save_kinodynamic_plan(
                result=self.kino_plan_result,
                save_path=ARGS.kino_save_plan,
                planner_name=self.planner_mode,
                environment_name=self.scene_config.environment_name,
                environment_path=self.scene_config.environment_path,
                start=start_state,
                goal=goal_xy,
                robot_name=self.robot_name,
                calibration=self.kino_model_calibration,
                calibration_path=self.kino_model_calibration_path,
            )
            self.kino_plan_saved_to = ARGS.kino_save_plan
            print(f"{self.planner_mode}: saved_plan={self.kino_plan_saved_to}")
        if not self.kino_plan_result.success:
            self.kino_stop_reason = f"planning_failed:{self.kino_plan_result.reason}"
            return
        self.kino_command_index = 0
        self.kino_command_elapsed_s = 0.0

    def _runtime_kino_collision(self, state: KinoState) -> bool:
        if self.kino_planner is None:
            return False
        return self.kino_planner.is_state_in_collision(state)

    def _log_kino_execution_status(
        self,
        *,
        control_step: int,
        command_index: int,
        command_count: int,
        goal_distance: float,
        command: tuple[float, float, float],
    ) -> None:
        print(
            f"kino_rrt_exec: planner={self.planner_mode} step={control_step} "
            f"command_index={command_index}/{command_count} dist_to_goal={goal_distance:.2f} "
            f"command=({command[0]:.2f},{command[1]:.2f},{command[2]:.2f})"
        )

    def _record_kino_execution_sample(
        self,
        *,
        control_step: int,
        robot_x: float,
        robot_y: float,
        robot_z: float,
        robot_yaw: float,
        command_index: int,
        planned_command: tuple[float, float, float],
        goal_distance: float,
    ) -> None:
        self.kino_executed_trajectory.append(
            {
                "control_step": control_step,
                "x": float(robot_x),
                "y": float(robot_y),
                "z": float(robot_z),
                "yaw": float(robot_yaw),
                "command_index": command_index,
                "planned_command": [float(planned_command[0]), float(planned_command[1]), float(planned_command[2])],
                "distance_to_goal": float(goal_distance),
            }
        )

    def _save_kino_execution_trace(self) -> None:
        if (
            not ARGS.kino_save_plan
            or self.kino_plan_saved_to is None
            or self.kino_plan_result is None
            or not self.kino_executed_trajectory
        ):
            return
        plan_start = self.kino_plan_result.states[0] if self.kino_plan_result.states else self._current_kino_state()
        save_kinodynamic_plan(
            result=self.kino_plan_result,
            save_path=self.kino_plan_saved_to,
            planner_name=self.planner_mode,
            environment_name=self.scene_config.environment_name,
            environment_path=self.scene_config.environment_path,
            start=plan_start,
            goal=self.scene_config.goal_xy,
            executed_trajectory=self.kino_executed_trajectory,
            robot_name=self.robot_name,
            calibration=self.kino_model_calibration,
            calibration_path=self.kino_model_calibration_path,
        )

    def _record_rrt_execution_sample(
        self,
        *,
        control_step: int,
        robot_x: float,
        robot_y: float,
        robot_z: float,
        robot_yaw: float,
        goal_distance: float,
        waypoint_index: int | None = None,
        path_index: int | None = None,
    ) -> None:
        self.rrt_executed_trajectory.append(
            {
                "control_step": control_step,
                "x": float(robot_x),
                "y": float(robot_y),
                "z": float(robot_z),
                "yaw": float(robot_yaw),
                "waypoint_index": waypoint_index,
                "path_index": path_index,
                "distance_to_goal": float(goal_distance),
            }
        )

    def _save_rrt_execution_log(self, exit_reason: str) -> None:
        if self.planner_mode != "rrt" or self.mode != "waypoint" or not ARGS.execution_log:
            return
        final_x, final_y, final_z, final_yaw = self._get_base_pose()
        final_distance_to_goal = math.hypot(self.scene_config.goal_xy[0] - final_x, self.scene_config.goal_xy[1] - final_y)
        start_pose = self.planning_start_pose
        payload = {
            "planner": self.planner_mode,
            "follower": self.follower,
            "robot": self.robot_name,
            "path_source": self.scene_config.path_source,
            "path_file": str(self.scene_config.loaded_path_file) if self.scene_config.loaded_path_file is not None else None,
            "environment_name": self.scene_config.environment_name,
            "environment_path": self.scene_config.environment_path,
            "planned_path": [list(waypoint) for waypoint in self.active_waypoints],
            "dense_path": [list(waypoint) for waypoint in self.dense_waypoints],
            "executed_trajectory": self.rrt_executed_trajectory,
            "start": {
                "x": float(start_pose.x) if start_pose is not None else float(self.scene_config.start_xy[0]),
                "y": float(start_pose.y) if start_pose is not None else float(self.scene_config.start_xy[1]),
                "z": float(start_pose.z) if start_pose is not None else float(final_z),
                "yaw": float(start_pose.yaw) if start_pose is not None else float(final_yaw),
            },
            "goal": {"x": float(self.scene_config.goal_xy[0]), "y": float(self.scene_config.goal_xy[1])},
            "success": self.phase == Phase.GOAL_REACHED,
            "reason": exit_reason,
            "final_distance_to_goal": float(final_distance_to_goal),
        }
        destination = Path(ARGS.execution_log)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"rrt_execution_log: saved={destination}")

    def _build_mcts_command_planner(self) -> CommandMCTSPlanner:
        actions = self._planner_actions()
        planner = CommandMCTSPlanner(
            world_size=self.scene_config.world_size,
            obstacles=[RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in self.scene_config.obstacles],
            obstacle_inflation=ARGS.mcts_obstacle_inflation,
            goal_radius=MCTS_GOAL_RADIUS,
            num_rollouts=ARGS.mcts_rollouts,
            horizon_steps=ARGS.mcts_horizon,
            rollout_dt=ARGS.mcts_dt,
            seed=ARGS.mcts_seed,
            actions=actions,
            goal_weight=ARGS.mcts_goal_weight,
            clearance_weight=ARGS.mcts_clearance_weight,
            path_weight=ARGS.mcts_path_weight,
        )
        print(
            f"mcts_planner: actions={len(actions)} horizon={planner.horizon_steps} "
            f"rollouts={planner.num_rollouts} goal_weight={planner.goal_weight:.2f} "
            f"clearance_weight={planner.clearance_weight:.2f} path_weight={planner.path_weight:.2f}"
        )
        return planner

    def _build_ppo_rollout_planner(self) -> PpoRolloutPlanner:
        return PpoRolloutPlanner(
            num_rollouts=ARGS.ppo_rollouts,
            horizon_steps=ARGS.ppo_horizon,
            seed=ARGS.mcts_seed,
            actions=self._planner_actions(),
        )

    def _build_ppo_rollout_evaluator(self) -> PpoRolloutEvaluator:
        return PpoRolloutEvaluator(
            world_size=self.scene_config.world_size,
            obstacle_inflation=ARGS.mcts_obstacle_inflation,
            goal_radius=self.scene_config.goal_radius,
            goal_weight=ARGS.mcts_goal_weight,
            clearance_weight=ARGS.mcts_clearance_weight,
            path_weight=ARGS.mcts_path_weight,
        )

    def _get_dynamic_mcts_obstacles(self) -> list[RectObstacle]:
        stage = omni.usd.get_context().get_stage()
        return get_current_obstacles_from_stage(stage, self.workshop_world.obstacle_runtime_specs)

    def _get_current_mcts_obstacles(self) -> list[RectObstacle]:
        if ARGS.dynamic_obstacles:
            current_obstacles = self._get_dynamic_mcts_obstacles()
            if current_obstacles:
                return current_obstacles
        return [RectObstacle(center=obstacle.center, size=obstacle.size) for obstacle in self.scene_config.obstacles]

    def _current_mcts_path_guidance(
        self, robot_xy: tuple[float, float]
    ) -> tuple[tuple[tuple[float, float], ...], tuple[float, float] | None]:
        if not self.dense_waypoints:
            return tuple(), None
        self.current_path_index = closest_path_index(robot_xy, self.dense_waypoints, start_index=self.current_path_index)
        remaining_path = self.dense_waypoints[self.current_path_index :]
        if not remaining_path:
            return tuple(), None
        if self.mcts_rollout_model == "ppo":
            guidance_distance = max(self.lookahead_distance, self.max_vx * ARGS.ppo_command_duration * ARGS.ppo_horizon)
        else:
            guidance_distance = max(self.lookahead_distance, self.max_vx * ARGS.mcts_dt * ARGS.mcts_horizon)
        target_index = lookahead_index(
            self.dense_waypoints,
            start_index=self.current_path_index,
            lookahead_distance_m=guidance_distance,
        )
        return remaining_path, self.dense_waypoints[target_index]

    def _record_mcts_rollout_summary(self, rollout_result: RolloutResult | PpoRolloutResult, *, robot_z: float) -> None:
        predicted_pose = rollout_result.final_pose if isinstance(rollout_result, PpoRolloutResult) else None
        if predicted_pose is None and isinstance(rollout_result, RolloutResult):
            final_state = rollout_result.final_state
            if final_state is not None:
                predicted_pose = PoseSample(x=final_state.x, y=final_state.y, z=robot_z, yaw=final_state.yaw)
        self.mcts_last_predicted_final_pose = predicted_pose
        self.mcts_last_predicted_goal_distance = rollout_result.final_distance
        self.mcts_last_min_clearance = rollout_result.min_clearance
        self.mcts_last_obstacle_penalty = rollout_result.obstacle_proximity_penalty
        self.mcts_last_path_distance = rollout_result.final_path_distance
        self.mcts_last_path_target_distance = rollout_result.path_target_distance
        self.mcts_last_path_progress_reward = rollout_result.path_progress_reward

    def _should_log_mcts_status(self, *, planned_now: bool) -> bool:
        if planned_now or self.phase == Phase.GOAL_REACHED:
            return True
        return ARGS.mcts_debug_every > 0 and self.physics_step_count % ARGS.mcts_debug_every == 0

    def _log_mcts_status(
        self,
        *,
        robot_x: float,
        robot_y: float,
        robot_z: float,
        robot_yaw: float,
        goal_distance: float,
        planned_now: bool,
    ) -> None:
        predicted_pose = self.mcts_last_predicted_final_pose
        predicted_pose_text = (
            f"predicted_final=({predicted_pose.x:.2f}, {predicted_pose.y:.2f}, {predicted_pose.z:.2f}, yaw={predicted_pose.yaw:.2f}) "
            if predicted_pose is not None
            else "predicted_final=(-) "
        )
        restore_text = ""
        if self.last_ppo_restore_error is not None:
            restore_text = (
                f"restore_error=({self.last_ppo_restore_error.dx:.4f}, {self.last_ppo_restore_error.dy:.4f}, "
                f"{self.last_ppo_restore_error.dz:.4f}, {self.last_ppo_restore_error.dyaw:.4f}) "
            )
        rollout_count = ARGS.ppo_rollouts if self.mcts_rollout_model == "ppo" else ARGS.mcts_rollouts
        horizon = ARGS.ppo_horizon if self.mcts_rollout_model == "ppo" else ARGS.mcts_horizon
        print(
            f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
            f"rollout_model={self.mcts_rollout_model} phase={self.phase.value} "
            f"event={'plan' if planned_now else 'tick'} "
            f"pose=({robot_x:.2f}, {robot_y:.2f}, {robot_z:.2f}, yaw={robot_yaw:.2f}) "
            f"goal_dist={goal_distance:.2f} "
            f"cmd=({self.mcts_held_command[0]:.2f}, {self.mcts_held_command[1]:.2f}, {self.mcts_held_command[2]:.2f}) "
            f"score={self.mcts_last_score:.2f} "
            f"predicted_goal_dist={self.mcts_last_predicted_goal_distance:.2f} "
            f"min_clearance={self.mcts_last_min_clearance:.2f} "
            f"obstacle_pen={self.mcts_last_obstacle_penalty:.2f} "
            f"path_dist={self.mcts_last_path_distance:.2f} "
            f"path_target_dist={self.mcts_last_path_target_distance:.2f} "
            f"path_progress={self.mcts_last_path_progress_reward:.2f} "
            f"collided={self.mcts_last_collided} "
            f"rollouts={rollout_count} horizon={horizon} "
            f"plan_ms={self.mcts_last_plan_ms:.1f} "
            f"{predicted_pose_text}{restore_text}"
        )

    def _sample_rollouts_for_render(
        self, candidate_rollouts: tuple[RolloutVisualization, ...]
    ) -> tuple[RolloutVisualization, ...]:
        render_limit = max(0, ARGS.mcts_max_rendered_rollouts)
        if render_limit == 0 or not candidate_rollouts:
            return tuple()
        if len(candidate_rollouts) <= render_limit:
            return candidate_rollouts
        if render_limit == 1:
            return (candidate_rollouts[0],)

        last_index = len(candidate_rollouts) - 1
        selected_indices = {
            min(last_index, round(sample_index * last_index / (render_limit - 1)))
            for sample_index in range(render_limit)
        }
        return tuple(candidate_rollouts[index] for index in sorted(selected_indices))

    def _refresh_mcts_rollout_visuals(self, best_rollout: RolloutResult) -> None:
        if not ARGS.mcts_render_rollouts or self.mcts_rollout_model != "kinematic":
            return
        self.workshop_world.draw_mcts_rollout_visuals(
            candidate_rollouts=self._sample_rollouts_for_render(best_rollout.candidate_rollouts),
            best_trajectory=best_rollout.trajectory,
            best_rollout_unsafe=best_rollout.collided or best_rollout.out_of_bounds,
        )

    def _replace_reference_path(self, new_waypoints: tuple[tuple[float, float], ...], current_xy: tuple[float, float]) -> None:
        if not new_waypoints:
            return
        if math.dist(current_xy, new_waypoints[0]) > 0.05:
            updated_waypoints = (current_xy,) + new_waypoints
        else:
            updated_waypoints = new_waypoints
        self.active_waypoints = updated_waypoints
        self.dense_waypoints = resample_path(self.active_waypoints, self.dense_spacing)
        self.current_waypoint_index = self._initial_waypoint_index(current_xy)
        self.current_path_index = self._initial_path_index(current_xy)
        self.path_visuals_stale = True
        print(
            f"Replan success: new_waypoint_count={len(self.active_waypoints)} "
            f"dense_waypoint_count={len(self.dense_waypoints)}"
        )
        print("Path visuals may still show the original path while the controller follows the replanned path.")

    def _attempt_replan(self, robot_x: float, robot_y: float, deviation_m: float) -> bool:
        if not ARGS.enable_replanning:
            return False
        # This is a workshop-friendly middle ground between offline RRT plus a local
        # follower and a future controller-aware planner. We keep the policy running
        # and only replace the reference path when execution drift becomes too large.
        time_since_last_replan = self.sim_time_s - self.last_replan_time_s
        cooldown_blocked = time_since_last_replan < ARGS.replan_cooldown
        max_replans_reached = self.replan_count >= ARGS.max_replans
        if deviation_m <= ARGS.replan_threshold or cooldown_blocked or max_replans_reached:
            return False

        print(
            f"Replanning triggered: cross_track={deviation_m:.2f}, "
            f"threshold={ARGS.replan_threshold:.2f}, replan_count={self.replan_count}"
        )
        planner = self._build_planner()
        planner_result = planner.plan((robot_x, robot_y), self.scene_config.goal_xy, smooth_iterations=DEFAULT_RRT_SMOOTH_ITERS)
        if not planner_result.success or len(planner_result.smoothed_path) < 2:
            print("Warning: online replanning failed; continuing on the current reference path.")
            self.last_replan_time_s = self.sim_time_s
            return False

        self.replan_count += 1
        self.last_replan_time_s = self.sim_time_s
        self._replace_reference_path(tuple(planner_result.smoothed_path), (robot_x, robot_y))
        return True

    def _compute_mcts_command(
        self,
    ) -> tuple[float, float, float, float, float, float, float, float, bool, float, bool]:
        robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
        goal_distance = math.hypot(self.scene_config.goal_xy[0] - robot_x, self.scene_config.goal_xy[1] - robot_y)
        if goal_distance < self.scene_config.goal_radius:
            self.phase = Phase.GOAL_REACHED
            return robot_x, robot_y, robot_z, robot_yaw, goal_distance, 0.0, 0.0, 0.0, False, 0.0, False

        planned_now = False
        if self.mcts_planner is None:
            raise RuntimeError("MCTS planner mode was requested but the planner was not initialized.")

        if self.mcts_command_elapsed_s >= ARGS.mcts_command_duration or self.mcts_last_plan_ms == 0.0:
            if ARGS.dynamic_obstacles:
                current_obstacles = self._get_dynamic_mcts_obstacles()
                if current_obstacles:
                    self.mcts_planner.update_obstacles(current_obstacles, obstacle_inflation=ARGS.mcts_obstacle_inflation)
                    if self.mcts_plan_count % 5 == 0:
                        obstacle_centers = [tuple(round(value, 2) for value in obstacle.center) for obstacle in current_obstacles]
                        print(f"dynamic_obstacles_update: centers={obstacle_centers}")
            path_points, path_target_xy = self._current_mcts_path_guidance((robot_x, robot_y))
            planning_started = time.perf_counter()
            best_rollout = self.mcts_planner.plan(
                start_pose=(robot_x, robot_y, robot_yaw),
                goal_xy=self.scene_config.goal_xy,
                previous_command=self.mcts_held_command,
                path_points=path_points,
                path_target_xy=path_target_xy,
            )
            self.mcts_last_plan_ms = (time.perf_counter() - planning_started) * 1000.0
            self.mcts_last_score = best_rollout.score
            self.mcts_last_collided = best_rollout.collided or best_rollout.out_of_bounds
            self._record_mcts_rollout_summary(best_rollout, robot_z=robot_z)
            self._refresh_mcts_rollout_visuals(best_rollout)
            self.mcts_held_command = (0.0, 0.0, 0.0) if self.mcts_last_collided else best_rollout.first_command
            self.mcts_command_elapsed_s = 0.0
            self.mcts_plan_count += 1
            planned_now = True

        return (
            robot_x,
            robot_y,
            robot_z,
            robot_yaw,
            goal_distance,
            self.mcts_held_command[0],
            self.mcts_held_command[1],
            self.mcts_held_command[2],
            self.mcts_last_collided,
            self.mcts_last_score,
            planned_now,
        )

    def _get_pose_sample(self) -> PoseSample:
        robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
        return PoseSample(x=robot_x, y=robot_y, z=robot_z, yaw=robot_yaw)

    def _step_hypothetical_command_with_render(
        self, command: tuple[float, float, float], duration_s: float
    ) -> tuple[PoseSample, ...]:
        step_count = max(1, math.ceil(duration_s / PHYSICS_DT))
        self.rollout_command = command
        self.in_hypothetical_rollout = True
        samples: list[PoseSample] = []
        try:
            for _ in range(step_count):
                SIMULATION_APP.update()
                samples.append(self._get_pose_sample())
        finally:
            self.in_hypothetical_rollout = False
            self.rollout_command = (0.0, 0.0, 0.0)
        return tuple(samples)

    def _step_hypothetical_command_without_render(
        self, command: tuple[float, float, float], duration_s: float
    ) -> tuple[PoseSample, ...]:
        if self.policy is None:
            raise RuntimeError(f"{self.robot_name} policy controller is not available.")

        # Use physics-only stepping so PPO rollouts do not drive the viewport through
        # hypothetical futures before the real command is selected and executed.
        step_count = max(1, math.ceil(duration_s / PHYSICS_DT))
        samples: list[PoseSample] = []
        for _ in range(step_count):
            self._set_command(*command)
            self.policy.forward(PHYSICS_DT, self.command)
            step_world(self.world, render=False)
            samples.append(self._get_pose_sample())
        return tuple(samples)

    def _step_hypothetical_command(self, command: tuple[float, float, float], duration_s: float) -> tuple[PoseSample, ...]:
        saved_last_command_values = self.last_command_values
        saved_command = self.command.clone() if self.command is not None else None
        try:
            if ARGS.ppo_render_rollouts:
                return self._step_hypothetical_command_with_render(command, duration_s)
            return self._step_hypothetical_command_without_render(command, duration_s)
        finally:
            self.last_command_values = saved_last_command_values
            if saved_command is not None and self.command is not None:
                self.command.copy_(saved_command)

    def _plan_with_ppo_rollouts(self) -> None:
        if self.policy is None or self.ppo_rollout_planner is None or self.ppo_rollout_evaluator is None:
            return
        goal_distance = math.hypot(self.scene_config.goal_xy[0] - self._get_pose_sample().x, self.scene_config.goal_xy[1] - self._get_pose_sample().y)
        if goal_distance < self.scene_config.goal_radius:
            self.phase = Phase.GOAL_REACHED
            self.mcts_held_command = (0.0, 0.0, 0.0)
            return

        snapshot = snapshot_spot_policy_state(self.policy)
        reference_pose = self._get_pose_sample()
        current_obstacles = self._get_current_mcts_obstacles()
        path_points, path_target_xy = self._current_mcts_path_guidance((reference_pose.x, reference_pose.y))
        if ARGS.dynamic_obstacles and self.mcts_plan_count % 5 == 0:
            obstacle_centers = [tuple(round(value, 2) for value in obstacle.center) for obstacle in current_obstacles]
            print(f"dynamic_obstacles_update: centers={obstacle_centers}")

        planning_started = time.perf_counter()
        best_result = self.ppo_rollout_planner.plan(
            previous_command=self.mcts_held_command,
            evaluate_sequence=lambda command_sequence: self.ppo_rollout_evaluator.evaluate_rollout(
                snapshot=snapshot,
                command_sequence=command_sequence,
                command_duration=ARGS.ppo_command_duration,
                goal_xy=self.scene_config.goal_xy,
                obstacles=current_obstacles,
                previous_command=self.mcts_held_command,
                path_points=path_points,
                path_target_xy=path_target_xy,
                restore_fn=lambda saved_snapshot: restore_spot_policy_state(self.policy, saved_snapshot),
                step_command_fn=self._step_hypothetical_command,
                get_pose_fn=self._get_pose_sample,
            )
        )
        self.mcts_last_plan_ms = (time.perf_counter() - planning_started) * 1000.0
        restore_spot_policy_state(self.policy, snapshot)
        restore_error = measure_pose_error(reference_pose, self._get_pose_sample())
        self.last_ppo_restore_error = restore_error

        if restore_error.planar_error > PPO_RESTORE_WARN_PLANAR_M or abs(restore_error.dyaw) > PPO_RESTORE_WARN_YAW_RAD:
            print(
                f"Warning: PPO rollout restore error is large: "
                f"dx={restore_error.dx:.4f}, dy={restore_error.dy:.4f}, dz={restore_error.dz:.4f}, dyaw={restore_error.dyaw:.4f}"
            )
            restore_spot_policy_state(self.policy, snapshot)
            restore_error = measure_pose_error(reference_pose, self._get_pose_sample())
            self.last_ppo_restore_error = restore_error

        if best_result.planning_failed:
            print("Warning: PPO rollout planning failed; falling back to zero command.")
            self.mcts_held_command = (0.0, 0.0, 0.0)
            self.mcts_last_score = -1e9
            self.mcts_last_collided = True
        elif best_result.collided or best_result.out_of_bounds:
            print("Warning: best PPO rollout was unsafe; falling back to zero command.")
            self.mcts_held_command = (0.0, 0.0, 0.0)
            self.mcts_last_score = best_result.score
            self.mcts_last_collided = True
        else:
            self.mcts_held_command = best_result.first_command
            self.mcts_last_score = best_result.score
            self.mcts_last_collided = False

        self._record_mcts_rollout_summary(best_result, robot_z=reference_pose.z)
        self.mcts_command_elapsed_s = 0.0
        self.mcts_plan_count += 1
        self._log_mcts_status(
            robot_x=reference_pose.x,
            robot_y=reference_pose.y,
            robot_z=reference_pose.z,
            robot_yaw=reference_pose.yaw,
            goal_distance=goal_distance,
            planned_now=True,
        )

    def on_physics_step(self, dt: float) -> None:
        if self.physics_callback_failure_reason is not None:
            return
        if self.policy is None or getattr(self.policy, "robot", None) is None:
            return
        try:
            if self.in_hypothetical_rollout:
                self._set_command(*self.rollout_command)
                self.policy.forward(dt, self.command)
                return

            self.sim_time_s += dt
            self.mcts_command_elapsed_s += dt

            if not self.physics_ready:
                self.physics_ready = True
                print("DEBUG: initializing policy: begin")
                self.policy.initialize()
                if hasattr(self.policy, "post_reset"):
                    self.policy.post_reset()
                if hasattr(self.policy, "default_pos") and hasattr(self.policy.robot, "set_joints_default_state"):
                    self.policy.robot.set_joints_default_state(self.policy.default_pos)
                self._ensure_command_tensor()
                self.command.zero_()
                self.last_command_values = (0.0, 0.0, 0.0)
                self.phase = Phase.SETTLING
                self.phase_elapsed_s = 0.0
                self.following_elapsed_s = 0.0
                self.warmup_step_count = 0
                self.sim_time_s = 0.0
                self.replan_count = 0
                self.last_replan_time_s = -1e9
                self.path_visuals_stale = False
                self.active_waypoints = tuple(self.scene_config.waypoints)
                self.mcts_command_elapsed_s = 0.0
                self.mcts_held_command = (0.0, 0.0, 0.0)
                self.mcts_last_score = 0.0
                self.mcts_last_collided = False
                self.mcts_last_plan_ms = 0.0
                self.mcts_plan_count = 0
                self.mcts_last_predicted_final_pose = None
                self.mcts_last_predicted_goal_distance = float("inf")
                self.mcts_last_min_clearance = float("inf")
                self.mcts_last_obstacle_penalty = 0.0
                self.mcts_last_path_distance = float("inf")
                self.mcts_last_path_target_distance = float("inf")
                self.mcts_last_path_progress_reward = 0.0
                self.last_ppo_restore_error = None
                self.in_hypothetical_rollout = False
                self.rollout_command = (0.0, 0.0, 0.0)
                self.current_waypoint_index = self._initial_waypoint_index(self.scene_config.start_xy)
                self.dense_waypoints = resample_path(self.active_waypoints, self.dense_spacing)
                self.current_path_index = self._initial_path_index(self.scene_config.start_xy)
                self.kino_plan_result = None
                self.kino_command_elapsed_s = 0.0
                self.kino_command_index = 0
                self.kino_stop_reason = None
                self.kino_plan_saved_to = None
                self.kino_executed_trajectory = []
                self.rrt_executed_trajectory = []
                print("DEBUG: initializing policy: done")
                print(f"{self.robot_name} initialized with the official policy lifecycle.")
                return

            self.phase_elapsed_s += dt

            if self.phase == Phase.SETTLING:
                self._announce_phase(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={Phase.SETTLING.value}"
                )
                self._set_command(0.0, 0.0, 0.0)
                self.policy.forward(dt, self.command)
                if self.phase_elapsed_s >= SETTLING_DURATION_S:
                    print("DEBUG: starting warmup")
                    self.phase = Phase.WARMUP
                    self.phase_elapsed_s = 0.0
                    self.following_elapsed_s = 0.0
                return

            if self.phase == Phase.WARMUP:
                self._announce_phase(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={Phase.WARMUP.value}"
                )
                self._set_command(0.0, 0.0, 0.0)
                self.policy.forward(dt, self.command)
                self.warmup_step_count += 1
                if self.warmup_step_count >= ARGS.warmup_steps:
                    print("DEBUG: finished warmup")
                    self._record_planning_start_pose()
                    if is_kinodynamic_planner(self.planner_mode):
                        self._plan_kinodynamic_commands()
                    self.phase = Phase.SMOKE_FORWARD if self.mode == "smoke" else Phase.WAYPOINT_FOLLOWING
                    self.phase_elapsed_s = 0.0
                    self.following_elapsed_s = 0.0
                    print("DEBUG: entering control loop")
                return

            if self.phase == Phase.SMOKE_FORWARD:
                self._announce_phase(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={Phase.SMOKE_FORWARD.value}"
                )
                self._set_command(*SMOKE_FORWARD_COMMAND)
                self.policy.forward(dt, self.command)
            elif self.phase == Phase.WAYPOINT_FOLLOWING:
                self._announce_phase(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={Phase.WAYPOINT_FOLLOWING.value}"
                )
                self.following_elapsed_s += dt
                if is_kinodynamic_planner(self.planner_mode):
                    robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
                    goal_distance = math.hypot(self.scene_config.goal_xy[0] - robot_x, self.scene_config.goal_xy[1] - robot_y)
                    next_command = None
                    if (
                        self.kino_plan_result is not None
                        and self.kino_plan_result.success
                        and self.kino_command_index < len(self.kino_plan_result.commands)
                    ):
                        next_command = self.kino_plan_result.commands[self.kino_command_index]
                        self._record_kino_execution_sample(
                            control_step=self.physics_step_count + 1,
                            robot_x=robot_x,
                            robot_y=robot_y,
                            robot_z=robot_z,
                            robot_yaw=robot_yaw,
                            command_index=self.kino_command_index,
                            planned_command=next_command,
                            goal_distance=goal_distance,
                        )
                    if goal_distance < self.scene_config.goal_radius:
                        self.phase = Phase.GOAL_REACHED
                        self._set_command(0.0, 0.0, 0.0)
                        self.policy.forward(dt, self.command)
                        return
                    current_state = KinoState(x=robot_x, y=robot_y, yaw=robot_yaw)
                    if self._runtime_kino_collision(current_state):
                        self.kino_stop_reason = "collision_or_bounds"
                        self._set_command(0.0, 0.0, 0.0)
                        self.policy.forward(dt, self.command)
                        return
                    if self.kino_plan_result is None or not self.kino_plan_result.success:
                        self.kino_stop_reason = self.kino_stop_reason or "planning_failed"
                        self._set_command(0.0, 0.0, 0.0)
                        self.policy.forward(dt, self.command)
                        return
                    if self.kino_command_index >= len(self.kino_plan_result.commands):
                        self.kino_stop_reason = "plan_exhausted"
                        self._set_command(0.0, 0.0, 0.0)
                        self.policy.forward(dt, self.command)
                        return
                    vx, vy, yaw_rate = next_command if next_command is not None else self.kino_plan_result.commands[self.kino_command_index]
                    self._set_command(vx, vy, yaw_rate)
                    self.policy.forward(dt, self.command)
                    self.physics_step_count += 1
                    if ARGS.kino_debug_every > 0 and self.physics_step_count % ARGS.kino_debug_every == 0:
                        self._log_kino_execution_status(
                            control_step=self.physics_step_count,
                            command_index=self.kino_command_index + 1,
                            command_count=len(self.kino_plan_result.commands),
                            goal_distance=goal_distance,
                            command=(vx, vy, yaw_rate),
                        )
                    self.kino_command_elapsed_s += dt
                    while self.kino_command_elapsed_s >= ARGS.kino_step_duration and self.kino_command_index < len(self.kino_plan_result.commands):
                        self.kino_command_elapsed_s -= ARGS.kino_step_duration
                        self.kino_command_index += 1
                    return
                if self.planner_mode == "mcts":
                    if self.mcts_rollout_model == "ppo":
                        robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
                        goal_distance = math.hypot(self.scene_config.goal_xy[0] - robot_x, self.scene_config.goal_xy[1] - robot_y)
                        if goal_distance < self.scene_config.goal_radius:
                            self.phase = Phase.GOAL_REACHED
                            vx, vy, yaw_rate = 0.0, 0.0, 0.0
                        else:
                            vx, vy, yaw_rate = self.mcts_held_command
                        self._set_command(vx, vy, yaw_rate)
                        self.policy.forward(dt, self.command)
                        self.physics_step_count += 1
                        if self._should_log_mcts_status(planned_now=False):
                            self._log_mcts_status(
                                robot_x=robot_x,
                                robot_y=robot_y,
                                robot_z=robot_z,
                                robot_yaw=robot_yaw,
                                goal_distance=goal_distance,
                                planned_now=False,
                            )
                        return
                    (
                        robot_x,
                        robot_y,
                        robot_z,
                        robot_yaw,
                        goal_distance,
                        vx,
                        vy,
                        yaw_rate,
                        rollout_collided,
                        rollout_score,
                        planned_now,
                    ) = self._compute_mcts_command()
                    self._set_command(vx, vy, yaw_rate)
                    self.policy.forward(dt, self.command)
                    self.physics_step_count += 1
                    if self._should_log_mcts_status(planned_now=planned_now):
                        self._log_mcts_status(
                            robot_x=robot_x,
                            robot_y=robot_y,
                            robot_z=robot_z,
                            robot_yaw=robot_yaw,
                            goal_distance=goal_distance,
                            planned_now=planned_now,
                        )
                    return
                if self.follower == "pure_pursuit":
                    follower_result = self._compute_pure_pursuit_command(dt)
                    deviation_m = follower_result.cross_track_error
                    if self._attempt_replan(follower_result.robot_x, follower_result.robot_y, deviation_m):
                        follower_result = self._compute_pure_pursuit_command(dt)
                        deviation_m = follower_result.cross_track_error
                    robot_x = follower_result.robot_x
                    robot_y = follower_result.robot_y
                    robot_z = follower_result.robot_z
                    robot_yaw = follower_result.robot_yaw
                    goal_distance = follower_result.goal_distance
                    vx = follower_result.vx
                    vy = follower_result.vy
                    yaw_rate = follower_result.yaw_rate
                    path_index = follower_result.path_index
                    lookahead_xy = follower_result.lookahead_xy
                    cross_track_error = follower_result.cross_track_error
                    self._record_rrt_execution_sample(
                        control_step=self.physics_step_count + 1,
                        robot_x=robot_x,
                        robot_y=robot_y,
                        robot_z=robot_z,
                        robot_yaw=robot_yaw,
                        goal_distance=goal_distance,
                        path_index=path_index,
                    )
                else:
                    follower_result = self._compute_sparse_command(dt)
                    deviation_m = follower_result.deviation_m
                    if self._attempt_replan(follower_result.robot_x, follower_result.robot_y, deviation_m):
                        follower_result = self._compute_sparse_command(dt)
                        deviation_m = follower_result.deviation_m
                    robot_x = follower_result.robot_x
                    robot_y = follower_result.robot_y
                    robot_z = follower_result.robot_z
                    robot_yaw = follower_result.robot_yaw
                    goal_distance = follower_result.goal_distance
                    vx = follower_result.vx
                    vy = follower_result.vy
                    yaw_rate = follower_result.yaw_rate
                    waypoint_index = follower_result.waypoint_index
                    self._record_rrt_execution_sample(
                        control_step=self.physics_step_count + 1,
                        robot_x=robot_x,
                        robot_y=robot_y,
                        robot_z=robot_z,
                        robot_yaw=robot_yaw,
                        goal_distance=goal_distance,
                        waypoint_index=waypoint_index,
                    )

                # Workshop idea: planners and followers only provide high-level motion
                # guidance as [vx, vy, yaw_rate]. The learned policy turns that into
                # stable whole-body locomotion; it does not receive joint targets here.
                self._set_command(vx, vy, yaw_rate)
                self.policy.forward(dt, self.command)
                self.physics_step_count += 1
                if self.physics_step_count % DEBUG_EVERY_N_STEPS == 0 or self.phase == Phase.GOAL_REACHED:
                    time_since_last_replan = self.sim_time_s - self.last_replan_time_s
                    cooldown_blocked = time_since_last_replan < ARGS.replan_cooldown
                    max_replans_reached = self.replan_count >= ARGS.max_replans
                    if self.follower == "pure_pursuit":
                        print(
                            f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                            f"follower={self.follower} phase={self.phase.value} "
                            f"path_index={path_index}/{len(self.dense_waypoints) - 1} "
                            f"pose=({robot_x:.2f}, {robot_y:.2f}, {robot_z:.2f}, yaw={robot_yaw:.2f}) "
                            f"goal_dist={goal_distance:.2f} "
                            f"cross_track={cross_track_error:.2f} "
                            f"replanning_enabled={ARGS.enable_replanning} "
                            f"replan_count={self.replan_count}/{ARGS.max_replans} "
                            f"time_since_replan={time_since_last_replan:.2f} "
                            f"cooldown_blocked={cooldown_blocked} "
                            f"maxed_out={max_replans_reached} "
                            f"lookahead=({lookahead_xy[0]:.2f}, {lookahead_xy[1]:.2f}) "
                            f"cmd=({vx:.2f}, {vy:.2f}, {yaw_rate:.2f})"
                        )
                    else:
                        print(
                            f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                            f"follower={self.follower} phase={self.phase.value} "
                            f"waypoint={waypoint_index}/{len(self.active_waypoints) - 1} "
                            f"pose=({robot_x:.2f}, {robot_y:.2f}, {robot_z:.2f}, yaw={robot_yaw:.2f}) "
                            f"goal_dist={goal_distance:.2f} "
                            f"cross_track={deviation_m:.2f} "
                            f"replanning_enabled={ARGS.enable_replanning} "
                            f"replan_count={self.replan_count}/{ARGS.max_replans} "
                            f"time_since_replan={time_since_last_replan:.2f} "
                            f"cooldown_blocked={cooldown_blocked} "
                            f"maxed_out={max_replans_reached} "
                            f"cmd=({vx:.2f}, {vy:.2f}, {yaw_rate:.2f})"
                        )
                return
            elif self.phase == Phase.GOAL_REACHED:
                self._announce_phase(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={Phase.GOAL_REACHED.value}"
                )
                self._set_command(0.0, 0.0, 0.0)
                self.policy.forward(dt, self.command)
                return

            robot_x, robot_y, robot_z, robot_yaw = self._get_base_pose()
            self.physics_step_count += 1
            if self.physics_step_count % DEBUG_EVERY_N_STEPS == 0:
                if self.follower == "pure_pursuit":
                    follower_debug = f"path_index={self.current_path_index}/{len(self.dense_waypoints) - 1}"
                else:
                    follower_debug = f"waypoint={self.current_waypoint_index}/{len(self.active_waypoints) - 1}"
                print(
                    f"mode={self.mode} robot={self.robot_name} planner={self.planner_mode} "
                    f"follower={self.follower} phase={self.phase.value} "
                    f"{follower_debug} "
                    f"pose=({robot_x:.2f}, {robot_y:.2f}, {robot_z:.2f}, yaw={robot_yaw:.2f}) "
                    f"dist=- "
                    f"cmd=({self.last_command_values[0]:.2f}, {self.last_command_values[1]:.2f}, {self.last_command_values[2]:.2f})"
                )

            if self.mode == "smoke" and self.phase_elapsed_s >= SMOKE_FORWARD_DURATION_S:
                self.phase = Phase.GOAL_REACHED
                self.phase_elapsed_s = 0.0
        except Exception:
            import traceback

            self.physics_callback_failure_reason = "physics_callback_error"
            traceback.print_exc()

    def run(self) -> None:
        self.setup()
        if self.world is None:
            raise RuntimeError("World was not initialized.")
        if self.world.physics_callback_exists(self.physics_callback_name):
            self.world.remove_physics_callback(self.physics_callback_name)
        self.world.add_physics_callback(self.physics_callback_name, callback_fn=self.on_physics_step)

        self.world.play()
        advance_simulation_app(5)

        control_steps = 0
        exit_reason = "error"
        try:
            while True:
                if not ARGS.headless and not SIMULATION_APP.is_running():
                    exit_reason = "app_closed"
                    break
                if self.phase == Phase.GOAL_REACHED:
                    exit_reason = "done"
                    break
                if self.kino_stop_reason is not None:
                    exit_reason = self.kino_stop_reason
                    break
                if control_steps >= ARGS.max_steps and self.phase in (Phase.SMOKE_FORWARD, Phase.WAYPOINT_FOLLOWING):
                    exit_reason = "max_steps"
                    break
                if (
                    self.planner_mode == "mcts"
                    and self.mcts_rollout_model == "ppo"
                    and self.mode == "waypoint"
                    and self.phase == Phase.WAYPOINT_FOLLOWING
                    and not self.in_hypothetical_rollout
                    and (self.mcts_command_elapsed_s >= ARGS.ppo_command_duration or self.mcts_last_plan_ms == 0.0)
                ):
                    self._plan_with_ppo_rollouts()
                step_world(self.world, render=not ARGS.headless)
                if self.physics_callback_failure_reason is not None:
                    exit_reason = self.physics_callback_failure_reason
                    break
                if self.phase in (Phase.SMOKE_FORWARD, Phase.WAYPOINT_FOLLOWING):
                    if control_steps == 0:
                        print("DEBUG: control step 0")
                    control_steps += 1
        except Exception:
            print("DEBUG: exiting control loop reason=error")
            raise

        if is_kinodynamic_planner(self.planner_mode):
            self._save_kino_execution_trace()
        if self.planner_mode == "rrt" and self.mode == "waypoint":
            self._save_rrt_execution_log(exit_reason)
        print(f"DEBUG: exiting control loop reason={exit_reason}")
        if self.phase == Phase.GOAL_REACHED and self.mode == "waypoint":
            print("Reached the final waypoint and stopped in the goal region.")
        elif self.phase == Phase.GOAL_REACHED and self.mode == "smoke":
            print("Smoke test complete.")
        elif exit_reason == "plan_exhausted":
            print("Kinodynamic command plan was exhausted before the goal was reached.")
        elif exit_reason.startswith("planning_failed"):
            print(f"Kinodynamic planning failed: {exit_reason.split(':', 1)[1] if ':' in exit_reason else exit_reason}.")
        elif exit_reason == "collision_or_bounds":
            print("Stopped kinodynamic execution after the robot entered collision or left the world bounds.")
        elif exit_reason == "max_steps":
            print(f"Stopped after {ARGS.max_steps} control steps.")
        else:
            print("Simulation exited before completion.")

    def cleanup(self) -> None:
        if self.world is not None and self.world.physics_callback_exists(self.physics_callback_name):
            self.world.remove_physics_callback(self.physics_callback_name)
        if self.world is not None:
            self.world.stop()


def main(argv: list[str] | None = None) -> int:
    print("DEBUG: entering main()")
    # 1. Parse CLI arguments for the workshop demo.
    # 2. Resolve robot/profile defaults and load the geometric path inputs.
    args = parse_args(argv)
    cli_argv = sys.argv[1:] if argv is None else argv
    configure_demo(args, cli_argv)
    print_run_configuration(args, SCENE_CONFIG)

    # 3. Create Isaac Sim only after argument validation, so --help stays cheap.
    # 4. Choose the robot policy wrapper and enter the Isaac execution loop below.
    initialize_isaac_app(args)

    controller = None
    try:
        print("DEBUG: creating robot controller")
        controller = RobotPolicyController(
            mode=args.mode,
            planner_mode=args.planner,
            follower=args.follower,
            scene_config=SCENE_CONFIG,
        )
        # 5. Warm up the learned locomotion policy.
        # 6. Record the post-warmup pose as the planning start.
        # 7. Load the saved geometric RRT path or fall back to the hardcoded one.
        # 8. Choose the local follower that converts path error into body commands.
        # 9. Send [vx, vy, yaw_rate] into the learned locomotion policy each step.
        # 10. Step simulation until the goal is reached or the demo exits.
        controller.run()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if controller is not None:
            controller.cleanup()
        print("DEBUG: closing SimulationApp")
        if SIMULATION_APP is not None:
            SIMULATION_APP.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
