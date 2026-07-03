#!/usr/bin/env python3

"""Robot policy selection helpers for Isaac Sim locomotion demos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


RobotName = Literal["spot", "go2", "anymal", "h1"]
ACTIVE_ROBOT_CHOICES = ("spot", "anymal", "h1")
GO2_UNAVAILABLE_MESSAGE = (
    "Go2FlatTerrainPolicy is not available in this Isaac Sim 5.1 branch. "
    "Use --robot spot, --robot anymal, or --robot h1."
)


@dataclass(frozen=True)
class MotionLimits:
    max_vx: float
    max_vy: float
    max_yaw_rate: float


@dataclass(frozen=True)
class RobotPolicyConfig:
    robot_name: RobotName
    prim_path: str
    default_spawn_position: tuple[float, float, float]
    default_motion_limits: MotionLimits
    supports_lateral_velocity: bool
    policy: object


@dataclass(frozen=True)
class RobotDefaults:
    robot_name: RobotName
    prim_path: str
    spawn_z: float
    default_motion_limits: MotionLimits
    supports_lateral_velocity: bool

    def spawn_position(self, start_xy: tuple[float, float]) -> tuple[float, float, float]:
        return (start_xy[0], start_xy[1], self.spawn_z)


def get_robot_defaults(robot_name: RobotName) -> RobotDefaults:
    if robot_name == "spot":
        return RobotDefaults(
            robot_name="spot",
            prim_path="/World/Spot",
            spawn_z=0.8,
            default_motion_limits=MotionLimits(max_vx=0.70, max_vy=0.40, max_yaw_rate=0.45),
            supports_lateral_velocity=True,
        )
    if robot_name == "go2":
        raise ValueError(GO2_UNAVAILABLE_MESSAGE)
    if robot_name == "anymal":
        return RobotDefaults(
            robot_name="anymal",
            prim_path="/World/Anymal",
            spawn_z=0.60,
            default_motion_limits=MotionLimits(max_vx=0.50, max_vy=0.30, max_yaw_rate=0.45),
            supports_lateral_velocity=True,
        )
    if robot_name == "h1":
        return RobotDefaults(
            robot_name="h1",
            prim_path="/World/H1",
            spawn_z=1.05,
            default_motion_limits=MotionLimits(max_vx=0.35, max_vy=0.0, max_yaw_rate=0.35),
            supports_lateral_velocity=False,
        )
    raise ValueError(f"Unsupported robot: {robot_name}")


def create_robot_policy(robot_name: RobotName, *, start_xy: tuple[float, float]) -> RobotPolicyConfig:
    # Isaac Sim robot policy imports must happen after SimulationApp exists.
    defaults = get_robot_defaults(robot_name)
    spawn_position = defaults.spawn_position(start_xy)

    if robot_name == "spot":
        from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy

        policy_class = SpotFlatTerrainPolicy
    elif robot_name == "anymal":
        from isaacsim.robot.policy.examples.robots import AnymalFlatTerrainPolicy

        policy_class = AnymalFlatTerrainPolicy
    elif robot_name == "h1":
        from isaacsim.robot.policy.examples.robots import H1FlatTerrainPolicy

        policy_class = H1FlatTerrainPolicy
    elif robot_name == "go2":
        raise ImportError(GO2_UNAVAILABLE_MESSAGE)
    else:
        raise ValueError(f"Unsupported robot: {robot_name}")

    policy = policy_class(
        prim_path=defaults.prim_path,
        position=list(spawn_position),
    )

    return RobotPolicyConfig(
        robot_name=defaults.robot_name,
        prim_path=defaults.prim_path,
        default_spawn_position=spawn_position,
        default_motion_limits=defaults.default_motion_limits,
        supports_lateral_velocity=defaults.supports_lateral_velocity,
        policy=policy,
    )
