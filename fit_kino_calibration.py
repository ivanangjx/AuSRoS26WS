#!/usr/bin/env python3

"""Fit a lightweight kino_rrt_lite command calibration from planned-vs-executed logs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path


IDENTIFIABLE_COMMAND_EPS = 1e-4
MIN_IDENTIFIABLE_SAMPLES = 3
MIN_SCALE = 0.1
MAX_SCALE = 3.0


@dataclass(frozen=True)
class SegmentEstimate:
    command_index: int
    planned_command: tuple[float, float, float]
    actual_command: tuple[float, float, float]
    sample_count: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit a scaled-command calibration for kino_rrt_lite plans.")
    parser.add_argument("--plan", type=Path, required=True, help="Saved kino plan JSON with executed_trajectory.")
    parser.add_argument("--save", type=Path, required=True, help="Output calibration JSON path.")
    parser.add_argument("--robot", type=str, required=True, help="Robot name to record in the calibration metadata.")
    return parser.parse_args(argv)


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def load_payload(plan_path: Path) -> dict[str, object]:
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Plan file '{plan_path}' must contain a JSON object")
    return payload


def read_step_duration(payload: dict[str, object], plan_path: Path) -> float:
    parameters = payload.get("parameters")
    if isinstance(parameters, dict) and "step_duration" in parameters:
        return float(parameters["step_duration"])
    if "step_duration" in payload:
        return float(payload["step_duration"])
    raise ValueError(f"Plan file '{plan_path}' is missing step_duration in parameters and top-level payload")


def read_command_triplet(entry: object, *, label: str) -> tuple[float, float, float]:
    if not isinstance(entry, (list, tuple)) or len(entry) != 3:
        raise ValueError(f"{label} must be a length-3 list or tuple, got {entry!r}")
    return (float(entry[0]), float(entry[1]), float(entry[2]))


def build_segment_estimates(
    payload: dict[str, object],
    *,
    plan_path: Path,
    step_duration: float,
    warnings: list[str],
) -> list[SegmentEstimate]:
    commands = payload.get("commands")
    executed_trajectory = payload.get("executed_trajectory")
    if not isinstance(commands, list) or not commands:
        raise ValueError(f"Plan file '{plan_path}' does not contain a non-empty 'commands' list")
    if not isinstance(executed_trajectory, list) or not executed_trajectory:
        raise ValueError(f"Plan file '{plan_path}' does not contain a non-empty 'executed_trajectory' list")

    grouped_samples: dict[int, list[dict[str, object]]] = defaultdict(list)
    for sample_index, sample in enumerate(executed_trajectory):
        if not isinstance(sample, dict):
            warnings.append(f"Ignored executed sample {sample_index} because it is not a JSON object.")
            continue
        if "command_index" not in sample:
            warnings.append(f"Ignored executed sample {sample_index} because it is missing command_index.")
            continue
        command_index = int(sample["command_index"])
        grouped_samples[command_index].append(sample)

    estimates: list[SegmentEstimate] = []
    for command_index in sorted(grouped_samples):
        if command_index < 0 or command_index >= len(commands):
            warnings.append(
                f"Ignored executed segment for command_index={command_index} because it is outside commands[0:{len(commands)}]."
            )
            continue

        samples = sorted(grouped_samples[command_index], key=lambda sample: int(sample.get("control_step", 0)))
        if len(samples) < 2:
            warnings.append(
                f"Ignored command_index={command_index} because it has only {len(samples)} executed sample(s)."
            )
            continue

        planned_command = read_command_triplet(commands[command_index], label=f"commands[{command_index}]")
        segment_start = samples[0]
        segment_end = samples[-1]
        if "planned_command" in segment_start:
            logged_command = read_command_triplet(
                segment_start["planned_command"],
                label=f"executed_trajectory segment {command_index} planned_command",
            )
            if any(abs(left - right) > 1e-6 for left, right in zip(planned_command, logged_command)):
                warnings.append(
                    f"command_index={command_index} logged planned_command does not match commands[{command_index}]; using commands list."
                )

        start_x = float(segment_start["x"])
        start_y = float(segment_start["y"])
        start_yaw = float(segment_start["yaw"])
        end_x = float(segment_end["x"])
        end_y = float(segment_end["y"])
        end_yaw = float(segment_end["yaw"])
        world_dx = end_x - start_x
        world_dy = end_y - start_y
        body_dx = math.cos(start_yaw) * world_dx + math.sin(start_yaw) * world_dy
        body_dy = -math.sin(start_yaw) * world_dx + math.cos(start_yaw) * world_dy
        actual_command = (
            body_dx / step_duration,
            body_dy / step_duration,
            wrap_to_pi(end_yaw - start_yaw) / step_duration,
        )
        estimates.append(
            SegmentEstimate(
                command_index=command_index,
                planned_command=planned_command,
                actual_command=actual_command,
                sample_count=len(samples),
            )
        )
    return estimates


def fit_scale(
    estimates: list[SegmentEstimate],
    *,
    axis_name: str,
    command_index: int,
    warnings: list[str],
) -> tuple[float, float, float, int]:
    identifiable_pairs = [
        (estimate.planned_command[command_index], estimate.actual_command[command_index])
        for estimate in estimates
        if abs(estimate.planned_command[command_index]) > IDENTIFIABLE_COMMAND_EPS
    ]
    sample_count = len(identifiable_pairs)
    if sample_count < MIN_IDENTIFIABLE_SAMPLES:
        warnings.append(
            f"{axis_name}_scale left at 1.0 because only {sample_count} identifiable nonzero-{axis_name} command segment(s) were available."
        )
        return 1.0, 0.0, 0.0, sample_count

    denominator = sum(command_value * command_value for command_value, _ in identifiable_pairs)
    if denominator <= 1e-12:
        warnings.append(f"{axis_name}_scale left at 1.0 because the identifiable command energy was too small.")
        return 1.0, 0.0, 0.0, sample_count

    raw_scale = sum(command_value * actual_value for command_value, actual_value in identifiable_pairs) / denominator
    scale = clamp(raw_scale, MIN_SCALE, MAX_SCALE)
    if abs(scale - raw_scale) > 1e-9:
        warnings.append(
            f"{axis_name}_scale raw fit {raw_scale:.4f} was clamped to the sane range [{MIN_SCALE:.1f}, {MAX_SCALE:.1f}]."
        )

    rmse_before = math.sqrt(
        sum((command_value - actual_value) ** 2 for command_value, actual_value in identifiable_pairs) / sample_count
    )
    rmse_after = math.sqrt(
        sum((scale * command_value - actual_value) ** 2 for command_value, actual_value in identifiable_pairs) / sample_count
    )
    return scale, rmse_before, rmse_after, sample_count


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = load_payload(args.plan)
    step_duration = read_step_duration(payload, args.plan)
    warnings: list[str] = []
    estimates = build_segment_estimates(payload, plan_path=args.plan, step_duration=step_duration, warnings=warnings)
    if not estimates:
        raise ValueError(f"Plan file '{args.plan}' did not yield any usable command segments for fitting")

    planner_name = str(payload.get("planner", "kino_rrt_lite"))
    if planner_name not in {"kino_rrt_lite", "kino_rrt"}:
        warnings.append(f"Plan planner={planner_name!r} is unusual for this fitter; continuing anyway.")

    vx_scale, vx_rmse_before, vx_rmse_after, vx_samples = fit_scale(
        estimates,
        axis_name="vx",
        command_index=0,
        warnings=warnings,
    )
    vy_scale, vy_rmse_before, vy_rmse_after, vy_samples = fit_scale(
        estimates,
        axis_name="vy",
        command_index=1,
        warnings=warnings,
    )
    yaw_rate_scale, yaw_rmse_before, yaw_rmse_after, yaw_samples = fit_scale(
        estimates,
        axis_name="yaw_rate",
        command_index=2,
        warnings=warnings,
    )

    calibration_payload = {
        "model": "scaled_command_v1",
        "robot": args.robot,
        "source_plan": str(args.plan),
        "planner": planner_name,
        "fit_samples": len(estimates),
        "vx_scale": vx_scale,
        "vy_scale": vy_scale,
        "yaw_rate_scale": yaw_rate_scale,
        "rmse_before": {
            "vx": vx_rmse_before,
            "vy": vy_rmse_before,
            "yaw_rate": yaw_rmse_before,
        },
        "rmse_after": {
            "vx": vx_rmse_after,
            "vy": vy_rmse_after,
            "yaw_rate": yaw_rmse_after,
        },
        "warnings": warnings,
        "notes": "Fitted from executed kino command segments.",
    }

    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(calibration_payload, indent=2), encoding="utf-8")

    print(f"plan: {args.plan}")
    print(f"planner: {planner_name}")
    print(f"robot: {args.robot}")
    print(f"step_duration: {step_duration:.3f}s")
    print(f"command_segments_used: {len(estimates)}")
    print(f"vx_scale: {vx_scale:.4f} identifiable_segments={vx_samples}")
    print(f"vy_scale: {vy_scale:.4f} identifiable_segments={vy_samples}")
    print(f"yaw_rate_scale: {yaw_rate_scale:.4f} identifiable_segments={yaw_samples}")
    print(f"rmse_before: vx={vx_rmse_before:.4f} vy={vy_rmse_before:.4f} yaw_rate={yaw_rmse_before:.4f}")
    print(f"rmse_after:  vx={vx_rmse_after:.4f} vy={vy_rmse_after:.4f} yaw_rate={yaw_rmse_after:.4f}")
    if warnings:
        print("warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    print(f"saved_calibration={args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
