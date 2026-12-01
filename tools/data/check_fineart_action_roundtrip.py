#!/usr/bin/env python3
"""Read exported JSONL back and compare decoded targets with original FineART rows."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from convert_fineart_actions import (
    ARMS,
    apply_arm_commands,
    load_fk,
    rotation_error_deg,
    sha,
    validate_sample,
    verify_source,
)
from fineart_action_protocol import parse_arm, parse_response, validate_context
from robot_profile import (
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    load_profile,
    profile_hash,
    profile_identity,
    quantize,
)


def pose_from_input(state):
    quaternion = np.asarray(state["quaternion_xyzw"], dtype=float)
    position = np.asarray(state["position_mm"], dtype=float)
    if (
        quaternion.shape != (4,)
        or position.shape != (3,)
        or not np.isfinite(quaternion).all()
        or not np.isfinite(position).all()
    ):
        raise ValueError("Expected finite position and quaternion in input state")
    x, y, z, w = quaternion
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid input quaternion")
    x, y, z, w = np.array([x, y, z, w]) / norm
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    pose[:3, 3] = position / 1000
    return pose


def rounding_limits(profile):
    """Endpoint budgets include action rounding and the visible input precision."""
    actions, state = profile["actions"], profile["state_encoding"]
    p = float(state["position_mm"]["quantum"])
    q = float(state["quaternion_xyzw"]["quantum"])
    input_limits = {
        "position_mm": np.sqrt(3) * p / 2 + 1e-9,
        "rotation_deg": float(np.rad2deg(2 * np.arcsin(min(1.0, 2 * q)))) + 1e-9,
    }
    endpoints = {
        "position_mm": np.sqrt(3) * float(actions["move"]["quantum"]) / 2
        + input_limits["position_mm"],
        "rotation_deg": 1.5 * float(actions["rotate"]["quantum"])
        + input_limits["rotation_deg"],
        "carriage_mm": float(actions["grip"]["quantum"]) / 2 + 1e-9,
    }
    return input_limits, endpoints


def check_row(record, sample, knots, fk, mapping, profile=DEFAULT_PROFILE):
    input_limits, _ = rounding_limits(profile)
    user = json.loads(record["messages"][1]["content"].split("\n", 4)[4])
    response = parse_response(record["messages"][-1]["content"], profile)
    validate_context(response, user, profile)
    states = validate_sample(sample, knots)
    verify_source(sample, knots[-1], mapping)
    if (
        user["control"]["step_ticks"] != np.diff([0, *knots]).tolist()
        or user["control"]["source_fps"] != sample["action_target"]["fps"]
        or user["task"] != sample["task"]
        or record["images"] != [item["path"] for item in sample["current_images"]]
    ):
        raise ValueError("Input/schedule differs from source")
    label = sample.get("active_subtask")
    if response["progress"] != (label["content"] if label else None):
        raise ValueError("Progress differs from the causal source label")
    metrics = {key: 0.0 for key in ("position_mm", "rotation_deg", "carriage_mm")}
    endpoint = metrics.copy()
    signs = {"opening": 0, "closing": 0}
    for arm in ARMS:
        index = mapping["order"].index(f"{arm}_gripper_finger")
        current = pose_from_input(user["state"][arm])
        carriage = user["state"][arm]["carriage_mm"]
        source_pose = fk.frame_pose(
            fk.q_from_state(states[0]), mapping["end_effector_links"][arm]
        ).copy()
        if (
            np.linalg.norm(current[:3, 3] - source_pose[:3, 3]) * 1000
            > input_limits["position_mm"]
            or rotation_error_deg(current[:3, :3] @ source_pose[:3, :3].T)
            > input_limits["rotation_deg"]
            or carriage
            != float(
                quantize(float(states[0, index] * 1000), profile["actions"]["grip"])
            )
        ):
            raise ValueError("Current state differs from source beyond input precision")
        start = 0
        for step, end in zip(response["steps"], knots):
            target, target_carriage = apply_arm_commands(
                current, carriage, step[arm], profile, arm
            )
            for kind, _, value in parse_arm(step[arm], profile, arm):
                if kind == "grip":
                    signs["opening" if value > 0 else "closing"] += 1
            vector = cv2.Rodrigues(target[:3, :3] @ current[:3, :3].T)[0].reshape(3)
            for tick in range(start + 1, end + 1):
                alpha = (tick - start) / (end - start)
                position = (1 - alpha) * current[:3, 3] + alpha * target[:3, 3]
                orient = cv2.Rodrigues(alpha * vector)[0] @ current[:3, :3]
                source_pose = fk.frame_pose(
                    fk.q_from_state(states[tick]), mapping["end_effector_links"][arm]
                ).copy()
                errors = {
                    "position_mm": float(
                        np.linalg.norm(position - source_pose[:3, 3]) * 1000
                    ),
                    "rotation_deg": rotation_error_deg(orient @ source_pose[:3, :3].T),
                    "carriage_mm": abs(
                        (1 - alpha) * carriage
                        + alpha * target_carriage
                        - float(states[tick, index] * 1000)
                    ),
                }
                for key, value in errors.items():
                    metrics[key] = max(metrics[key], value)
                    if tick == end:
                        endpoint[key] = max(endpoint[key], value)
            # Use the official mapping to verify both symmetric carriage assignments.
            joint_target = states[end].copy()
            joint_target[index] = target_carriage / 1000
            q = fk.q_from_state(joint_target)
            for q_index in fk.q_targets[index]:
                if abs(float(q[q_index]) - target_carriage / 1000) > 1e-12:
                    raise ValueError("Mirrored carriage assignment differs")
            current, carriage, start = target, target_carriage, end
    return {"path_max": metrics, "endpoint_max": endpoint, "grip_commands": signs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "configs/nanoastra_baseline/fineart_geometry.lock.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    profile = load_profile(args.robot_profile)
    fk, mapping = load_fk(args.assets, args.geometry_lock)
    samples = {
        s["sample_id"]: s
        for s in map(json.loads, args.manifest.read_text().splitlines())
    }
    report = {
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "source_manifest_sha256": sha(args.manifest),
        "checker_sha256": sha(Path(__file__)),
        "exports": [],
        "scope": (
            "Serialized input + action -> numeric targets -> original rows/FK; "
            "not IK or hardware replay"
        ),
    }
    _, rounding = rounding_limits(profile)
    for directory in args.exports:
        summary = json.loads((directory / "summary.json").read_text())
        if summary["robot_profile_sha256"] != profile_hash(profile):
            raise ValueError("Export profile differs from checker profile")
        limits = summary["review_limits_not_robot_safety_limits"]
        audits = {
            a["export_line"]: a
            for a in map(
                json.loads, (directory / "audit.jsonl").read_text().splitlines()
            )
            if a["export_line"] is not None
        }
        passed, failures, checks = 0, [], []
        for line_number, line in enumerate(
            (directory / "candidates.jsonl").read_text().splitlines(), 1
        ):
            try:
                audit = audits[line_number]
                if hashlib.sha256(line.encode()).hexdigest() != audit["record_sha256"]:
                    raise ValueError("JSONL record differs from audit hash")
                check = check_row(
                    json.loads(line),
                    samples[audit["sample_id"]],
                    audit["knots"],
                    fk,
                    mapping,
                    profile,
                )
                for key in limits:
                    if (
                        check["path_max"][key] > limits[key]
                        or check["endpoint_max"][key] > rounding[key]
                    ):
                        raise ValueError(
                            f"Decoded {key} exceeds path or rounding limit: {check}"
                        )
                checks.append(check)
                passed += 1
            except (ValueError, KeyError, TypeError, OSError) as error:
                failures.append({"line": line_number, "error": str(error)})
        if passed + len(failures) != len(audits) or not passed:
            failures.append(
                {"line": None, "error": "Missing or empty exported records"}
            )
        result = {
            "directory": str(directory),
            "jsonl_sha256": sha(directory / "candidates.jsonl"),
            "passed": passed,
            "failures": failures,
            "endpoint_rounding_limits": rounding,
            "max_errors": {
                section: {key: max(c[section][key] for c in checks) for key in limits}
                for section in ("path_max", "endpoint_max")
            }
            if checks
            else {},
            "grip_commands": {
                sign: sum(c["grip_commands"][sign] for c in checks)
                for sign in ("opening", "closing")
            },
        }
        report["exports"].append(result)
        print(json.dumps(result), flush=True)
    report["status"] = (
        "passed" if all(not r["failures"] for r in report["exports"]) else "failed"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
