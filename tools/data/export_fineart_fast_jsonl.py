#!/usr/bin/env python3
"""Batch-export prepared FineART windows as review-only Swift FAST JSONL."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from convert_fineart_actions import (
    convert_sample,
    load_fk,
    sha,
    validate_sample,
    verify_source,
)
from fineart_action_protocol import parse_response, serialize_response, validate_context
from robot_profile import (
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    load_profile,
    profile_hash,
    profile_identity,
)


def swift_record(example: dict, profile=DEFAULT_PROFILE) -> dict:
    """Only current input and final assistant supervision enter the training shape."""
    payload = {
        key: value for key, value in example["user"].items() if key != "current_images"
    }
    images = example["image_paths"]
    cameras = list(example["user"]["current_images"])
    if len(cameras) != 4 or len(images) != 4:
        raise ValueError("Exactly four current images are required")
    user = "\n".join(f"{camera}: <image>" for camera in cameras)
    user += "\n" + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    assistant = serialize_response(example["assistant"], profile)
    validate_context(parse_response(assistant, profile), payload, profile)
    if parse_response(assistant, profile) != example["assistant"]:
        raise ValueError("Action round-trip changed the response")
    if user.count("<image>") != 4 or "<think>" in assistant or "</think>" in assistant:
        raise ValueError("Unexpected template tokens in sample")
    return {
        "messages": [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "images": images,
    }


def quality_metrics(audit: dict) -> dict:
    return {
        "position_mm": max(
            v["max_position_mm"] for v in audit["errors_by_arm"].values()
        ),
        "rotation_deg": max(
            v["max_rotation_deg"] for v in audit["errors_by_arm"].values()
        ),
        "carriage_mm": max(
            v["max_carriage_mm"] for v in audit["errors_by_arm"].values()
        ),
    }


def quality_reasons(metrics: dict, limits: dict) -> list[str]:
    return [
        f"{key}={value:.6g} exceeds {limits[key]:.6g}"
        for key, value in metrics.items()
        if not math.isfinite(value) or value > limits[key]
    ]


def write_row(file, row: dict) -> None:
    file.write(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def export_batch(
    manifest: Path,
    out: Path,
    fk,
    mapping: dict,
    knots: list[int],
    limits: dict,
    limit: int = 0,
    profile=DEFAULT_PROFILE,
) -> dict:
    """Quarantine invalid rows; publish data files only after processing finishes."""
    if limit < 0 or any(not math.isfinite(x) or x <= 0 for x in limits.values()):
        raise ValueError("Invalid limit or quality thresholds")
    out.mkdir(parents=True, exist_ok=False)
    seen, episodes = set(), set()
    counts = Counter(
        {
            key: 0
            for key in (
                "examined",
                "source_verified",
                "protocol_roundtrip_passed",
                "exported",
                "quality_rejected",
                "invalid",
            )
        }
    )
    tasks = {}
    measured = []
    with (
        (out / "candidates.jsonl.partial").open("w") as accepted,
        (out / "audit.jsonl.partial").open("w") as audits,
        (out / "rejected.jsonl.partial").open("w") as rejected,
        manifest.open() as source,
    ):
        for line_number, line in enumerate(source, 1):
            if limit and counts["examined"] >= limit:
                break
            counts["examined"] += 1
            sample, stage = {}, "source_validation"
            task = None
            try:
                sample = json.loads(line)
                identity = (sample["episode_index"], sample["frame_index"])
                if identity in seen:
                    raise ValueError("Duplicate episode/frame in manifest")
                seen.add(identity)
                episodes.add(sample["episode_index"])
                task = tasks.setdefault(sample["task"], Counter())
                task["examined"] += 1
                validate_sample(sample, knots)
                verification = verify_source(sample, knots[-1], mapping)
                for item in sample["current_images"]:
                    image = cv2.imread(item["path"])
                    if image is None or image.shape[:2] != (360, 640):
                        raise ValueError("Current image does not decode to 640x360")
                counts["source_verified"] += 1
                stage = "conversion"
                example, audit = convert_sample(sample, fk, mapping, knots, profile)
                stage = "protocol_validation"
                record = swift_record(example, profile)
                metrics = quality_metrics(audit)
                reasons = quality_reasons(metrics, limits)
                measured.append(metrics)
                counts["protocol_roundtrip_passed"] += 1
                audit.update(
                    {
                        "manifest_line": line_number,
                        "task": sample["task"],
                        "source_verification": verification,
                        "metrics": metrics,
                        "quality_reasons": reasons,
                        "export_line": None,
                    }
                )
                if reasons:
                    counts["quality_rejected"] += 1
                    task["quality_rejected"] += 1
                    write_row(
                        rejected,
                        {
                            "sample_id": sample["sample_id"],
                            "stage": "quality",
                            "manifest_line": line_number,
                            "reasons": reasons,
                        },
                    )
                else:
                    counts["exported"] += 1
                    task["exported"] += 1
                    audit["export_line"] = counts["exported"]
                    audit["record_sha256"] = hashlib.sha256(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode()
                    ).hexdigest()
                    write_row(accepted, record)
                write_row(audits, audit)
            except (ValueError, TypeError, KeyError, OSError) as error:
                counts["invalid"] += 1
                if task is not None:
                    task["invalid"] += 1
                write_row(
                    rejected,
                    {
                        "sample_id": sample.get("sample_id")
                        if isinstance(sample, dict)
                        else None,
                        "manifest_line": line_number,
                        "stage": stage,
                        "reasons": [str(error)],
                    },
                )
    for name in ("candidates.jsonl", "audit.jsonl", "rejected.jsonl"):
        (out / (name + ".partial")).rename(out / name)
    distributions = (
        {
            key: {
                label: float(np.percentile([r[key] for r in measured], q))
                for label, q in [("median", 50), ("p95", 95), ("max", 100)]
            }
            for key in limits
        }
        if measured
        else {}
    )
    return {
        "status": "review_only_not_training_release",
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "counts": dict(counts),
        "task_count": len(tasks),
        "episode_count": len(episodes),
        "by_task": {key: dict(value) for key, value in tasks.items()},
        "knots": knots,
        "review_limits_not_robot_safety_limits": limits,
        "metrics_all_converted": distributions,
        "manifest_sha256": sha(manifest),
        "files_sha256": {
            name: sha(out / name)
            for name in ("candidates.jsonl", "audit.jsonl", "rejected.jsonl")
        },
        "source_code_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in (
                "export_fineart_fast_jsonl.py",
                "convert_fineart_actions.py",
                "fineart_action_protocol.py",
                "robot_profile.py",
            )
        },
        "split": "pilot_review_only; no train/eval split assigned",
        "not_verified": [
            "physical gripper execution",
            "IK/collisions/control replay",
            "task success",
            "9B inference latency",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "configs/nanoastra_baseline/fineart_geometry.lock.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--knots", type=int, nargs="+", default=[6])
    parser.add_argument(
        "--limit", type=int, default=0, help="0 processes the prepared manifest"
    )
    parser.add_argument("--max-position-mm", type=float, required=True)
    parser.add_argument("--max-rotation-deg", type=float, required=True)
    parser.add_argument("--max-carriage-mm", type=float, required=True)
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    profile = load_profile(args.robot_profile)
    fk, mapping = load_fk(args.assets, args.geometry_lock)
    limits = {
        "position_mm": args.max_position_mm,
        "rotation_deg": args.max_rotation_deg,
        "carriage_mm": args.max_carriage_mm,
    }
    summary = export_batch(
        args.manifest, args.out, fk, mapping, args.knots, limits, args.limit, profile
    )
    summary["geometry_lock_sha256"] = sha(args.geometry_lock)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
