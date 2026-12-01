"""Canonical FAST action JSON shared by data export and downstream parsing.

Pose-only candidate v1: world-axis rotations (deg), translations (cm), or wait.
This validates representation, not robot feasibility or task success.
"""

import json
import math
import re

PROTOCOL_ID = "fineart_ee_pose_v1_candidate"
COMMAND_ORDER = (
    ("rotate", "roll"),
    ("rotate", "pitch"),
    ("rotate", "yaw"),
    ("move", "x"),
    ("move", "y"),
    ("move", "z"),
)
NUMBER = r"[+-](?:0|[1-9]\d*)\.\d+"
COMMAND = re.compile(rf"(move|rotate) (x|y|z|roll|pitch|yaw) ({NUMBER})")


def parse_command(command: str) -> tuple[str, str | None, float]:
    if command == "wait":
        return "wait", None, 0.0
    if not isinstance(command, str) or not (match := COMMAND.fullmatch(command)):
        raise ValueError(f"Invalid command: {command!r}")
    kind, axis, number = match.groups()
    if (kind, axis) not in COMMAND_ORDER:
        raise ValueError(f"Wrong axis for {kind}")
    digits = 2 if kind == "move" else 1
    value = float(number)
    if not math.isfinite(value) or value == 0 or len(number.split(".")[1]) != digits:
        raise ValueError(
            "Commands require finite nonzero values at canonical precision"
        )
    return kind, axis, value


def parse_arm(commands: list[str]) -> list[tuple[str, str | None, float]]:
    if not isinstance(commands, list) or not 1 <= len(commands) <= 6:
        raise ValueError("Arm commands must be a nonempty list of at most six commands")
    parsed = [parse_command(command) for command in commands]
    if any(kind == "wait" for kind, _, _ in parsed):
        if commands != ["wait"]:
            raise ValueError("wait must be the sole arm command")
        return parsed
    order = [COMMAND_ORDER.index((kind, axis)) for kind, axis, _ in parsed]
    if order != sorted(set(order)):
        raise ValueError("Commands must have unique axes in roll/pitch/yaw/x/y/z order")
    return parsed


def validate_response(response: dict) -> None:
    if not isinstance(response, dict) or set(response) != {"progress", "steps"}:
        raise ValueError("Response requires exactly progress and steps")
    progress = response["progress"]
    if progress is not None and (not isinstance(progress, str) or not progress.strip()):
        raise ValueError("progress must be nonempty text or null")
    steps = response["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a nonempty list")
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"left", "right"}:
            raise ValueError("Each step requires exactly left and right")
        for arm in ("left", "right"):
            parse_arm(step[arm])


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_response(text: str) -> dict:
    response = json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
    )
    validate_response(response)
    return response


def serialize_response(response: dict) -> str:
    validate_response(response)
    return json.dumps(
        response, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
