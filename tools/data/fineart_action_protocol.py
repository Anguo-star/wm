"""Canonical FAST action JSON shared by data export and downstream parsing.

EEF + gripper v2: world rotations (deg), translations (cm), carriage deltas (mm).
This validates representation, not robot feasibility or task success.
"""

import json
import math
import re

PROTOCOL_ID = "fineart_ee_gripper_v2_candidate"
COMMAND_ORDER = (
    ("rotate", "roll"),
    ("rotate", "pitch"),
    ("rotate", "yaw"),
    ("move", "x"),
    ("move", "y"),
    ("move", "z"),
    ("grip", None),
)
NUMBER = r"[+-](?:0|[1-9][0-9]*)\.[0-9]+"
COMMAND = re.compile(
    rf"(?:(move|rotate) (x|y|z|roll|pitch|yaw)|(?P<grip>grip)) ({NUMBER})"
)
CARRIAGE_LIMIT_MM = 44.0


def parse_command(command: str) -> tuple[str, str | None, float]:
    if command == "wait":
        return "wait", None, 0.0
    if not isinstance(command, str) or not (match := COMMAND.fullmatch(command)):
        raise ValueError(f"Invalid command: {command!r}")
    kind, axis, grip, number = match.groups()
    if grip:
        kind = grip
    if (kind, axis) not in COMMAND_ORDER:
        raise ValueError(f"Wrong axis for {kind}")
    digits = 1 if kind == "rotate" else 2
    value = float(number)
    if not math.isfinite(value) or value == 0 or len(number.split(".")[1]) != digits:
        raise ValueError(
            "Commands require finite nonzero values at canonical precision"
        )
    if kind == "grip" and abs(value) > CARRIAGE_LIMIT_MM:
        raise ValueError("Carriage delta exceeds the 44 mm nominal travel")
    return kind, axis, value


def parse_arm(commands: list[str]) -> list[tuple[str, str | None, float]]:
    if not isinstance(commands, list) or not 1 <= len(commands) <= 7:
        raise ValueError(
            "Arm commands must be a nonempty list of at most seven commands"
        )
    parsed = [parse_command(command) for command in commands]
    if any(kind == "wait" for kind, _, _ in parsed):
        if commands != ["wait"]:
            raise ValueError("wait must be the sole arm command")
        return parsed
    order = [COMMAND_ORDER.index((kind, axis)) for kind, axis, _ in parsed]
    if order != sorted(set(order)):
        raise ValueError(
            "Commands must have unique axes in roll/pitch/yaw/x/y/z/grip order"
        )
    return parsed


def decode_carriage(current_mm: float, commands: list[str]) -> float:
    """Decode the named carriage coordinate, not full jaw width; never clip."""
    if (
        not isinstance(current_mm, (int, float))
        or isinstance(current_mm, bool)
        or not math.isfinite(current_mm)
        or not 0 <= current_mm <= CARRIAGE_LIMIT_MM
        or abs(current_mm - round(current_mm, 2)) > 1e-8
    ):
        raise ValueError("Carriage state must be on the 0.01 mm grid within [0,44]")
    for kind, _, value in parse_arm(commands):
        if kind == "grip":
            current_mm = round(current_mm + value, 2)
    if not 0 <= current_mm <= CARRIAGE_LIMIT_MM:
        raise ValueError("Decoded carriage target is outside [0,44] mm")
    return current_mm


def validate_context(response: dict, user: dict) -> None:
    """Check the step schedule and state-dependent carriage limits, without IK."""
    validate_response(response)
    control = user["control"]
    fps, ticks = control["source_fps"], control["step_ticks"]
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or fps <= 0
        or not isinstance(ticks, list)
        or len(ticks) != len(response["steps"])
        or any(type(t) is not int or t <= 0 for t in ticks)
    ):
        raise ValueError("Invalid source clock or action step schedule")
    for arm in ("left", "right"):
        current = user["state"][arm]["carriage_mm"]
        for step in response["steps"]:
            current = decode_carriage(current, step[arm])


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
