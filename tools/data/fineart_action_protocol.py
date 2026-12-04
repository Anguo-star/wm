"""Parse and serialize the versioned mm/deg EEF action protocol.

Robot names, encoding grids and gripper limits come from a robot profile.
FineART is the default; another robot supplies its own profile and source adapter.
"""

import json
import math
import re

from robot_profile import (
    DEFAULT_PROFILE,
    decimal,
    gripper_spec,
    is_on_grid,
    profile_identity,
    quantize,
    strict_json,
)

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
COMMAND = re.compile(rf"(?:(move|rotate) (x|y|z|roll|pitch|yaw)|(grip)) ({NUMBER})")


def format_command(kind, axis, value, profile=DEFAULT_PROFILE):
    if (kind, axis) not in COMMAND_ORDER:
        raise ValueError("Unsupported command/axis")
    spec = profile["actions"][kind]
    value = quantize(value, spec)
    if not value:
        return None
    prefix = kind if axis is None else f"{kind} {axis}"
    return f"{prefix} {value:+.{spec['decimals']}f}"


def parse_command(command, profile=DEFAULT_PROFILE):
    if command == "wait":
        return "wait", None, 0.0
    if not isinstance(command, str) or not (match := COMMAND.fullmatch(command)):
        raise ValueError(f"Invalid command: {command!r}")
    kind, axis, grip, text = match.groups()
    kind = grip or kind
    if (kind, axis) not in COMMAND_ORDER:
        raise ValueError(f"Wrong axis for {kind}")
    spec, value = profile["actions"][kind], decimal(text)
    if (
        not value
        or len(text.split(".")[1]) != spec["decimals"]
        or not is_on_grid(value, spec["quantum"])
        or not math.isfinite(float(value))
    ):
        raise ValueError("Command must be nonzero, canonical and on its encoding grid")
    return kind, axis, float(value)


def parse_arm(commands, profile=DEFAULT_PROFILE, effector=None):
    if not isinstance(commands, list) or not 1 <= len(commands) <= len(COMMAND_ORDER):
        raise ValueError("Expected one to seven arm commands")
    parsed = [parse_command(command, profile) for command in commands]
    if effector is not None:
        allowed = profile["effectors"][effector]["commands"]
        if any(kind not in allowed for kind, _, _ in parsed):
            raise ValueError("Command is unsupported by this effector")
    if any(kind == "wait" for kind, _, _ in parsed):
        if commands != ["wait"]:
            raise ValueError("wait must be the sole arm command")
        return parsed
    order = [COMMAND_ORDER.index((kind, axis)) for kind, axis, _ in parsed]
    if order != sorted(set(order)):
        raise ValueError(
            "Commands require unique axes in roll/pitch/yaw/x/y/z/grip order"
        )
    return parsed


def decode_carriage(current_mm, commands, profile=DEFAULT_PROFILE, effector=None):
    """Decode the profile's gripper coordinate without clipping or normalization."""
    g = gripper_spec(profile, effector)
    lo, hi = map(decimal, g["range_mm"])
    q = decimal(profile["actions"]["grip"]["quantum"])
    current = decimal(current_mm)
    if not lo <= current <= hi or not is_on_grid(current, q):
        raise ValueError("Gripper state is outside its range or encoding grid")
    for kind, _, value in parse_arm(commands, profile, effector):
        if kind == "grip":
            current += decimal(value)
    if not lo <= current <= hi:
        raise ValueError("Decoded gripper target is outside the profile range")
    return float(current)


def validate_response(response, profile=DEFAULT_PROFILE):
    if not isinstance(response, dict) or set(response) != {"progress", "steps"}:
        raise ValueError("Response requires exactly progress and steps")
    progress = response["progress"]
    if progress is not None and (not isinstance(progress, str) or not progress.strip()):
        raise ValueError("progress must be nonempty text or null")
    steps = response["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a nonempty list")
    for step in steps:
        if not isinstance(step, dict) or set(step) != set(profile["effectors"]):
            raise ValueError("Step effectors differ from the robot profile")
        for arm in profile["effectors"]:
            parse_arm(step[arm], profile, arm)


def validate_context(response, user, profile=DEFAULT_PROFILE):
    validate_response(response, profile)
    if user.get("action_profile") != profile_identity(profile):
        raise ValueError(
            "Protocol/robot/encoding profile mismatch; no implicit migration"
        )
    control = user.get("control")
    if control is None:
        pass  # Event plans end at observation boundaries.
    elif set(control) == {"max_steps"}:
        max_steps = control["max_steps"]
        if type(max_steps) is not int or not 1 <= len(response["steps"]) <= max_steps:
            raise ValueError("Response exceeds the requested step cap")
    elif set(control) == {"source_fps", "step_ticks"}:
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
    else:
        raise ValueError("Expected a step cap or a fixed source schedule")
    for arm, capability in profile["effectors"].items():
        if "grip" in capability["commands"]:
            current = user["state"][arm][capability["gripper"]["state_field"]]
            for step in response["steps"]:
                current = decode_carriage(current, step[arm], profile, arm)


def parse_response(text, profile=DEFAULT_PROFILE):
    response = strict_json(text)
    validate_response(response, profile)
    return response


def serialize_response(response, profile=DEFAULT_PROFILE):
    validate_response(response, profile)
    return json.dumps(
        response, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
