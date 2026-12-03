"""Load and render prepared FineART records for FAST ACT."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

CAMERAS = (
    ("cam_high", "high camera"),
    ("cam_low", "low camera"),
    ("cam_left_wrist", "left wrist camera"),
    ("cam_right_wrist", "right wrist camera"),
)
_ARCHIVED_FAST_SCHEMA = '{"progress":text_or_null,"steps":[{"left":[commands],"right":[commands]}]}.'


def _render_fineart_system(
    fields: dict[str, str], rules: str, views: str, require_progress: bool
) -> str:
    frame = json.loads(fields["Frame"])
    effectors = json.loads(fields["Effectors"])
    actions = json.loads(fields["Action encoding"])
    bases = ", ".join(f"{arm} {position}" for arm, position in frame["base_positions_mm"].items())
    ranges = []
    for arm, effector in effectors.items():
        minimum, maximum = effector["gripper"]["range_mm"]
        ranges.append(f"{arm} {minimum} to {maximum} mm")
    precision = ", ".join(
        f"{name} (increments of {spec['quantum']} {spec['unit']}, "
        f"{spec['decimals']} digits after the decimal point)"
        for name, spec in actions.items()
    )
    rules = rules.replace(
        "Signed decimals follow Action encoding.", f"Use signed values: {precision}."
    )
    rules = rules.replace(
        "\nState is position_mm, quaternion_xyzw and carriage_mm from recorded data/FK.", ""
    )
    progress = 'Set "progress" to a short description of the current subtask.'
    if not require_progress:
        progress += " Use null if the current subtask is unknown."
    return "\n\n".join((
        "Use the current images and robot state to choose the next executable steps.",
        "ROBOT\nA dual-arm robot with an end effector and a symmetric gripper on each arm.",
        f"COORDINATE FRAME\nUse the shared {frame['handedness']}-handed {frame['name']} frame. "
        f"The positive Z axis points {frame['z_axis']}. Arm bases in mm: {bases}.",
        f"IMAGES\nFour current camera views appear in this order:\n{views}",
        "GRIPPER\nThe state is the displacement of one mirrored carriage. "
        f"Allowed ranges: {', '.join(ranges)}.",
        f"ACTIONS\n{rules}",
        "RESPONSE FORMAT\nReturn one JSON object without reasoning text. "
        f"{progress}\n"
        '{"progress":"<current subtask>","steps":[{"left":["<command>"],"right":["<command>"]}]}',
    ))


def render_fast_system(robot_prompt: str, *, require_progress: bool = False) -> str:
    """Render prepared FineART prompts as robot, camera, action, and response instructions."""
    robot, separator, response = robot_prompt.strip().partition("\nMode FAST:")
    views = "\n".join(f"{index}. {name}" for index, (_, name) in enumerate(CAMERAS, 1))
    fields = dict(line.split(": ", 1) for line in robot.splitlines() if ": " in line)
    _, _, body = response.partition("\n")
    schema, _, rules = body.partition("\n")
    if (
        schema == _ARCHIVED_FAST_SCHEMA
        and fields.get("Protocol") == "ee_delta_mm_deg_v3"
        and {"Frame", "Effectors", "Action encoding"} <= fields.keys()
    ):
        return _render_fineart_system(fields, rules, views, require_progress)

    sections = [robot, f"CURRENT CAMERA VIEWS\n{views}\nImages follow this order."]
    if separator:
        if require_progress:
            response = response.replace(
                '"progress":text_or_null', '"progress":"<current subtask>"', 1
            )
        sections.append(separator.lstrip("\n") + response)
    return "\n\n".join(sections)


def render_fast_user(
    payload: dict, *, turn: int = 1, feedback: str | None = None
) -> str:
    """Format one observation for training or inference, with optional past feedback."""
    sections = [
        "\n".join("<image>" for _ in CAMERAS),
        f"TASK\n{payload['task']}",
        f"TURN {turn}",
    ]
    if feedback:
        sections.append(f"PREVIOUS TURN FEEDBACK\n{feedback}")
    state_lines = []
    for arm in ("left", "right"):
        state = payload["state"][arm]
        state_lines.append(
            f"{arm.title()} end-effector position {state['position_mm']} mm, "
            f"quaternion (x, y, z, w) {state['quaternion_xyzw']}, "
            f"gripper carriage {state['carriage_mm']} mm."
        )
    sections.append("CURRENT STATE\n" + "\n".join(state_lines))
    if "control" in payload:
        sections.append(
            "CONTROL\n" + json.dumps(payload["control"], ensure_ascii=False)
        )
    sections.append("CAMERA ORDER\n" + ", ".join(name for _, name in CAMERAS))
    sections.append(
        "Return one JSON object with the current progress and the next action steps."
    )
    return "\n\n".join(sections)


def _has_progress(messages: list[dict]) -> bool:
    progress = json.loads(messages[-1]["content"]).get("progress")
    return isinstance(progress, str) and bool(progress.strip())


class FineARTFastDataset(Sequence[dict]):
    """A map-style adapter over prepared records, with rendering at sample access."""

    def __init__(
        self,
        records: Sequence[dict],
        robot_prompt: str | None = None,
        *,
        require_progress: bool = False,
        user_renderer: Callable[[dict], str] = render_fast_user,
        map_path: Callable[[Path], Path] | None = None,
    ):
        if require_progress:
            filter_records = getattr(records, "filter", None)
            if filter_records is None:
                records = [row for row in records if _has_progress(row["messages"])]
            else:
                records = filter_records(
                    _has_progress, input_columns=["messages"], desc="Select labeled progress"
                )
        self.records = records
        self.require_progress = require_progress
        self.system_prompt = (
            render_fast_system(robot_prompt, require_progress=require_progress)
            if robot_prompt else None
        )
        self.user_renderer = user_renderer
        self.map_path = map_path

    @classmethod
    def from_jsonl(
        cls,
        *paths: str | Path,
        cache_dir: str | Path | None = None,
        require_progress: bool = False,
        **options,
    ):
        """Open prepared JSONL shards through the local Hugging Face Arrow cache."""
        from datasets import load_dataset

        files = list(dict.fromkeys(Path(path).resolve(strict=True) for path in paths))
        if not files:
            raise ValueError("Supply at least one FineART JSONL file")
        if "robot_prompt" not in options:
            prompt_files = {
                path.with_name("system_prompt.txt").resolve() for path in files
            }
            prompts = {
                path.read_text(encoding="utf-8")
                for path in prompt_files
                if path.is_file()
            }
            if len(prompts) > 1:
                raise ValueError(
                    "FineART shards use different robot prompts. Load each profile separately."
                )
            options["robot_prompt"] = next(iter(prompts), None)
        records = load_dataset(
            "json",
            data_files=[str(path) for path in files],
            split="train",
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        return cls(records, require_progress=require_progress, **options)

    @classmethod
    def from_indexes(
        cls,
        *indexes: str | Path,
        map_path: Callable[[Path], Path] | None = None,
        require_progress: bool = False,
        **options,
    ):
        """Read verified candidate shards listed in one or more fast/index.json files."""
        paths = []
        for index in indexes:
            index = Path(index)
            entries = json.loads(index.read_text(encoding="utf-8"))["files"]
            for entry in entries.values():
                if entry["status"] == "data_path_verified" and entry["rows"]:
                    path = index.parent / entry["jsonl"]
                    paths.append(map_path(path) if map_path is not None else path)
        return cls.from_jsonl(
            *paths, map_path=map_path, require_progress=require_progress, **options
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]

        row = self.records[index]
        messages = row["messages"]
        roles = [message["role"] for message in messages]
        if roles == ["system", "user", "assistant"]:
            system = render_fast_system(
                messages[0]["content"], require_progress=self.require_progress
            )
        elif roles == ["user", "assistant"] and self.system_prompt is not None:
            system = self.system_prompt
        else:
            raise ValueError(
                f"Sample {index} requires a FineART system prompt and a user/assistant pair"
            )

        user, assistant = messages[-2:]
        *camera_lines, payload = user["content"].split("\n", len(CAMERAS))
        expected = [f"{key}: <image>" for key, _ in CAMERAS]
        if camera_lines != expected or len(row["images"]) != len(CAMERAS):
            raise ValueError(f"Unexpected camera inputs in FineART sample {index}")
        images = list(row["images"])
        if self.map_path is not None:
            images = [str(self.map_path(Path(path))) for path in images]
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": self.user_renderer(json.loads(payload))},
                {"role": "assistant", "content": assistant["content"]},
            ],
            "images": images,
        }

    def inference_input(self, index: int) -> dict:
        sample = self[index]
        return {**sample, "messages": sample["messages"][:-1]}
