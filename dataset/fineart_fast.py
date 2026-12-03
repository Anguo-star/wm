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


def render_fast_system(robot_prompt: str) -> str:
    """Add the view layout to the exported FineART robot and action contract."""
    robot, separator, response = robot_prompt.strip().partition("\nMode FAST:")
    views = "\n".join(f"{index}. {name}" for index, (_, name) in enumerate(CAMERAS, 1))
    sections = [robot, f"CURRENT CAMERA VIEWS\n{views}\nImages follow this order."]
    if separator:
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
            records = [row for row in records if _has_progress(row["messages"])]
        self.records = records
        self.system_prompt = render_fast_system(robot_prompt) if robot_prompt else None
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
        if require_progress:
            records = records.filter(
                _has_progress, input_columns=["messages"], desc="Select labeled progress"
            )
        return cls(records, **options)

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
            system = render_fast_system(messages[0]["content"])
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
