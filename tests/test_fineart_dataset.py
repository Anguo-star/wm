import json
from pathlib import Path

import pytest

from dataset import FineARTFastDataset
from dataset.fineart_fast import render_fast_system


def archived_prompt(version):
    path = Path(__file__).resolve().parents[1] / "configs" / f"fineart_fast_{version}" / "example.jsonl"
    with path.open(encoding="utf-8") as source:
        return json.loads(next(source))["messages"][0]["content"]


@pytest.fixture
def records():
    system = archived_prompt("v3")
    arm = {
        "position_mm": [0, 0, 0],
        "quaternion_xyzw": [0, 0, 0, 1],
        "carriage_mm": 0,
    }
    payload = {"task": "Put the can on the shelf", "state": {"left": arm, "right": arm}}
    cameras = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
    user = "\n".join([*(f"{camera}: <image>" for camera in cameras), json.dumps(payload)])
    return [
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": json.dumps({"progress": progress, "steps": []})},
            ],
            "images": [f"{camera}.jpg" for camera in cameras],
        }
        for progress in (None, "Grasp the can", " \t", "Move the can to the shelf")
    ]


def assert_labeled_subset(dataset, full):
    assert len(full) == 4
    assert json.loads(full[0]["messages"][-1]["content"])["progress"] is None
    assert len(dataset) == 2
    for selected, original in zip(dataset, (full[1], full[3])):
        assert selected["messages"][1:] == original["messages"][1:]
        assert selected["images"] == original["images"]
    assert dataset.inference_input(0)["messages"] == dataset[0]["messages"][:-1]

    prompt = dataset[0]["messages"][0]["content"]
    assert "ROBOT\nA dual-arm robot" in prompt and "COORDINATE FRAME\n" in prompt
    assert "IMAGES\n" in prompt and "GRIPPER\n" in prompt
    assert "ACTIONS\n" in prompt and "RESPONSE FORMAT\n" in prompt
    assert "Protocol:" not in prompt and "Robot profile:" not in prompt
    assert "reference_frame" not in prompt and "Action encoding:" not in prompt
    assert "translation in mm" in prompt and "increments of 0.1 mm" in prompt
    assert "control.step_ticks" in prompt
    assert 'Set "progress" to a short description of the current subtask.' in prompt
    assert "Use null" not in prompt
    assert "Use null" in full[1]["messages"][0]["content"]


def test_require_progress_for_in_memory_records(records):
    assert_labeled_subset(
        FineARTFastDataset(records, require_progress=True), FineARTFastDataset(records)
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_require_progress_for_prepared_files(tmp_path, records, indexed):
    pytest.importorskip("datasets")
    shard = tmp_path / "candidates.jsonl"
    if indexed:
        prompt = records[0]["messages"][0]["content"]
        shard.with_name("system_prompt.txt").write_text(prompt, encoding="utf-8")
        records = [{**row, "messages": row["messages"][1:]} for row in records]
        index = tmp_path / "index.json"
        entry = {"jsonl": shard.name, "status": "data_path_verified", "rows": len(records)}
        index.write_text(json.dumps({"files": {"file.parquet": entry}}), encoding="utf-8")
        load, path = FineARTFastDataset.from_indexes, index
    else:
        load, path = FineARTFastDataset.from_jsonl, shard

    shard.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    options = {"cache_dir": tmp_path / "cache"}
    assert_labeled_subset(
        load(path, require_progress=True, **options), load(path, **options)
    )


def test_older_prompt_keeps_its_original_distance_units():
    prompt = render_fast_system(archived_prompt("v2"), require_progress=True)
    assert " cm" in prompt
    assert '"progress":"<current subtask>"' in prompt
