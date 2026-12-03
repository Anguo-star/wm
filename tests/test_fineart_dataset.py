import json

import pytest

from dataset import FineARTFastDataset


@pytest.fixture
def records():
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
                {"role": "system", "content": "Robot profile: FineART"},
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
    assert dataset[:] == [full[1], full[3]]
    assert dataset.inference_input(0) == full.inference_input(1)


def test_require_progress_for_in_memory_records(records):
    assert_labeled_subset(
        FineARTFastDataset(records, require_progress=True), FineARTFastDataset(records)
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_require_progress_for_prepared_files(tmp_path, records, indexed):
    pytest.importorskip("datasets")
    shard = tmp_path / "candidates.jsonl"
    shard.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    if indexed:
        index = tmp_path / "index.json"
        entry = {"jsonl": shard.name, "status": "data_path_verified", "rows": len(records)}
        index.write_text(json.dumps({"files": {"file.parquet": entry}}), encoding="utf-8")
        load, path = FineARTFastDataset.from_indexes, index
    else:
        load, path = FineARTFastDataset.from_jsonl, shard

    options = {"cache_dir": tmp_path / "cache"}
    assert_labeled_subset(
        load(path, require_progress=True, **options), load(path, **options)
    )
