"""Numerical and causality invariants of the FineART conversion stage."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/data"))
from check_fineart_action_roundtrip import pose_from_input
from convert_fineart_actions import (
    apply_arm_commands,
    apply_commands,
    encode_segments,
    pose_commands,
    validate_knots,
    validate_sample,
)


def sample_fixture():
    return {
        "observation_state": [0.0] * 14,
        "frame_index": 10,
        "timestamp": 1.0,
        "action_target": {
            "values": [[0.0] * 14 for _ in range(6)],
            "fps": 30,
            "source_frame_indices": list(range(10, 16)),
            "source_timestamps": [1 + i / 30 for i in range(6)],
        },
        "active_subtask": {"timestamp": 0.8, "content": "move"},
        "current_images": [
            {"camera": camera, "decoded_pts": 1.0}
            for camera in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
        ],
    }


class FineArtConversionTests(unittest.TestCase):
    def test_jsonl_input_pose_normalization_and_nonfinite_rejection(self):
        state = {"position_cm": [10, 20, 30], "quaternion_xyzw": [0, 0, 2, 2]}
        pose = pose_from_input(state)
        np.testing.assert_allclose(pose[:3, 3], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(
            pose[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
        )
        for field, values in [
            ("position_cm", [float("nan"), 0, 0]),
            ("quaternion_xyzw", [0, 0, 0, 0]),
        ]:
            bad = deepcopy(state)
            bad[field] = values
            with self.assertRaises(ValueError):
                pose_from_input(bad)

    def test_gripper_only_open_close_and_quantized_start(self):
        poses = {
            arm: np.repeat(np.eye(4)[None], 4, axis=0) for arm in ("left", "right")
        }
        carriage = {arm: [0.003, 1.234, 0.0002, 43.999] for arm in poses}
        result = encode_segments(poses, [1, 2, 3], carriage)
        self.assertEqual(
            [s["right"] for s in result["steps"]],
            [["grip +1.23"], ["grip -1.23"], ["grip +44.00"]],
        )
        self.assertLessEqual(result["errors_by_arm"]["right"]["max_carriage_mm"], 0.005)
        pose, value = apply_arm_commands(
            np.eye(4), 1.23, ["move x +1.00", "grip -1.23"]
        )
        self.assertAlmostEqual(pose[0, 3], 0.01)
        self.assertEqual(value, 0.0)
        with self.assertRaises(ValueError):
            apply_commands(np.eye(4), ["grip +1.00"])
        with self.assertRaises(ValueError):
            encode_segments(poses, [3], {arm: [0, 1, 45, 0] for arm in poses})

    def test_gripper_reversal_not_hidden_by_matching_endpoint(self):
        poses = {
            arm: np.repeat(np.eye(4)[None], 3, axis=0) for arm in ("left", "right")
        }
        carriage = {arm: [0, 10, 0] for arm in poses}
        compressed = encode_segments(poses, [2], carriage)
        self.assertEqual(compressed["steps"][0]["right"], ["wait"])
        self.assertEqual(compressed["errors_by_arm"]["right"]["max_carriage_mm"], 10)
        full = encode_segments(poses, [1, 2], carriage)
        self.assertEqual(full["errors_by_arm"]["right"]["max_carriage_mm"], 0)

    def test_metres_to_centimetres_and_signed_zero(self):
        target = np.eye(4)
        target[:3, 3] = [-0.0293763, 0.00075654, 0.00366297]
        self.assertEqual(
            pose_commands(np.eye(4), target),
            ["move x -2.94", "move y +0.08", "move z +0.37"],
        )
        target[:3, 3] = [-1e-9, 0, 0]
        self.assertEqual(pose_commands(np.eye(4), target), ["wait"])

    def test_rotations_act_in_world_not_tool_frame(self):
        current = np.eye(4)
        current[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        rx = np.array([[1, 0, 0], [0, np.sqrt(3) / 2, -0.5], [0, 0.5, np.sqrt(3) / 2]])
        target = current.copy()
        target[:3, :3] = rx @ current[:3, :3]
        commands = pose_commands(current, target)
        self.assertEqual(commands, ["rotate roll +30.0"])
        np.testing.assert_allclose(
            apply_commands(current, commands), target, atol=1e-12
        )

    def test_noncommuting_rotation_order_and_stationary_reference_point(self):
        start = np.eye(4)
        start[:3, 3] = [1, 2, 3]
        result = apply_commands(start, ["rotate roll +90.0", "rotate yaw +90.0"])
        np.testing.assert_allclose(
            result[:3, :3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12
        )
        np.testing.assert_array_equal(result[:3, 3], start[:3, 3])
        np.testing.assert_array_equal(start[:3, :3], np.eye(3))

    def test_curve_error_is_not_hidden_by_matching_endpoint(self):
        curve = np.repeat(np.eye(4)[None], 3, axis=0)
        curve[1, :3, 3] = [0.01, 0.005, 0]
        curve[2, :3, 3] = [0.02, 0, 0]
        result = encode_segments({"left": curve, "right": curve}, [2])
        self.assertAlmostEqual(result["errors_by_arm"]["right"]["max_position_mm"], 5.0)
        self.assertAlmostEqual(
            result["errors_by_arm"]["right"]["max_endpoint_position_mm"], 0.0
        )

    def test_later_segment_uses_decoded_rounded_endpoint(self):
        curve = np.repeat(np.eye(4)[None], 3, axis=0)
        curve[1, 0, 3], curve[2, 0, 3] = 0.00006, 0.00012
        result = encode_segments({"left": curve, "right": curve}, [1, 2])
        self.assertEqual(result["steps"][0]["right"], ["move x +0.01"])
        self.assertEqual(result["steps"][1]["right"], ["wait"])
        self.assertAlmostEqual(
            result["derivation"][1]["arms"]["right"]["unrounded_delta_cm"][0], 0.002
        )

    def test_reject_malformed_knots_poses_and_unsupported_commands(self):
        for knots in ([], [0], [3, 3], [4, 2], [7], [True], [2.5]):
            with self.subTest(knots=knots), self.assertRaises(ValueError):
                validate_knots(knots, 6)
        bad = np.repeat(np.eye(4)[None], 2, axis=0)
        bad[1, 0, 0] = -1
        with self.assertRaises(ValueError):
            encode_segments({"left": bad, "right": bad}, [1])
        for command in (
            "move roll +1.0",
            "rotate x +1.0",
            "gripper close",
            "move x NaN",
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                apply_commands(np.eye(4), [command])

    def test_reject_singular_rotation(self):
        target = np.eye(4)
        target[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        with self.assertRaisesRegex(ValueError, "singularity"):
            pose_commands(np.eye(4), target)

    def test_reject_future_label_image_and_broken_timeline(self):
        original = sample_fixture()
        self.assertEqual(validate_sample(original, [6]).shape, (7, 14))
        changes = [
            lambda s: s["active_subtask"].update(timestamp=1.1),
            lambda s: s["current_images"][0].update(decoded_pts=1.1),
            lambda s: s["action_target"]["source_frame_indices"].__setitem__(2, 13),
            lambda s: s["action_target"]["source_timestamps"].__setitem__(2, 2.0),
            lambda s: s["observation_state"].__setitem__(0, float("nan")),
        ]
        for change in changes:
            modified = deepcopy(original)
            change(modified)
            with self.assertRaises(ValueError):
                validate_sample(modified, [6])


if __name__ == "__main__":
    unittest.main()
