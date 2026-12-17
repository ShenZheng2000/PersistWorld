"""Table 12 geometry and evaluation checks. Run with python tests/test_trajectory.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools")]
from persistworld.trajectory import make_pose_fn
from evaluate import merge
from evaluate_tc import PlannedOccupancy


def dataset(poses, stamps):
    """A restricted pose dictionary makes any future pose lookup fail."""
    tables = SimpleNamespace(reference_pose=poses.__getitem__,
                             sample={i: {"timestamp": stamp} for i, stamp in enumerate(stamps)})
    return SimpleNamespace(raw_scenes={"scene-1": list(range(len(stamps)))}, tables=tables)


class TrajectoryTest(unittest.TestCase):
    def test_gt_and_scene_start(self):
        ds = dataset({0: np.eye(4)}, [0, 500000, 1000000])
        self.assertIsNone(make_pose_fn("gt", ds))
        fn = make_pose_fn("cv", ds)
        self.assertTrue(torch.equal(fn({"horizons": [1]}, "scene-1", 0)[0, 0], torch.eye(4)))
        self.assertEqual(fn({"horizons": []}, "scene-1", 2).shape, (1, 0, 4, 4))

    def test_actual_timestamps_and_planar_motion(self):
        previous = np.eye(4)
        current = np.eye(4)
        current[:3, 3] = [2., 0., 0.1]
        c, s = np.cos(0.1), np.sin(0.1)
        current[1:3, 1:3] = [[c, -s], [s, c]]
        ds = dataset({0: previous, 1: current}, [0, 400000, 900000, 1500000])
        fn = make_pose_fn("cv", ds)
        prediction = fn({"horizons": [1]}, "scene-1", 1)
        expected = current.copy()
        expected[0, 3] += 5.5
        np.testing.assert_allclose(prediction[0, 0].numpy(), expected, atol=1e-7)

    def test_constant_turn(self):
        turn = np.eye(4)
        turn[:2, :2] = [[0., -1.], [1., 0.]]
        turn[:2, 3] = [2., 2.]
        ds = dataset({0: np.eye(4), 1: turn}, [0, 500000, 1000000, 1500000])
        pred = make_pose_fn("cv", ds)({"horizons": [1]}, "scene-1", 1)
        np.testing.assert_allclose(pred[0, 0].numpy(), turn @ turn @ turn, atol=1e-6)

    def test_planner_lidar_offset(self):
        cur = np.eye(4)
        cur[:2, 3] = [10., 50.]
        ds = dataset({0: cur}, [0, 500000, 1000000])
        ds.tables.sample_reference = {0: "lidar"}
        ds.tables.sample_data = {"lidar": {"calibrated_sensor_token": "mount"}}
        ds.tables.calibrated_sensor = {"mount": {"translation": [1., 0., 1.8]}}
        rows = [[10., 50., 0.] for _ in range(7)]
        rows[2] = [12., 50., np.pi/2]
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"plans.json"
            file.write_text(json.dumps({"trajs": {f"scene-1-{i}": rows for i in [42, 40, 41]}}))
            pred = make_pose_fn("file", ds, file)({"horizons": [1]}, "scene-1", 0)
        np.testing.assert_allclose(pred[0, 0, :3, 3].numpy(), [13., 49., 0.])

    def test_tc_applies_offset_in_target_frame(self):
        base = np.eye(4)
        base[:2, :2] = [[0., -1.], [1., 0.]]
        offset = np.eye(4)
        offset[0, 3] = 2.
        data = dict(sample_idx="a", fut_list=[0, 2, 4, 6], fut2cur=[np.eye(4), base, base, base])
        hook = PlannedOccupancy(lambda x: x, {"a": [offset, np.eye(4), np.eye(4)]})
        poses = hook(data)["fut2cur"]
        np.testing.assert_allclose(poses[0], np.eye(4))
        np.testing.assert_allclose(poses[1], base @ offset)
        np.testing.assert_allclose(poses[2], base)

    def test_reject_inconsistent_shards(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d)/f"{i}.json" for i in range(2)]
            for sources in [({}, {"traj": "cv"}), ({"traj": "file", "traj_sha256": "a"},
                                                   {"traj": "file", "traj_sha256": "b"})]:
                for i, meta in enumerate(sources):
                    paths[i].write_text(json.dumps(dict(shard=[i, 2], **meta)))
                with self.assertRaisesRegex(ValueError, "different trajectories"):
                    merge(SimpleNamespace(shards=paths))


if __name__ == "__main__":
    unittest.main()
