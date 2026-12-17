"""Future ego poses for trajectory conditioning (Appendix E, Table 12).

Keep the input images, query times, scoring masks and labels unchanged.
The file option expects COME's bevplanner_ego_in_bev_with_yaw.json.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def _planar(x, y, angle):
    mat = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    mat[:2, :2] = ((c, -s), (s, c))
    mat[:2, 3] = (x, y)
    return mat


def _body_twist(relative, seconds):
    """SE(2) logarithm of the planar part of the last motion, per second."""
    if seconds <= 0:
        raise ValueError("Keyframe timestamps must increase")
    x, y = relative[:2, 3]
    a = math.atan2(relative[1, 0], relative[0, 0])
    a = (a + np.pi) % (2 * np.pi) - np.pi
    if abs(a) < 1e-9:
        return np.array([x, y, 0.0]) / seconds
    s, c = math.sin(a) / a, (1 - math.cos(a)) / a
    det = s*s + c*c
    return np.array([(s*x + c*y) / det, (-c*x + s*y) / det, a]) / seconds


def _integrate(motion, seconds):
    """Integrate constant body-frame velocity and yaw rate on the current ego plane."""
    x, y, a = motion * seconds
    if abs(a) < 1e-9:
        return _planar(x, y, a)
    s, c = math.sin(a) / a, (1 - math.cos(a)) / a
    return _planar(s*x - c*y, c*x + s*y, a)


def lidar_offset(tables, token):
    """Position of the reference LiDAR in ego coordinates, from calibration only."""
    ref = tables.sample_data[tables.sample_reference[token]]
    sensor = tables.calibrated_sensor[ref["calibrated_sensor_token"]]
    return np.asarray(sensor["translation"], dtype=np.float64)


def _read_plans(filename):
    content = Path(filename).read_bytes()
    by_scene = {}
    for key, values in json.loads(content)["trajs"].items():
        name, index = key.rsplit("-", 1)
        by_scene.setdefault(name, []).append((int(index), values))
    plans = {}
    for name, items in by_scene.items():
        items.sort(key=lambda x: x[0])
        if any(idx != items[0][0] + j for j, (idx, _) in enumerate(items)):
            raise ValueError(f"Nonconsecutive waypoint indices in {name}")
        plans[name] = [v for _, v in items]
    return plans, hashlib.sha256(content).hexdigest()


class Trajectory:
    """The model uses world poses. Planning metrics use relative poses before float32 conversion."""

    def __init__(self, kind, ds, traj_file=""):
        if kind not in ("gt", "cv", "file"):
            raise ValueError(f"Unknown trajectory source {kind}")
        if bool(traj_file) != (kind == "file"):
            raise ValueError("Use --traj-file exactly when --traj file is selected")
        self.kind, self.ds = kind, ds
        self.sha256 = None
        if kind == "file":
            self.plans, self.sha256 = _read_plans(traj_file)

    def relative(self, scene, k, steps):
        """Return current_from_future for keyframe offsets in steps, e.g. [2, 4, 6]."""
        tables = self.ds.tables
        rows = self.ds.raw_scenes[scene]
        token = rows[k]
        cur = tables.reference_pose(token)
        if self.kind == "gt":
            return [np.linalg.solve(cur, tables.reference_pose(rows[k + step])) for step in steps]
        if self.kind == "cv":
            if k == 0:
                return [np.eye(4) for _ in steps]

            def stamp(index):
                return tables.sample[rows[index]]["timestamp"] / 1e6

            now = stamp(k)
            prev = tables.reference_pose(rows[k - 1])
            velocity = _body_twist(np.linalg.solve(prev, cur), now - stamp(k - 1))
            # Use query timestamps only. No future pose enters the extrapolation.
            return [_integrate(velocity, stamp(k + step) - now) for step in steps]

        if len(self.plans.get(scene, ())) != len(rows):
            raise ValueError(f"Expected one planned trajectory per keyframe in {scene}")
        plan = np.asarray(self.plans[scene][k], dtype=np.float64)
        if plan.shape != (7, 3) or not np.isfinite(plan).all() or max(steps, default=0) > 6:
            raise ValueError("Expected current pose and six finite [x, y, relative_yaw] rows")
        if not np.allclose(plan[0, :2], cur[:2, 3], rtol=0, atol=0.005):
            raise ValueError(f"Plan and scene indices do not match at {scene}, {k}")
        # Undo COME's global XY encoding, then account for the rotating LiDAR offset.
        lever = lidar_offset(tables, token)
        xy = np.linalg.solve(cur[:2, :2], (plan[1:, :2] - cur[:2, 3]).T).T
        rel = []
        for step in steps:
            pose = _planar(0.0, 0.0, plan[step, 2])
            pose[:2, 3] = xy[step-1] + lever[:2] - (pose[:3, :3] @ lever)[:2]
            rel.append(pose)
        return rel

    def __call__(self, batch, scene, k):
        steps = [2 * h for h in batch["horizons"]]
        if not steps:
            return torch.empty((1, 0, 4, 4), dtype=torch.float32)
        cur = self.ds.tables.reference_pose(self.ds.raw_scenes[scene][k])
        world = np.stack([cur @ q for q in self.relative(scene, k, steps)])
        return torch.from_numpy(world.astype(np.float32)).unsqueeze(0)


def make_pose_fn(kind, ds, traj_file=""):
    """The default GT path keeps the dataset's original tensors."""
    return None if kind == "gt" and not traj_file else Trajectory(kind, ds, traj_file)
