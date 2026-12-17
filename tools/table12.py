"""Check Table 12 trajectory L2 on CPU and optionally export SparseWorld-TC pose offsets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persistworld.config import load_config
from persistworld.loaders.occ3d import build_dataset
from persistworld.trajectory import Trajectory, lidar_offset


def compute(ds, source, tc_out=None):
    """Use LiDAR-origin waypoints in current ego axes, following the BEV-Planner metric."""
    errors = []
    tokens, offsets = [], []
    counts = np.zeros(3, dtype=int)
    for scene in ds.scene_names:
        rows = ds.raw_scenes[scene]
        world = [ds.tables.reference_pose(t) for t in rows]
        lever = [lidar_offset(ds.tables, t) for t in rows]
        for k, token in enumerate(rows):
            steps = range(1, min(6, len(rows)-1-k) + 1)
            planned = source.relative(scene, k, steps)
            actual = [np.linalg.solve(world[k], world[k+i]) for i in steps]
            delta = np.tile(np.eye(4), (3, 1, 1))
            for h in range(1, len(steps)//2 + 1):
                counts[h-1] += 1
                j = 2*h-1
                if source.kind != "gt":
                    delta[h-1] = np.linalg.solve(actual[j], planned[j])
            tokens.append(token)
            offsets.append(delta)
            if len(steps) == 6:
                distances = []
                for i, gt, pred in zip(steps, actual, planned):
                    # The same current LiDAR origin cancels when subtracting the waypoints.
                    target = gt[:2, 3] + gt[:2, :3] @ lever[k+i]
                    sensor = lever[k+i] if source.kind == "gt" else lever[k]
                    query = pred[:2, 3] + pred[:2, :3] @ sensor
                    distances.append(np.linalg.norm(query - target))
                errors.append(distances)

    if len(set(tokens)) != 6019 or counts.tolist() != [5719, 5419, 5119] or len(errors) != 5119:
        raise ValueError("Expected the full Occ3D-nuScenes validation split")
    distances = np.asarray(errors)
    l2 = [float(distances[:, :end].mean()) for end in (2, 4, 6)]
    if tc_out:
        path = Path(tc_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez_compressed(f, tokens=np.asarray(tokens), gt_from_planned=np.asarray(offsets),
                                traj=source.kind, traj_sha256=source.sha256 or "")
    return dict(traj=source.kind, traj_sha256=source.sha256, anchors=len(tokens),
                targets=counts.tolist(), complete_anchors=len(errors),
                plan_L2_1s=l2[0], plan_L2_2s=l2[1], plan_L2_3s=l2[2], avg_l2=float(np.mean(l2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj", choices=["gt", "cv", "file"], required=True)
    parser.add_argument("--traj-file", help="COME BEV-Planner JSON with yaw")
    parser.add_argument("--tc-out", help="optional .npz for tools/evaluate_tc.py")
    args = parser.parse_args()
    if bool(args.traj_file) != (args.traj == "file"):
        parser.error("Use --traj-file exactly when --traj file is selected")
    ds = build_dataset(load_config("main"), "val")
    print(json.dumps(compute(ds, Trajectory(args.traj, ds, args.traj_file), args.tc_out), indent=2))


if __name__ == "__main__":
    main()
