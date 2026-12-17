"""Future ego poses for evaluation along a non-GT trajectory (paper App. E, Tab. 12).

``make_pose_fn(kind, ds, traj_file)`` returns ``fn(batch, scene, k) -> future_world_from_ego [1,K,4,4]``
(float32, CPU) or None for ``gt``. Labels stay GT, so a pose error counts against the forecast.

- ``cv``: constant velocity, the motion from keyframe k-1 to k repeated 2h times (stationary at k = 0).
- ``file``: BEV-Planner trajectories released by COME (``bevplanner_ego_in_bev_with_yaw.json``):
  ``trajs['<scene>-<i>']`` (i: global val-sample index, keyframe k of a scene = its smallest i + k) = 7 rows ``[x, y, dyaw]``, row 0 the current frame, rows 1..6 at +0.5..+3 s,
  ``x, y`` global, ``dyaw`` the yaw change from the current frame. Horizons up to 3 s.
"""
import json

import numpy as np
import torch


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def make_pose_fn(kind, ds, traj_file=''):
    if kind == 'gt':
        return None
    pose = ds.tables.reference_pose

    if kind == 'cv':
        def fn(batch, scene, k):
            rows = ds.raw_scenes[scene]
            cur = pose(rows[k])
            step = np.linalg.solve(pose(rows[k-1]), cur) if k > 0 else np.eye(4)
            out = [cur@np.linalg.matrix_power(step, 2*h) for h in batch['horizons']]
            return torch.from_numpy(np.stack(out).astype(np.float32))[None]
        return fn

    if kind == 'file':
        if not traj_file:
            raise ValueError('--traj file needs --traj-file')
        trajs = json.load(open(traj_file))['trajs']
        # Keys hold a global val-sample index; a scene's keyframe k is its smallest index + k.
        first = {}
        for key in trajs:
            scene, i = key.rsplit('-', 1)
            first[scene] = min(first.get(scene, int(i)), int(i))

        def fn(batch, scene, k):
            key = f'{scene}-{first.get(scene, 0)+k}'
            if key not in trajs:
                raise KeyError(f'No planned trajectory for {scene} keyframe {k}')
            plan = np.asarray(trajs[key], np.float64)
            cur = pose(ds.raw_scenes[scene][k])
            out = []
            for h in batch['horizons']:
                if not 1 <= 2*h < len(plan):
                    raise ValueError(f'Planned trajectory covers up to {(len(plan)-1)/2} s, got horizon {h} s')
                x, y, dyaw = plan[2*h]
                p = _rot_z(dyaw)@cur          # yaw about the global z axis, roll/pitch of the current pose
                p[:3, 3] = (x, y, cur[2, 3])
                out.append(p)
            return torch.from_numpy(np.stack(out).astype(np.float32))[None]
        return fn

    raise ValueError(f'Unknown trajectory kind {kind}')
