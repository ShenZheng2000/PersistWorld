"""Prepare the box labels and initial anchors of QueryAgg from the nuScenes metadata (no LiDAR data is read).

    python tools/prepare_boxes.py            # writes DATA_ROOT/occ3d_nuscenes/dynamic_boxes.npz
    python tools/prepare_boxes.py --anchors  # also recomputes configs/queryagg_anchors.json

The box file holds, for every keyframe, the annotated boxes of the eight dynamic classes seen by at least one
LiDAR or radar point, in the global frame. Velocities are finite differences between the neighbouring
annotations of the same object, as in the nuScenes devkit. The anchors are k-means centres of the training
boxes in the ego frame with the mean box size.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from persistworld.loaders.nuscenes import NuScenesTables, quaternion_matrix
from persistworld.loaders.occ3d import ego_boxes
from persistworld.model.queryagg import DYNAMIC_CLASSES
from persistworld.paths import CONFIG_DIR, DATA_ROOT

CATEGORIES = {
    'vehicle.car': 'car', 'vehicle.truck': 'truck', 'vehicle.construction': 'construction_vehicle',
    'vehicle.bus.bendy': 'bus', 'vehicle.bus.rigid': 'bus', 'vehicle.trailer': 'trailer',
    'vehicle.motorcycle': 'motorcycle', 'vehicle.bicycle': 'bicycle', 'human.pedestrian.adult': 'pedestrian',
    'human.pedestrian.child': 'pedestrian', 'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.police_officer': 'pedestrian'}


def box_velocity(annotation, annotations, stamps):
    """Global velocity (m/s) from the neighbouring annotations, or None (nuScenes devkit rule)."""
    first = annotations[annotation['prev']] if annotation['prev'] else annotation
    last = annotations[annotation['next']] if annotation['next'] else annotation
    if first is last:
        return None
    dt = stamps[last['sample_token']]-stamps[first['sample_token']]
    if dt > (3. if annotation['prev'] and annotation['next'] else 1.5):
        return None
    return (np.array(last['translation'])-np.array(first['translation']))/dt


def collect(root):
    """Arrays of the box file: boxes [N,12] (centre, l w h, heading direction, velocity) sorted by keyframe."""
    read = lambda name: json.loads((root/f'{name}.json').read_text())
    category = {r['token']: CATEGORIES.get(r['name']) for r in read('category')}
    instance = {r['token']: category[r['category_token']] for r in read('instance')}
    stamps = {r['token']: r['timestamp']/1e6 for r in read('sample')}
    annotations = {r['token']: r for r in read('sample_annotation')}
    rows = {token: [] for token in stamps}
    for a in annotations.values():
        name = instance[a['instance_token']]
        if name is None or a['num_lidar_pts']+a['num_radar_pts'] < 1:
            continue
        velocity = box_velocity(a, annotations, stamps)
        w, l, h = a['size']
        rows[a['sample_token']].append((
            [*a['translation'], l, w, h, *quaternion_matrix(a['rotation'])[:, 0],
             *(np.zeros(3) if velocity is None else velocity)], DYNAMIC_CLASSES.index(name), velocity is not None))
    tokens = sorted(rows)
    flat = [r for t in tokens for r in rows[t]]
    return dict(tokens=np.array(tokens), offsets=np.cumsum([0]+[len(rows[t]) for t in tokens]),
                boxes=np.array([r[0] for r in flat], np.float64), classes=np.array([r[1] for r in flat], np.int64),
                velocity_valid=np.array([r[2] for r in flat], bool))


def make_anchors(data, root, split_file, count):
    """[count,11] initial boxes: k-means centres of the training boxes in the ego frame, heading along x."""
    from scipy.cluster.vq import kmeans2
    tables = NuScenesTables(root)
    names = set(json.loads(split_file.read_text())['train'])
    scenes = {t for t, s in tables.scene.items() if s['name'] in names}
    boxes = []
    for i, token in enumerate(data['tokens']):
        if tables.sample[token]['scene_token'] in scenes:
            part = slice(data['offsets'][i], data['offsets'][i+1])
            boxes.append(ego_boxes(data['boxes'][part], tables.reference_pose(token)))
    boxes = np.concatenate(boxes)
    boxes = boxes[(np.abs(boxes[:, :2]) < 40).all(1) & (boxes[:, 2] > -1) & (boxes[:, 2] < 5.4)]
    sample = np.random.default_rng(0).permutation(len(boxes))[:60000]
    centres, _ = kmeans2(boxes[sample, :3], count, iter=30, minit='++', seed=0)
    anchors = np.zeros((count, 11))
    anchors[:, :3] = centres
    anchors[:, 3:6] = np.log(np.exp(boxes[:, 3:6]).mean(0))
    anchors[:, 7] = 1
    return anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--anchors', action='store_true', help='recompute configs/queryagg_anchors.json')
    parser.add_argument('--count', type=int, default=300, help='number of anchors')
    args = parser.parse_args()
    base = DATA_ROOT/'occ3d_nuscenes'
    root = base/'raw_nuscenes/extracted/v1.0-trainval'
    data = collect(root)
    np.savez(base/'dynamic_boxes.npz', **data)
    print('keyframes', len(data['tokens']), 'boxes', len(data['boxes']),
          {c: int((data['classes'] == i).sum()) for i, c in enumerate(DYNAMIC_CLASSES)},
          'with velocity %.3f' % data['velocity_valid'].mean())
    if args.anchors:
        rows = make_anchors(data, root, base/'official_splits.json', args.count)
        text = ',\n'.join(json.dumps([round(float(v), 4) for v in r]) for r in rows)
        (CONFIG_DIR/'queryagg_anchors.json').write_text(f'[\n{text}\n]\n')
        print('anchors', rows.shape, 'centre range', rows[:, :3].min(0).round(1), rows[:, :3].max(0).round(1))


if __name__ == '__main__':
    main()
