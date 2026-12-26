"""Evaluation on the Occ3D-nuScenes val split.

Streaming (Tab. 1, 2, 3 and the appendix): one state per scene, reset after every ``--period``
capture groups (8) and at scene starts; every keyframe is answered with the state it holds.

    python tools/evaluate.py eval --ckpt runs/main/epoch_20.pt --out results/main.json
    python tools/evaluate.py eval --variant gt --ckpt runs/gt/epoch_20.pt --out results/gt.json    # Occ-GT protocol
    python tools/evaluate.py eval --variant gt --ckpt runs/gt/epoch_20.pt --protocol come8 --out results/gt_come8.json
    python tools/evaluate.py eval --variant gt --baseline copy_forward --out results/gt_warp.json    # GT + warp rows
    python tools/evaluate.py windowed --ckpt runs/windowed/epoch_20.pt --out results/windowed.json    # Tab. 3

The horizons default to 1..8 s for GT and 1..3 s for --traj cv or file (Table 12).

Large runs can be split with ``--shard i/N`` (by scene, one process per GPU) and merged with
``python tools/evaluate.py merge --out results/main.json results/main.shard*.json``.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from persistworld import eval_protocol as ep
from persistworld import streaming as st
from persistworld.build import build_model, load_weights
from persistworld.config import load_config
from persistworld.loaders.occ3d import build_dataset
from persistworld.metrics import confusion_matrix, details, summary_lines
from persistworld.training import window_inputs
from persistworld.trajectory import make_pose_fn

# Occ3D grid of the copy-forward baseline: shape, lower corner (m), voxel size (m) and free class.
SHAPE = (200, 200, 16)
ORIGIN = np.array([-40., -40., -1.])
VOXEL = .4
FREE = 17

# Bins (m) of the distance-wise IoU, measured from the ego at the target time; 40+ is for the consistency check.
RANGES = {'0-10': (0, 10), '10-20': (10, 20), '20-30': (20, 30), '30-40': (30, 40), '40+': (40, np.inf)}


def range_masks():
    """Voxel masks per bin of the radial distance sqrt(x^2+y^2) of the voxel centre."""
    x, y = np.meshgrid(*[ORIGIN[a]+(np.arange(SHAPE[a])+.5)*VOXEL for a in (0, 1)], indexing='ij')
    r = np.hypot(x, y)
    return {name: np.broadcast_to(((r >= lo) & (r < hi))[..., None], SHAPE) for name, (lo, hi) in RANGES.items()}


def copy_forward(ds, scene, k, horizons, sup):
    """Baseline '+ warp': the current input grid moved into each target frame with the ego poses
    (nearest voxel centre, free outside the input grid); horizon 0 is the input grid itself."""
    rows = ds.raw_scenes[scene]
    pose = ds.tables.reference_pose
    grid = (sup['current_labels'][0].numpy() if ds.history_source == 'gt'
            else ds._history_grid(scene, rows[k])).astype(np.uint8)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing='ij'), -1).reshape(-1, 3)
    centres = np.concatenate([ORIGIN+(idx+.5)*VOXEL, np.ones((len(idx), 1))], 1)
    out = [grid]
    for h in horizons:
        p = centres@np.linalg.solve(pose(rows[k]), pose(rows[k+2*h])).T
        ijk = np.floor((p[:, :3]-ORIGIN)/VOXEL).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < np.array(SHAPE)), 1)
        warped = np.full(len(p), FREE, np.uint8)
        warped[inside] = grid.reshape(-1)[np.ravel_multi_index(ijk[inside].T, SHAPE)]
        out.append(warped.reshape(SHAPE))
    return out


def setup(args):
    """Config, model (None for a baseline) and val dataset of the command line."""
    cfg = load_config(args.variant, args.config)
    ds = build_dataset(cfg, 'val')
    ds.eval_horizons = tuple(int(x) for x in args.horizons.split(','))
    if args.baseline:
        return cfg, None, ds
    torch.set_num_threads(4)
    model = build_model(cfg)
    load_weights(model, args.ckpt)
    model = model.cuda().eval().requires_grad_(False)
    return cfg, model, ds


def evaluate(args):
    """Streaming evaluation: every keyframe in order, scored under the selected protocol."""
    cfg, model, ds = setup(args)
    protocol = ep.resolve(args.protocol, ds)
    names = ds.scene_names[:args.scenes] if args.scenes else ds.scene_names
    shard, shards = map(int, args.shard.split('/'))
    names = names[shard::shards]
    jobs = [(s, k) for s in names for k in range(ep.stream_length(protocol, ds, s))]
    if model is None:   # a baseline keeps no state: only the scored anchors are loaded
        jobs = [(s, k) for s, k in jobs if ep.scored(protocol, ds, s, k)]
    nh = max(ds.eval_horizons)+1
    nc = cfg['model']['num_classes']
    free = cfg['model']['free_id']
    cm = np.zeros((nh, nc, nc), np.int64)
    by_depth = {}
    rings = range_masks()
    by_range = {key: np.zeros_like(cm) for key in rings}
    runner = st.SingleState(args.period) if model is not None else None
    pose_fn = make_pose_fn(args.traj, ds, args.traj_file)
    dumped = {}
    scored = 0

    def load(q):
        cpu = ds.frame(*q, load_rgb=model is not None)
        if pose_fn is not None:
            pred, gt = pose_fn(cpu, *q), cpu['future_world_from_ego']
            cpu['future_world_from_ego'] = gt if args.pred_pose_in == 'reader' else pred   # Evolver
            cpu['reader_world_from_ego'] = gt if args.pred_pose_in == 'evolver' else pred  # Reader
        return (st.pin(cpu) if model is not None else cpu), ds.get_supervision(*q, include_current=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        pending = [pool.submit(load, q) for q in jobs[:8]]
        cursor = len(pending)
        for done, (scene, k) in enumerate(jobs, 1):
            cpu, sup = pending.pop(0).result()
            if cursor < len(jobs):
                pending.append(pool.submit(load, jobs[cursor]))
                cursor += 1
            score = ep.scored(protocol, ds, scene, k)
            horizons = [0]+list(cpu['horizons'])
            if model is not None:
                batch = st.transfer(cpu, torch.device('cuda'))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    cur, fut = runner.step_frame(model, batch)
                logits = [cur['occupancy']]+[x['occupancy'] for x in fut]
                depth = runner.stream.session.updates
                preds = [lg[0].argmax(-1).cpu().numpy() for lg in logits] if score or args.dump else None
            else:
                depth = None
                preds = copy_forward(ds, scene, k, cpu['horizons'], sup)
            ys = [sup['current_labels'], *(sup['labels'].unbind(1) if 'labels' in sup else [])]
            if score:
                scored += 1
                dcm = by_depth.setdefault(depth, np.zeros_like(cm))
                for h, pred, y, mask in zip(horizons, preds, ys, ep.masks(protocol, sup)):
                    one = confusion_matrix(pred, y[0].numpy(), mask[0].numpy(), nc)
                    cm[h] += one
                    dcm[h] += one
                    for key, ring in rings.items():
                        by_range[key][h] += confusion_matrix(pred, y[0].numpy(), mask[0].numpy() & ring, nc)
            if args.dump and preds is not None:
                for h, pred in zip(horizons, preds):
                    if h <= 3:
                        dumped.setdefault(scene, {})[f"{cpu['token']}_{h}"] = pred.astype(np.uint8)
                if k == ep.stream_length(protocol, ds, scene)-1 and scene in dumped:
                    Path(args.dump).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(Path(args.dump)/f'{scene}.npz', **dumped.pop(scene))
            if done % 200 == 0 or done == len(jobs):
                print(json.dumps(dict(done=done, total=len(jobs), seconds=round(time.monotonic()-t0))), flush=True)
    if scored != ep.count(protocol, ds, names):
        raise AssertionError('Scored anchors differ from the protocol')
    result = dict(variant=cfg['variant'], checkpoint=args.ckpt, baseline=args.baseline or None, protocol=protocol,
                  period=args.period, anchors=scored, scenes=names, shard=[shard, shards],
                  horizons=list(ds.eval_horizons), metrics=details(cm, free), confusion=cm.tolist(),
                  by_depth={str(d): v.tolist() for d, v in by_depth.items()},
                  by_range={'radial': {n: v.tolist() for n, v in by_range.items()}})
    if pose_fn is not None:
        result.update(traj=pose_fn.kind, traj_sha256=pose_fn.sha256, pred_pose_in=args.pred_pose_in)
    write(args.out, result)


def evaluate_windowed(args):
    """The windowed model: every val keyframe answered from a state rebuilt from its eight-group window."""
    args.baseline = ''
    cfg, model, ds = setup(args)
    names = ds.scene_names[:args.scenes] if args.scenes else ds.scene_names
    shard, shards = map(int, args.shard.split('/'))
    names = names[shard::shards]
    jobs = [(s, k) for s in names for k in range(len(ds.scenes[s]))]
    nh = max(ds.eval_horizons)+1
    nc = cfg['model']['num_classes']
    cm = np.zeros((nh, nc, nc), np.int64)

    def load(q):
        return ds.get_query(*q), ds.get_supervision(*q, include_current=True)
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        pending = [pool.submit(load, q) for q in jobs[:8]]
        cursor = len(pending)
        for _ in jobs:
            batch, sup = pending.pop(0).result()
            if cursor < len(jobs):
                pending.append(pool.submit(load, jobs[cursor]))
                cursor += 1
            with torch.autocast('cuda', dtype=torch.bfloat16):
                fut, cur = model.forward_query(window_inputs(batch, torch.device('cuda')), current_readout=True)
            logits = [cur['occupancy']]+[x['occupancy'] for x in fut]
            ys = [sup['current_labels'], *(sup['labels'].unbind(1) if 'labels' in sup else [])]
            ms = [sup['current_mask_camera'], *(sup['mask_camera'].unbind(1) if 'mask_camera' in sup else [])]
            for h, lg, y, m in zip([0]+list(batch['horizons']), logits, ys, ms):
                if h < nh:
                    cm[h] += confusion_matrix(lg[0].argmax(-1).cpu().numpy(), y[0].numpy(), m[0].numpy(), nc)
    write(args.out, dict(variant='windowed', checkpoint=args.ckpt, protocol='camera', anchors=len(jobs),
                         scenes=names, shard=[shard, shards], horizons=list(ds.eval_horizons),
                         metrics=details(cm, cfg['model']['free_id']), confusion=cm.tolist()))


def write(path, result):
    """Save the result JSON and print the summary (mIoU / IoU per horizon)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result))
    print('\n'.join(summary_lines(result['metrics'])))


def merge(args):
    """Combine the shard results of one evaluation (sums of the confusion matrices)."""
    parts = [json.loads(Path(f).read_text()) for f in args.shards]
    n = {r['shard'][1] for r in parts}
    if len(n) != 1 or sorted(r['shard'][0] for r in parts) != list(range(n.pop())):
        raise ValueError('Missing or duplicate shards')
    for key in ('variant', 'checkpoint', 'protocol', 'horizons'):
        if len({json.dumps(r.get(key)) for r in parts}) != 1:
            raise ValueError(f'Shards differ in {key}')
    if len({(r.get('traj', 'gt'), r.get('traj_sha256'), r.get('pred_pose_in', 'both')) for r in parts}) != 1:
        raise ValueError('Shards use different trajectories')
    cm = sum(np.asarray(r['confusion'], np.int64) for r in parts)
    out = dict(parts[0], shard=None, anchors=sum(r['anchors'] for r in parts),
               scenes=[s for r in parts for s in r['scenes']], metrics=details(cm), confusion=cm.tolist())
    if all('by_depth' in r for r in parts):
        depth = {}
        for r in parts:
            for d, v in r['by_depth'].items():
                depth[d] = depth.get(d, 0)+np.asarray(v, np.int64)
        out['by_depth'] = {d: v.tolist() for d, v in depth.items()}
    if all('by_range' in r for r in parts):
        out['by_range'] = {m: {n: sum(np.asarray(r['by_range'][m][n], np.int64) for r in parts).tolist()
                               for n in bins} for m, bins in parts[0]['by_range'].items()}
    write(args.out, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['eval', 'windowed', 'merge'],
                        help='eval: streaming evaluation; windowed: the windowed model; merge: combine shard results')
    parser.add_argument('shards', nargs='*', help='merge: shard result files')
    parser.add_argument('--variant', default='main', help='model variant (see persistworld/config.py)')
    parser.add_argument('--config', default=None, help='base config (default configs/persistworld_occ3d.json)')
    parser.add_argument('--ckpt', default='', help='checkpoint (not needed with --baseline)')
    parser.add_argument('--out', required=True, help='result JSON file')
    parser.add_argument('--horizons', help='comma-separated seconds (default 1..8 for gt, 1..3 for cv/file)')
    parser.add_argument('--traj', choices=['gt', 'cv', 'file'], default='gt',
                        help='future ego trajectory for streaming evaluation (Table 12)')
    parser.add_argument('--traj-file', help='COME BEV-Planner JSON with yaw, used with --traj file')
    parser.add_argument('--pred-pose-in', choices=['both', 'evolver', 'reader'], default='both',
                        help='which module gets the --traj poses; the other keeps the GT poses')
    parser.add_argument('--period', type=int, default=st.PERIOD,
                        help='reset period of the state (8; 1..16 for the reset-period figure)')
    parser.add_argument('--protocol', choices=['auto', 'camera', 'occgt', 'come8'], default='auto',
                        help='auto: occgt for ground-truth occupancy input, camera otherwise')
    parser.add_argument('--baseline', choices=['', 'copy_forward'], default='',
                        help='score the input occupancy warped with the ego poses instead of a model '
                             '(gt and stc variants)')
    parser.add_argument('--scenes', type=int, default=0, help='first N val scenes only (quick checks)')
    parser.add_argument('--shard', default='0/1', help='i/N: evaluate every N-th scene, starting at scene i')
    parser.add_argument('--dump', default='',
                        help='directory for argmax predictions <scene>.npz (keys <token>_<h>, h = 0..3, uint8)')
    args = parser.parse_intermixed_args()   # allows `merge --out FILE SHARD...`
    if bool(args.traj_file) != (args.traj == 'file'):
        parser.error('Use --traj-file exactly when --traj file is selected')
    if args.traj != 'gt' and (args.mode != 'eval' or args.baseline):
        parser.error('Trajectory substitution requires streaming model evaluation')
    if args.pred_pose_in != 'both' and args.traj == 'gt':
        parser.error('--pred-pose-in needs --traj cv or file')
    if args.horizons is None:
        args.horizons = '1,2,3,4,5,6,7,8' if args.traj == 'gt' else '1,2,3'
    if args.traj == 'file' and not set(args.horizons.split(',')) <= {'1', '2', '3'}:
        parser.error('The COME trajectory file covers 1, 2 and 3 seconds')
    if args.mode == 'merge':
        merge(args)
    elif args.mode == 'windowed':
        evaluate_windowed(args)
    else:
        if not args.baseline and not args.ckpt:
            parser.error('--ckpt is required')
        evaluate(args)
