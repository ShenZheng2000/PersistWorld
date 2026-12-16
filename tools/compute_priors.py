"""Class priors of the occupancy objective from the Occ3D training split (CPU only).

Per training query: the masked class frequencies of the current grid (weight 0.25) and the mean of the
1/2/3 s targets, averaged within each scene (``--per-scene`` anchors spread evenly), then over scenes.
The result is ``objective.class_priors`` of configs/persistworld_occ3d.json.

    python tools/compute_priors.py --per-scene 4
    python tools/compute_priors.py --full-grid  # visibility-weighted recipe, all training anchors
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from persistworld.config import load_config
from persistworld.loaders.occ3d import build_dataset


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--per-scene', type=int, default=4, help='anchors per training scene, spread evenly')
    group.add_argument('--full-grid', action='store_true', help='use all legal labels at every training anchor')
    args = parser.parse_args()
    cfg = load_config('main')
    cfg['data']['long_horizons'] = []
    ds = build_dataset(cfg, 'train')

    def freq(scene, token):
        labels, mask = ds._occupancy(scene, token)
        return np.bincount(labels[mask], minlength=18)[:18]/max(int(mask.sum()), 1)
    def full_scene(scene):
        # Reuse one histogram per target. The camera mask is not needed for these priors.
        n = len(ds.scenes[scene])
        rows = []
        for token in ds.raw_scenes[scene]:
            with np.load(ds.label_path(scene, token), allow_pickle=False) as frame:
                labels = frame['semantics']
            hist = np.bincount(labels.ravel(), minlength=18)[:18]
            if hist.sum() == 0:
                raise ValueError('Training frame has no valid labels')
            rows.append(hist / hist.sum())
        freqs = np.asarray(rows)
        future = np.stack([freqs[2*h:2*h+n] for h in (1, 2, 3)], axis=1)
        return (.25*freqs[:n] + future.mean(1)).mean(0)/1.25

    def masked_scene(s):
        n = len(ds.scenes[s])
        rows = ds.raw_scenes[s]
        picks = sorted({int(i) for i in np.linspace(0, n-1, args.per_scene)})
        q = [(.25*freq(s, rows[i])+np.mean([freq(s, rows[i+2*h]) for h in (1, 2, 3)], 0))/1.25 for i in picks]
        return np.mean(q, 0)

    if args.full_grid:
        with ThreadPoolExecutor(max_workers=8) as pool:
            scenes = list(pool.map(full_scene, ds.scene_names))
    else:
        scenes = [masked_scene(s) for s in ds.scene_names]
    priors = np.mean(scenes, 0)
    priors = priors/priors.sum()
    print(json.dumps(dict(class_priors=[float(x) for x in priors],
                          per_scene='all' if args.full_grid else args.per_scene, scenes=len(scenes))))


if __name__ == '__main__':
    main()
