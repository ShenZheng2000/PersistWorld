"""Optional Table 12 evaluation in a separate SparseWorld-TC checkout and environment."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persistworld.metrics import confusion_matrix, details, summary_lines


class PlannedOccupancy:
    """Apply the same pose error to TC's CAM_FRONT-based transforms. Keep its target labels."""

    def __init__(self, loader, offsets):
        self.loader = loader
        self.offsets = offsets

    def __call__(self, sample):
        token = sample["sample_idx"]
        result = self.loader(sample)
        if list(result["fut_list"]) != [0, 2, 4, 6]:
            raise ValueError("Expected the Table 12 frame group [0, 2, 4, 6]")
        for j, offset in enumerate(self.offsets[token], 1):
            pose = result["fut2cur"][j].astype(np.float64)
            result["fut2cur"][j] = (pose @ offset).astype(np.float32)
        return result


def load_offsets(path):
    with np.load(path, allow_pickle=False) as f:
        tokens, poses = f["tokens"], f["gt_from_planned"]
        if (len(tokens) != 6019 or len(set(tokens)) != 6019 or poses.shape != (6019, 3, 4, 4)
                or not np.isfinite(poses).all()):
            raise ValueError("Incomplete Table 12 validation offsets")
        return dict(zip(tokens, poses)), str(f["traj"]), str(f["traj_sha256"]) or None


def evaluate(args):
    # Resolve paths before entering TC, whose loaders expect data/nuscenes under its root.
    root = args.root.resolve()
    ckpt = args.ckpt.resolve()
    out = args.out.resolve()
    ann = args.ann_file.resolve() if args.ann_file else None
    offsets, kind, signature = load_offsets(args.poses)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    from mmcv import Config
    from mmcv.parallel import collate, scatter
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    import loaders, models  # noqa: F401  register TC modules
    from models.utils import sparse2dense, VERSION

    cfg = Config.fromfile(str(root/"configs/sw-tc.py"))
    if ann:
        cfg.data.val.ann_file = str(ann)
    ds = build_dataset(cfg.data.val)
    transforms = ds.pipeline.transforms
    sweeps = next(t for t in transforms if type(t).__name__ == "LoadMultiViewImageFromMultiSweeps")
    sweeps.force_offline = True
    if sweeps.test_interval != 6:
        raise ValueError("Expected TC's test_interval=6")
    index = next(i for i, t in enumerate(transforms) if type(t).__name__ == "LoadOccFromFile")
    occ = transforms[index]
    occ.future_frames = [0, 2, 4, 6]
    transforms[index] = PlannedOccupancy(occ, offsets)

    groups = {}
    for i, info in enumerate(ds.data_infos):
        groups.setdefault(info["scene_name"], []).append((i, info["token"]))
    if len(groups) != 150 or [t for name in sorted(groups) for _, t in groups[name]] != list(offsets):
        raise ValueError("TC validation scenes or sample order differ from the exported poses")

    model = build_model(cfg.model)
    weights = torch.load(str(ckpt), map_location="cpu")
    if "version" in weights:
        VERSION.name = weights["version"]
    state = weights.get("state_dict", weights.get("model", weights))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state, weights
    model.cuda().eval().requires_grad_(False)
    model.fp16_enabled = True

    rank, world = map(int, args.shard.split("/"))
    if not 0 <= rank < world <= len(groups):
        raise ValueError("Expected --shard i/N with 0 <= i < N <= 150")
    names = sorted(groups)[rank::world]
    cm = np.zeros((4, 18, 18), dtype=np.int64)
    counts = np.zeros(4, dtype=np.int64)
    for num, scene in enumerate(names, 1):
        rows = groups[scene]
        for k, (i, _) in enumerate(rows):
            model.memory.clear()
            while not model.queue.empty():
                model.queue.get()
            with torch.inference_mode():
                batch = scatter(collate([ds[i]], samples_per_gpu=1), [0])[0]
                result = model(return_loss=False, rescale=True, **batch)
            for h in range(4):
                if k + 2*h >= len(rows):
                    break
                frame = result[h]
                grid, _ = sparse2dense(frame["occ_loc"], frame["sem_pred"],
                                       dense_shape=(200, 200, 16), empty_value=17)
                if torch.is_tensor(grid):
                    grid = grid.cpu().numpy()
                token = rows[k + 2*h][1]
                with np.load(Path(occ.occ_root)/scene/token/"labels.npz") as labels:
                    cm[h] += confusion_matrix(grid, labels["semantics"], labels["mask_camera"], 18)
                counts[h] += 1
        print(f"{num}/{len(names)} scenes", flush=True)
    metrics = details(cm)
    result = dict(variant="sw-tc-small", checkpoint=str(ckpt), protocol="camera", traj=kind,
                  traj_sha256=signature, horizons=[1, 2, 3], anchors=int(counts[0]), scenes=names,
                  shard=[rank, world], metrics=metrics, confusion=cm.tolist())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print("\n".join(summary_lines(metrics)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="SparseWorld-TC checkout")
    parser.add_argument("--ckpt", required=True, type=Path, help="released sw-tc-small.pth")
    parser.add_argument("--poses", required=True, type=Path, help="offsets from tools/table12.py --tc-out")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ann-file", type=Path, help="override TC's val annotation path")
    parser.add_argument("--shard", default="0/1")
    evaluate(parser.parse_args())
