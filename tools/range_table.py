"""Distance-wise IoU / mIoU (1-3 s mean) of result JSONs, with the bin-sum consistency check.

    python tools/range_table.py results/main_gt_range.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from persistworld.metrics import details

for path in sys.argv[1:]:
    result = json.loads(Path(path).read_text())
    total = np.asarray(result['confusion'])
    print(path)
    bins = result['by_range']['radial']
    if not np.array_equal(sum(np.asarray(v) for v in bins.values()), total):
        raise AssertionError('Distance bins do not sum to the total confusion')
    for name, cm in bins.items():
        ph = details(np.asarray(cm))['per_horizon']
        geo = [ph[h]['geometry_iou_percent'] for h in '123']
        sem = [ph[h]['semantic_miou_percent'] for h in '123']
        print(f'  {name:5s} IoU {np.mean(geo):.2f}  mIoU {np.mean(sem):.2f}  '
              f'IoU at 0/1/2/3 s ' + ' '.join(f"{ph[h]['geometry_iou_percent']:.2f}" for h in '0123'))
