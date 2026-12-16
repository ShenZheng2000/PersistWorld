"""Synthetic objective checks. No data or pretrained weights required."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persistworld import losses
from persistworld.config import load_config
from persistworld.training import learning_rate


def spec(weighted=True):
    config = ROOT / 'configs/persistworld_visibility_weighted.json' if weighted else None
    o = load_config('main', config)['objective']
    return losses.objective_spec(**o)


def examples(device='cpu'):
    # Include both regions, void labels, each class, a partial block, and a non-contiguous layout.
    idx = torch.arange(2*7*5*3, device=device).reshape(2, 7, 5, 3)
    y = idx % 18
    mask = idx // 18 % 2 == 0
    y[idx % 49 == 0] = 255
    y[idx % 71 == 0] = -1
    x = torch.cos(idx[..., None] * .19 + torch.arange(18, device=device))
    x = x.permute(0, 3, 2, 1, 4).contiguous().permute(0, 3, 2, 1, 4)
    return x.requires_grad_(), y, mask


def reference(x, y, mask, obj):
    # Combine two camera-only reductions with their actual counts, not equal weights.
    total = x.float().sum()*0
    count = 0
    for region, weight in [(mask, 4.), (~mask, .5)]:
        n = ((y >= 0) & (y < 18) & region).sum()
        term = losses.focal_field_loss(x, y, region, obj['positive_weights'],
                                      obj['negative_weights'], obj['train_loss_scale'], weight, 17)
        total = total + n*term
        count = count+n
    return total / count.clamp_min(1)


class TestSupervision(unittest.TestCase):
    def test_paper_mask_and_weighted_grid(self):
        x, y, mask = examples()
        old, new = spec(False), spec()
        self.assertIsNone(old['outside_free_weight'])
        self.assertEqual(old['ray_free_weight'], 4.)
        self.assertEqual(new['outside_free_weight'], .5)
        self.assertAlmostEqual(new['ray_free_weight'], .6612967410084584)
        self.assertEqual(losses.grid_loss(SimpleNamespace(occupancy_objective=old), x, y, mask & False).item(), 0.)
        model = SimpleNamespace(occupancy_objective=new)
        for m in (mask, mask | True, mask & False, y == 17):
            value = losses.grid_loss(model, x, y, m)
            expected = reference(x, y, m, new)
            torch.testing.assert_close(value, expected)
            grad = torch.autograd.grad(value, x)[0]
            torch.testing.assert_close(grad, torch.autograd.grad(expected, x)[0])
            self.assertTrue(torch.all(grad[(y < 0) | (y >= 18)] == 0))
        empty = losses.grid_loss(model, x, torch.full_like(y, 255), mask)
        self.assertEqual(empty.item(), 0.)
        self.assertFalse(torch.autograd.grad(empty, x)[0].any().item())

    def test_only_free_labels_change_weight(self):
        m = SimpleNamespace(occupancy_objective=spec())
        x = torch.zeros(1, 1, 1, 4, 18, requires_grad=True)
        y = torch.tensor([17, 17, 6, 6], dtype=torch.uint8).reshape(x.shape[:-1])
        mask = torch.tensor([1, 0, 1, 0], dtype=torch.uint8).reshape(y.shape)
        g = torch.autograd.grad(losses.grid_loss(m, x, y, mask), x)[0].reshape(4, 18)
        torch.testing.assert_close(g[0], g[1]*8)
        torch.testing.assert_close(g[2], g[3])
        self.assertGreater(g[1].norm().item(), 0.)
        with self.assertRaises(ValueError):
            losses.objective_spec([.25, .75], num_classes=2, free_id=1, outside_free_weight=-1)

    def test_current_future_and_auxiliary_ray(self):
        x, y, mask = examples()
        obj = spec()
        model = SimpleNamespace(occupancy_objective=obj, writer=SimpleNamespace(depth_bins=2, depth_bin_size=.8),
                                config=SimpleNamespace(bounds=(-40,-40,-1,40,40,5.4),
                                                       occupancy_shape=(200,200,16), free_id=17))
        y, mask, x = y[:1], mask[:1], x[:1]
        batch = dict(rgb=torch.zeros(1, 1, 1, 3, 16, 16), horizons=[1,2,3,5],
                     current_world_from_ego=torch.eye(4)[None], image_from_world=torch.eye(4)[None,None,None])
        masks = [~mask, mask, ~mask, mask]
        sup = dict(current_labels=y, current_mask_camera=mask, labels=torch.stack([y]*4, 1),
                   mask_camera=torch.stack(masks, 1))
        pred = dict(occupancy=x)
        t = torch.tensor([0., 1.])
        valid = torch.ones_like(t, dtype=torch.bool)
        logits = torch.tensor([.2, -.4], requires_grad=True)
        with patch.object(losses.ray_depth, 'render_ray_targets', return_value=(t, valid)):
            total, ray = losses.frame_loss(model, batch, sup, [pred]*4, pred, lambda: logits)
        ray_ref = losses.ray_depth.ray_focal_loss(logits, t, valid, obj['field_priors'], 17, .6612967410084584)[0]/2
        expected = torch.stack([reference(x, y, m, obj) for m in masks]).mean()
        expected = expected + .25*(reference(x, y, mask, obj) + ray_ref)
        torch.testing.assert_close(ray, ray_ref)
        torch.testing.assert_close(total, expected)
        self.assertTrue(torch.isfinite(torch.autograd.grad(total, logits)[0]).all())

    def test_schedule(self):
        paper = load_config()['train']
        t = load_config(path=ROOT/'configs/persistworld_visibility_weighted.json')['train']
        self.assertEqual((paper['epochs'], paper['decay_from_epoch']), (20,16))
        self.assertEqual((t['epochs'], t['decay_from_epoch']), (40,32))
        for epoch, expected in [(32,.0003), (40,.0001)]:
            lr = learning_rate(t['lr'], t['warmup_updates'], epoch*374-1, 374, t['epochs'],
                               t['decay_from_epoch'], t['decay_floor'])
            self.assertAlmostEqual(lr, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for Triton execution')
    def test_fused(self):
        for weighted in (False, True):
            x, y, mask = examples('cuda')
            obj = spec(weighted)
            for dtype in (torch.float32, torch.bfloat16):
                z = x.detach().to(dtype).requires_grad_()
                model = SimpleNamespace(occupancy_objective=obj, fused_loss=True)
                actual = losses.grid_loss(model, z, y, mask)
                model.fused_loss = False
                expected = losses.grid_loss(model, z, y, mask)
                torch.testing.assert_close(actual, expected, rtol=5e-5, atol=2e-6)
                torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0],
                                           rtol=.01 if dtype == torch.bfloat16 else 5e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
