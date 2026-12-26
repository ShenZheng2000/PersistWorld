"""CPU tests of QueryAgg on synthetic data (no dataset or pretrained weights).

    python tests/test_queryagg.py      (or: pytest tests/test_queryagg.py)
"""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from persistworld import streaming as st
from persistworld.build import load_weights
from persistworld.config import load_config
from persistworld.losses import frame_loss, objective_spec
from persistworld.model import PersistWorld, PersistWorldConfig, geometry
from persistworld.model import queryagg as qa
from persistworld.model.execution import configure_execution
from persistworld.query_losses import query_loss
from test_cpu_smoke import SMALL, RandomEncoder, frame, supervision, world_from_ego

SMALL_QUERIES = dict(num_queries=90, num_temporal=60)


def box(center, yaw, velocity, size=(4.4, 2., 1.6)):
    return torch.tensor([[*center, *[math.log(s) for s in size], math.sin(yaw), math.cos(yaw), *velocity]])


def labels(seed=0, count=6):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=g)
    yaw = rand(count)*6.28
    boxes = torch.cat([rand(count, 2)*24-12, rand(count, 1)*2, rand(count, 3), yaw.sin()[:, None], yaw.cos()[:, None],
                       rand(count, 3)*4-2], 1)
    return dict(gt_boxes=boxes, gt_classes=torch.randint(0, 8, (count,), generator=g),
                gt_velocity_valid=rand(count) > .2)


def anchors(count):
    g = torch.Generator().manual_seed(3)
    out = torch.zeros(count, 11)
    out[:, :2] = torch.rand(count, 2, generator=g)*28-14
    out[:, 2] = 1.
    out[:, 3:6] = torch.tensor([1.4, .6, .5])
    out[:, 7] = 1.
    return out


def build(queryagg=True, **options):
    """A small camera model; the same seed gives the same base weights with and without QueryAgg."""
    cfg = load_config('main')
    torch.manual_seed(0)
    q = qa.QueryAggConfig(**{**SMALL_QUERIES, **options}) if queryagg else None
    model = PersistWorld(RandomEncoder(), PersistWorldConfig(**{**cfg['model'], **SMALL}), queryagg=q,
                         anchors=anchors(q.num_queries) if q else None)
    configure_execution(model, dict(sync_free_forward=False))
    o = cfg['objective']
    model.occupancy_objective = objective_spec(o['class_priors'], o['free_weight'], o['loss_scale'], o['current_weight'])
    return model


def activate(model, seed=1):
    """Leave the zero initialization, so that injected queries change the state and scores vary."""
    torch.manual_seed(seed)
    torch.nn.init.normal_(model.queryagg.injection.out.weight, std=.5)
    for layer in model.queryagg.layers:
        torch.nn.init.normal_(layer.box[-1].weight, std=.05)
        torch.nn.init.normal_(layer.score[-1].weight, std=.5)
        torch.nn.init.zeros_(layer.score[-1].bias)


def stream(model, steps=3, batch_labels=None):
    s, out = st.Stream(), []
    for k in range(steps):
        b = {**frame(k), **(batch_labels[k] if batch_labels else {})}
        cur = s.observe(model, b)
        fut = s.forecast(model, b)
        s.finish()
        out.append((cur, fut, s.session.queries))
    return out


def test_move_boxes_matches_constant_velocity():
    def pose(yaw, xy):
        m = torch.eye(4)
        m[:2, :2] = torch.tensor([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        m[:2, 3] = torch.tensor(xy)
        return m
    a, b = pose(.3, [2., 1.]), pose(1.4, [5., 2.])
    start, end = box((10., 5., 1.), .4, (6., 2., 0.)), box((13., 6., 1.), .4, (6., 2., 0.))
    moved = qa.move_boxes(qa.move_boxes(start, geometry.inverse(a)), geometry.solve(b, a), .5)
    torch.testing.assert_close(moved, qa.move_boxes(end, geometry.inverse(b)), atol=1e-5, rtol=0)
    # Velocity in the scene frame: rotated, not translated.
    torch.testing.assert_close(qa.move_boxes(box((0., 0, 0), 0., (3., 0, 0)), pose(math.pi/2, [9., 9.]))[0, 8:],
                               torch.tensor([0., 3., 0.]), atol=1e-6, rtol=0)


def test_local_selection_matches_every_subcell():
    g = torch.Generator().manual_seed(0)
    n, shape = 40, (45, 38, 12)
    size, lower = torch.tensor([.8, .8, .8]), torch.tensor([-17., -13., -2.])
    yaw = torch.rand(n, generator=g)*6.28
    boxes = torch.cat([torch.rand(n, 3, generator=g)*torch.tensor([50., 44., 12.])+lower-6,   # some outside
                       torch.rand(n, 3, generator=g)*3-1, 3*yaw.sin()[:, None], 3*yaw.cos()[:, None],
                       torch.randn(n, 3, generator=g)], 1)
    boxes[:3, 0] += 200                                          # entirely outside the lattice
    cell, owner, edge = qa.box_edges(boxes, lower, size, shape, .4)
    grid = torch.stack(torch.meshgrid(*[torch.arange(k) for k in shape], indexing='ij'), -1).reshape(-1, 3)
    offset = (grid+.5)*size+lower-boxes[:, None, :3]
    local = torch.einsum('kji,knj->kni', qa.box_rotation(boxes), offset)
    inside = (local.abs() <= (boxes[:, None, 3:6].exp()/2+.4)).all(-1)
    expected = {(int(k), int(c)) for k, c in inside.nonzero()}
    assert len(expected) > 300 and int((~inside.any(1)).sum()) >= 3, len(expected)
    assert len(cell) == len(expected) and set(zip(owner.tolist(), cell.tolist())) == expected
    torch.testing.assert_close(edge[:, :3], local[owner, cell], atol=1e-4, rtol=0)
    torch.testing.assert_close(edge[:, 8:], boxes[owner, 8:])


def test_at_most_64_confident_queries():
    scores = torch.full((300, 8), -5.)
    scores[:200, 2] = torch.linspace(.1, 5, 200)
    chosen = qa.select_queries(scores, .3, 64)
    assert sorted(chosen.tolist()) == list(range(136, 200))
    scores[10:] = -5.
    assert len(qa.select_queries(scores, .3, 64)) == 10
    model = build(score_threshold=0.).eval()
    with torch.no_grad():
        assert all(len(cur['detections']['injected']) == 64 for cur, _, _ in stream(model))


def test_injection_is_local_and_uses_velocity():
    torch.manual_seed(0)
    layer = qa.Injection(256, 48)
    volume, x = torch.randn(30, 30, 12, 48), torch.randn(2, 256)
    boxes = torch.cat([box((10., 9., 3.), .4, (6., 2., 0.)), box((11., 9., 3.), 1., (0., 0., 0.))])
    args = (torch.zeros(3), torch.full((3,), .8), .4)
    assert torch.equal(layer(volume, x, boxes, *args), volume)
    torch.nn.init.normal_(layer.out.weight, std=.1)
    out = layer(volume, x, boxes, *args)
    changed = (out != volume).any(-1).flatten().nonzero()[:, 0]
    assert torch.equal(changed, qa.box_edges(boxes, args[0], args[1], volume.shape[:3], .4)[0].unique())
    still = boxes.clone()
    still[:, 8:] = 0
    assert (layer(volume, x, still, *args)-out).abs().max() > 1e-4
    assert torch.equal(layer(volume, x[:0], boxes[:0], *args), volume)
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())


def test_baseline_unchanged_at_initialization():
    # Threshold 0: 64 queries are injected in every frame, through the zero-initialized layer.
    base, model = build(False).eval(), build(score_threshold=0.).eval()
    own = dict(model.named_parameters())
    assert all(torch.equal(p, own[n]) for n, p in base.named_parameters())
    with torch.no_grad():
        for (c0, f0, _), (c1, f1, _) in zip(stream(base), stream(model)):
            assert len(c1['detections']['injected']) == 64
            for a, b in zip([c0]+f0, [c1]+f1):
                assert torch.equal(a['occupancy'], b['occupancy']) and torch.equal(a['state'].features, b['state'].features)


def test_ground_truth_never_reaches_state_or_memory():
    model = build(score_threshold=0.).train()
    activate(model)
    runs = []
    for seed in (0, 1):   # different boxes and noise, same count
        torch.manual_seed(seed)
        runs.append(stream(model, 3, [labels(10*seed+k) for k in range(3)]))
    for (c0, f0, q0), (c1, f1, q1) in zip(*runs):
        d0, d1 = c0['detections'], c1['detections']
        assert not torch.equal(d0['layers'][-1]['denoise_boxes'], d1['layers'][-1]['denoise_boxes'])
        assert torch.equal(d0['injected'], d1['injected']) and int(d0['injected'].max()) < 90
        assert q0.features.shape == (60, 256)
        for name in ('features', 'boxes', 'confidence'):
            assert torch.equal(getattr(q0, name), getattr(q1, name)) and not getattr(q0, name).requires_grad
        for p, r in zip(d0['layers'], d1['layers']):
            assert all(torch.equal(p[k], r[k]) for k in ('boxes', 'scores', 'quality'))
        for a, b in zip([c0]+f0, [c1]+f1):
            assert torch.equal(a['occupancy'], b['occupancy'])
    # No gradient path from the denoising outputs to the free queries' inputs or back.
    with torch.no_grad():
        plain = stream(model, 3)
    assert plain[-1][0]['detections']['denoise'] is None
    torch.testing.assert_close(plain[-1][2].boxes, runs[0][-1][2].boxes, atol=1e-3, rtol=1e-3)
    model.eval()
    with torch.no_grad():   # labels in a batch are ignored outside training
        assert stream(model, 1, [labels()])[0][0]['detections']['denoise'] is None


def test_sessions_do_not_share_changes():
    model = build(score_threshold=0.).eval()
    activate(model)
    with torch.no_grad():
        s = st.Stream()
        s.observe(model, frame(0))
        s.finish()
        snap, kept = s.snapshot(), s.session.queries
        copy = [getattr(kept, n).clone() for n in ('features', 'boxes', 'confidence')]
        results = []
        for _ in range(2):   # replaying a write from a snapshot gives the same result
            branch = st.Stream()
            branch.restore(snap)
            results.append(branch.observe(model, frame(1))['occupancy'])
        assert torch.equal(*results) and s.session.queries is kept
        assert all(torch.equal(getattr(kept, n), c) for n, c in zip(('features', 'boxes', 'confidence'), copy))
        assert branch.session.queries is not kept
        q = model.queryagg
        assert q.track(kept, kept.world_from_ego, kept.time+2.5) is None
        torch.testing.assert_close(q.track(kept, kept.world_from_ego, kept.time).boxes, kept.boxes, atol=1e-4, rtol=1e-4)
        s.reset()
        assert s.session is None


def test_losses_average_layers_and_backpropagate():
    for count in (6, 0):   # with and without labelled boxes
        model = build(score_threshold=0.).train()
        activate(model)
        model.queryagg.checkpoint_layers = count == 6
        model.writer.record_depth = True
        s = st.Stream()
        with torch.no_grad():
            s.observe(model, frame(0))
            s.finish()
        b = {**frame(1), **labels(2, count)}
        cur, fut = s.observe(model, b), None
        fut = s.forecast(model, b)
        loss, _ = frame_loss(model, b, supervision(), fut, cur, lambda: model.writer.depth_records[-1][0, 0])
        loss.backward()
        detection, denoising = cur['query_losses']
        assert torch.isfinite(loss) and detection > 0 and (denoising > 0) == (count > 0)
        assert all(p.grad.isfinite().all() for p in model.queryagg.parameters() if p.grad is not None)
        missing = {n for n, p in model.queryagg.named_parameters() if p.grad is None}
        # Without labelled boxes only the classification is trained: no box or quality targets exist.
        allowed = ('.quality.', 'layers.2.box.') if count == 0 else ()
        assert all(any(a in n for a in allowed) for n in missing), missing
        d = cur['detections']
        single = [query_loss(dict(d, layers=[p]), b) for p in d['layers']]
        total = query_loss(d, b)
        for i in range(2):
            torch.testing.assert_close(total[i], sum(x[i] for x in single)/len(single))
        torch.testing.assert_close(query_loss(dict(d, layers=d['layers']*4), b)[0], total[0])


def test_perfect_predictions_have_low_loss():
    b = labels(4)
    scores = torch.full((90, 8), -12.)
    scores[torch.arange(6), b['gt_classes']] = 12.
    boxes = anchors(90)
    boxes[:6] = b['gt_boxes']
    quality = torch.full((90, 2), 12.)
    good = query_loss(dict(layers=[dict(scores=scores, boxes=boxes, quality=quality)], denoise=None), b)[0]
    boxes = boxes.clone()
    boxes[:6, 8] += 3                                           # wrong velocity only
    bad = query_loss(dict(layers=[dict(scores=scores, boxes=boxes, quality=quality)], denoise=None), b)[0]
    assert good < 1e-3 and bad > good+.1


def test_warm_start_from_a_checkpoint_without_queryagg():
    base, model = build(False), build()
    with torch.no_grad():
        base.reader.out.weight.add_(1)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/'base.pt'
        torch.save(dict(model=base.state_dict()), path)
        try:
            load_weights(model, path)
        except ValueError:
            pass
        else:
            raise AssertionError('Missing QueryAgg weights must be refused without warm_start')
        load_weights(model, path, warm_start=True)
    assert torch.equal(model.reader.out.weight, base.reader.out.weight)


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
