"""QueryAgg: object queries that write dynamic-object features and velocities into the world state.

A PyTorch version of StreamOcc's query-guided aggregation, run once per write between the writer and the
memory. A set of 3D box queries is carried across keyframes (moved by the ego motion and by each object's
own velocity) and refined by a few decoder layers, which sample the image features and, in the last layer,
the state just written. The confident queries are then injected into the 0.8 m sub-cells inside their boxes.

Boxes are vectors (x, y, z, log l, log w, log h, sin yaw, cos yaw, vx, vy, vz) in the ego frame of the
occupancy labels (``current_world_from_ego``); l is the extent along the heading. The injection expresses
the box pose and the velocity in the scene frame, the frame of the state lattice. It is a residual whose
last layer starts at zero, so a new QueryAgg leaves the model it is added to unchanged.

Ground truth reaches this module only as denoising queries, in training. They are cut off from the other
queries by the attention mask, and neither injected nor carried to the next keyframe.

One scene per call; queries have no batch dimension.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import geometry
from . import host_sync as hs
from .state import pack_subcells, unpack_subcells

DYNAMIC_CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'motorcycle', 'bicycle', 'pedestrian')
BOX_DIM = 11
SIZE = slice(3, 6)
SIN, COS = 6, 7
HEADING = slice(6, 8)
VELOCITY = slice(8, 11)
LOG_SIZE_RANGE = (-3., 3.3)              # about 5 cm to 27 m; bounds the sub-cells one box can select
# Position, log size, yaw and planar velocity noise of the denoising queries (StreamOcc).
NOISE_SCALE = (2., 2., 2., .5, .5, .5, .5, .5, .5, .5, 0.)


@dataclass
class QueryAggConfig:
    dim: int = 256
    heads: int = 8
    num_queries: int = 300
    num_temporal: int = 200              # queries carried to the next keyframe
    layers: int = 3                      # one single-frame layer, then temporal ones; the last samples the state
    learned_points: int = 6              # sampling points per query besides the 7 fixed ones
    score_threshold: float = .3
    max_injected: int = 64
    box_margin: float = .4               # metres added around a box when it selects sub-cells
    confidence_decay: float = .6
    max_time_interval: float = 2.        # older queries are dropped (s)
    denoise_groups: int = 5
    denoise_max_boxes: int = 32
    loss_weight: float = .2
    anchors: str = 'queryagg_anchors.json'   # initial boxes, relative to configs/ (tools/prepare_boxes.py)


@dataclass(frozen=True)
class QueryState:
    """Queries carried by one session; never modified in place (forks of a session share them)."""
    features: torch.Tensor               # [T,C], detached
    boxes: torch.Tensor                  # [T,11] in the ego frame ``world_from_ego``, detached
    confidence: torch.Tensor             # [T]
    world_from_ego: torch.Tensor         # [4,4]
    time: float


def mlp(inputs, dim, layers):
    """``layers`` blocks of Linear, ReLU, LayerNorm."""
    out = []
    for _ in range(layers):
        out += [nn.Linear(inputs, dim), nn.ReLU(), nn.LayerNorm(dim)]
        inputs = dim
    return nn.Sequential(*out)


def box_rotation(boxes):
    """[N,3,3] rotations about z by the (normalized) box headings: box axes -> frame of the boxes."""
    sin, cos = F.normalize(boxes[:, HEADING].float(), dim=-1, eps=1e-6).unbind(-1)
    zero, one = torch.zeros_like(sin), torch.ones_like(sin)
    return torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(-1, 3, 3)


def box_size(boxes):
    """[N,3] extents in metres along the box axes."""
    return boxes[:, SIZE].float().clamp(*LOG_SIZE_RANGE).exp()


def move_boxes(boxes, target_from_source, dt=0.):
    """Boxes after ``dt`` seconds at constant velocity, in another frame (position, yaw and velocity rotate)."""
    with torch.autocast(device_type=boxes.device.type, enabled=False):
        boxes, matrix = boxes.float(), target_from_source.float()
        center = geometry.transform_points(matrix, boxes[:, :3]+boxes[:, VELOCITY]*dt)
        cos_sin = torch.stack([boxes[:, COS], boxes[:, SIN]], -1) @ matrix[:2, :2].T
        velocity = boxes[:, VELOCITY] @ matrix[:3, :3].T
        return torch.cat([center, boxes[:, SIZE], cos_sin[:, 1:], cos_sin[:, :1], velocity], -1)


def box_edges(boxes, lower, size, shape, margin):
    """Sub-cells whose centre lies in an oriented box grown by ``margin``, among those in its bounds only.

    ``lower``/``size`` [3]: corner and edge lengths (m) of the lattice of ``shape`` sub-cells. Returns the flat
    sub-cell index [E], the box index [E] and the edge attributes [E,11]: offset in the box axes, log size,
    heading and velocity of the box, the last two in the frame of ``boxes``.
    """
    with torch.no_grad(), torch.autocast(device_type=boxes.device.type, enabled=False):
        boxes = boxes.detach().float()
        rotation = box_rotation(boxes)
        half = box_size(boxes)/2+margin
        reach = (rotation.abs() @ half[..., None])[..., 0]            # half extents of the axis-aligned bounds
        last = hs.const([n-1 for n in shape], device=boxes.device, dtype=torch.long)
        lo = torch.ceil((boxes[:, :3]-reach-lower)/size-.5).long().clamp_min(0)
        hi = torch.minimum(torch.floor((boxes[:, :3]+reach-lower)/size-.5).long(), last)
        extent = (hi-lo+1).clamp_min(0)
        count = extent.prod(-1)
        # Enumerate the lattice points of all bounds at once.
        owner = torch.repeat_interleave(torch.arange(len(boxes), device=boxes.device), count)
        local = torch.arange(len(owner), device=boxes.device)-(count.cumsum(0)-count)[owner]
        ny, nz = extent[owner, 1], extent[owner, 2]
        index = torch.stack([local//(ny*nz), local//nz % ny, local % nz], -1)+lo[owner]
        offset = (index+.5)*size+lower-boxes[owner, :3]
        offset = torch.einsum('eji,ej->ei', rotation[owner], offset)
        inside = (offset.abs() <= half[owner]).all(-1)
        owner, index, offset = owner[inside], index[inside], offset[inside]
        cell = (index[:, 0]*shape[1]+index[:, 1])*shape[2]+index[:, 2]
        heading = F.normalize(boxes[:, HEADING], dim=-1, eps=1e-6)
        return cell, owner, torch.cat([offset, boxes[owner, SIZE], heading[owner], boxes[owner, VELOCITY]], -1)


def select_queries(scores, threshold, limit):
    """Indices of the queries scoring above ``threshold``, the ``limit`` most confident ones at most."""
    confidence, index = scores.detach().float().sigmoid().amax(-1).topk(min(limit, len(scores)))
    return index[confidence > threshold]


class BoxEncoder(nn.Module):
    """Embedding of position, size, heading and velocity, concatenated."""
    def __init__(self, dim):
        super().__init__()
        parts = (dim//2, dim//8, dim//8, dim//4)
        self.parts = nn.ModuleList([mlp(n, d, 2) for n, d in zip((3, 3, 2, 3), parts)])

    def forward(self, boxes):
        fields = (boxes[:, :3], boxes[:, SIZE], boxes[:, HEADING], boxes[:, VELOCITY])
        return torch.cat([m(x) for m, x in zip(self.parts, fields)], -1)


class QueryAttention(nn.Module):
    """Residual attention between queries; box embeddings are concatenated to query and key (decoupled)."""
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(2*dim, dim)
        self.key = nn.Linear(2*dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, embed, memory, memory_embed, mask=None):
        def split(t):
            return t.reshape(1, t.shape[0], self.heads, -1).transpose(1, 2)
        q = split(self.query(torch.cat([x, embed.to(x.dtype)], -1)))
        k = split(self.key(torch.cat([memory, memory_embed.to(memory.dtype)], -1))).to(q.dtype)
        v = split(self.value(memory)).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x+self.out(out.transpose(1, 2).reshape(x.shape[0], -1))


class KeyPoints(nn.Module):
    """Sampling points of a box: its centre, points towards the six faces and learned points inside it."""
    def __init__(self, dim, learned):
        super().__init__()
        self.learned = nn.Linear(dim, 3*learned)
        nn.init.xavier_uniform_(self.learned.weight)
        nn.init.zeros_(self.learned.bias)
        fixed = torch.zeros(7, 3)
        for axis in range(3):
            fixed[1+2*axis, axis], fixed[2+2*axis, axis] = .45, -.45
        self.register_buffer('fixed', fixed, persistent=False)
        self.count = 7+learned

    def forward(self, x, boxes):
        learned = self.learned(x).float().reshape(x.shape[0], -1, 3).sigmoid()-.5
        with torch.autocast(device_type=x.device.type, enabled=False):
            points = torch.cat([self.fixed.expand(x.shape[0], -1, -1), learned], 1)*box_size(boxes)[:, None]
            return points @ box_rotation(boxes).transpose(1, 2)+boxes[:, None, :3].float()


class ImageSampling(nn.Module):
    """Deformable aggregation of the image features at the projected key points of every query."""
    def __init__(self, dim, heads, learned):
        super().__init__()
        self.heads = heads
        self.points = KeyPoints(dim, learned)
        self.camera = mlp(12, dim, 2)
        self.weight = nn.Linear(dim, heads*self.points.count)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, embed, boxes, maps, unit_from_ego):
        """``maps`` [N,C,h,w]; ``unit_from_ego`` [N,4,4] projects ego points to image coordinates in [0,1]."""
        n, c = maps.shape[:2]
        points = self.points(x, boxes)
        count = self.points.count
        with torch.autocast(device_type=x.device.type, enabled=False):
            projected = geometry.transform_points(unit_from_ego, points.reshape(-1, 3))
            depth = projected[..., 2:]
            grid = (2*projected[..., :2]/depth.clamp_min(1e-5)-1).clamp(-2, 2)
            grid = torch.where(depth > 1e-5, grid, 2.)                 # behind the camera: outside the image
            sampled = F.grid_sample(maps.float(), grid[:, :, None], align_corners=False)[..., 0]
        camera = self.camera(unit_from_ego[:, :3].flatten(1))
        weight = self.weight((x+embed)[:, None]+camera[None]).float()
        weight = weight.reshape(-1, n*count, self.heads).softmax(1).reshape(-1, n, count, self.heads)
        sampled = sampled.reshape(n, self.heads, c//self.heads, -1, count)
        return self.out(torch.einsum('nhcqp,qnph->qhc', sampled, weight).reshape(-1, c))


class StateSampling(nn.Module):
    """Aggregation of the sub-cell features of the written state at the key points of every query."""
    def __init__(self, dim, heads, learned, state_dim):
        super().__init__()
        self.heads = heads
        self.points = KeyPoints(dim, learned)
        self.weight = nn.Linear(dim, heads*self.points.count)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        self.value = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, dim))
        self.out = nn.Linear(dim, dim)

    def forward(self, x, embed, boxes, volume, scene_from_ego, lower, span):
        """``volume`` [X,Y,Z,d]: sub-cells of the box starting at ``lower`` with extent ``span`` (m, scene frame)."""
        points = self.points(x, boxes)
        count = self.points.count
        with torch.autocast(device_type=x.device.type, enabled=False):
            scene = geometry.transform_points(scene_from_ego, points.reshape(-1, 3))
            grid = (2*(scene-lower)/span-1).reshape(1, 1, -1, count, 3)
            sampled = F.grid_sample(volume.permute(3, 2, 1, 0)[None].float(), grid, align_corners=False)
        value = self.value(sampled[0, :, 0].permute(1, 2, 0)).float()  # Q,P,C
        weight = self.weight(x+embed).float().reshape(-1, count, self.heads).softmax(1)
        value = value.reshape(*value.shape[:2], self.heads, -1)
        return self.out(torch.einsum('qphc,qph->qhc', value, weight).flatten(1))


class QueryLayer(nn.Module):
    """Decoder layer: attention to the carried queries and among queries, sampling, FFN and box refinement."""
    def __init__(self, c, classes, state_dim, temporal, from_state):
        super().__init__()
        d = c.dim
        self.from_state = from_state
        self.temporal = QueryAttention(d, c.heads) if temporal else None
        self.among = QueryAttention(d, c.heads) if temporal else None
        self.norm_attention = nn.LayerNorm(d) if temporal else None
        self.sampling = (StateSampling(d, c.heads, c.learned_points, state_dim) if from_state
                         else ImageSampling(d, c.heads, c.learned_points))
        # Image features are concatenated to the query, state features are added to it (StreamOcc).
        inputs = d if from_state else 2*d
        self.norm_ff = nn.LayerNorm(inputs)
        self.ff = nn.Sequential(nn.Linear(inputs, 4*d), nn.ReLU(), nn.Linear(4*d, d))
        self.skip = nn.Identity() if from_state else nn.Linear(inputs, d)
        self.norm_out = nn.LayerNorm(d)
        self.box = nn.Sequential(mlp(d, d, 2), nn.Linear(d, BOX_DIM))
        self.score = nn.Sequential(mlp(d, d, 2), nn.Linear(d, classes))
        self.quality = nn.Sequential(mlp(d, d, 2), nn.Linear(d, 2))
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)
        nn.init.constant_(self.score[-1].bias, -4.595)               # initial score of 0.01

    def forward(self, x, embed, boxes, memory, memory_embed, mask, source, dt):
        """``source``: the sampling arguments (images or state); ``mask`` [Q,Q], True = attend."""
        if self.temporal is not None:
            if memory is None:                                       # first keyframe: attend to the queries
                x = self.temporal(x, embed, x, embed, mask)
            else:
                x = self.temporal(x, embed, memory, memory_embed)
            if self.from_state:
                x = self.norm_attention(x+self.sampling(x, embed, boxes, *source))
                x = self.among(x, embed, x, embed, mask)
            else:
                x = self.norm_attention(self.among(x, embed, x, embed, mask))
        h = x if self.from_state else torch.cat([self.sampling(x, embed, boxes, *source).to(x.dtype), x], -1)
        h = self.norm_ff(h)
        x = self.norm_out(self.skip(h)+self.ff(h))
        delta = self.box(x+embed).float()
        # The velocity is refined as a displacement over the time step.
        boxes = boxes+torch.cat([delta[:, :8], delta[:, VELOCITY]/dt], -1)
        return x, boxes, self.score(x).float(), self.quality(x+embed).float()


class Injection(nn.Module):
    """Attention of the sub-cells inside each box to its query, added through a zero-initialized layer."""
    def __init__(self, dim, state_dim, heads=4):
        super().__init__()
        self.heads = heads
        self.norm_query = nn.LayerNorm(dim)
        self.norm_state = nn.LayerNorm(state_dim)
        self.query = nn.Linear(state_dim, state_dim)
        self.key = nn.Linear(dim, state_dim)
        self.value = nn.Linear(dim, state_dim)
        self.key_edge = nn.Linear(BOX_DIM, state_dim)
        self.value_edge = nn.Linear(BOX_DIM, state_dim)
        self.gate = nn.Linear(2*state_dim, state_dim)
        self.ff = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, 4*state_dim), nn.ReLU(),
                                nn.Linear(4*state_dim, state_dim))
        self.out = nn.Linear(state_dim, state_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, volume, x, boxes, lower, size, margin):
        """``volume`` [X,Y,Z,d] with the queries ``x`` [K,C] written into their ``boxes`` [K,11] (scene frame)."""
        if not len(boxes):
            return volume
        cell, owner, edge = box_edges(boxes, lower, size, volume.shape[:3], margin)
        if not len(cell):
            return volume
        touched, target = torch.unique(cell, return_inverse=True)
        flat = volume.reshape(-1, volume.shape[-1])
        n, d = len(touched), flat.shape[-1]
        state = self.norm_state(flat[touched].float())
        x = self.norm_query(x)

        def split(t):
            return t.float().reshape(t.shape[0], self.heads, d//self.heads)
        key = split(self.key(x))[owner]+split(self.key_edge(edge))
        value = split(self.value(x))[owner]+split(self.value_edge(edge))
        score = (split(self.query(state))[target]*key).sum(-1)/(d//self.heads)**.5       # E,heads
        # Softmax over the boxes of each sub-cell and an empty choice of score 0, so weak boxes can be ignored.
        top = score.new_zeros(n, self.heads).scatter_reduce(0, target[:, None].expand_as(score), score.detach(), 'amax')
        weight = (score-top[target]).exp()
        total = (-top).exp().index_add(0, target, weight)
        message = value*(weight/total[target])[..., None]
        message = message.new_zeros(n, self.heads, d//self.heads).index_add(0, target, message).reshape(n, d)
        message = message*self.gate(torch.cat([message, state.to(message.dtype)], -1)).float().sigmoid()
        update = self.out(message+self.ff(message+state))
        return flat.index_add(0, touched, update.to(flat.dtype)).reshape(volume.shape)


class QueryAgg(nn.Module):
    """Streaming object queries: track, decode, inject. ``anchors`` [num_queries, 11] are the initial boxes."""
    def __init__(self, config, feature_dim, packed_dim, anchors):
        super().__init__()
        self.config = c = config
        if tuple(anchors.shape) != (c.num_queries, BOX_DIM):
            raise ValueError(f'Expected {c.num_queries} anchors of {BOX_DIM} values, got {tuple(anchors.shape)}')
        if c.layers < 2 or not 0 < c.num_temporal < c.num_queries:
            raise ValueError('QueryAgg needs at least two layers and fewer carried queries than queries')
        self.classes = len(DYNAMIC_CLASSES)
        # New queries start from a zero feature (StreamOcc); their box embeddings tell them apart.
        self.anchors = nn.Parameter(anchors.detach().clone().float())
        self.image = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, c.dim))
        self.encoder = BoxEncoder(c.dim)
        self.layers = nn.ModuleList([QueryLayer(c, self.classes, packed_dim//8, i > 0, i == c.layers-1)
                                     for i in range(c.layers)])
        self.injection = Injection(c.dim, packed_dim//8)
        self.checkpoint_layers = False   # execution option (execution.configure_execution)

    def track(self, state, world_from_ego, time):
        """The carried queries moved to ``time`` and to the ego frame ``world_from_ego``; None if too old."""
        if state is None or not 0 <= time-state.time <= self.config.max_time_interval:
            return None
        relative = geometry.solve(world_from_ego, state.world_from_ego)
        return QueryState(state.features, move_boxes(state.boxes, relative, time-state.time), state.confidence,
                          world_from_ego, time)

    def _carry(self, x, boxes, scores, previous, world_from_ego, time):
        """The most confident queries, detached, for the next keyframe."""
        c = self.config
        confidence = scores.detach().sigmoid().amax(-1)
        if previous is not None:                                     # the carried queries come first
            kept = torch.maximum(previous.confidence*c.confidence_decay, confidence[:c.num_temporal])
            confidence = torch.cat([kept, confidence[c.num_temporal:]])
        confidence, index = confidence.topk(c.num_temporal)
        return QueryState(x.detach()[index], boxes.detach()[index], confidence, world_from_ego.detach(), time)

    def _denoising(self, labels):
        """Noisy copies of the labelled boxes in independent groups, with their targets; None without boxes."""
        from ..query_losses import assign
        c = self.config
        target = labels['gt_boxes'][:c.denoise_max_boxes].float()
        m = len(target)
        if not c.denoise_groups or not m:
            return None
        scale = hs.const(list(NOISE_SCALE), target)
        shape = (c.denoise_groups, m, BOX_DIM)
        near = target+(2*torch.rand(shape, device=target.device)-1)*scale
        sign = torch.where(torch.rand(shape, device=target.device) > .5, 1., -1.)
        far = target+sign*(1+torch.rand(shape, device=target.device))*scale
        noisy = torch.cat([near, far], 1)                              # G,2M,11
        # In each group the closest noisy box of every label is positive; the others are background.
        classes = torch.full(noisy.shape[:2], self.classes, dtype=torch.long, device=target.device)
        source = torch.zeros_like(classes)
        for g, (query, label) in enumerate(assign(noisy, target)):
            classes[g, query] = labels['gt_classes'][label]
            source[g, query] = label
        group = torch.arange(c.denoise_groups, device=target.device).repeat_interleave(2*m)
        source = source.flatten()
        return dict(noisy=noisy.flatten(0, 1), group=group, classes=classes.flatten(), target=target[source],
                    velocity_valid=labels['gt_velocity_valid'][source])

    def forward(self, window, features, patch_grid, image_hw, *, image_from_ego, scene_from_ego, world_from_ego, time,
                state=None, labels=None):
        """Refine the queries on the newly written ``window`` and inject the confident ones.

        ``features`` [N,P,C] and ``image_from_ego`` [N,4,4]: images of the current capture group; ``state``:
        the queries of the session (None at its start); ``labels``: boxes of this keyframe, for denoising in
        training only. Returns the packed features of the window, the QueryState to carry and the predictions.
        """
        c = self.config
        free = c.num_queries
        previous = self.track(state, world_from_ego, time)
        dt = time-state.time if previous is not None and time > state.time else .5
        volume = unpack_subcells(window.features)[0]
        size = hs.const([s/2 for s in window.cell_size], device=volume.device)
        lower = hs.upload([o*s for o, s in zip(window.origin, window.cell_size)], size)
        span = hs.upload([n*s for n, s in zip(window.shape, window.cell_size)], size)
        h, w = image_hw
        # Pixel centres (uv+0.5)/size, as in the writer.
        unit = hs.const([[1/w, 0, .5/w, 0], [0, 1/h, .5/h, 0], [0, 0, 1., 0], [0, 0, 0, 1.]], size)
        unit_from_ego = geometry.compose(unit, image_from_ego)
        maps = self.image(features).transpose(1, 2).reshape(len(features), c.dim, *patch_grid)

        denoise = self._denoising(labels) if self.training and labels is not None else None
        boxes = self.anchors.float()
        mask = None
        if denoise is not None:
            boxes = torch.cat([boxes, denoise['noisy']])
            # Free queries see free queries only; each denoising group sees itself only.
            group = torch.cat([denoise['group'].new_full((free,), -1), denoise['group']])
            mask = group[:, None] == group[None]
        x = maps.new_zeros(len(boxes), c.dim)
        memory = memory_embed = None
        if previous is not None:
            memory, memory_embed = previous.features, self.encoder(previous.boxes)
        predictions = []
        for i, layer in enumerate(self.layers):
            embed = self.encoder(boxes)
            if i > 1 and memory is not None:
                memory_embed = embed[:c.num_temporal]                  # refined boxes of the carried queries
            source = (volume, scene_from_ego, lower, span) if layer.from_state else (maps, unit_from_ego)
            args = (x, embed, boxes, memory, memory_embed, mask, source, dt)
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                x, boxes, scores, quality = checkpoint(layer, *args, use_reentrant=False)
            else:
                x, boxes, scores, quality = layer(*args)
            predictions.append(dict(boxes=boxes[:free], scores=scores[:free], quality=quality[:free],
                                    denoise_boxes=boxes[free:], denoise_scores=scores[free:]))
            if i == 0 and previous is not None:
                # The carried queries replace the least confident new ones; denoising queries stay as they are.
                best = scores[:free].detach().amax(-1).topk(free-c.num_temporal).indices
                x = torch.cat([previous.features.to(x.dtype), x[best], x[free:]])
                boxes = torch.cat([previous.boxes, boxes[best], boxes[free:]])
        # Denoising queries end here: only the free ones are carried or injected.
        x, boxes, scores = x[:free], boxes[:free], scores[:free]
        queries = self._carry(x, boxes, scores, previous, world_from_ego, time)
        chosen = select_queries(scores, c.score_threshold, c.max_injected)
        # Position, heading and velocity in the scene frame, the frame of the state and of the evolver.
        scene_boxes = move_boxes(boxes[chosen].detach(), scene_from_ego)
        volume = self.injection(volume, x[chosen], scene_boxes, lower, size, c.box_margin)
        return pack_subcells(volume[None]), queries, dict(layers=predictions, denoise=denoise, injected=chosen)
