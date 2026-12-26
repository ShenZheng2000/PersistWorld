"""Detection and denoising losses of the object queries (model/queryagg.py), as in StreamOcc / Sparse4D.

Per decoder layer: Hungarian matching, focal classification (weight 2), L1 on the box vector (0.25), and
centerness and yawness of the matched queries; denoising queries have fixed targets and no quality terms.
Both losses are averaged over the decoder layers, so their size does not depend on the decoder depth.
"""
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

CLASS_WEIGHT = 2.
BOX_WEIGHT = .25
MATCH_WEIGHTS = (2., 2., 2., .5, .5, .5, 0., 0., 0., 0., 0.)     # box terms of the matching cost
BOX_WEIGHTS = (2., 2., 2., 1., 1., 1., 1., 1., 1., 1., 0.)       # box terms of the loss (no vertical velocity)
MIN_REGRESSION_SCORE = .05                                       # matched queries below it are only classified


def _solve(cost):
    """Hungarian assignment of each [Q,M] cost of a batch [B,Q,M] -> list of (query, label) index tensors."""
    device = cost.device
    cost = torch.nan_to_num(cost.detach().float(), nan=1e8, posinf=1e8, neginf=1e8).cpu().numpy()
    return [tuple(torch.as_tensor(i, dtype=torch.long, device=device) for i in linear_sum_assignment(c)) for c in cost]


def _box_cost(boxes, target):
    """Weighted L1 distances [...,Q,M] of box vectors."""
    weight = target.new_tensor(MATCH_WEIGHTS)
    return BOX_WEIGHT*torch.cdist(boxes.float()*weight, (target*weight).expand(*boxes.shape[:-2], *target.shape), p=1)


def assign(boxes, target):
    """Assignment of box groups [G,Q,11] to the labels [M,11] by box distance."""
    return _solve(_box_cost(boxes, target))


def match(scores, boxes, classes, target):
    """Assignment (query, label) of predictions to labels by classification and box cost."""
    p = scores.detach().float().sigmoid()[:, classes]
    positive = -(p+1e-12).log()*.25*(1-p)**2
    negative = -(1-p+1e-12).log()*.75*p**2
    return _solve((CLASS_WEIGHT*(positive-negative)+_box_cost(boxes.detach(), target))[None])[0]


def focal(scores, classes):
    """Sum of the sigmoid focal loss; class index ``scores.shape[1]`` is background."""
    target = F.one_hot(classes, scores.shape[1]+1)[:, :-1].float()
    p = scores.sigmoid()
    pt = torch.where(target > 0, p, 1-p)
    alpha = torch.where(target > 0, .25, .75)
    return (alpha*(1-pt)**2*F.binary_cross_entropy_with_logits(scores, target, reduction='none')).sum()


def box_l1(boxes, target, velocity_valid):
    """Weighted L1 of matched boxes; velocity terms only where the label has a velocity."""
    weight = target.new_tensor(BOX_WEIGHTS).expand_as(target).clone()
    weight[:, 8:] *= velocity_valid[:, None]
    return ((boxes-target).abs()*weight).sum()


def layer_loss(prediction, labels):
    """Detection loss of one decoder layer."""
    scores, boxes = prediction['scores'].float(), prediction['boxes'].float()
    target = labels['gt_boxes'].float()
    count = max(len(target), 1)
    classes = torch.full((len(scores),), scores.shape[1], dtype=torch.long, device=scores.device)
    if not len(target):
        return CLASS_WEIGHT*focal(scores, classes)/count
    query, label = match(scores, boxes, labels['gt_classes'], target)
    classes[query] = labels['gt_classes'][label]
    loss = CLASS_WEIGHT*focal(scores, classes)/count
    keep = scores[query].detach().amax(-1).sigmoid() > MIN_REGRESSION_SCORE
    query, label = query[keep], label[keep]
    boxes, target = boxes[query], target[label]
    quality = prediction['quality'][query].float()
    loss = loss+BOX_WEIGHT*box_l1(boxes, target, labels['gt_velocity_valid'][label])/count
    centerness = torch.exp(-(boxes[:, :3]-target[:, :3]).norm(dim=-1)).detach()
    loss = loss+F.binary_cross_entropy_with_logits(quality[:, 0], centerness, reduction='sum')/count
    yaw = (F.cosine_similarity(boxes[:, 6:8], target[:, 6:8], dim=-1) > 0).float().detach()
    p = quality[:, 1].sigmoid().clamp(1e-6, 1-1e-6)
    yawness = -(yaw*(1-p)**2*p.log()+(1-yaw)*p**2*(1-p).log())
    return loss+yawness.sum()/count


def denoise_loss(prediction, denoise):
    """Loss of the denoising queries of one decoder layer."""
    scores, boxes = prediction['denoise_scores'].float(), prediction['denoise_boxes'].float()
    count = max(len(scores), 1)
    positive = denoise['classes'] < scores.shape[1]
    loss = CLASS_WEIGHT*focal(scores, denoise['classes'])
    loss = loss+BOX_WEIGHT*box_l1(boxes[positive], denoise['target'][positive], denoise['velocity_valid'][positive])
    return loss/count


def query_loss(detections, labels):
    """(detection loss, denoising loss), each the mean over the decoder layers."""
    with torch.autocast(device_type=labels['gt_boxes'].device.type, enabled=False):
        layers = detections['layers']
        detection = torch.stack([layer_loss(p, labels) for p in layers]).mean()
        if detections['denoise'] is None:
            return detection, detection.new_zeros(())
        return detection, torch.stack([denoise_loss(p, detections['denoise']) for p in layers]).mean()
