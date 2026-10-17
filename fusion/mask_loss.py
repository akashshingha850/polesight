"""Optional Dice term for the YOLO-seg instance-mask loss.

Ultralytics' ``v8SegmentationLoss.single_mask_loss`` is per-pixel BCE inside the ground-truth
box, averaged over the box. For a pole a few pixels wide almost every pixel in its box is
background, so BCE is dominated by the easy background and barely penalises a mask that
misses the shaft. A Dice term is normalised by the object's own size instead (research
report, "Fix the mask head before fusing harder").

``enable(w)`` replaces ``single_mask_loss`` with

    sum_i [ BCE_i + w * (1 - Dice_i) ],   Dice_i = (2 sum p g + 1) / (sum p + sum g + 1)

with p = sigmoid(mask logits) and both p and g cropped to the instance's box, the same crop
as the BCE term. It patches the class, so it covers ``v8SegmentationLoss`` and the YOLO26
``E2ELoss`` that wraps it. Call it in the training process before training starts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask


def enable(weight: float) -> None:
    def single_mask_loss(gt_mask, pred, proto, xyxy, area):
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
        bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        bce = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()
        p = crop_mask(pred_mask.sigmoid(), xyxy).flatten(1)
        g = crop_mask(gt_mask, xyxy).flatten(1)
        dice = (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum(1) + 1)
        return bce + weight * (1 - dice).sum()

    v8SegmentationLoss.single_mask_loss = staticmethod(single_mask_loss)
