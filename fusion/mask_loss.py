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


def enable_box_crop(out: int = 48) -> None:
    """Box-cropped mask loss: BCE on an ``out`` x ``out`` grid sampled inside each instance's box.

    The stock loss upsamples the prototypes to the target size and forms every positive anchor's
    mask over the whole canvas before zeroing everything outside its box, so at full-resolution
    targets (``mask_ratio=1``) almost all of its memory and time go to pixels it discards. Here the
    prototypes are sampled with ``roi_align`` at their own resolution (box in prototype coordinates)
    and the ground truth at its own resolution (the same box, scaled), at the same ``out`` x ``out``
    points, and BCE is averaged over those points. That is the stock objective (in-box BCE averaged
    over the box), evaluated by sampling, at a cost independent of the canvas size. Ground-truth
    crops are taken once per object, not once per positive anchor.

    Patches ``v8SegmentationLoss.loss`` (a copy of Ultralytics 8.4.19's, without the prototype
    upsampling) and ``calculate_segmentation_loss``.
    """
    from torchvision.ops import roi_align

    def calculate_segmentation_loss(self, fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto,
                                    pred_masks, imgsz):
        _, _, mh, mw = proto.shape
        gh, gw = masks.shape[-2:]
        xyxy = target_bboxes / imgsz[[1, 0, 1, 0]]  # normalised boxes per anchor
        loss = proto.new_zeros(())
        for i in range(fg_mask.shape[0]):
            fg = fg_mask[i]
            if not fg.any():
                continue
            idx = target_gt_idx[i][fg]  # object index (within image i) per positive anchor
            uniq, inv = idx.unique(return_inverse=True)
            if self.overlap:
                gt = (masks[i][None] == (uniq + 1).view(-1, 1, 1)).float()  # (u, gh, gw)
            else:
                gt = masks[batch_idx.view(-1) == i][uniq].float()
            b = xyxy[i][fg].detach().float()
            pbox = b * b.new_tensor([mw, mh, mw, mh])
            gbox = b * b.new_tensor([gw, gh, gw, gh])
            n = b.shape[0]
            p = roi_align(proto[i][None].float(), torch.cat([b.new_zeros(n, 1), pbox], 1), (out, out), 1.0, 2, True)
            g = roi_align(gt[:, None], torch.cat([inv.to(b.dtype)[:, None], gbox], 1), (out, out), 1.0, 2, True)[:, 0]
            logit = torch.einsum("in,inhw->ihw", pred_masks[i][fg].float(), p)
            loss = loss + F.binary_cross_entropy_with_logits(logit, g, reduction="none").mean(dim=(1, 2)).sum()
        return loss / fg_mask.sum()

    def loss_fn(self, preds, batch):
        pred_masks, proto = preds["mask_coefficient"].permute(0, 2, 1).contiguous(), preds["proto"]
        loss = torch.zeros(5, device=self.device)  # box, seg, cls, dfl, semseg
        if isinstance(proto, tuple) and len(proto) == 2:
            proto, pred_semseg = proto
        else:
            pred_semseg = None
        (fg_mask, target_gt_idx, target_bboxes, _, _), det_loss, _ = self.get_assigned_targets_and_loss(preds, batch)
        loss[0], loss[2], loss[3] = det_loss[0], det_loss[1], det_loss[2]
        batch_size = proto.shape[0]
        if fg_mask.sum():
            masks = batch["masks"].to(self.device).float()
            # (no prototype upsampling: calculate_segmentation_loss samples both at their own resolution)
            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_masks.dtype) * self.stride[0]
            loss[1] = self.calculate_segmentation_loss(fg_mask, masks, target_gt_idx, target_bboxes,
                                                       batch["batch_idx"].view(-1, 1), proto, pred_masks, imgsz)
            if pred_semseg is not None:
                sem_masks = batch["sem_masks"].to(self.device)
                sem_masks = F.one_hot(sem_masks.long(), num_classes=self.nc).permute(0, 3, 1, 2).float()
                if self.overlap:
                    sem_masks[(masks == 0).unsqueeze(1).expand_as(sem_masks)] = 0
                else:
                    bi = batch["batch_idx"].view(-1)
                    for i in range(batch_size):
                        inst = masks[bi == i]
                        if len(inst):
                            sem_masks[i, :, inst.sum(dim=0) == 0] = 0
                loss[4] = self.bcedice_loss(pred_semseg, sem_masks) * self.hyp.box
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()
            if pred_semseg is not None:
                loss[4] += (pred_semseg * 0).sum()
        loss[1] *= self.hyp.box
        return loss * batch_size, loss.detach()

    v8SegmentationLoss.calculate_segmentation_loss = calculate_segmentation_loss
    v8SegmentationLoss.loss = loss_fn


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
