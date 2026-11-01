"""RTMDet-Ins with the YOLO mask fix: stride-2 prototypes fed from P2 and a box-cropped full-resolution mask loss.

Experiment 22 asks whether the head change that lifts YOLO (``p2_seg.py``, ``mask_loss.enable_box_crop``) transfers to
another prototype-based segmenter. RTMDet-Ins (stock: 8 prototypes at stride 8, Dice loss on ground truth subsampled
every 4th pixel) scores 4.49 mask with 30.2 box on PoleSight, the same coarse-grid failure as YOLO's stock head.

    backbone stage 1 (stride 4) ----------------------------------------------.
    neck P3..P5 -> stock MaskFeatModule fusion + stacked convs (stride 8) -> 2x bilinear + Conv1x1(P2) (stride 4)
                -> ConvTranspose 2x, Conv3x3 (stride 2) -> stock 1x1 projection -> 8 prototypes at stride 2

* ``CSPNeXtPAFPNP2``: the stock neck on backbone stages 2-4, with the stage-1 map passed through as an extra last output
  (same parameter names, so the COCO checkpoint still loads into the neck).
* ``RTMDetInsS2Head``: takes that map off the feature tuple for its mask branch; the detection branch is unchanged.
* Loss: per positive sample, the prototypes and the full-resolution ground-truth mask are both ``roi_align``-sampled on
  the same ``crop_grid`` x ``crop_grid`` points inside its ground-truth box; the dynamic 1x1 convs run on those points
  (with the relative coordinates of the points), and RTMDet's Dice loss compares the two. As YOLO's box-crop loss, this
  never builds a full-frame mask per positive, which at stride 2 would not fit in memory.
* Inference: masks at stride 2, upsampled 2x and cropped to the predicted box (the loss sees only the box, as in YOLO).

Registered with MMDetection's registry on import (``custom_imports`` in ``configs/rtmdet_ins_m_s2_iri.py``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.ops import batched_nms
from mmdet.models.dense_heads.rtmdet_ins_head import MaskFeatModule, RTMDetInsSepBNHead
from mmdet.models.necks import CSPNeXtPAFPN
from mmdet.registry import MODELS
from mmdet.structures.bbox import get_box_tensor, get_box_wh, scale_boxes
from mmdet.utils import reduce_mean
from torchvision.ops import roi_align


@MODELS.register_module()
class CSPNeXtPAFPNP2(CSPNeXtPAFPN):
    """The stock neck on inputs[1:], with inputs[0] (backbone stride 4) appended to its outputs."""

    def forward(self, inputs):
        return (*super().forward(inputs[1:]), inputs[0])


class MaskFeatS2(MaskFeatModule):
    """Stock fusion and convs at stride 8, then stride 4 (+ P2 lateral) and stride 2, then the stock projection."""

    def __init__(self, in_channels, feat_channels, p2_channels, act_cfg, norm_cfg, **kw):
        super().__init__(in_channels, feat_channels, act_cfg=act_cfg, norm_cfg=norm_cfg, **kw)
        self.lat = ConvModule(p2_channels, feat_channels, 1, act_cfg=None, norm_cfg=norm_cfg)
        self.up2 = nn.ConvTranspose2d(feat_channels, feat_channels, 2, 2)
        self.cv = ConvModule(feat_channels, feat_channels, 3, padding=1, act_cfg=act_cfg, norm_cfg=norm_cfg)
        self.p2 = None  # set by RTMDetInsS2Head.forward

    def forward(self, features):
        size = features[0].shape[-2:]
        x = torch.cat([features[0]] + [F.interpolate(f, size=size, mode="bilinear") for f in features[1:self.num_levels]], 1)
        x = self.stacked_convs(self.fusion_conv(x))
        x = F.interpolate(x, size=self.p2.shape[-2:], mode="bilinear", align_corners=False) + self.lat(self.p2)
        self.p2 = None
        return self.projection(self.cv(self.up2(x)))


@MODELS.register_module()
class RTMDetInsS2Head(RTMDetInsSepBNHead):
    def __init__(self, *args, p2_channels: int = 96, mask_stride: int = 2, crop_grid: int = 48, **kw):
        self.p2_channels, self.mask_stride, self.crop_grid = p2_channels, mask_stride, crop_grid
        super().__init__(*args, **kw)

    def _init_layers(self) -> None:
        super()._init_layers()
        self.mask_head = MaskFeatS2(self.in_channels, self.feat_channels, self.p2_channels, act_cfg=self.act_cfg,
                                    norm_cfg=self.norm_cfg, stacked_convs=4, num_levels=len(self.prior_generator.strides),
                                    num_prototypes=self.num_prototypes)

    def forward(self, feats):
        self.mask_head.p2 = feats[-1]
        return super().forward(feats[:-1])

    def _dynamic_mlp(self, feat: torch.Tensor, coord: torch.Tensor, kernels: torch.Tensor, priors: torch.Tensor):
        """Mask logits of each instance at its own points: ``feat`` (n, C, h, w) sampled prototypes, ``coord``
        (n, 2, h, w) the image (x, y) of each point; RTMDet's relative coordinates and dynamic 1x1 convs."""
        n, _, h, w = feat.shape
        rel = (priors[:, :2, None, None] - coord) / (priors[:, 2, None, None, None] * 8)
        x = torch.cat([rel, feat], 1).reshape(1, -1, h, w)
        weights, biases = self.parse_dynamic_params(kernels)
        for i, (wt, b) in enumerate(zip(weights, biases)):
            x = F.conv2d(x, wt, bias=b, groups=n)
            if i < len(weights) - 1:
                x = F.relu(x)
        return x.reshape(n, h, w)

    def _mask_predict_by_feat_single(self, mask_feat, kernels, priors):
        """Full-map logits at the prototype stride (inference)."""
        n = priors.shape[0]
        c, h, w = mask_feat.shape[-3:]
        if n < 1:
            return mask_feat.new_empty((0, h, w))
        s = self.mask_stride
        ys = (torch.arange(h, device=mask_feat.device, dtype=mask_feat.dtype) + 0.5) * s
        xs = (torch.arange(w, device=mask_feat.device, dtype=mask_feat.dtype) + 0.5) * s
        coord = torch.stack(torch.meshgrid(xs, ys, indexing="xy"))[None]  # (1, 2, h, w): x, y pixel centres
        return self._dynamic_mlp(mask_feat.reshape(1, c, h, w).expand(n, -1, -1, -1), coord.expand(n, -1, -1, -1),
                                 kernels, priors)

    def loss_mask_by_feat(self, mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances):
        g, s = self.crop_grid, self.mask_stride
        logits, targets = [], []
        for mask_feat, kernels, sr, gt in zip(mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances):
            if sr.pos_inds.numel() == 0 or gt.masks.numel() == 0:
                continue
            idx = sr.pos_assigned_gt_inds
            box = get_box_tensor(gt.bboxes)[idx].float()
            n = box.shape[0]
            rois = torch.cat([box.new_zeros(n, 1), box / s], 1)
            feat = roi_align(mask_feat[None].float(), rois, (g, g), 1.0, 2, True)
            t = roi_align(gt.masks[:, None].float(), torch.cat([idx[:, None].float(), box], 1), (g, g), 1.0, 2, True)[:, 0]
            step = (box[:, 2:] - box[:, :2]) / g  # bin size (x, y); bins sampled at their centres
            j = torch.arange(g, device=box.device, dtype=box.dtype) + 0.5
            cx = box[:, 0, None] + j[None] * step[:, 0, None]  # (n, g)
            cy = box[:, 1, None] + j[None] * step[:, 1, None]
            coord = torch.stack([cx[:, None, :].expand(n, g, g), cy[:, :, None].expand(n, g, g)], 1)
            logits.append(self._dynamic_mlp(feat, coord, kernels[sr.pos_inds], sr.pos_priors))
            targets.append(t)
        num_pos = reduce_mean(mask_feats.new_tensor([sum(len(t) for t in targets)])).clamp_(min=1).item()
        if not logits:
            return mask_feats.sum() * 0
        return self.loss_mask(torch.cat(logits), torch.cat(targets), weight=None, avg_factor=num_pos)

    def _bbox_mask_post_process(self, results, mask_feat, cfg, rescale=False, with_nms=True, img_meta=None):
        """As the parent, with masks upsampled from the prototype stride and cropped to the box before rescaling."""
        assert with_nms, "with_nms must be True for RTMDet-Ins"
        if hasattr(results, "score_factors"):
            results.scores = results.scores * results.pop("score_factors")
        if cfg.get("min_bbox_size", -1) >= 0:
            w, h = get_box_wh(results.bboxes)
            results = results[(w > cfg.min_bbox_size) & (h > cfg.min_bbox_size)]
        if results.bboxes.numel() > 0:
            det, keep = batched_nms(get_box_tensor(results.bboxes), results.scores, results.labels, cfg.nms)
            results = results[keep]
            results.scores = det[:, -1]
            results = results[:cfg.max_per_img]
            logits = F.interpolate(self._mask_predict_by_feat_single(mask_feat, results.kernels, results.priors)[None],
                                   scale_factor=self.mask_stride, mode="bilinear", align_corners=False)[0]
            b = get_box_tensor(results.bboxes)
            ys = torch.arange(logits.shape[1], device=b.device)[None, :, None] + 0.5
            xs = torch.arange(logits.shape[2], device=b.device)[None, None, :] + 0.5
            inside = ((xs >= b[:, 0, None, None]) & (xs <= b[:, 2, None, None]) & (ys >= b[:, 1, None, None])
                      & (ys <= b[:, 3, None, None]))
            logits = logits.masked_fill(~inside, -1e4)[None]
            if rescale:
                sf = [1 / x for x in img_meta["scale_factor"]]
                results.bboxes = scale_boxes(results.bboxes, sf)
                ori_h, ori_w = img_meta["ori_shape"][:2]
                logits = F.interpolate(logits, size=[math.ceil(logits.shape[-2] * sf[1]), math.ceil(logits.shape[-1] * sf[0])],
                                       mode="bilinear", align_corners=False)[..., :ori_h, :ori_w]
            results.masks = logits.sigmoid()[0] > cfg.mask_thr_binary
        else:
            if rescale:
                results.bboxes = scale_boxes(results.bboxes, [1 / x for x in img_meta["scale_factor"]])
            h, w = img_meta["ori_shape"][:2] if rescale else img_meta["img_shape"][:2]
            results.masks = torch.zeros((results.bboxes.shape[0], h, w), dtype=torch.bool, device=results.bboxes.device)
        return results
