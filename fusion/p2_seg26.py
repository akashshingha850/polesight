"""Stride-2 prototypes fed from P2 for the YOLO26 ``Segment26`` head (``Proto26P2``).

YOLO26's ``Proto26`` differs from YOLO11's ``Proto``: it first fuses P3, P4 and P5 into one
stride-8 feature (``feat_refine`` 1x1 convs, nearest upsampling, sum, ``feat_fuse`` 3x3 conv),
then runs the shared ``Proto`` layers (``cv1``, 2x ``upsample``, ``cv2``, ``cv3``) to stride-4
prototypes. While training it also returns a semantic-segmentation map from the fused stride-8
feature (``semseg``), which the loss compares with stride-8 nearest-downsampled class masks.

``Proto26P2`` keeps all of that, COCO-pretrained, and changes only the end of the prototype path,
exactly as ``p2_seg.ProtoP2`` does for YOLO11:

    fused P3..P5 (stride 8) --feat_fuse, cv1, upsample, cv2--> stride 4   (stock layers)
                            [+ Conv1x1(P2)]                                (optional lateral)
                            --ConvTranspose 2x, Conv3x3, Conv1x1--> 32 prototypes at stride 2

The semantic branch is left exactly as in the stock head (same input, same stride, same loss), so
a comparison with the stock YOLO26 model isolates the prototype change.

Built by ``p2_seg.P2SegModel`` when the model's head is a ``Segment26``; the P2 feature map is
handed over in ``P2SegModel._predict_once``. Checkpoints pickle this class by module path, so
import this module as ``p2_seg26``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv


def s1_stage(c_in: int, c_out: int) -> nn.Module | None:
    """Stride 2 -> 1 (ablation ``p1``): ConvTranspose 2x and Conv3x3; None when ``c_out`` is 0 (the stride-2 head)."""
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 2, 2, 0, bias=True), Conv(c_out, c_out, 3)) if c_out else None


class Proto26P2(nn.Module):
    def __init__(self, base: nn.Module, c_p2: int, nm: int = 32, c_mid: int = 128, use_p2: bool = True, c_s1: int = 0):
        """Wrap a stock ``Proto26`` ``base``; ``c_p2`` is the channel width of the P2 feature map; ``c_s1`` > 0 adds
        a stride-1 stage of that width (``s1_stage``)."""
        super().__init__()
        # Stock, COCO-pretrained layers (same attribute names, so ``model.load`` transfers them)
        self.feat_refine, self.feat_fuse, self.semseg = base.feat_refine, base.feat_fuse, base.semseg
        self.cv1, self.upsample, self.cv2 = base.cv1, base.upsample, base.cv2
        c_ = base.cv2.conv.out_channels
        # New layers: P2 lateral and the stride-4 -> stride-2 stage
        self.use_p2 = use_p2
        self.lat = Conv(c_p2, c_, 1) if use_p2 else None
        self.up2 = nn.ConvTranspose2d(c_, c_mid, 2, 2, 0, bias=True)
        self.cv4 = Conv(c_mid, c_mid, 3)
        self.up1 = s1_stage(c_mid, c_s1)
        self.cv3 = Conv(c_s1 or c_mid, nm)
        self.p2 = None  # set by P2SegModel before the head runs

    def forward(self, x: list[torch.Tensor], return_semseg: bool = True):
        feat = x[0]  # same multi-scale fusion as Proto26.forward
        for i, f in enumerate(self.feat_refine):
            feat = feat + F.interpolate(f(x[i + 1]), size=feat.shape[2:], mode="nearest")
        y = self.cv2(self.upsample(self.cv1(self.feat_fuse(feat))))  # stride 4
        if self.use_p2:
            y = y + self.lat(self.p2)
        self.p2 = None
        p = self.cv4(self.up2(y))  # stride 2
        if getattr(self, "up1", None) is not None:  # stride 1 (older checkpoints have no up1)
            p = self.up1(p)
        p = self.cv3(p)
        if self.training and return_semseg and self.semseg is not None:
            return p, self.semseg(feat)
        return p

    def fuse(self):
        """As ``Proto26.fuse``: the semantic branch is training-only."""
        self.semseg = None
