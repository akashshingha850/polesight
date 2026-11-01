"""YOLO-seg with stride-2 mask prototypes fed from stride-4 backbone features (P2): common parts.

The step-1 diagnostics (README, "Step 1 diagnostics") showed the stock head is capped by its
stride-4 prototype grid: perfect masks pushed through a stride-4 grid score about what the model
scores (≈15–16 native mask mAP50-95), while a stride-2 grid allows ≈47. This module replaces the
``Proto`` of an Ultralytics ``Segment`` head by ``ProtoP2``:

    P3 (stride 8) --cv1, upsample, cv2--> stride 4   (the stock, COCO-pretrained layers)
                  [+ Conv1x1(P2)]                     (backbone layer 2, stride 4; optional)
                  --ConvTranspose 2x, Conv3x3, Conv1x1--> 32 prototypes at stride 2

``use_p2=False`` keeps the same stride-2 head but without the P2 lateral: the control that shows
whether real stride-4 features matter, or only the finer output grid.

Model families:

    YOLO11 ``Segment`` head    ``ProtoP2``                (this module)
    YOLO26 ``Segment26`` head  ``p2_seg26.Proto26P2``    (multi-scale fusion + semantic branch kept)

Common to both, in this module: ``P2SegModel`` (builds the right prototype module for the head and
captures the P2 feature map in ``_predict_once``), ``StrideAwareSegValidator`` and ``P2SegTrainer``.
P2 is backbone layer 2 (Conv 0 /2, Conv 1 /4, C3k2 2) in both yolo11-seg.yaml and yolo26-seg.yaml.

The P2 feature map is captured in ``P2SegModel._predict_once`` and handed to the head. Ultralytics'
validator hard-codes a prototype stride of 4 (``4 * proto.shape`` and ``s // 4``);
``StrideAwareSegValidator`` reads the stride from the batch instead, so training-time validation
(and so ``best.pt`` selection) scores the stride-2 masks correctly.

Checkpoints pickle these classes by module path, so import this module as ``p2_seg``.
"""

from __future__ import annotations

from copy import copy, deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationTrainer, SegmentationValidator
from ultralytics.nn.modules import Conv, Segment, Segment26
from ultralytics.nn.tasks import SegmentationModel, yaml_model_load
from ultralytics.utils import RANK, ops

import p2_seg26  # noqa: E402  (YOLO26 prototype module; imported by this name so checkpoints unpickle)

P2_LAYER = 2  # last stride-4 backbone layer in yolo11-seg.yaml and yolo26-seg.yaml (Conv 0 /2, Conv 1 /4, C3k2 2)


class ProtoP2(nn.Module):
    def __init__(self, base: nn.Module, c_p2: int, nm: int = 32, c_mid: int = 128, use_p2: bool = True, c_s1: int = 0):
        """``c_s1`` > 0 adds a second 2x stage of that width: prototypes at stride 1 (ablation ``p1``)."""
        super().__init__()
        self.cv1, self.upsample, self.cv2 = base.cv1, base.upsample, base.cv2  # stock layers, stride 8 -> 4
        c_ = base.cv2.conv.out_channels
        self.use_p2 = use_p2
        self.lat = Conv(c_p2, c_, 1) if use_p2 else None
        self.up2 = nn.ConvTranspose2d(c_, c_mid, 2, 2, 0, bias=True)
        self.cv4 = Conv(c_mid, c_mid, 3)
        self.up1 = p2_seg26.s1_stage(c_mid, c_s1)
        self.cv3 = Conv(c_s1 or c_mid, nm)
        self.p2 = None  # set by P2SegModel before the head runs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.upsample(self.cv1(x)))
        if self.use_p2:
            y = y + self.lat(self.p2)
        self.p2 = None
        y = self.cv4(self.up2(y))
        return self.cv3(self.up1(y) if getattr(self, "up1", None) is not None else y)



class P2SegModel(SegmentationModel):
    def __init__(self, cfg="yolo11m-seg.yaml", ch=3, nc=None, verbose=True, use_p2=True, proto_width=128, stride1=0, nm=32):
        if nm != 32:  # number of prototypes: the head's second argument; its coefficient convs then start untrained
            cfg = deepcopy(cfg if isinstance(cfg, dict) else yaml_model_load(cfg))
            cfg["head"][-1][-1][1] = nm
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        head = self.model[-1]
        with torch.no_grad():  # channel width of the P2 layer, read off a dummy forward
            x = torch.zeros(1, ch, 64, 64)
            for m in self.model[: P2_LAYER + 1]:
                x = m(x)
        if type(head) is Segment26:  # YOLO26 (checked first: Segment26 subclasses Segment)
            head.proto = p2_seg26.Proto26P2(head.proto, x.shape[1], head.nm, c_mid=proto_width, use_p2=use_p2, c_s1=stride1)
        elif type(head) is Segment:  # YOLO11
            head.proto = ProtoP2(head.proto, x.shape[1], head.nm, c_mid=proto_width, use_p2=use_p2, c_s1=stride1)
        else:
            raise TypeError(f"no stride-2 prototype module for head {type(head).__name__}")
        head.proto_stride = 1 if stride1 else 2
        self.use_p2 = use_p2

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if not isinstance(getattr(self.model[-1], "proto", None), (ProtoP2, p2_seg26.Proto26P2)):  # parent's stride probe
            return super()._predict_once(x, profile, visualize, embed)
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m is self.model[-1]:
                m.proto.p2 = y[P2_LAYER]
            x = m(x)
            y.append(x if (m.i in self.save or m.i == P2_LAYER) else None)
        return x


class StrideAwareSegValidator(SegmentationValidator):
    """SegmentationValidator that takes the prototype stride from the batch instead of assuming 4."""

    _imgsz = None
    _stride = 4

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        self._imgsz = tuple(batch["img"].shape[2:])
        return batch

    def postprocess(self, preds):
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = DetectionValidator.postprocess(self, preds[0])
        imgsz = list(self._imgsz)
        self._stride = imgsz[0] // proto.shape[2]
        for i, pred in enumerate(preds):
            coefficient = pred.pop("extra")
            pred["masks"] = (
                self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
                if coefficient.shape[0]
                else torch.zeros((0, *(imgsz if self.process is ops.process_mask_native else proto.shape[2:])),
                                 dtype=torch.uint8, device=pred["bboxes"].device)
            )
        return preds

    def _prepare_batch(self, si, batch):
        pb = DetectionValidator._prepare_batch(self, si, batch)
        nl = pb["cls"].shape[0]
        if self.args.overlap_mask:
            masks = batch["masks"][si]
            index = torch.arange(1, nl + 1, device=masks.device).view(nl, 1, 1)
            masks = (masks == index).float()
        else:
            masks = batch["masks"][batch["batch_idx"] == si]
        if nl:
            native = self.process is ops.process_mask_native
            mask_size = [s if native else s // self._stride for s in pb["imgsz"]]
            if masks.shape[1:] != mask_size:
                masks = F.interpolate(masks[None], mask_size, mode="bilinear", align_corners=False)[0].gt_(0.5)
        pb["masks"] = masks
        return pb


class P2SegTrainer(SegmentationTrainer):
    use_p2 = True
    proto_width = 128  # channels of the stride-2 stage (train_fused.py --proto-width)
    stride1 = 0  # channels of the stride-1 stage, 0 = none (train_fused.py --proto p1)
    nm = 32  # number of prototypes (train_fused.py --nm)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = P2SegModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1,
                           use_p2=self.use_p2, proto_width=self.proto_width, stride1=self.stride1, nm=self.nm)
        if weights:
            model.load(weights)  # shape-checked: everything but the new prototype layers
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss"
        return StrideAwareSegValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                       _callbacks=self.callbacks)
