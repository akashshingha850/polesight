"""Second-stage mask refiner: a small U-Net on upsampled box crops (README "Mask refiner").

The detector's boxes are good (box mAP ≈ 33) while its masks lose most of the points (a perfect-mask
oracle on the same detections scores ≈ 59, README "Step 1 diagnostics"). The refiner re-predicts each
instance's mask from the image alone, at a higher resolution than the frame:

    box (native xyxy) --pad 20% + 3 px--> crop region --bilinear--> 96x96 input
        channels: I, R (the packed IRI frame), a plane marking the box, one plane per class
    U-Net (4 levels) --> 96x96 logits --bilinear--> crop region at native resolution --> > 0 --> mask

Training uses ground-truth boxes with random jitter (size, offset), so it needs no detector outputs on
the training split (no out-of-fold detector runs); at test time it is applied to any detector's boxes.
Shared by ``train_refiner.py`` (training) and ``refine_eval.py`` (scoring).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP = 96  # side of the refiner's input and output (pixels)
PAD_FRAC, PAD_PX = 0.20, 3.0  # context around the box, per side: 20% of its size plus 3 px
NUM_CLASSES = 4
IN_CH = 2 + 1 + NUM_CLASSES  # I, R, box plane, class planes


def crop_region(box: np.ndarray, h: int, w: int) -> tuple[int, int, int, int]:
    """Integer crop region (x0, y0, x1, y1), exclusive end, around a native xyxy box, clipped to the frame."""
    x0, y0, x1, y1 = (float(v) for v in box)
    px, py = PAD_FRAC * (x1 - x0) + PAD_PX, PAD_FRAC * (y1 - y0) + PAD_PX
    rx0, ry0 = max(0, int(np.floor(x0 - px))), max(0, int(np.floor(y0 - py)))
    rx1, ry1 = min(w, int(np.ceil(x1 + px))), min(h, int(np.ceil(y1 + py)))
    return rx0, ry0, max(rx1, rx0 + 1), max(ry1, ry0 + 1)


def make_inputs(img: torch.Tensor, boxes: np.ndarray, classes: np.ndarray,
                det_masks: torch.Tensor | None = None) -> tuple[torch.Tensor, list]:
    """Refiner inputs for the boxes of one frame.

    ``img``: (2, H, W) float tensor (I, R in [0, 1]) on the target device, or (N, 2, H, W) with one frame
    per box (batched training over many frames). Returns (N, IN_CH, CROP, CROP)
    and the crop regions. Crops are sampled with ``roi_align``-style bilinear grids, so a region narrower
    than CROP is upsampled (a 5-px shaft becomes ~40 px wide). ``det_masks`` (N, H, W), the detector's own mask of
    each box, adds one more channel, resampled like the targets (the mask-input refiner, ``train_refiner.py --mask-input``).
    """
    h, w = img.shape[-2:]
    regions = [crop_region(b, h, w) for b in boxes]
    if not regions:
        return img.new_zeros((0, IN_CH, CROP, CROP)), regions
    r = torch.tensor(regions, dtype=torch.float32, device=img.device)
    # grid over each region, pixel centres, normalised to [-1, 1] of the frame (align_corners=False)
    t = (torch.arange(CROP, device=img.device, dtype=torch.float32) + 0.5) / CROP
    gx = (r[:, 0:1] + t[None] * (r[:, 2:3] - r[:, 0:1])) / w * 2 - 1  # (N, CROP)
    gy = (r[:, 1:2] + t[None] * (r[:, 3:4] - r[:, 1:2])) / h * 2 - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)  # (N, CROP, CROP, 2)
    frames = img if img.dim() == 4 else img[None].expand(len(regions), -1, -1, -1)
    x = F.grid_sample(frames, grid, mode="bilinear", align_corners=False)
    # box plane: 1 inside the (unpadded) box, in crop coordinates
    b = torch.as_tensor(np.asarray(boxes, np.float32), device=img.device)
    px = r[:, 0:1] + t[None] * (r[:, 2:3] - r[:, 0:1])
    py = r[:, 1:2] + t[None] * (r[:, 3:4] - r[:, 1:2])
    inx = (px >= b[:, 0:1]) & (px <= b[:, 2:3])
    iny = (py >= b[:, 1:2]) & (py <= b[:, 3:4])
    box_plane = (iny[:, :, None] & inx[:, None, :]).float()[:, None]
    cls = F.one_hot(torch.as_tensor(np.asarray(classes), device=img.device).long(), NUM_CLASSES).float()
    cls_planes = cls[:, :, None, None].expand(-1, -1, CROP, CROP)
    extra = [] if det_masks is None else [crop_targets(det_masks, regions)]
    return torch.cat([x, box_plane, cls_planes, *extra], 1), regions


def crop_targets(mask: torch.Tensor, regions: list) -> torch.Tensor:
    """Soft targets: each instance's native binary mask resampled to its CROP x CROP region (bilinear)."""
    h, w = mask.shape[-2:]
    r = torch.tensor(regions, dtype=torch.float32, device=mask.device)
    t = (torch.arange(CROP, device=mask.device, dtype=torch.float32) + 0.5) / CROP
    gx = (r[:, 0:1] + t[None] * (r[:, 2:3] - r[:, 0:1])) / w * 2 - 1
    gy = (r[:, 1:2] + t[None] * (r[:, 3:4] - r[:, 1:2])) / h * 2 - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)
    return F.grid_sample(mask[:, None].float(), grid, mode="bilinear", align_corners=False)


def paste(logits: torch.Tensor, regions: list, h: int, w: int) -> np.ndarray:
    """Native-frame binary masks (N, h, w) from refiner logits (N, 1, CROP, CROP) and their regions."""
    out = np.zeros((len(regions), h, w), bool)
    for k, (x0, y0, x1, y1) in enumerate(regions):
        m = F.interpolate(logits[k:k + 1], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0, 0]
        out[k, y0:y1, x0:x1] = (m > 0).cpu().numpy()
    return out


def _block(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(inplace=True))


class RefinerUNet(nn.Module):
    """4-level U-Net, widths w, 2w, 4w, 8w (≈ 1.9 M parameters at w = 32); 96 -> 12 at the bottom."""

    def __init__(self, width: int = 32, in_ch: int = IN_CH):
        super().__init__()
        c = [width, 2 * width, 4 * width, 8 * width]
        self.enc = nn.ModuleList([_block(in_ch, c[0]), _block(c[0], c[1]), _block(c[1], c[2]), _block(c[2], c[3])])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(3)])
        self.dec = nn.ModuleList([_block(2 * c[i], c[i]) for i in range(3)])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in (2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def load_frame(path, device) -> torch.Tensor:
    """(2, H, W) float tensor of the I and R channels of a packed IRI frame (channels I, R, I)."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return torch.from_numpy(im[..., :2].transpose(2, 0, 1).copy()).to(device).float() / 255.0
