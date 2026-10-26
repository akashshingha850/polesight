#!/usr/bin/env python3
"""Train the second-stage mask refiner (``refiner.py``) on ground-truth boxes with jitter.

Data: the packed ``IRI`` training frames and the shared native ground truth (``coco_native.gt_dataset``:
the same rows every model is scored against). Every step samples instances, jitters their boxes the way a
detector errs (centre shift and log-normal size changes, scaled to the box), crops and upsamples them, and
fits the soft native mask with BCE + Dice. Crops are flipped left-right at random.

Selection: mean IoU on the valid split with the same jitter (fixed seed), checked every ``--val-every``
steps; the best weights are kept. The test split is not touched here (``refine_eval.py`` scores it).

    python fusion/train_refiner.py --seed 0                # -> fusion/runs_refiner/refiner_w32_st3000_s0/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coco_native as cn  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fusion" / "data"


def load_split(layout: str, split: str, device) -> dict:
    """Frames (F, 2, H, W), and per instance: frame index, class, native xyxy box and binary mask."""
    gt = cn.gt_dataset(DATA / layout / split)
    frames = torch.stack([R.load_frame(DATA / layout / split / "images" / im["file_name"], device) for im in gt["images"]])
    a = gt["annotations"]
    boxes = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in (x["bbox"] for x in a)], np.float32)
    masks = torch.from_numpy(np.stack([mask_utils.decode(x["segmentation"]) for x in a])).to(device)  # (N, H, W) uint8
    return {"frames": frames, "frame": torch.tensor([x["image_id"] for x in a], device=device),
            "cls": np.array([x["category_id"] for x in a]), "boxes": boxes, "masks": masks}


def jitter(boxes: np.ndarray, rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Detector-like box errors: centre shift ~ N(0, 10% of size + 0.5 px), size x exp(N(0, 0.15)) +- 1 px."""
    x0, y0, x1, y1 = boxes.T
    bw, bh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2 + rng.normal(0, 0.10 * bw + 0.5)
    cy = (y0 + y1) / 2 + rng.normal(0, 0.10 * bh + 0.5)
    nw = np.maximum(1.0, bw * np.exp(rng.normal(0, 0.15, len(bw))) + rng.uniform(-1, 1, len(bw)))
    nh = np.maximum(1.0, bh * np.exp(rng.normal(0, 0.15, len(bh))) + rng.uniform(-1, 1, len(bh)))
    out = np.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)
    return np.clip(out, 0, [w, h, w, h]).astype(np.float32)


def batch(d: dict, idx: np.ndarray, rng: np.random.Generator, flip: bool) -> tuple[torch.Tensor, torch.Tensor]:
    h, w = d["masks"].shape[-2:]
    t = torch.as_tensor(idx, device=d["masks"].device)
    x, regions = R.make_inputs(d["frames"][d["frame"][t]], jitter(d["boxes"][idx], rng, h, w), d["cls"][idx])
    y = R.crop_targets(d["masks"][t], regions)
    if flip:  # left-right flip of whole crops (inputs, box plane and targets alike)
        f = torch.as_tensor(rng.random(len(idx)) < 0.5, device=x.device)
        x[f], y[f] = x[f].flip(-1), y[f].flip(-1)
    return x, y


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = logits.sigmoid().flatten(1)
    yt = y.flatten(1)
    dice = 1 - (2 * (p * yt).sum(1) + 1) / (p.sum(1) + yt.sum(1) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()


@torch.no_grad()
def val_iou(model, d: dict, seed: int = 123) -> float:
    """Mean instance IoU at the native frame on jittered GT boxes (fixed jitter), via the paste path."""
    model.eval()
    rng = np.random.default_rng(seed)
    h, w = d["masks"].shape[-2:]
    ious = []
    for s in range(0, len(d["cls"]), 512):
        idx = np.arange(s, min(s + 512, len(d["cls"])))
        t = torch.as_tensor(idx, device=d["masks"].device)
        x, regions = R.make_inputs(d["frames"][d["frame"][t]], jitter(d["boxes"][idx], rng, h, w), d["cls"][idx])
        pm = torch.from_numpy(R.paste(model(x), regions, h, w)).to(d["masks"].device)
        g = d["masks"][t].bool()
        ious += ((pm & g).flatten(1).sum(1) / (pm | g).flatten(1).sum(1).clamp(min=1)).tolist()
    model.train()
    return float(np.mean(ious))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="IRI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=32, help="U-Net base width")
    ap.add_argument("--steps", type=int, default=3000, help="cosine schedule length (8000 overfits: valid IoU peaks at 1500)")
    ap.add_argument("--batch", type=int, default=256, help="instances per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = ROOT / "fusion" / "runs_refiner" / f"refiner_w{a.width}_st{a.steps}_s{a.seed}"
    if (out / "train.json").exists():
        print(f"[skip] {out.name}: already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_split(a.layout, "train", dev), load_split(a.layout, "valid", dev)
    model = R.RefinerUNet(a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    best, log, t0 = -1.0, [], time.time()
    for step in range(a.steps):
        x, y = batch(tr, rng.integers(0, len(tr["cls"]), a.batch), rng, flip=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            iou = val_iou(model, va)
            log.append({"step": step + 1, "loss": loss.item(), "val_iou": iou})
            print(f"step {step + 1:5d}  loss {loss.item():.4f}  val IoU {iou:.4f}  ({time.time() - t0:.0f} s)", flush=True)
            if iou > best:
                best = iou
                torch.save({"width": a.width, "state_dict": model.state_dict()}, out / "best.pt")
    (out / "train.json").write_text(json.dumps({"args": vars(a), "best_val_iou": best, "log": log,
                                                "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                                                "minutes": (time.time() - t0) / 60}, indent=2) + "\n")
    print(f"best val IoU {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
