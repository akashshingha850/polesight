#!/usr/bin/env python3
"""Train an RF-DETR-Seg model on the packed PoleSight frames and score it with the shared native COCO evaluation.

Runs in its own environment (``.venv-rfdetr``: rfdetr 1.11.2, Apache-2.0, on the main environment's
torch 2.10 + CUDA 12.8; see fusion/README.md "Reproduce"). Steps:

1. Dataset view ``fusion/data/rfdetr/<layout>/{train,valid,test}``: image symlinks plus
   ``_annotations.coco.json`` copied from ``fusion/data/coco/<layout>/<split>.json``
   (``fusion/mmdet/export_coco.py``: native RLE masks, the same rows every other model trains and is
   scored on). The dataset itself is unchanged.
2. Training with RF-DETR's own recipe (AdamW, EMA, its augmentation, COCO-pretrained weights). One
   change, forced by the 8:1 frames: ``square_resize_div_64=False``. The default squashes each frame to
   a square, which shrinks pole widths 1.4-2.4x; the aspect-preserving resize instead scales the frame
   to 1333x167 (x1.30), the same at every multi-scale step (the 1333-px long-side cap always binds).
   ``scale_jitter=False`` follows from it: the jitter branch takes 552x552 crops of a x4.3 upscaled frame,
   and a batch mixing those with full frames fails in the mask matcher (target masks are not padded to
   the batch shape in rfdetr 1.11.2). Flips and RF-DETR's other augmentation stay on.
3. ``checkpoint_best_total.pth`` scored on the test split by ``coco_native.coco_map`` (pycocotools, segm,
   maxDets 300, native GT), predicting at 168x1344 (x1.31, divisible by patch 12 x 2 windows) with
   threshold 0.001 and up to the model's ``num_select`` detections → ``eval_native.json``.

``--square`` keeps RF-DETR's stock square resize and scale jitter (and predicts at its square resolution), the
control for the aspect-preserving change (run names ``-sq``).

    .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --seed 0 --device 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fusion"))
SPLITS = ("train", "valid", "test")
SHAPE = (168, 1344)  # (h, w) prediction size: x1.31 of 128x1024, both divisible by patch 12 x 2 windows


def dataset_view(layout: str) -> Path:
    """RF-DETR's COCO layout over the existing packed images and COCO ground truth (no copies of images)."""
    out = ROOT / "fusion" / "data" / "rfdetr" / layout
    for split in SPLITS:
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        gt = json.loads((ROOT / "fusion" / "data" / "coco" / layout / f"{split}.json").read_text())
        for im in gt["images"]:
            link = d / im["file_name"]
            if not link.exists():
                link.symlink_to(ROOT / "fusion" / "data" / layout / split / "images" / im["file_name"])
        shutil.copyfile(ROOT / "fusion" / "data" / "coco" / layout / f"{split}.json", d / "_annotations.coco.json")
    return out


def model_class(size: str):
    import rfdetr
    return getattr(rfdetr, {"nano": "RFDETRSegNano", "small": "RFDETRSegSmall", "medium": "RFDETRSegMedium",
                            "large": "RFDETRSegLarge", "xlarge": "RFDETRSegXLarge"}[size])


def evaluate(checkpoint: Path, size: str, layout: str, out: Path, square: bool = False, resolution: int | None = None,
             split: str = "test") -> dict:
    import numpy as np
    import torch
    from PIL import Image

    import coco_native as cn

    res_kw = {"resolution": resolution} if resolution else {}
    model = model_class(size)(pretrain_weights=str(checkpoint), **res_kw)
    split_name, split = split, ROOT / "fusion" / "data" / layout / split
    gt = cn.gt_dataset(split)
    load = lambda im: Image.open(split / "images" / im["file_name"]).convert("RGB")  # noqa: E731
    shape = None if square else SHAPE  # None = the model's square training resolution
    kw = dict(threshold=0.001, shape=shape)
    for im in gt["images"][:5]:  # warm-up outside the timed loop
        model.predict(load(im), **kw)
    dets, t, boxes = [], 0.0, {}
    for im in gt["images"]:
        img = load(im)
        torch.cuda.synchronize()
        t0 = time.time()
        r = model.predict(img, **kw)  # supervision.Detections at the original 1024x128 frame
        torch.cuda.synchronize()
        t += time.time() - t0
        boxes[im["file_name"]] = {"boxes": r.xyxy.tolist(), "cls": r.class_id.tolist(), "conf": r.confidence.tolist()}
        for m, b, s, c in zip(r.mask, r.xyxy, r.confidence, r.class_id):
            dets.append({"image_id": im["id"], "category_id": int(c), "segmentation": cn.rle(np.asarray(m)),
                         "score": float(s), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    res = cn.coco_map(gt, dets)
    params = sum(p.numel() for p in model.model.model.parameters()) / 1e6
    rec = {"split": split_name, "checkpoint": str(checkpoint), "size": size, "shape": shape or "square",  "n_images": len(gt["images"]), "n_dets": len(dets),
           "mask": res["segm"], "box": res.get("bbox"), "ms_per_image": 1000 * t / len(gt["images"]), "params_M": params}
    out.write_text(json.dumps(rec, indent=2) + "\n")
    # the native-frame detections (no masks), for second-stage refiners (fusion/refine_eval.py --dets)
    (out.parent / f"{split_name}_boxes.json").write_text(json.dumps(boxes) + "\n")
    # the scored mask detections, for pooling route folds out of fold (fusion/cv_coco_eval.py)
    (out.parent / f"{split_name}_dets.json").write_text(json.dumps({"images": gt["images"], "dets": dets}) + "\n")
    print(f"{out.parent.name}: mask {res['segm']['mAP50-95'] * 100:.2f} box {res['bbox']['mAP50-95'] * 100:.2f} "
          f"(pycocotools, native GT)")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="medium", choices=["nano", "small", "medium", "large", "xlarge"])
    ap.add_argument("--layout", default="IRI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16, help="images per step; with --accum, RF-DETR's published default is 4 x 4")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = batch x accum)")
    ap.add_argument("--square", action="store_true",
                    help="RF-DETR's stock square resize and scale jitter (control for the aspect-preserving default; name -sq)")
    ap.add_argument("--resolution", type=int, help="square training / prediction side (default: the size's own, e.g. 432; "
                    "name -r<n>); 1008 keeps the 1024-px frame width, divisible by patch 12 x 2 windows")
    ap.add_argument("--oof-fold", type=int, default=None,
                    help="out-of-fold fold of the released training frames (build_oof_splits.py; export_coco.py --layout "
                         "oof/fold<k>/<layout>; name -oof<k>); scored on the fold's held-out training frames")
    ap.add_argument("--score-split", choices=["valid", "test"],
                    help="only score the trained run on this split -> eval_native_<split>.json and <split>_boxes.json")
    ap.add_argument("--cv-fold", type=int, help="train on route fold k (fusion/data/cv/fold<k>, COCO view from "
                    "export_coco.py --layout cv/fold<k>/<layout>; name -cv<k>); scored on the fold's held-out routes")
    ap.add_argument("--work-dir", help="override the run directory (smoke tests only)")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.device)
    name = f"rfdetr_seg_{a.size}{'-sq' if a.square else ''}{f'-r{a.resolution}' if a.resolution else ''}_{a.layout}"
    name += f"{'' if a.cv_fold is None else f'-cv{a.cv_fold}'}{'' if a.oof_fold is None else f'-oof{a.oof_fold}'}_s{a.seed}"
    layout = a.layout if a.cv_fold is None else f"cv/fold{a.cv_fold}/{a.layout}"
    layout = layout if a.oof_fold is None else f"oof/fold{a.oof_fold}/{a.layout}"
    work = Path(a.work_dir) if a.work_dir else ROOT / "fusion" / "runs_rfdetr" / name
    if a.score_split:
        evaluate(work / "checkpoint_best_total.pth", a.size, layout, work / f"eval_native_{a.score_split}.json",
                 square=a.square, resolution=a.resolution, split=a.score_split)
        return
    if (work / "eval_native.json").exists():
        print(f"[skip] {name}: already done")
        return
    work.mkdir(parents=True, exist_ok=True)
    best = work / "checkpoint_best_total.pth"
    resize = {} if a.square else dict(square_resize_div_64=False, scale_jitter=False)
    if not best.exists():
        model_class(a.size)(**({"resolution": a.resolution} if a.resolution else {})).train(
            dataset_dir=str(dataset_view(layout)), output_dir=str(work), epochs=a.epochs, batch_size=a.batch,
            grad_accum_steps=a.accum, seed=a.seed, num_workers=6, tensorboard=False, progress_bar=None, devices=1, **resize)
    evaluate(best, a.size, layout, work / "eval_native.json", square=a.square, resolution=a.resolution)


if __name__ == "__main__":
    main()
