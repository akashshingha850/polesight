#!/usr/bin/env python3
"""Train one model per (layout, seed, imgsz) on the packed datasets.

The recipe is the published baseline's (scripts/train.py with train_default.yaml:
AdamW via optimizer=auto, 100 epochs, batch 16, stock augmentation, seed-controlled,
deterministic) with exactly the changes the research notes call for:

    * data            the packed layout (build_fusion_data.py), not the 16-bit PNG
    * hsv_h/s/v = 0   a packed image has distinct channels, so HSV jitter would remix
                      the modalities (fusion_sota.md 1.3). Applied to every arm,
                      controls included, so augmentation is not a confound.
    * imgsz           640 (as published) or 1024 (native width, fusion_sota.md 1.1)
    * mask_ratio      prototype-mask target downsampling (Ultralytics default 4); a value other
                      than 4 is a separate arm, named ``<layout>-mr<k>`` (e.g. ``RRR-mr2``)
    * dice            optional Dice term in the mask loss (mask_loss.py), arm suffix ``-dice<w>``
    * box_crop        box-cropped mask loss (mask_loss.enable_box_crop), arm suffix ``-bc``: makes
                      full-resolution mask targets (mask_ratio=1) affordable
    * bf16            bfloat16 instead of float16 autocast (arm suffix ``-bf16``); used to rerun the
                      runs whose fp16 training collapsed (``eval.json`` "zero_val_epochs")
    * cv_fold         route-grouped CV fold k (build_cv_splits.py): trains on fold k's train routes,
                      scores on its held-out routes; arm suffix ``-cv<k>``
    * proto_width     channels of the stride-2 prototype stage (default 128), suffix ``-w<n>``
    * box_crop_grid   sampling grid of the box-cropped loss (default 48), suffix ``-g<n>``
    * proto           ``p2``: stride-2 prototypes fed from P2 (p2_seg.py), arm suffix ``-p2``;
                      ``s2``: the same stride-2 head without the P2 lateral (control), ``-s2``

After training, the best checkpoint is scored on the test split with Ultralytics'
own validator and the result is written to <run>/eval.json.

    python fusion/train_fused.py --layouts III RRR IRI IRG --seeds 0 1 2
    python fusion/train_fused.py --layouts III RRR --seeds 0 --imgsz 1024
    python fusion/train_fused.py --model yolo11m-seg --layouts IRI --seeds 0 --imgsz 1024 \
        --mask-ratio 1 --proto p2 --box-crop          # the current best recipe (README)

Experiments run these through fusion/run_queue.py with the job lists in fusion/experiments/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

from ultralytics import YOLO, settings  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mask_loss  # noqa: E402
import p2_seg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fusion" / "data"
RUNS = ROOT / "fusion" / "runs"


PROTO_WIDTH, BOX_CROP_GRID, NM = 128, 48, 32  # defaults of p2_seg's stride-2 stage, mask_loss.enable_box_crop, prototypes
S1_WIDTH = 32  # channels of the stride-1 stage of --proto p1 (narrow: a stride-1 map at 1024x1024 is 16x the stride-4 one)


def arm_name(layout: str, mask_ratio: int = 4, dice: float = 0.0, proto: str = "stock", box_crop: bool = False,
             cv_fold: int | None = None, bf16: bool = False, proto_width: int = PROTO_WIDTH,
             box_crop_grid: int = BOX_CROP_GRID, nm: int = NM, fence_oversample: int = 1) -> str:
    """Arm suffixes, in order: -mr<k> -dice<w> -p2|-s2|-p1 -w<n> -nm<n> -bc -g<n> -fo<k> -cv<k> -bf16 (defaults omitted)."""
    return (layout + ("" if mask_ratio == 4 else f"-mr{mask_ratio}") + (f"-dice{dice:g}" if dice else "")
            + ("" if proto == "stock" else f"-{proto}") + ("" if proto_width == PROTO_WIDTH else f"-w{proto_width}")
            + ("" if nm == NM else f"-nm{nm}") + ("-bc" if box_crop else "") + ("" if box_crop_grid == BOX_CROP_GRID else f"-g{box_crop_grid}")
            + ("" if fence_oversample == 1 else f"-fo{fence_oversample}")
            + ("" if cv_fold is None else f"-cv{cv_fold}") + ("-bf16" if bf16 else ""))


def data_yaml(layout: str, cv_fold: int | None = None) -> Path:
    """The packed dataset of a layout: the released split, or route-grouped CV fold ``cv_fold``."""
    return (DATA / layout if cv_fold is None else DATA / "cv" / f"fold{cv_fold}" / layout) / "data.yaml"


def oversampled_yaml(data: Path, k: int) -> tuple[Path, float]:
    """A copy of ``data`` whose training list repeats every frame with a fence pole (class 0) ``k`` times, and the
    ratio of the new list's length to the old one (the epochs are divided by it, so the optimiser steps match)."""
    d = data.parent
    frames = sorted((d / "train" / "images").glob("*.png"))
    has_fence = lambda f: any(ln.split()[:1] == ["0"] for ln in (d / "train" / "labels" / f"{f.stem}.txt").read_text().splitlines())  # noqa: E731
    lines = [f"./train/images/{f.name}" for f in frames for _ in range(k if has_fence(f) else 1)]
    (d / f"train_fo{k}.txt").write_text("\n".join(lines) + "\n")
    out = d / f"data_fo{k}.yaml"
    out.write_text(data.read_text().replace("train: train/images", f"train: train_fo{k}.txt"))
    return out, len(lines) / len(frames)


def run_name(model: str, layout: str, imgsz: int, seed: int, mask_ratio: int = 4, dice: float = 0.0,
             proto: str = "stock", box_crop: bool = False, cv_fold: int | None = None, bf16: bool = False,
             proto_width: int = PROTO_WIDTH, box_crop_grid: int = BOX_CROP_GRID, nm: int = NM,
             fence_oversample: int = 1) -> str:
    arm = arm_name(layout, mask_ratio, dice, proto, box_crop, cv_fold, bf16, proto_width, box_crop_grid, nm, fence_oversample)
    return f"{model}_{arm}_{imgsz}_s{seed}"


def no_batch_shrink(trainer) -> None:
    """Fail on CUDA OOM instead of letting Ultralytics halve the batch in the first epoch,
    which would silently change the recipe."""
    trainer._oom_retries = 3


def use_bf16() -> None:
    """Train under bfloat16 autocast instead of Ultralytics' float16. Same memory, but float32
    range, so activations cannot overflow (the NaN epochs seen with float16 AMP)."""
    import torch
    import ultralytics.engine.trainer as tr

    tr.autocast = lambda enabled, device="cuda": torch.amp.autocast(device, enabled=enabled, dtype=torch.bfloat16)


def zero_val_epochs(csv: Path) -> int:
    rows = [r.split(",") for r in csv.read_text().splitlines()]
    col = [c.strip() for c in rows[0]].index("metrics/mAP50-95(M)")
    return sum(float(r[col]) == 0.0 for r in rows[1:] if len(r) > col)


def metrics_block(m) -> dict:
    return {
        "mAP50-95": float(m.map),
        "mAP50": float(m.map50),
        "precision": float(m.mp),
        "recall": float(m.mr),
        "per_class_mAP50-95": [float(x) for x in m.maps],
    }


def train_one(model: str, layout: str, imgsz: int, seed: int, epochs: int, batch: int, device: str,
              mask_ratio: int = 4, dice: float = 0.0, proto: str = "stock", box_crop: bool = False,
              cv_fold: int | None = None, bf16: bool = False, proto_width: int = PROTO_WIDTH,
              box_crop_grid: int = BOX_CROP_GRID, nm: int = NM, fence_oversample: int = 1) -> None:
    if (proto_width != PROTO_WIDTH or nm != NM) and proto == "stock":
        raise ValueError("--proto-width and --nm apply to the stride-2 heads (--proto p2 / s2 / p1)")
    if box_crop_grid != BOX_CROP_GRID and not box_crop:
        raise ValueError("--box-crop-grid applies to --box-crop")
    if dice and box_crop:
        raise ValueError("--dice and --box-crop both replace the mask loss; pick one")
    name = run_name(model, layout, imgsz, seed, mask_ratio, dice, proto, box_crop, cv_fold, bf16, proto_width, box_crop_grid, nm,
                    fence_oversample)
    data = data_yaml(layout, cv_fold)
    train_data, ratio = oversampled_yaml(data, fence_oversample) if fence_oversample > 1 else (data, 1.0)
    epochs = round(epochs / ratio)
    out = RUNS / name
    best = out / "train" / "weights" / "best.pt"
    if (out / "eval.json").exists():
        print(f"[skip] {name}: already done")
        return
    start = time.time()
    if not best.exists():
        if dice:
            mask_loss.enable(dice)
        if box_crop:
            mask_loss.enable_box_crop(box_crop_grid)
        if bf16:
            use_bf16()
        yolo = YOLO(str(ROOT / f"{model}.pt"))
        yolo.add_callback("on_train_epoch_start", no_batch_shrink)
        extra = {}
        if proto != "stock":
            p2_seg.P2SegTrainer.use_p2 = proto in ("p2", "p1")
            p2_seg.P2SegTrainer.proto_width = proto_width
            p2_seg.P2SegTrainer.stride1 = S1_WIDTH if proto == "p1" else 0
            p2_seg.P2SegTrainer.nm = nm
            extra["trainer"] = p2_seg.P2SegTrainer
        yolo.train(
            **extra,
            data=str(train_data),
            task="segment",
            epochs=epochs,
            patience=epochs,
            batch=batch,
            imgsz=imgsz,
            seed=seed,
            deterministic=True,
            workers=6,
            cache=True,
            plots=False,
            val=True,
            device=device,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            mask_ratio=mask_ratio,
            project=str(out),
            name="train",
            exist_ok=True,
        )
    train_h = (time.time() - start) / 3600
    val = YOLO(str(best)).val(
        **({} if proto == "stock" else {"validator": p2_seg.StrideAwareSegValidator}),
        data=str(data),
        split="test",
        imgsz=imgsz,
        batch=16,
        half=False,
        plots=False,
        verbose=False,
        device=device,
        project=str(out),
        name="test",
        exist_ok=True,
    )
    record = {
        "run": name,
        "model": model,
        "layout": layout,
        "arm": arm_name(layout, mask_ratio, dice, proto, box_crop),
        "proto": proto,
        "box_crop_loss": box_crop,
        "proto_width": proto_width if proto != "stock" else None,
        "n_prototypes": nm,
        "fence_oversample": fence_oversample,
        "box_crop_grid": box_crop_grid if box_crop else None,
        "cv_fold": cv_fold,
        "bf16": bf16,
        # Epochs whose validation mask mAP is exactly 0: a silent fp16 collapse (a NaN epoch that
        # leaves the model dead while the training loss recovers). Should be 0 for a healthy run.
        "zero_val_epochs": zero_val_epochs(out / "train" / "results.csv"),
        "data": str(data),
        "mask_ratio": mask_ratio,
        "dice_weight": dice,
        "imgsz": imgsz,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "train_hours": round(train_h, 3),
        "box": metrics_block(val.box),
        "mask": metrics_block(val.seg),
        "speed_ms": {k: float(v) for k, v in val.speed.items()},
        "weights": str(best),
    }
    (out / "eval.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {name}: mask mAP50-95={record['mask']['mAP50-95'] * 100:.2f} "
          f"box mAP50-95={record['box']['mAP50-95'] * 100:.2f} ({train_h:.2f} h)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", nargs="+", default=["III", "RRR", "IRI", "IRG"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--model", default="yolo11m-seg")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--mask-ratio", type=int, default=4)
    ap.add_argument("--dice", type=float, default=0.0, help="weight of the Dice term in the mask loss (0 = stock BCE)")
    ap.add_argument("--proto", default="stock", choices=["stock", "p2", "s2", "p1"],
                    help="prototype head (p2_seg.py): p2 = stride 2 + P2 lateral, s2 = without the lateral, p1 = p2 + a stride-1 stage")
    ap.add_argument("--box-crop", action="store_true", help="box-cropped mask loss (mask_loss.enable_box_crop)")
    ap.add_argument("--cv-fold", type=int, default=None, help="route-grouped CV fold (build_cv_splits.py)")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (arm suffix -bf16)")
    ap.add_argument("--proto-width", type=int, default=PROTO_WIDTH, help="channels of the stride-2 prototype stage (-w<n>)")
    ap.add_argument("--box-crop-grid", type=int, default=BOX_CROP_GRID, help="box-crop loss sampling grid (-g<n>)")
    ap.add_argument("--nm", type=int, default=NM, help="number of prototypes of the stride-2 heads (-nm<n>)")
    ap.add_argument("--fence-oversample", type=int, default=1,
                    help="repeat training frames with a fence pole k times, epochs scaled to keep the steps (-fo<k>)")
    a = ap.parse_args()
    settings.update({"wandb": False})
    for seed in a.seeds:
        for layout in a.layouts:
            train_one(a.model, layout, a.imgsz, seed, a.epochs, a.batch, a.device, a.mask_ratio, a.dice, a.proto, a.box_crop, a.cv_fold, a.bf16,
                      a.proto_width, a.box_crop_grid, a.nm, a.fence_oversample)


if __name__ == "__main__":
    main()
