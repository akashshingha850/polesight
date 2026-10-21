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


def arm_name(layout: str, mask_ratio: int = 4, dice: float = 0.0, proto: str = "stock", box_crop: bool = False) -> str:
    return (layout + ("" if mask_ratio == 4 else f"-mr{mask_ratio}") + (f"-dice{dice:g}" if dice else "")
            + ("" if proto == "stock" else f"-{proto}") + ("-bc" if box_crop else ""))


def run_name(model: str, layout: str, imgsz: int, seed: int, mask_ratio: int = 4, dice: float = 0.0,
             proto: str = "stock", box_crop: bool = False) -> str:
    return f"{model}_{arm_name(layout, mask_ratio, dice, proto, box_crop)}_{imgsz}_s{seed}"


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


def metrics_block(m) -> dict:
    return {
        "mAP50-95": float(m.map),
        "mAP50": float(m.map50),
        "precision": float(m.mp),
        "recall": float(m.mr),
        "per_class_mAP50-95": [float(x) for x in m.maps],
    }


def train_one(model: str, layout: str, imgsz: int, seed: int, epochs: int, batch: int, device: str,
              mask_ratio: int = 4, dice: float = 0.0, proto: str = "stock", box_crop: bool = False) -> None:
    if dice and box_crop:
        raise ValueError("--dice and --box-crop both replace the mask loss; pick one")
    name = run_name(model, layout, imgsz, seed, mask_ratio, dice, proto, box_crop)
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
            mask_loss.enable_box_crop()
        yolo = YOLO(str(ROOT / f"{model}.pt"))
        yolo.add_callback("on_train_epoch_start", no_batch_shrink)
        extra = {}
        if proto != "stock":
            p2_seg.P2SegTrainer.use_p2 = proto == "p2"
            extra["trainer"] = p2_seg.P2SegTrainer
        yolo.train(
            **extra,
            data=str(DATA / layout / "data.yaml"),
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
        data=str(DATA / layout / "data.yaml"),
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
    ap.add_argument("--proto", default="stock", choices=["stock", "p2", "s2"], help="prototype head (p2_seg.py)")
    ap.add_argument("--box-crop", action="store_true", help="box-cropped mask loss (mask_loss.enable_box_crop)")
    a = ap.parse_args()
    settings.update({"wandb": False})
    for seed in a.seeds:
        for layout in a.layouts:
            train_one(a.model, layout, a.imgsz, seed, a.epochs, a.batch, a.device, a.mask_ratio, a.dice, a.proto, a.box_crop)


if __name__ == "__main__":
    main()
