#!/usr/bin/env python3
"""Train the two-stream mid-level fusion model (dual_stream.py) and its control.

    IR   main stream = range model (RRR, seed s), aux stream = intensity backbone (III, seed s),
         fed the packed IRI images: main reads channel 1 (range), aux reads channel 0 (intensity)
    RR   control: the same architecture, but the aux stream is the range backbone of a *different*
         seed (RRR, seed s+1) and both streams read range. Separates "two modalities" from
         "twice the parameters, extra epochs and a second range model" (fusion_sota.md section 4).

Both warm-start from their Tier-0 checkpoints (train_fused.py), so the fusion convolutions are
the only new parameters, and both fine-tune with the same recipe: AdamW, lr0 0.0005, 1 warm-up
epoch, 50 epochs, close_mosaic 10, colour augmentation off, batch 16. A fused model has therefore
seen 100 + 50 epochs; compare it against RR (same budget), not only against the 100-epoch rows.

Options beyond the 640-px recipe (each a separate arm, suffix in the run name):

    --mask-ratio k   prototype-target downsampling, as in train_fused.py (suffix -mr<k>); the
                     warm-start checkpoints are the matching -mr<k> single-model runs
    --bf16           bfloat16 instead of float16 autocast (suffix -bf16): same memory, float32
                     range; fixes the fp16 NaN epochs of the 1024-px fine-tunes
    --ckpt-aux       gradient-checkpoint the aux stream (dual_stream.py): numerically identical,
                     ~10 GB less memory (needed for yolo26m-seg at 1024 / mr2 / batch 16)
    --pool           seeds the RR control draws its partner from (default 0 1 2), so one-seed
                     jobs pair the same checkpoints as a full sweep

    python fusion/train_mid.py --modes IR RR --seeds 0 1 2
    python fusion/train_mid.py --model yolo26m-seg --modes IR --seeds 0 --imgsz 1024 --mask-ratio 2 --bf16 --ckpt-aux
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ultralytics import YOLO, settings  # noqa: E402

import dual_stream  # noqa: E402  (must be imported as `dual_stream`: checkpoints pickle it by name)
from train_fused import no_batch_shrink, use_bf16  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fusion" / "data"
RUNS = ROOT / "fusion" / "runs"
N_SEEDS = 3


def best(model: str, layout: str, imgsz: int, seed: int) -> Path:
    return RUNS / f"{model}_{layout}_{imgsz}_s{seed}" / "train" / "weights" / "best.pt"


def run_one(mode: str, seed: int, model: str, imgsz: int, epochs: int, lr0: float, device: str, pool: list[int],
            mask_ratio: int = 4, bf16: bool = False, ckpt_aux: bool = False) -> None:
    sfx = "" if mask_ratio == 4 else f"-mr{mask_ratio}"  # same arm suffix as train_fused.py
    name = f"{model}_MID{mode}{sfx}{'-bf16' if bf16 else ''}_{imgsz}_s{seed}"
    out = RUNS / name
    if (out / "eval.json").exists():
        print(f"[skip] {name}")
        return
    main_ckpt = best(model, "RRR" + sfx, imgsz, seed)
    if mode == "IR":
        aux_ckpt, layout, chans = best(model, "III" + sfx, imgsz, seed), "IRI", (1, 0)
    else:
        aux_ckpt, layout, chans = best(model, "RRR" + sfx, imgsz, pool[(pool.index(seed) + 1) % len(pool)]), "RRR", (0, 1)
    for p in (main_ckpt, aux_ckpt):
        if not p.exists():
            print(f"[wait] {name}: missing {p}")
            return
    dual_stream.DualStreamTrainer.main_ckpt = str(main_ckpt)
    dual_stream.DualStreamTrainer.aux_ckpt = str(aux_ckpt)
    dual_stream.DualStreamTrainer.chans = chans
    dual_stream.DualStreamTrainer.ckpt_aux = ckpt_aux
    data = str(DATA / layout / "data.yaml")
    start = time.time()
    if not (out / "train" / "weights" / "best.pt").exists():
        if bf16:
            use_bf16()
        trainer = dual_stream.DualStreamTrainer(overrides=dict(
            model=f"{model}.yaml", data=data, task="segment", epochs=epochs, patience=epochs, batch=16,
            imgsz=imgsz, seed=seed, deterministic=True, workers=6, cache=True, plots=False, val=True,
            device=device, optimizer="AdamW", lr0=lr0, warmup_epochs=1, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
            mask_ratio=mask_ratio, project=str(out), name="train", exist_ok=True))
        trainer.add_callback("on_train_epoch_start", no_batch_shrink)
        trainer.train()
    train_h = (time.time() - start) / 3600
    w = out / "train" / "weights" / "best.pt"
    val = YOLO(str(w)).val(data=data, split="test", imgsz=imgsz, batch=16, half=False, plots=False,
                           verbose=False, device=device, project=str(out), name="test", exist_ok=True)
    rec = {"run": name, "model": model, "layout": layout, "arm": f"MID{mode}{sfx}{'-bf16' if bf16 else ''}", "mask_ratio": mask_ratio, "bf16": bf16, "imgsz": imgsz, "seed": seed,
           "epochs": epochs, "lr0": lr0, "main_ckpt": str(main_ckpt), "aux_ckpt": str(aux_ckpt),
           "train_hours": round(train_h, 3),
           "box": {"mAP50-95": float(val.box.map), "mAP50": float(val.box.map50)},
           "mask": {"mAP50-95": float(val.seg.map), "mAP50": float(val.seg.map50),
                    "per_class_mAP50-95": [float(x) for x in val.seg.maps]},
           "speed_ms": {k: float(v) for k, v in val.speed.items()}, "weights": str(w)}
    (out / "eval.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {name}: mask mAP50-95={rec['mask']['mAP50-95'] * 100:.2f} ({train_h:.2f} h)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["IR", "RR"], choices=["IR", "RR"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pool", nargs="+", type=int, default=[0, 1, 2],
                    help="seed pool the RR control draws its aux partner from (next seed in the pool), "
                         "so a single-seed job pairs the same checkpoints as the full sweep")
    ap.add_argument("--model", default="yolo11m-seg")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--device", default="0")
    ap.add_argument("--mask-ratio", type=int, default=4)
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast instead of float16 (arm suffix -bf16)")
    ap.add_argument("--ckpt-aux", action="store_true", help="gradient-checkpoint the aux stream (less memory, same result)")
    a = ap.parse_args()
    settings.update({"wandb": False})
    for seed in a.seeds:
        for mode in a.modes:
            run_one(mode, seed, a.model, a.imgsz, a.epochs, a.lr0, a.device, a.pool, a.mask_ratio, a.bf16, a.ckpt_aux)


if __name__ == "__main__":
    main()
