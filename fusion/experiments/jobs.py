"""Shared helpers for the experiment job lists in this folder (used by ``fusion/run_queue.py``).

Each experiment file defines ``JOBS``: a list of ``Job``s built with the helpers below, which
spell out the exact ``train_fused.py`` / ``train_mid.py`` command lines that produced the runs in
``fusion/runs/`` (and so the tables in ``fusion/results/``). Run names follow the arm naming of
the training scripts, e.g. ``yolo11m-seg_IRI-mr1-p2-bc_1024_s0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = "fusion/runs"
SEEDS = (0, 1, 2)


@dataclass
class Job:
    name: str
    args: list[str]
    deps: tuple = field(default_factory=tuple)
    interpreter: str | None = None  # e.g. ".venv-mmdet/bin/python"; None = the main .venv

    def ready(self) -> bool:
        return all((ROOT / d).exists() for d in self.deps)


def best(model: str, arm: str, imgsz: int, seed: int) -> str:
    """Path of a run's best checkpoint (a dependency for warm-started jobs)."""
    return f"{RUNS}/{model}_{arm}_{imgsz}_s{seed}/train/weights/best.pt"


def fused(model: str, layout: str, seed: int, imgsz: int = 640, mask_ratio: int = 4, *, dice: float = 0.0,
          proto: str = "stock", box_crop: bool = False, cv_fold: int | None = None, bf16: bool = False,
          proto_width: int = 128, box_crop_grid: int = 48, nm: int = 32, fence_oversample: int = 1, batch: int = 16,
          deps=()) -> Job:
    """One ``train_fused.py`` run (single model, any packed layout).

    ``batch`` is not part of the run name (recorded in eval.json): Ultralytics accumulates gradients to its
    nominal batch of 64, so a smaller batch for a model that does not fit keeps the same optimiser steps.
    """
    args = ["fusion/train_fused.py", "--model", model, "--layouts", layout, "--seeds", str(seed), "--imgsz", str(imgsz),
            "--mask-ratio", str(mask_ratio)]
    tag = layout + ("" if mask_ratio == 4 else f"-mr{mask_ratio}")
    if dice:
        args += ["--dice", f"{dice:g}"]
        tag += f"-dice{dice:g}"
    if proto != "stock":
        args += ["--proto", proto]
        tag += f"-{proto}"
    if proto_width != 128:
        args += ["--proto-width", str(proto_width)]
        tag += f"-w{proto_width}"
    if nm != 32:
        args += ["--nm", str(nm)]
        tag += f"-nm{nm}"
    if box_crop:
        args += ["--box-crop"]
        tag += "-bc"
    if box_crop_grid != 48:
        args += ["--box-crop-grid", str(box_crop_grid)]
        tag += f"-g{box_crop_grid}"
    if fence_oversample != 1:
        args += ["--fence-oversample", str(fence_oversample)]
        tag += f"-fo{fence_oversample}"
    if cv_fold is not None:
        args += ["--cv-fold", str(cv_fold)]
        tag += f"-cv{cv_fold}"
    if bf16:
        args += ["--bf16"]
        tag += "-bf16"
    if batch != 16:
        args += ["--batch", str(batch)]
    return Job(f"{model} {tag} {imgsz} s{seed}", args, tuple(deps))


def mmdet(config: str, seed: int) -> Job:
    """One MMDetection baseline run (fusion/mmdet/train.py) in the separate .venv-mmdet environment."""
    return Job(f"mmdet {config} s{seed}", ["fusion/mmdet/train.py", f"fusion/mmdet/configs/{config}.py", "--seed", str(seed)],
               interpreter=".venv-mmdet/bin/python")


def rfdetr(size: str, seed: int, layout: str = "IRI", square: bool = False, resolution: int | None = None,
           batch: int = 16, accum: int = 1, cv_fold: int | None = None, oof_fold: int | None = None) -> Job:
    """One RF-DETR-Seg run (fusion/rfdetr/train.py) in the separate .venv-rfdetr environment (batch x accum = 16)."""
    args = ["fusion/rfdetr/train.py", "--size", size, "--layout", layout, "--seed", str(seed)]
    args += (["--square"] if square else []) + (["--resolution", str(resolution)] if resolution else [])
    args += ["--batch", str(batch), "--accum", str(accum)] if accum != 1 else []
    args += [] if cv_fold is None else ["--cv-fold", str(cv_fold)]
    args += [] if oof_fold is None else ["--oof-fold", str(oof_fold)]
    cv = ("" if cv_fold is None else f"-cv{cv_fold}") + ("" if oof_fold is None else f"-oof{oof_fold}")
    return Job(f"rfdetr seg-{size}{'-sq' if square else ''}{f'-r{resolution}' if resolution else ''} {layout}{cv} s{seed}", args,
               interpreter=".venv-rfdetr/bin/python")


def maskdino(seed: int, layout: str = "IRI") -> Job:
    """One Mask DINO R50 run (fusion/maskdino/train.py) in the separate .venv-maskdino environment."""
    return Job(f"maskdino r50 {layout} s{seed}", ["fusion/maskdino/train.py", "--layout", layout, "--seed", str(seed)],
               interpreter=".venv-maskdino/bin/python")

def refiner(seed: int, width: int = 32, steps: int = 3000, layout: str = "IRI", cv_fold: int | None = None) -> Job:
    """One second-stage mask refiner (fusion/train_refiner.py) -> fusion/runs_refiner/refiner_w<width>_st<steps>[..]_s<seed>."""
    args = ["fusion/train_refiner.py", "--width", str(width), "--steps", str(steps), "--seed", str(seed), "--layout", layout]
    args += [] if cv_fold is None else ["--cv-fold", str(cv_fold)]
    return Job(f"refiner w{width} st{steps} {layout}{'' if cv_fold is None else f'-cv{cv_fold}'} s{seed}", args)


def mid(model: str, mode: str, seed: int, imgsz: int = 640, mask_ratio: int = 4, *, bf16: bool = False,
        ckpt_aux: bool = False, pool=SEEDS) -> Job:
    """One ``train_mid.py`` two-stream run; waits for the Stage 1 checkpoints it warm-starts from."""
    sfx = "" if mask_ratio == 4 else f"-mr{mask_ratio}"
    partner = pool[(pool.index(seed) + 1) % len(pool)]
    deps = (best(model, "RRR" + sfx, imgsz, seed),
            best(model, "III" + sfx, imgsz, seed) if mode == "IR" else best(model, "RRR" + sfx, imgsz, partner))
    args = ["fusion/train_mid.py", "--model", model, "--modes", mode, "--seeds", str(seed), "--imgsz", str(imgsz),
            "--mask-ratio", str(mask_ratio)]
    if bf16:
        args.append("--bf16")
    if ckpt_aux:
        args.append("--ckpt-aux")
    return Job(f"{model} MID{mode}{sfx}{'-bf16' if bf16 else ''} {imgsz} s{seed}", args, deps)
