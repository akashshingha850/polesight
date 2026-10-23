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

    def ready(self) -> bool:
        return all((ROOT / d).exists() for d in self.deps)


def best(model: str, arm: str, imgsz: int, seed: int) -> str:
    """Path of a run's best checkpoint (a dependency for warm-started jobs)."""
    return f"{RUNS}/{model}_{arm}_{imgsz}_s{seed}/train/weights/best.pt"


def fused(model: str, layout: str, seed: int, imgsz: int = 640, mask_ratio: int = 4, *, dice: float = 0.0,
          proto: str = "stock", box_crop: bool = False, cv_fold: int | None = None, bf16: bool = False,
          deps=()) -> Job:
    """One ``train_fused.py`` run (single model, any packed layout)."""
    args = ["fusion/train_fused.py", "--model", model, "--layouts", layout, "--seeds", str(seed), "--imgsz", str(imgsz),
            "--mask-ratio", str(mask_ratio)]
    tag = layout + ("" if mask_ratio == 4 else f"-mr{mask_ratio}")
    if dice:
        args += ["--dice", f"{dice:g}"]
        tag += f"-dice{dice:g}"
    if proto != "stock":
        args += ["--proto", proto]
        tag += f"-{proto}"
    if box_crop:
        args += ["--box-crop"]
        tag += "-bc"
    if cv_fold is not None:
        args += ["--cv-fold", str(cv_fold)]
        tag += f"-cv{cv_fold}"
    if bf16:
        args += ["--bf16"]
        tag += "-bf16"
    return Job(f"{model} {tag} {imgsz} s{seed}", args, tuple(deps))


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
