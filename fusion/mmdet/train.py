#!/usr/bin/env python3
"""Train one MMDetection baseline (fusion/mmdet/configs) on PoleSight, then score it natively.

Run with the separate MMDetection environment (``.venv-mmdet``: Python 3.10, PyTorch 2.1.2 + CUDA 12.1,
mmcv 2.1.0, mmdet 3.3.0; see fusion/README.md "MMDetection baselines"). The run goes to
``fusion/runs_mmdet/<config>_s<seed>/``; after training, ``eval_native.py`` scores the best
checkpoint on the test split (pycocotools, native-resolution ground truth, maxDets 300) into
``<run>/eval_native.json``. Finished runs (that file exists) are skipped.

    .venv-mmdet/bin/python fusion/mmdet/train.py fusion/mmdet/configs/pointrend_r50_iri.py --seed 0 --device 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, help="override max_epochs (smoke tests only)")
    ap.add_argument("--work-dir", help="override the run directory (smoke tests only)")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.device)
    from mmengine.config import Config
    from mmengine.runner import Runner

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_native

    name = f"{Path(a.config).stem}_s{a.seed}"
    work = Path(a.work_dir) if a.work_dir else ROOT / "fusion" / "runs_mmdet" / name
    if (work / "eval_native.json").exists():
        print(f"[skip] {name}: already done")
        return
    cfg = Config.fromfile(a.config)
    cfg.work_dir = str(work)
    # Seeded; cuDNN not forced deterministic (some mmcv CUDA ops have no deterministic kernel)
    cfg.randomness = dict(seed=a.seed, deterministic=False)
    if a.epochs:
        cfg.train_cfg.max_epochs = a.epochs
        cfg.train_cfg.val_interval = a.epochs
        cfg.default_hooks.checkpoint.interval = a.epochs
    best = sorted(work.glob("best_coco_segm_mAP_epoch_*.pth"))
    if not best:
        Runner.from_cfg(cfg).train()
        best = sorted(work.glob("best_coco_segm_mAP_epoch_*.pth"))
    eval_native.evaluate(a.config, best[-1], work / "eval_native.json")


if __name__ == "__main__":
    main()
