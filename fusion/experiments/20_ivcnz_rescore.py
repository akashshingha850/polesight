"""Experiment 20: the IVCNZ 2026 baselines re-scored at the native frame (RESULTS.md "IVCNZ baselines at the native frame").

The IVCNZ paper reports mask mAP50-95 on Ultralytics' imgsz/4 grid (best 11.93). Its checkpoints were not kept, so all
15 models (n/s/m/l/x of each family) are retrained with the paper's own wrapper and recipe (``scripts/train.py``, stock
defaults, 640 px, seed 0, the 16-bit renderings read by Ultralytics' loader) on intensity and on range, at batch 16 for
every model (the paper halved it for YOLOv8-l/x, YOLO11-l/x and YOLO26-m/l/x):
``fusion/configs/ivcnz_{intensity,range}.yaml`` differ from ``configs/train_*.yaml`` only in ``project`` and
``variants``. ``fusion/ivcnz_rescore.py`` then scores each checkpoint on the grid, at the native frame and with
pycocotools. One job per family and rendering, one per GPU.

    python fusion/run_queue.py fusion/experiments/20_ivcnz_rescore.py
"""
from jobs import Job

JOBS = [Job(f"ivcnz_{fam}_{m}", ["scripts/train.py", "--config", f"fusion/configs/ivcnz_{m}.yaml", fam])
        for m in ("intensity", "range") for fam in ("yolov8", "yolo11", "yolo26")]
