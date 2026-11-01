"""Experiment 22 reruns: TTPLA best recipe at batch 8, and one collapsed fp16 run in bf16.

At batch 16 the box-cropped loss ran out of memory on TTPLA (many long cables per frame; seeds 0 and 2 at epoch 67 of 100,
42 GB in use; the runs are kept in logs/failed/oom_*). Batch 8 keeps the optimiser steps: Ultralytics accumulates
gradients to its nominal batch of 64. Seeds that finished at batch 16 are skipped (their eval.json exists).

nm64 seed 2 collapsed silently under fp16 AMP (validation NaN from epoch 6 on, best checkpoint epoch 1, 10.45 mask):
rerun in bf16 (``-bf16``), as the collapsed runs of experiments 10–12.
"""
from jobs import SEEDS, fused

JOBS = [fused("yolo26m-seg", "TTPLA", s, imgsz=1024, mask_ratio=1, proto="p2", box_crop=True, batch=8) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", 2, imgsz=1024, mask_ratio=1, proto="p2", box_crop=True, nm=64, bf16=True)]
