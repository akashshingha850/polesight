"""Experiment 18: Mask DINO R50 on the unchanged dataset (RESULTS.md "Mask DINO"; completes the non-YOLO screen).

Mask DINO (Li et al., CVPR 2023), official code, COCO instance checkpoint (46.1 mask AP), the same recipe changes as
the Mask2Former R50 baseline (native 1024x128, flip only, 100 epochs, lr x0.1 at 80 / 95), scored by pycocotools on
the shared native ground truth. Three seeds, as Mask2Former; one job per GPU.

    python fusion/run_queue.py fusion/experiments/18_maskdino.py
"""
from jobs import SEEDS, maskdino

JOBS = [maskdino(s) for s in SEEDS]
