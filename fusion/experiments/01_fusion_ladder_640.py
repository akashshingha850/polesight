"""Fusion ladder at 640 px, mask_ratio 4 (README "Results", "YOLO26m-seg vs YOLO11m-seg").

Stage 1: single-modality controls (III, RRR) and early fusion (IRI, IRG); Stage 2: two-stream mid
fusion (MIDIR) and its R+R control (MIDRR), fp16 AMP, warm-started from Stage 1. Both families.
The yolo11m-seg rows in results/results_yolo11m-seg_640.* were produced on the original machine
(RTX 4500 Ada) with fusion/run_stage{1,2}.sh, which run the same commands.
Score: see score.sh (analyze.py, compare_models.py).
"""
from jobs import SEEDS, fused, mid

JOBS = []
for model in ("yolo11m-seg", "yolo26m-seg"):
    JOBS += [fused(model, layout, s) for s in SEEDS for layout in ("III", "RRR", "IRI", "IRG")]
    JOBS += [mid(model, mode, s) for s in SEEDS for mode in ("IR", "RR")]
