"""Experiment 25: bf16 rerun of yolo26m-seg RRR-mr2 @ 1024, seed 1 (docs/improvement_ladder.md, ladder rows 2-3).
The fp16 run (yolo26m-seg_RRR-mr2_1024_s1, experiment 02) had a NaN epoch and scored 11.90 native against 15.84 and
16.08 for seeds 0 and 2, which inflates ladder step 3 (early fusion, +1.99) and the RRR cell of figure p3 (14.61).
Rerun in bf16 (``-bf16``), as the collapsed runs of experiments 10-12, 22b and 23.
Score: score.sh 25.
"""
from jobs import fused

JOBS = [fused("yolo26m-seg", "RRR", 1, imgsz=1024, mask_ratio=2, bf16=True)]
