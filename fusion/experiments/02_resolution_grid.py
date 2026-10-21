"""Range-only resolution x mask_ratio grid (README "Mask scoring at native resolution ...").

RRR at 640 / 1024 px with mask_ratio 4 / 2, both families, 3 seeds (yolo26m-seg RRR @ 640 / mr4
comes from 01). mask_ratio 1 at 1024 px took ~4 h per run with the stock loss and was dropped.
Score: see score.sh (oracle_eval.py --tag resolution / oracle).
"""
from jobs import SEEDS, fused

JOBS = [fused(m, "RRR", s, sz, mr) for m in ("yolo11m-seg", "yolo26m-seg") for sz, mr in ((640, 2), (1024, 4), (1024, 2))
        for s in SEEDS]
JOBS += [fused("yolo11m-seg", "RRR", s, 640, 4) for s in SEEDS]  # yolo11 640 baseline retrained on this machine
