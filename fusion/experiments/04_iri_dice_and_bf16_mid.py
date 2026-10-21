"""Round 3 (README "Round 3 at 1024 px / mask_ratio 2"): early fusion + Dice, bf16 mid fusion (yolo11).
Score: see score.sh (oracle_eval.py --tag best_vs_*; analyze.py ... --mid-suffix=-bf16).
"""
from jobs import SEEDS, fused, mid

JOBS = [fused(m, "IRI", s, 1024, 2, dice=1) for m in ("yolo11m-seg", "yolo26m-seg") for s in SEEDS]
JOBS += [mid("yolo11m-seg", mode, s, 1024, 2, bf16=True) for s in SEEDS for mode in ("IR", "RR")]
