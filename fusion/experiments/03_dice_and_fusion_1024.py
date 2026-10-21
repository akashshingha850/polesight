"""Round 2 (README "Round 2 at 1024 px / mask_ratio 2"): Dice mask loss, fusion ladder at 1024 / mr2.

Dice (--dice 1) on range-only for both families; yolo11m-seg III and IRI; fp16 mid fusion
(MIDIR, MIDRR), which hit NaN epochs and was redone in bf16 in 04.
Score: see score.sh (oracle_eval.py --tag dice; analyze.py --variant=-mr2 --native).
"""
from jobs import SEEDS, fused, mid

M = "yolo11m-seg"
JOBS = [fused(M, "III", s, 1024, 2) for s in SEEDS]
JOBS += [fused(m, "RRR", s, 1024, 2, dice=1) for m in ("yolo11m-seg", "yolo26m-seg") for s in SEEDS]
JOBS += [fused(M, "IRI", s, 1024, 2) for s in SEEDS]
JOBS += [mid(M, mode, s, 1024, 2) for s in SEEDS for mode in ("IR", "RR")]
