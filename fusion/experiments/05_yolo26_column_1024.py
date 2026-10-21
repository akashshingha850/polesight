"""Round 4 (README "Round 4: the yolo26m-seg column"): yolo26m-seg III, IRI and bf16 mid fusion at 1024 / mr2.

The yolo26 two-stream model needs the aux stream gradient-checkpointed (--ckpt-aux) to fit
48 GB at batch 16 (numerically identical).
Score: see score.sh (analyze.py --model yolo26m-seg ... --mid-suffix=-bf16).
"""
from jobs import SEEDS, fused, mid

M = "yolo26m-seg"
JOBS = [fused(M, layout, s, 1024, 2) for layout in ("III", "IRI") for s in SEEDS]
JOBS += [mid(M, mode, s, 1024, 2, bf16=True, ckpt_aux=True) for s in SEEDS for mode in ("IR", "RR")]
