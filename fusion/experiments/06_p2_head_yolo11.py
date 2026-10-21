"""Stride-2 prototype head on yolo11m-seg (README "Stride-2 prototype head"): p2 and its no-P2 control s2.
IRI, 1024 px, mask_ratio 2, stock BCE. Score: see score.sh (oracle_eval.py --tag p2head).
"""
from jobs import SEEDS, fused

JOBS = [fused("yolo11m-seg", "IRI", s, 1024, 2, proto=h) for s in SEEDS for h in ("p2", "s2")]
