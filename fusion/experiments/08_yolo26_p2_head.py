"""Stride-2 P2 prototype head on yolo26m-seg (p2_seg26.Proto26P2), README "YOLO26 with the stride-2 head".

IRI, 1024 px, 3 seeds: p2 with stock BCE at mask_ratio 2, and the best yolo11 recipe (p2 + box-cropped
loss + full-resolution targets, mask_ratio 1). The stock-head baseline is 05's yolo26m-seg IRI-mr2.
Score: see score.sh (oracle_eval.py --tag p2head26).
"""
from jobs import SEEDS, fused

JOBS = [fused("yolo26m-seg", "IRI", s, 1024, 2, proto="p2") for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, 1024, 1, proto="p2", box_crop=True) for s in SEEDS]
