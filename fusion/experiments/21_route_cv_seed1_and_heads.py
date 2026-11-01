"""Model-paper P2 GPU work, part 1: the second seed of the RF-DETR route CV, and head ablations part 2.

1. Route CV of RF-DETR-Seg Medium 1248 + refiner (experiment 19) with seed 1, IRI only: the range-only control
   stays at one seed (its gap, -3.8, is far outside seed noise). Score: cv_coco_eval.py --seed 1.
2. Head ablations of the best yolo26m-seg recipe (IRI, 1024 px, mask_ratio 1, box-cropped loss), 3 seeds:
   s2 = the same stride-2 head without the P2 lateral (experiment 06 measured it only on yolo11 at mask_ratio 2).
Score: score.sh 21.
"""
from jobs import SEEDS, fused, refiner, rfdetr

JOBS = [refiner(1, cv_fold=k) for k in range(5)]  # ~4 min each
JOBS += [rfdetr("medium", 1, "IRI", square=True, resolution=1248, batch=2, accum=8, cv_fold=k) for k in range(5)]
JOBS += [fused("yolo26m-seg", "IRI", s, imgsz=1024, mask_ratio=1, proto="s2", box_crop=True) for s in SEEDS]
