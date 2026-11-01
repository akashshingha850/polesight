"""Route-grouped cross-validation of the best non-YOLO pipeline: RF-DETR-Seg Medium at 1248 + mask refiner.

Same 5 route folds as experiments 10-11 (build_cv_splits.py), seed 0. Each fold trains RF-DETR on its
training routes, and a refiner on the same routes; both are scored on the held-out routes. RRR is the
range-only control of the same pipeline (detector and refiner), paired on all 1,088 frames.
Batch 2 x accumulation 8 for memory, as in experiment 17.
Run first: build_cv_splits.py, and mmdet/export_coco.py --layout cv/fold<k>/{IRI,RRR}.
Score: see score.sh (cv_coco_eval.py).
"""
from jobs import refiner, rfdetr

JOBS = [refiner(0, layout=layout, cv_fold=k) for layout in ("IRI", "RRR") for k in range(5)]  # ~4 min each
JOBS += [rfdetr("medium", 0, layout, square=True, resolution=1248, batch=2, accum=8, cv_fold=k) for layout in ("IRI", "RRR") for k in range(5)]
