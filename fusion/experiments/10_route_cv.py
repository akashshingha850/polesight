"""Route-grouped cross-validation (README "Route-grouped cross-validation"; ROADMAP step 2).

yolo26m-seg, 1024 px, one seed (0) per fold, 5 folds (build_cv_splits.py), a 2x2 design:
mask head {stock (mr2), best recipe (p2 + mr1 + box-crop)} x modality {RRR, IRI}. Out-of-fold
predictions score all 1,088 frames once, so the two claims (the mask-head gain; intensity helping
fence poles beyond route vt7) are tested on paired data from every route.
Run python fusion/build_cv_splits.py first. Score: see score.sh (cv_eval.py).
"""
from jobs import fused

M = "yolo26m-seg"
BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
STOCK = dict(imgsz=1024, mask_ratio=2)
JOBS = []
for k in range(5):  # best-recipe runs first: the longest jobs
    JOBS += [fused(M, layout, 0, cv_fold=k, **BEST) for layout in ("IRI", "RRR")]
for k in range(5):
    JOBS += [fused(M, layout, 0, cv_fold=k, **STOCK) for layout in ("IRI", "RRR")]

# Two fp16 runs collapsed silently (a NaN epoch, then validation mask mAP exactly 0 for the rest of
# training: RRR-mr1-p2-bc-cv3 from epoch 33, RRR-mr2-cv2 from epoch 12). They are rerun in bf16
# (precision only, same recipe); cv_eval.py --replace-bf16 uses the bf16 run for those folds.
JOBS += [fused(M, "RRR", 0, cv_fold=3, bf16=True, **BEST), fused(M, "RRR", 0, cv_fold=2, bf16=True, **STOCK)]
