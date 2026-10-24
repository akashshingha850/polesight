"""Second seed for the route-grouped cross-validation (README "Route-grouped cross-validation").

Same 20 runs as experiment 10 (yolo26m-seg, 1024 px, mask head x modality, 5 route folds) with
seed 1, under the same protocol: fp16 training; a run whose fp16 training collapses (eval.json
"zero_val_epochs" > 0) is rerun in bf16 and used via cv_eval.py --replace-bf16.
Score: see score.sh (cv_eval.py --seeds 0 1).
"""
from jobs import fused

M = "yolo26m-seg"
BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
STOCK = dict(imgsz=1024, mask_ratio=2)
JOBS = []
for k in range(5):  # best-recipe runs first: the longest jobs
    JOBS += [fused(M, layout, 1, cv_fold=k, **BEST) for layout in ("IRI", "RRR")]
for k in range(5):
    JOBS += [fused(M, layout, 1, cv_fold=k, **STOCK) for layout in ("IRI", "RRR")]

# IRI-mr2 fold 0 diverged in fp16 at epoch 29 (Ultralytics' NaN recovery failed: corrupted last.pt);
# rerun in bf16 under the same protocol. The failed run tree is in fusion/logs/failed/.
JOBS.append(fused(M, "IRI", 1, cv_fold=0, bf16=True, **STOCK))
