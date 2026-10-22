"""Five seeds and fusion at the best recipe (README "Five seeds, fusion at the best recipe"; ROADMAP step 1).

1. Range-only with the best recipe (RRR, mr1, p2, box-crop), both families, seeds 0-2: gives the
   intensity contribution at the best recipe (IRI vs RRR, same head, loss and budget).
2. Seeds 3 and 4 for the headline cells, both families: stock-head IRI-mr2, best-recipe IRI and
   best-recipe RRR, so the headline comparisons use 5 seeds.
Score: see score.sh (oracle_eval.py --tag seeds5 / fusion_best_recipe).
"""
from jobs import fused

BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
JOBS = []
for m in ("yolo11m-seg", "yolo26m-seg"):
    JOBS += [fused(m, "RRR", s, **BEST) for s in (0, 1, 2)]
for s in (3, 4):
    for m in ("yolo11m-seg", "yolo26m-seg"):
        JOBS += [fused(m, "IRI", s, 1024, 2), fused(m, "IRI", s, **BEST), fused(m, "RRR", s, **BEST)]
