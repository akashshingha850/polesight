"""MMDetection baselines and mask-head ablations (README "Baselines and ablations"; ROADMAP step 3).

Baselines (fusion/mmdet, .venv-mmdet), 3 seeds, packed early-fusion IRI images, native 1024x128:
    Mask R-CNN R50-FPN + PointRend (36 epochs, COCO-pretrained), RTMDet-Ins-m (100 epochs, COCO-pretrained)
Ablations of the best yolo26m-seg recipe (IRI, 1024 px, mask_ratio 1, p2 head, box-cropped loss), 3 seeds:
    stride-2 stage width 64 / 256 (default 128), box-crop sampling grid 24 / 96 (default 48)
All scored with pycocotools against the same native ground truth (score.sh 12).
Run python fusion/mmdet/export_coco.py --layout IRI first (with .venv-mmdet).
"""
from jobs import SEEDS, fused, mmdet

BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
JOBS = [mmdet(c, s) for c in ("pointrend_r50_iri", "rtmdet_ins_m_iri") for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, **BEST, proto_width=w) for w in (64, 256) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, **BEST, box_crop_grid=g) for g in (24, 96) for s in SEEDS]

# Outcomes that change the job list (README "Baselines and ablations"):
# - box-crop grid 96 does not fit 48 GB at batch 16 (OOM at ~42 GB in epoch 1, all 3 seeds; no_batch_shrink
#   stops Ultralytics from halving the batch), so that ablation is reported as infeasible at this recipe;
# - RTMDet-Ins-m was rerun with polygon training annotations (train_poly.json): the RLE file with
#   poly2mask=False gave no ground truth (zero box and mask losses), and batch 16 then ran out of memory,
#   so its config uses batch 8 x 2 gradient accumulation (logs: mmdet_rtmdet_ins_m_iri_s<k>.rerun.log);
# - grid 24 seed 1 collapsed silently in fp16 (72 zero-validation epochs) and is rerun in bf16.
JOBS = [j for j in JOBS if "-g96" not in j.name]
JOBS.append(fused("yolo26m-seg", "IRI", 1, **BEST, box_crop_grid=24, bf16=True))
