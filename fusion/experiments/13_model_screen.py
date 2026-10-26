"""Model screen: larger YOLO26 models at the best recipe (README "Model screen"; ROADMAP "best model").

The dataset and splits are unchanged; only the model changes. Seed 0 first, as a screen: a model
that beats yolo26m-seg (18.94 pycocotools / 19.43 native over 5 seeds) gets seeds 1-4 appended here.
    yolo26l-seg, yolo26x-seg: IRI, 1024 px, mask_ratio 1, stride-2 P2 head, box-cropped loss
The non-YOLO screen (Mask2Former in .venv-mmdet, RF-DETR-Seg in .venv-rfdetr) runs on the other
GPU; see the README section for its commands. Scored with check_native_coco.py (score.sh 13).

    python fusion/run_queue.py fusion/experiments/13_model_screen.py --gpus 0
"""
from jobs import fused

BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
# yolo26l-seg uses 40 GB at batch 16; yolo26x-seg cannot fit, so it trains at batch 8 (gradients are still
# accumulated to Ultralytics' nominal batch of 64, so the optimiser steps match; only BatchNorm sees 8 images).
JOBS = [fused("yolo26l-seg", "IRI", 0, **BEST), fused("yolo26x-seg", "IRI", 0, **BEST, batch=8)]
