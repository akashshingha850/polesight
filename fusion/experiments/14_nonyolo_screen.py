"""Non-YOLO screen on the unchanged dataset (README "Model screen"; complements 13_model_screen.py).

Packed early-fusion IRI frames at native 1024x128, scored by pycocotools against the
shared native ground truth (fusion/coco_native.py), as the experiment 12 baselines:
    Mask2Former R50 (fusion/mmdet/configs/mask2former_r50_iri.py, .venv-mmdet), 3 seeds
    RF-DETR-Seg Medium and Large (fusion/rfdetr/train.py, .venv-rfdetr), seed 0 as a screen;
    the better size gets seeds 1-2 appended here if it is competitive

    python fusion/run_queue.py fusion/experiments/14_nonyolo_screen.py --gpus 1
"""
from jobs import SEEDS, mmdet, rfdetr

JOBS = [mmdet("mask2former_r50_iri", s) for s in SEEDS]
JOBS += [rfdetr(size, 0) for size in ("medium", "large")]

# Outcome that changes the job list (README "Model screen"): RF-DETR-Seg Medium with the aspect-preserving resize
# scored 1.9 mask / 11.5 box, so Large was stopped and the stock square recipe is run first as the control.
JOBS = [j for j in JOBS if "seg-large" not in j.name]
JOBS.append(rfdetr("medium", 0, square=True))
# The stock square recipe scores 8.3 mask / 28.5 box at 432x432, where one stride-4 mask cell spans 9.5 px of
# the 1024-px frame width; 1008x1008 keeps the width (mask cells ~4 px, as YOLO's stock grid).
# Batch 16 runs out of memory at 1008, so it uses RF-DETR's published 4 x 4 accumulation (same effective batch).
JOBS.append(rfdetr("medium", 0, square=True, resolution=1008, batch=4, accum=4))
# 1008x1008 scores 22.61 mask / 38.27 box on test (24.13 / 39.43 on valid; RF-DETR's own validation mask
# metric reads ~9 and is not comparable), the best single model: seeds 1-2, one per GPU.
JOBS += [rfdetr("medium", s, square=True, resolution=1008, batch=4, accum=4) for s in (1, 2)]
