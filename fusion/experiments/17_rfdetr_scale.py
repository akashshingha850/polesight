"""Experiment 17: RF-DETR-Seg beyond Medium at 1008 (README "RF-DETR scale").

Two levers on the best single model (RF-DETR-Seg Medium, stock square resize at 1008, 22.23 ± 0.43), seed 0 each
as a screen, one per GPU; the dataset and recipe are unchanged otherwise.
  - Model: XLarge at 1008 (6 decoder layers instead of 5, 300 queries instead of 200, COCO-pretrained at 624).
    Large is skipped: it has Medium's architecture (backbone, decoder, queries) and differs only in its
    pretraining resolution (504 vs 432), which the 1008 fine-tune overrides.
  - Resolution: Medium at 1248 (1.22x the frame width; mask cells ~3.3 px instead of ~4). 1248 = 52 x 24
    (patch 12 x 2 windows). Batch 2 x accumulation 8 (the same effective batch of 16) for memory.

    python fusion/run_queue.py fusion/experiments/17_rfdetr_scale.py    # both GPUs, one job each
"""
from jobs import rfdetr

JOBS = [rfdetr("xlarge", 0, square=True, resolution=1008, batch=4, accum=4),
        rfdetr("medium", 0, square=True, resolution=1248, batch=2, accum=8)]
# Screen (seed 0; test mask / box, valid mask): XLarge 1008 22.10 / 38.66, valid 24.41 (Medium 1008: 22.23 ± 0.43,
# valid 24.34): the larger model adds nothing. Medium 1248 23.91 / 39.79, valid 25.39: resolution helps -> seeds 1-2.
JOBS += [rfdetr("medium", s, square=True, resolution=1248, batch=2, accum=8) for s in (1, 2)]
