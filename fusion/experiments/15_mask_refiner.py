"""Second-stage mask refiner on detector boxes (README "Mask refiner"; ROADMAP "best model").

A small U-Net re-predicts each instance's mask from an upsampled crop of its box (fusion/refiner.py),
trained on jittered ground-truth boxes of the training split (fusion/train_refiner.py, ~4 min each).
Selection on the valid split (refine_eval.py --split val): the default (width 32, 3000 steps) was fixed
before the test split was scored. Test scoring: score.sh section 15.

    python fusion/run_queue.py fusion/experiments/15_mask_refiner.py --gpus 0
"""
from jobs import SEEDS, refiner

JOBS = [refiner(s) for s in SEEDS]           # the chosen recipe, 3 seeds
JOBS += [refiner(0, width=64)]               # wider U-Net (valid: +0.2 over width 32)
JOBS += [refiner(0, steps=8000)]             # longer schedule (valid IoU peaks at step 1500, then overfits)
