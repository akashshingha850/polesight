"""Experiment 24: seeds 1 and 2 of the mask-input refiner of experiment 22 (RESULTS.md "A refiner that sees the detector mask").

The best pipeline (box fusion of six RF-DETR-Seg models + the mask-input refiner, 27.66) rests on one refiner seed.
Same recipe as experiment 22's ``refiner w32 st3000 mask-input s0``: trained on the out-of-fold RF-DETR masks, no test
frame involved. Score: score.sh 24 (gate_eval.py and fusion_gate_eval.py per seed).
"""
from jobs import Job, refiner

OOF = "fusion/runs_rfdetr/rfdetr_seg_medium-sq-r1248_IRI-oof{}_s0/"
DEPS = tuple(OOF.format(k) + "test_dets.json" for k in range(5)) + (OOF.format(0) + "valid_dets.json",)
JOBS = [Job(f"refiner w32 st3000 mask-input s{s}", refiner(s).args + ["--mask-input"], deps=DEPS) for s in (1, 2)]
