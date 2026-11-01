"""Model-paper P2/P3 GPU work, part 2: head ablations, the head on RTMDet-Ins, fence-pole oversampling, RF-DETR 1488.

All on the released split, IRI, scored with pycocotools (score.sh 22). The best yolo26m-seg recipe is IRI, 1024 px,
mask_ratio 1, p2 head, box-cropped loss; each YOLO arm below changes one thing, 3 seeds:

1. RTMDet-Ins-m with the YOLO fix (mmdet/s2_head.py): stride-2 prototypes from P2 + box-cropped full-resolution
   loss, against its stock head (experiment 12: 4.49 mask, 30.2 box).
2. p1: a stride-1 prototype stage (32 channels) on top of the stride-2 one.
3. nm16 / nm64: number of prototypes (default 32); the coefficient convs then start untrained.
4. mask_ratio 1 without the box-cropped loss (stock Ultralytics loss on full-resolution targets), seed 0 only: it is
   the cost argument for the box-cropped loss (yolo11 needed ~300 s/epoch at 45 GB). Batch 8: Ultralytics
   accumulates to its nominal batch of 64, so the optimiser steps are the same.
5. fo3: training frames with a fence pole repeated 3 times (epochs scaled to keep the optimiser steps), the
   route-shift remedy that needs no new data; fence poles are the weakest class and 70 of 95 test fence poles are vt7's.
6. P3: RF-DETR-Seg Medium at 1488², seed 0, batch 1 x accumulation 16 (1248² needed 2 x 8).
7. P3, a second dataset: TTPLA power lines and towers (build_ttpla.py, 1024x576 RGB, cables ~3 px thick), yolo26m-seg
   stock head at mask_ratio 2 against the best recipe, 1024 px, 3 seeds. Same training settings as PoleSight
   (including no HSV jitter), so only the head and the loss differ between the two arms.
8. Out-of-fold RF-DETR-Seg 1248² on the released training frames (build_oof_splits.py, 5 random folds, seed 0): the
   detector masks a refiner with a mask input trains on (train_refiner.py --mask-input; no test frame is involved).
"""
from jobs import SEEDS, Job, fused, mmdet, refiner, rfdetr

BEST = dict(imgsz=1024, mask_ratio=1, proto="p2", box_crop=True)
JOBS = [mmdet("rtmdet_ins_m_s2_iri", s) for s in SEEDS]
JOBS += [rfdetr("medium", 0, "IRI", square=True, resolution=1248, batch=2, accum=8, oof_fold=k) for k in range(5)]
JOBS += [fused("yolo26m-seg", "TTPLA", s, **arm) for arm in (dict(imgsz=1024, mask_ratio=2), BEST) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, imgsz=1024, mask_ratio=1, proto="p1", box_crop=True) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, **BEST, nm=n) for n in (16, 64) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", s, **BEST, fence_oversample=3) for s in SEEDS]
JOBS += [fused("yolo26m-seg", "IRI", 0, imgsz=1024, mask_ratio=1, proto="p2", batch=8)]
JOBS += [rfdetr("medium", 0, "IRI", square=True, resolution=1488, batch=1, accum=16)]

# The mask-input refiner, once the out-of-fold detectors exist: valid predictions of fold 0 (checkpoint selection),
# then the refiner (score: gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s0, score.sh 22)
OOF = "fusion/runs_rfdetr/rfdetr_seg_medium-sq-r1248_IRI-oof{}_s0/"
JOBS.append(Job("rfdetr oof0 valid predictions", ["fusion/rfdetr/train.py", "--size", "medium", "--seed", "0", "--square",
                "--resolution", "1248", "--oof-fold", "0", "--score-split", "valid"],
                deps=(OOF.format(0) + "eval_native.json",), interpreter=".venv-rfdetr/bin/python"))
mi = refiner(0)
JOBS.append(Job("refiner w32 st3000 mask-input s0", mi.args + ["--mask-input"],
                deps=tuple(OOF.format(k) + "test_dets.json" for k in range(5)) + (OOF.format(0) + "valid_dets.json",)))
