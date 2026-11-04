#!/usr/bin/env bash
# Scoring commands behind every table in fusion/results/, in the order the experiments ran.
# Run from the repository root after the matching experiment's training jobs
# (python fusion/run_queue.py fusion/experiments/<NN>_*.py). Per-image scores are cached in
# fusion/cache/, so re-running a line is cheap. "native" = masks scored at the original 1024x128
# frame (fuse_eval.py); every number in the README from "Mask scoring at native resolution" on
# is native.
#
#   bash fusion/experiments/score.sh            # everything
#   bash fusion/experiments/score.sh 07         # one experiment
set -euo pipefail
cd "$(dirname "$0")/../.." && source fusion/env.sh
only="${1:-}"
run() { [[ -z "$only" || "$1" == "$only" ]] && { shift; echo "+ $*"; "$@"; } || true; }

# 01  fusion ladder at 640 px (Ultralytics' coarse mask grid, as in the first README tables)
run 01 $PY fusion/analyze.py --model yolo11m-seg --imgsz 640
run 01 $PY fusion/analyze.py --model yolo26m-seg --imgsz 640 --layouts III RRR IRI   # IRG seed 2 diverged (README)
run 01 $PY fusion/compare_models.py --models yolo11m-seg yolo26m-seg
run 01 $PY fusion/oracle_eval.py --model yolo26m-seg --cells RRR@640 III@640 IRI@640 MIDIR@640 MIDRR@640

# 02  resolution x mask_ratio grid (range only)
for m in yolo11m-seg yolo26m-seg; do
  run 02 $PY fusion/oracle_eval.py --model $m --cells RRR@640 RRR-mr2@640 RRR@1024 RRR-mr2@1024 \
    --modes coarse native gt --tag resolution_dice/resolution
done

# 03  Dice mask loss; fusion ladder at 1024 / mr2 (fp16 mid fusion)
for m in yolo11m-seg yolo26m-seg; do
  run 03 $PY fusion/oracle_eval.py --model $m --cells RRR-mr2@1024 RRR-mr2-dice1@1024 --modes coarse native gt --tag resolution_dice/dice
done
run 03 $PY fusion/analyze.py --model yolo11m-seg --imgsz 1024 --variant=-mr2 --native --layouts III RRR IRI

# 04  early fusion + Dice; bf16 mid fusion (yolo11)
for m in yolo11m-seg yolo26m-seg; do
  run 04 $PY fusion/oracle_eval.py --model $m --cells RRR-mr2@1024 IRI-mr2@1024 RRR-mr2-dice1@1024 IRI-mr2-dice1@1024 \
    --modes native gt --ref RRR-mr2@1024 --tag resolution_dice/best_vs_RRR-mr2
done
run 04 $PY fusion/oracle_eval.py --model yolo11m-seg --cells RRR-mr2@1024 IRI-mr2@1024 RRR-mr2-dice1@1024 IRI-mr2-dice1@1024 \
  --modes native gt --ref IRI-mr2@1024 --tag resolution_dice/best_vs_IRI-mr2
run 04 $PY fusion/analyze.py --model yolo11m-seg --imgsz 1024 --variant=-mr2 --native --mid-suffix=-bf16 --layouts III RRR IRI

# 05  yolo26m-seg column at 1024 / mr2
run 05 $PY fusion/analyze.py --model yolo26m-seg --imgsz 1024 --variant=-mr2 --native --mid-suffix=-bf16 --layouts III RRR IRI
run 05 $PY fusion/oracle_eval.py --model yolo26m-seg --cells RRR-mr2@1024 IRI-mr2@1024 RRR-mr2-dice1@1024 IRI-mr2-dice1@1024 \
  --modes native gt --ref IRI-mr2@1024 --tag resolution_dice/best_vs_IRI-mr2

# Step-1 mask-head diagnostics on existing checkpoints (no training): needs 03-05
M="native pad1 pad2 gt gt_crop gt_crop_pad2 grid4 grid2 proto rowline tol1 gt_tol1 low gt_low"
for m in yolo11m-seg yolo26m-seg; do
  run diag $PY fusion/oracle_eval.py --model $m --cells IRI-mr2@1024 RRR-mr2@1024 --modes $M --tag diagnostics/diag
done
run diag $PY fusion/oracle_eval.py --model yolo11m-seg --cells IRI-mr2@1024 --modes native sam --tag diagnostics/diag_sam  # needs sam2.1_b.pt

# 06  stride-2 prototype head (yolo11)
run 06 $PY fusion/oracle_eval.py --model yolo11m-seg --cells IRI-mr2@1024 IRI-mr2-s2@1024 IRI-mr2-p2@1024 \
  --modes native gt gt_crop_pad2 proto pad1 pad2 tol1 low --ref IRI-mr2@1024 --tag mask_head/p2head
run 06 $PY fusion/oracle_eval.py --model yolo11m-seg --cells IRI-mr2-s2@1024 IRI-mr2-p2@1024 --modes native \
  --ref IRI-mr2-s2@1024 --tag mask_head/p2head_vs_s2

# 07  box-cropped loss + full-resolution targets on the p2 head (yolo11)
run 07 $PY fusion/oracle_eval.py --model yolo11m-seg --cells IRI-mr2-p2@1024 IRI-mr2-p2-bc@1024 IRI-mr1-p2-bc@1024 IRI-mr2@1024 \
  --modes native gt proto pad1 tol1 low --ref IRI-mr2-p2@1024 --tag mask_head/boxcrop

# 08  stride-2 head on yolo26 (and the cross-family comparison of the best recipes)
run 08 $PY fusion/oracle_eval.py --model yolo26m-seg --cells IRI-mr2@1024 IRI-mr2-p2@1024 IRI-mr1-p2-bc@1024 \
  --modes native gt proto pad1 tol1 low --ref IRI-mr2@1024 --tag mask_head/p2head26
run 08 $PY fusion/oracle_eval.py --model yolo26m-seg --cells IRI-mr2-p2@1024 IRI-mr1-p2-bc@1024 --modes native \
  --ref IRI-mr2-p2@1024 --tag mask_head/p2head26_vs_p2

# 09  metric check against pycocotools, fusion at the best recipe, 5 seeds
run 09 $PY fusion/check_native_coco.py                                    # needs pycocotools (requirements.txt)
for m in yolo11m-seg yolo26m-seg; do
  run 09 $PY fusion/oracle_eval.py --model $m --seeds 0 1 2 3 4 --modes native gt --ref IRI-mr2@1024 --tag mask_head/seeds5 \
    --cells IRI-mr2@1024 IRI-mr1-p2-bc@1024 RRR-mr1-p2-bc@1024
  run 09 $PY fusion/oracle_eval.py --model $m --seeds 0 1 2 3 4 --modes native --ref RRR-mr1-p2-bc@1024 --tag mask_head/fusion_best_recipe \
    --cells RRR-mr1-p2-bc@1024 IRI-mr1-p2-bc@1024
done

# 10  route-grouped cross-validation (run python fusion/build_cv_splits.py before training)
run 10 $PY fusion/cv_eval.py --model yolo26m-seg --arms IRI-mr2 RRR-mr2 IRI-mr1-p2-bc RRR-mr1-p2-bc --replace-bf16 --seeds 0 --tag seed0
run 10 $PY fusion/cv_eval.py --model yolo26m-seg --arms IRI-mr2 RRR-mr2 IRI-mr1-p2-bc RRR-mr1-p2-bc --folds 0 1 4 --tag folds014  # sensitivity: no replaced folds

# 11  second seed for the route CV; the main route-CV table pools both seeds
run 11 $PY fusion/cv_eval.py --model yolo26m-seg --arms IRI-mr2 RRR-mr2 IRI-mr1-p2-bc RRR-mr1-p2-bc --replace-bf16 --seeds 0 1
run 11 $PY fusion/cv_eval.py --model yolo26m-seg --arms IRI-mr2 RRR-mr2 IRI-mr1-p2-bc RRR-mr1-p2-bc --replace-bf16 --seeds 1 --tag seed1

# 12  MMDetection baselines and mask-head ablations, all on pycocotools with native ground truth
Y=""; for m in yolo11m-seg yolo26m-seg; do for arm in IRI-mr2 IRI-mr1-p2-bc; do for s in 0 1 2 3 4; do Y="$Y ${m}_${arm}_1024_s$s"; done; done; done
run 12 $PY fusion/check_native_coco.py --runs $Y --tag baselines/coco_yolo_headline
A=""; for arm in IRI-mr1-p2-w64-bc IRI-mr1-p2-w256-bc; do for s in 0 1 2; do A="$A yolo26m-seg_${arm}_1024_s$s"; done; done
# grid 24: seed 1 is the bf16 rerun of a collapsed fp16 run; grid 96 did not fit 48 GB (README)
A="$A yolo26m-seg_IRI-mr1-p2-bc-g24_1024_s0 yolo26m-seg_IRI-mr1-p2-bc-g24-bf16_1024_s1 yolo26m-seg_IRI-mr1-p2-bc-g24_1024_s2"
run 12 $PY fusion/check_native_coco.py --runs $A --tag baselines/coco_yolo_ablations
run 12 $PY fusion/compare_baselines.py --yolo coco_yolo_headline coco_yolo_ablations   # MMDetection evals come from fusion/mmdet/train.py

# 13-14  Model screen on the unchanged dataset: larger YOLO26 at the best recipe; Mask2Former and RF-DETR-Seg
#        (MMDetection / RF-DETR evals come from their train.py; compare_baselines.py collects them)
run 13 $PY fusion/check_native_coco.py --runs yolo26l-seg_IRI-mr1-p2-bc_1024_s0 yolo26x-seg_IRI-mr1-p2-bc_1024_s0 --tag baselines/coco_yolo_scale
# Test-time ensembles of existing checkpoints (WBF with mask averaging, fuse_eval.py): <name>=<run>+<run>+...
r() { echo "yolo26$1-seg_IRI-mr1-p2-bc_1024_s$2"; }
run 13 $PY fusion/check_native_coco.py --tag baselines/coco_yolo_ensembles \
    --runs "yolo26m-seg_IRI-mr1-p2-bc-ens5_1024_s0=$(r m 0)+$(r m 1)+$(r m 2)+$(r m 3)+$(r m 4)" \
           "yolo26m-seg_IRI-mr1-p2-bc-ens3_1024_s0=$(r m 0)+$(r m 1)+$(r m 2)" \
           "yolo26mlx-seg_IRI-mr1-p2-bc-ens3_1024_s0=$(r m 0)+$(r l 0)+$(r x 0)"
run 13 $PY fusion/check_native_coco.py --tag baselines/coco_yolo_ensembles2 \
    --runs "yolo26m-seg_IRI-mr1-p2-bc-ens3_1024_s1=$(r m 2)+$(r m 3)+$(r m 4)" \
           "yolo26mlx-seg_IRI-mr1-p2-bc-ens7_1024_s0=$(r m 0)+$(r m 1)+$(r m 2)+$(r m 3)+$(r m 4)+$(r l 0)+$(r x 0)" \
           "yolo26mlx-seg_IRI-mr1-p2-bc-ens3_1024_s1=$(r m 1)+$(r l 0)+$(r x 0)"
# Flip test-time augmentation: <run>@flip sees the flipped frames, fused with the unflipped pass
T=(); for s in 0 1 2 3 4; do T+=("yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s$s=$(r m $s)+$(r m $s)@flip"); done
E5=""; for s in 0 1 2 3 4; do E5+="$(r m $s)+$(r m $s)@flip+"; done
run 13 $PY fusion/check_native_coco.py --tag baselines/coco_yolo_tta --runs "${T[@]}" "yolo26m-seg_IRI-mr1-p2-bc-ens5tta_1024_s0=${E5%+}"
E7="$E5"; for m in l x; do E7+="$(r $m 0)+$(r $m 0)@flip+"; done
run 13 $PY fusion/check_native_coco.py --tag baselines/coco_yolo_tta2 --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
run 13 $PY fusion/compare_baselines.py   # default tags: headline, ablations, scale, ensembles(2), tta(2)

# 15  Mask refiner on detector boxes (refine_eval.py): selection on the valid split, then test
for R in fusion/runs_refiner/refiner_w32_st3000_s{0,1,2} fusion/runs_refiner/refiner_w64_st3000_s0 fusion/runs_refiner/refiner_w32_st8000_s0; do
    run 15 $PY fusion/refine_eval.py --refiner $R --split val --runs "$(r m 0)" --tag "refiner/refiner_val_$(basename $R)"
done
run 15 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 --split test --tag refiner/refiner_test \
    --runs $(for s in 0 1 2 3 4; do r m $s; done) "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}" \
    --dets $(for s in 0 1 2; do RF=rfdetr_seg_medium-sq-r1008_IRI_s$s; echo "$RF=fusion/runs_rfdetr/$RF/test_boxes.json"; done)
# RF-DETR-Seg 1008 boxes (3 seeds): its test boxes come from its train.py; the valid split is scored on request
for s in 0 1 2; do
    run 15 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --seed $s --square --resolution 1008 --score-split valid
done
run 15 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 --split val --tag refiner/refiner_val_rfdetr \
    --dets $(for s in 0 1 2; do RF=rfdetr_seg_medium-sq-r1008_IRI_s$s; echo "$RF=fusion/runs_rfdetr/$RF/valid_boxes.json"; done)
for s in 1 2; do
    run 15 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s$s --split test --runs "$(r m 0)" --tag refiner/refiner_test_r$s
done

# 16  Cross-framework box fusion before the refiner (refine_eval.py --fuse): box WBF over RF-DETR-Seg 1008
#     seeds and YOLO runs/ensembles, then the refiner on the fused boxes. A single source is the identity
#     (rf0 reproduces section 15). Combination chosen on the valid split, then the same set scored on test.
RFB() { echo "rf$1=fusion/runs_rfdetr/rfdetr_seg_medium-sq-r1008_IRI_s$1/$2_boxes.json"; }
for sp in val test; do
    b=$([[ $sp == val ]] && echo valid || echo test)
    f16() { local name=$1; shift; run 16 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 \
        --split $sp --fuse $name --tag "box_fusion/fusion_${sp}_$name" "$@"; }
    f16 rf0 --dets $(RFB 0 $b)
    f16 rf3 --dets $(RFB 0 $b) $(RFB 1 $b) $(RFB 2 $b)
    f16 m0 --runs "$(r m 0)"
    f16 ens7tta --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
    f16 rf0_m0 --dets $(RFB 0 $b) --runs "$(r m 0)"
    f16 rf0_ens7tta --dets $(RFB 0 $b) --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
    f16 rf3_ens7tta --dets $(RFB 0 $b) $(RFB 1 $b) $(RFB 2 $b) --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
done
# Refiner box cap (--max-det): k chosen on valid (25-150), then k = 50 / 100 on test
for k in 25 50 100 150; do
    run 16 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 --split val --max-det $k \
        --fuse rf0_k$k --tag box_fusion/fusion_val_rf0_k$k --dets $(RFB 0 valid)
    run 16 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 --split val --max-det $k \
        --fuse rf3_k$k --tag box_fusion/fusion_val_rf3_k$k --dets $(RFB 0 valid) $(RFB 1 valid) $(RFB 2 valid)
done
k16() { local k=$1 name=$2; shift 2; run 16 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 \
    --split test --max-det $k --fuse ${name}_k$k --tag box_fusion/fusion_test_${name}_k$k "$@"; }
for k in 50 100; do
    k16 $k rf0 --dets $(RFB 0 test)
    k16 $k rf3 --dets $(RFB 0 test) $(RFB 1 test) $(RFB 2 test)
    k16 $k rf0_m0 --dets $(RFB 0 test) --runs "$(r m 0)"
done
k16 100 m0 --runs "$(r m 0)"
k16 100 ens7tta --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
k16 100 rf3_ens7tta --dets $(RFB 0 test) $(RFB 1 test) $(RFB 2 test) --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"

# 17  RF-DETR-Seg scale: XLarge 1008 and Medium 1248 (test boxes/eval from train.py; valid on request), then the
#     refiner and box fusion with the 1248 seeds (valid first, then test)
for spec in "xlarge 0 1008" "medium 0 1248" "medium 1 1248" "medium 2 1248"; do set -- $spec
    run 17 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size $1 --seed $2 --square --resolution $3 --score-split valid
done
run 17 $PY fusion/compare_baselines.py
QB() { echo "q$1=fusion/runs_rfdetr/rfdetr_seg_medium-sq-r1248_IRI_s$1/$2_boxes.json"; }
for sp in val test; do
    b=$([[ $sp == val ]] && echo valid || echo test)
    f17() { local name=$1; shift; run 17 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 \
        --split $sp --fuse $name --tag "box_fusion/fusion_${sp}_$name" "$@"; }
    for s in 0 1 2; do f17 r1248_$s --dets $(QB $s $b); done
    f17 q3 --dets $(QB 0 $b) $(QB 1 $b) $(QB 2 $b)
    f17 q0_m0 --dets $(QB 0 $b) --runs "$(r m 0)"
    f17 q3_rf3 --dets $(QB 0 $b) $(QB 1 $b) $(QB 2 $b) $(RFB 0 $b) $(RFB 1 $b) $(RFB 2 $b)
    f17 q3_ens7tta --dets $(QB 0 $b) $(QB 1 $b) $(QB 2 $b) --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
    f17 q3_rf3_ens7tta --dets $(QB 0 $b) $(QB 1 $b) $(QB 2 $b) $(RFB 0 $b) $(RFB 1 $b) $(RFB 2 $b) \
        --runs "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0=${E7%+}"
done

# 18  Mask DINO R50 (fusion/maskdino/train.py writes each seed's eval_native.json; this adds the row to the table)
run 18 $PY fusion/compare_baselines.py --keep-latency  # adds the row; YOLO latencies as measured in 12-17
MD() { echo "md$1=fusion/runs_maskdino/maskdino_r50_IRI_s$1/$2_boxes.json"; }
run 18 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 --split test --tag refiner/refiner_test_maskdino \
    --dets $(MD 0 test) $(MD 1 test) $(MD 2 test)
f18() { local name=$1; shift; run 18 $PY fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000_s0 \
    --split val --fuse $name --tag "box_fusion/fusion_val_$name" "$@"; }
f18 md3 --dets $(MD 0 valid) $(MD 1 valid) $(MD 2 valid)
f18 q3_rf3_md3 --dets $(QB 0 valid) $(QB 1 valid) $(QB 2 valid) $(RFB 0 valid) $(RFB 1 valid) $(RFB 2 valid) $(MD 0 valid) $(MD 1 valid) $(MD 2 valid)
# valid 28.09 vs 28.01 without Mask DINO: a tie, so the cheaper 6-model set stays chosen and test is not scored

# 19  Route-grouped CV of RF-DETR-Seg Medium 1248 + refiner vs YOLO26 best recipe, IRI and RRR (pycocotools, pooled)
for k in 0 1 2 3 4; do for L in IRI RRR; do run 19 $PY fusion/mmdet/export_coco.py --layout cv/fold$k/$L; done; done  # before training
for k in 0 1 2 3 4; do run 19 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --layout IRI --seed 0 --square \
    --resolution 1248 --cv-fold $k --score-split valid; done  # valid masks for the class gate (before cv_coco_eval.py)
for s in 0 1 2; do for sp in valid test; do run 19 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --layout IRI \
    --seed $s --square --resolution 1248 --score-split $sp; done; done  # <split>_dets.json for gate_eval.py
run 19 $PY fusion/cv_coco_eval.py  # -> route_cv/route_cv_rfdetr
run 19 $PY fusion/gate_eval.py              # -> refiner/refiner_gate_r1248
run 19 $PY fusion/route_diagnostics.py      # -> diagnostics/route_shift

# 20  Model-paper P1: IVCNZ baselines at the native frame (after run_queue.py experiments/20_ivcnz_rescore.py),
#     metrics beyond mAP50-95, cost, label audit aid, figures
run 20 $PY fusion/ivcnz_rescore.py                         # -> ivcnz/ivcnz_native
run 20 $PY fusion/metrics_eval.py                          # -> metrics/metrics
run 20 $PY fusion/cost_eval.py --part yolo                 # -> baselines/cost (YOLO rows, refiner)
run 20 .venv-rfdetr/bin/python fusion/cost_eval.py --part rfdetr   # -> baselines/cost (RF-DETR rows)
run 20 $PY fusion/label_audit.py                           # -> diagnostics/label_audit, label_audit_vt7/
run 20 $PY fusion/route_diagnostics.py                     # -> diagnostics/route_shift (released-split section)
run 20 $PY fusion/figures.py                               # -> fusion/figures/

# 21  Route CV of RF-DETR + refiner, seed 1 (IRI); YOLO26 head without the P2 lateral (s2)
for k in 0 1 2 3 4; do run 21 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --layout IRI --seed 1 --square \
    --resolution 1248 --cv-fold $k --score-split valid; done  # valid masks for the class gate
run 21 $PY fusion/cv_coco_eval.py --seed 1   # -> route_cv/route_cv_rfdetr_s1 (YOLO26 seed 1 from experiment 11)

# 22  Head ablations part 2, the head on RTMDet-Ins, fence-pole oversampling, RF-DETR 1488, TTPLA, refiner follow-ups,
#     3D evaluation (before training: build_ttpla.py, build_oof_splits.py + export_coco.py --layout oof/fold<k>/IRI)
H2=""; for arm in mr1-s2-bc mr1-p1-bc mr1-p2-nm16-bc mr1-p2-nm64-bc mr1-p2-bc-fo3; do
    for s in 0 1 2; do H2+=" yolo26m-seg_IRI-${arm}_1024_s$s"; done; done
H2=${H2/mr1-p2-nm64-bc_1024_s2/mr1-p2-nm64-bc-bf16_1024_s2}  # fp16 collapse, bf16 rerun (experiments/22b_ttpla_batch8.py)
run 22 $PY fusion/check_native_coco.py --runs $H2 yolo26m-seg_IRI-mr1-p2_1024_s0 --tag baselines/coco_yolo_heads2
run 22 $PY fusion/compare_baselines.py --keep-latency   # + RTMDet-Ins s2 and RF-DETR 1488 (their train.py evals)
run 22 $PY fusion/ttpla_eval.py                          # -> ttpla/ttpla
run 22 $PY fusion/detgate_eval.py                        # -> refiner/refiner_detgate_r1248
for s in 0 1 2; do for sp in valid test; do run 22 .venv-rfdetr/bin/python fusion/rfdetr/train.py --size medium --layout IRI \
    --seed $s --square --resolution 1008 --score-split $sp; done; done  # 1008 masks for the fusion gate
run 22 $PY fusion/fusion_gate_eval.py                    # -> box_fusion/fusion_gate_q3_rf3
run 22 $PY fusion/gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s0 --tag refiner/refiner_gate_r1248_mi
run 22 $PY fusion/fusion_gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s0 --tag box_fusion/fusion_gate_q3_rf3_mi
run 22 $PY fusion/eval_3d.py                             # -> metrics/eval_3d

# 23  Channel order: RIR against IRI and RRR at the best yolo26m-seg recipe (experiments/23_rir_channel_order.py)
# paired native comparison on seeds 0 and 2 (RIR seed 1 is the bf16 rerun, which oracle_eval cannot substitute);
# all three seeds on pycocotools, as the bf16 substitutions of sections 12 and 22
run 23 $PY fusion/oracle_eval.py --model yolo26m-seg --seeds 0 2 --modes native --ref IRI-mr1-p2-bc@1024 --tag mask_head/channel_order \
    --cells IRI-mr1-p2-bc@1024 RIR-mr1-p2-bc@1024 RRR-mr1-p2-bc@1024
R23=""; for arm in IRI RIR RRR; do for s in 0 1 2; do R23="$R23 yolo26m-seg_${arm}-mr1-p2-bc_1024_s$s"; done; done
R23=${R23/RIR-mr1-p2-bc_1024_s1/RIR-mr1-p2-bc-bf16_1024_s1}
run 23 $PY fusion/check_native_coco.py --runs $R23 --tag mask_head/coco_channel_order

# 24  Seeds 1-2 of the mask-input refiner (experiments/24_mask_input_refiner_seeds.py); seed 0 is section 22
for s in 1 2; do
  run 24 $PY fusion/gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s$s --tag refiner/refiner_gate_r1248_mi_s$s
  run 24 $PY fusion/fusion_gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s$s --tag box_fusion/fusion_gate_q3_rf3_mi_s$s
done

# 25  bf16 rerun of the collapsed fp16 seed 1 of yolo26m-seg RRR-mr2 @ 1024 (experiments/25_rrr_mr2_seed1_bf16.py);
# ladder steps 2 and 3 of docs/improvement_ladder.md re-scored with it in place of the fp16 run
S25="--swap RRR-mr2@1024:1=RRR-mr2-bf16"
run 25 $PY fusion/oracle_eval.py --model yolo26m-seg --modes native --cells RRR@1024 RRR-mr2@1024 $S25 --tag ladder_steps/step2_s1bf16
run 25 $PY fusion/oracle_eval.py --model yolo26m-seg --modes native --cells RRR-mr2@1024 IRI-mr2@1024 $S25 --tag ladder_steps/step3_s1bf16
run 25 $PY fusion/oracle_eval.py --model yolo26m-seg --modes native --cells RRR@640 RRR-mr2@1024 $S25 --tag ladder_steps/steps12_s1bf16

# 26  The ladder under the IVCNZ mask scorer: native, the validator on each run's own grid, and the paper's 160x20 grid (no training)
run 26 $PY fusion/grid_ladder_eval.py

# 27  Audit of the grid scorer: a 1-px move on every test pole, perfect masks on each grid, and the ground-truth path of eval.json (no training)
run 27 $PY fusion/scorer_audit.py
