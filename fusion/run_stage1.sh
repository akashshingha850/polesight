#!/usr/bin/env bash
# Stage 1: single-modality controls and early fusion at the published 640 px setting,
# 4 layouts x 3 seeds (seed-major, so a partial sweep is still a balanced comparison).
# Finished runs are skipped, so this is safe to re-run after an interruption.
#   MODEL=yolo26m-seg DEVICE=1 fusion/run_stage1.sh
cd "$(dirname "$0")/.." && source fusion/env.sh && mkdir -p fusion/logs
$PY fusion/train_fused.py --model "$MODEL" --layouts III RRR IRI IRG --seeds 0 1 2 --imgsz 640 \
  --device "${DEVICE:-0}" >> "fusion/logs/stage1_$MODEL.log" 2>&1
