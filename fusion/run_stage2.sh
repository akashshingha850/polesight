#!/usr/bin/env bash
# Stage 2: two-stream mid-level fusion and its R+R control, warm-started from the Stage 1
# checkpoints. Needs RRR and III for every seed. Finished runs are skipped.
#   MODEL=yolo26m-seg DEVICE=1 fusion/run_stage2.sh
cd "$(dirname "$0")/.." && source fusion/env.sh && mkdir -p fusion/logs
$PY fusion/train_mid.py --model "$MODEL" --modes IR RR --seeds 0 1 2 --device "${DEVICE:-0}" \
  >> "fusion/logs/stage2_$MODEL.log" 2>&1
