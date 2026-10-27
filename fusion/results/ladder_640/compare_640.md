# Fusion ladder across models @ 640 px

Models: `yolo11m-seg` (seeds [0, 1, 2]), `yolo26m-seg` (seeds [0, 1, 2]). Test split, 109 frames, mask and box mAP50-95 in points, mean ± std over seeds. Same recipe, data encoding and evaluator (`fuse_eval.py`) for every model.

Δ is the seed-mean difference against `yolo11m-seg`. It is unpaired, so read it against the seed std.

## Mask mAP50-95 per arm

| Arm | `yolo11m-seg` | `yolo26m-seg` | Δ yolo26m-seg |
|---|---:|---:|---:|
| III | 9.56 ± 0.12 | 7.29 ± 0.62 | -2.26 |
| RRR | 10.21 ± 0.48 | 9.03 ± 0.38 | -1.18 |
| IRI | 10.41 ± 0.24 | 8.66 ± 0.09 | -1.75 |
| MIDIR | 11.40 ± 0.45 | 9.28 ± 0.26 | -2.12 |
| MIDRR | 10.34 ± 0.09 | 9.01 ± 0.24 | -1.33 |
| late-wbf I+R | 10.96 ± 0.17 | 8.57 ± 0.04 | -2.39 |
| late-wbf R+R (ctrl) | 10.41 ± 0.24 | 8.82 ± 0.26 | -1.59 |
| late-wbf I+I (ctrl) | 9.60 ± 0.11 | 7.37 ± 0.26 | -2.23 |
| late-nms I+R | 10.69 ± 0.44 | 8.96 ± 0.26 | -1.73 |
| late-nms R+R (ctrl) | 10.40 ± 0.45 | 9.43 ± 0.57 | -0.96 |
| late-nms I+I (ctrl) | 9.58 ± 0.22 | 7.84 ± 0.42 | -1.75 |
| late-wbf I+R class-aware (val-tuned) | 10.21 ± 0.20 | 8.82 ± 0.31 | -1.38 |

## Box mAP50-95 per arm

| Arm | `yolo11m-seg` | `yolo26m-seg` | Δ yolo26m-seg |
|---|---:|---:|---:|
| III | 23.55 ± 1.28 | 24.96 ± 1.92 | +1.41 |
| RRR | 26.31 ± 0.42 | 29.26 ± 0.65 | +2.95 |
| IRI | 28.64 ± 0.40 | 29.38 ± 0.33 | +0.74 |
| MIDIR | 28.32 ± 0.54 | 31.26 ± 1.62 | +2.94 |
| MIDRR | 27.19 ± 0.73 | 29.27 ± 0.50 | +2.08 |
| late-wbf I+R | 28.51 ± 0.78 | 31.02 ± 1.23 | +2.51 |
| late-wbf R+R (ctrl) | 27.65 ± 0.25 | 30.54 ± 0.24 | +2.89 |
| late-wbf I+I (ctrl) | 24.91 ± 0.52 | 26.44 ± 0.91 | +1.52 |
| late-nms I+R | 27.29 ± 0.75 | 30.08 ± 0.89 | +2.79 |
| late-nms R+R (ctrl) | 26.70 ± 0.10 | 29.95 ± 0.35 | +3.26 |
| late-nms I+I (ctrl) | 23.55 ± 0.71 | 25.62 ± 0.80 | +2.07 |
| late-wbf I+R class-aware (val-tuned) | 26.89 ± 0.41 | 30.11 ± 0.32 | +3.22 |

## Per class, mask mAP50-95 (seed mean)

| Arm | class | `yolo11m-seg` | `yolo26m-seg` |
|---|---|---:|---:|
| RRR | fence_pole | 8.42 | 5.09 |
| RRR | gantry_sign_pole | 10.60 | 12.09 |
| RRR | light_pole | 13.99 | 12.97 |
| RRR | traffic_pole | 7.82 | 5.96 |
| III | fence_pole | 11.43 | 4.39 |
| III | gantry_sign_pole | 9.90 | 10.44 |
| III | light_pole | 12.82 | 10.85 |
| III | traffic_pole | 4.07 | 3.50 |
| MIDIR | fence_pole | 12.51 | 5.77 |
| MIDIR | gantry_sign_pole | 10.58 | 11.55 |
| MIDIR | light_pole | 15.14 | 13.01 |
| MIDIR | traffic_pole | 7.36 | 6.78 |
| late-wbf I+R | fence_pole | 11.69 | 5.41 |
| late-wbf I+R | gantry_sign_pole | 10.81 | 11.33 |
| late-wbf I+R | light_pole | 14.09 | 12.02 |
| late-wbf I+R | traffic_pole | 7.23 | 5.51 |

## Fusion gains, paired within each model: mask mAP50-95

Seed-mean Δ mask mAP50-95 with a 95% paired-bootstrap CI over test frames (from `analyze.py`).

| A − B | `yolo11m-seg` Δ [95% CI] | `yolo26m-seg` Δ [95% CI] |
|---|---|---|
| IRI − RRR | +0.20 [-0.72, +1.34] | -0.37 [-1.42, +1.11] |
| MIDIR − RRR | +1.19 [+0.47, +1.87] | +0.25 [-0.66, +1.00] |
| MIDIR − MIDRR | +1.05 [+0.44, +1.82] | +0.27 [-0.49, +0.91] |
| MIDRR − RRR | +0.13 [-0.54, +0.75] | -0.02 [-0.73, +0.56] |
| late-wbf I+R − RRR | +0.75 [-0.18, +1.61] | -0.46 [-1.22, +0.41] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.55 [-0.28, +1.41] | -0.25 [-0.94, +0.55] |
| late-nms I+R − RRR | +0.48 [-0.27, +1.30] | -0.07 [-0.81, +0.81] |
| RRR − III | +0.65 [-0.83, +2.03] | +1.73 [+0.39, +3.07] |

## Fusion gains, paired within each model: box mAP50-95

Seed-mean Δ box mAP50-95 with a 95% paired-bootstrap CI over test frames (from `analyze.py`).

| A − B | `yolo11m-seg` Δ [95% CI] | `yolo26m-seg` Δ [95% CI] |
|---|---|---|
| IRI − RRR | +2.33 [+0.90, +3.87] | +0.12 [-1.41, +1.80] |
| MIDIR − RRR | +2.01 [+0.81, +3.21] | +2.00 [+0.88, +3.05] |
| MIDIR − MIDRR | +1.13 [+0.18, +2.25] | +1.98 [+0.94, +3.24] |
| MIDRR − RRR | +0.88 [+0.18, +1.49] | +0.01 [-0.80, +0.75] |
| late-wbf I+R − RRR | +2.20 [+1.01, +3.26] | +1.76 [+0.63, +2.70] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.86 [-0.48, +1.94] | +0.47 [-0.60, +1.63] |
| late-nms I+R − RRR | +0.98 [+0.01, +2.14] | +0.82 [-0.37, +1.93] |
| RRR − III | +2.76 [+0.57, +5.07] | +4.30 [+2.02, +6.81] |
