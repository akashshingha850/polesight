# Fusion ladder across models @ 640 px

Models: `yolo11m-seg` (seeds [0, 1, 2]), `yolo26m-seg` (seeds [0, 1, 2]). Test split, 109 frames, mask and box mAP50-95 in points, mean ± std over seeds. Same recipe, data encoding and evaluator (`fuse_eval.py`) for every model.

Δ is the seed-mean difference against `yolo11m-seg`. It is unpaired, so read it against the seed std.

## Mask mAP50-95 per arm

| Arm | `yolo11m-seg` | `yolo26m-seg` | Δ yolo26m-seg |
|---|---:|---:|---:|
| III | 9.83 ± 0.33 | 7.29 ± 0.62 | -2.53 |
| RRR | 10.03 ± 0.27 | 9.03 ± 0.38 | -1.01 |
| IRI | 10.64 ± 0.68 | 8.66 ± 0.09 | -1.98 |
| MIDIR | 11.39 ± 0.42 | 9.28 ± 0.26 | -2.11 |
| MIDRR | 10.61 ± 0.38 | 9.01 ± 0.24 | -1.59 |
| late-wbf I+R | 10.65 ± 0.43 | 8.57 ± 0.04 | -2.08 |
| late-wbf R+R (ctrl) | 10.02 ± 0.08 | 8.82 ± 0.26 | -1.20 |
| late-wbf I+I (ctrl) | 9.77 ± 0.27 | 7.37 ± 0.26 | -2.40 |
| late-nms I+R | 10.77 ± 0.49 | 8.96 ± 0.26 | -1.81 |
| late-nms R+R (ctrl) | 9.98 ± 0.29 | 9.43 ± 0.57 | -0.55 |
| late-nms I+I (ctrl) | 10.15 ± 0.41 | 7.84 ± 0.42 | -2.31 |
| late-wbf I+R class-aware (val-tuned) | 10.41 ± 0.39 | 8.82 ± 0.31 | -1.59 |

## Box mAP50-95 per arm

| Arm | `yolo11m-seg` | `yolo26m-seg` | Δ yolo26m-seg |
|---|---:|---:|---:|
| III | 23.32 ± 0.62 | 24.96 ± 1.92 | +1.64 |
| RRR | 26.55 ± 0.68 | 29.26 ± 0.65 | +2.71 |
| IRI | 27.53 ± 0.71 | 29.38 ± 0.33 | +1.86 |
| MIDIR | 28.03 ± 0.76 | 31.26 ± 1.62 | +3.23 |
| MIDRR | 26.41 ± 0.29 | 29.27 ± 0.50 | +2.86 |
| late-wbf I+R | 28.20 ± 0.66 | 31.02 ± 1.23 | +2.82 |
| late-wbf R+R (ctrl) | 27.49 ± 0.27 | 30.54 ± 0.24 | +3.05 |
| late-wbf I+I (ctrl) | 24.45 ± 0.15 | 26.44 ± 0.91 | +1.99 |
| late-nms I+R | 26.81 ± 0.67 | 30.08 ± 0.89 | +3.26 |
| late-nms R+R (ctrl) | 26.37 ± 0.45 | 29.95 ± 0.35 | +3.59 |
| late-nms I+I (ctrl) | 23.68 ± 0.20 | 25.62 ± 0.80 | +1.94 |
| late-wbf I+R class-aware (val-tuned) | 27.62 ± 0.71 | 30.11 ± 0.32 | +2.49 |

## Per class, mask mAP50-95 (seed mean)

| Arm | class | `yolo11m-seg` | `yolo26m-seg` |
|---|---|---:|---:|
| RRR | fence_pole | 6.98 | 5.09 |
| RRR | gantry_sign_pole | 10.09 | 12.09 |
| RRR | light_pole | 15.17 | 12.97 |
| RRR | traffic_pole | 7.89 | 5.96 |
| III | fence_pole | 12.06 | 4.39 |
| III | gantry_sign_pole | 10.62 | 10.44 |
| III | light_pole | 13.09 | 10.85 |
| III | traffic_pole | 3.53 | 3.50 |
| MIDIR | fence_pole | 11.47 | 5.77 |
| MIDIR | gantry_sign_pole | 10.61 | 11.55 |
| MIDIR | light_pole | 15.97 | 13.01 |
| MIDIR | traffic_pole | 7.52 | 6.78 |
| late-wbf I+R | fence_pole | 10.98 | 5.41 |
| late-wbf I+R | gantry_sign_pole | 10.83 | 11.33 |
| late-wbf I+R | light_pole | 14.18 | 12.02 |
| late-wbf I+R | traffic_pole | 6.62 | 5.51 |

## Fusion gains, paired within each model: mask mAP50-95

Seed-mean Δ mask mAP50-95 with a 95% paired-bootstrap CI over test frames (from `analyze.py`).

| A − B | `yolo11m-seg` Δ [95% CI] | `yolo26m-seg` Δ [95% CI] |
|---|---|---|
| IRI − RRR | +0.60 [-0.25, +1.77] | -0.37 [-1.42, +1.11] |
| MIDIR − RRR | +1.36 [+0.42, +2.26] | +0.25 [-0.66, +1.00] |
| MIDIR − MIDRR | +0.78 [+0.10, +1.73] | +0.27 [-0.49, +0.91] |
| MIDRR − RRR | +0.57 [+0.02, +1.14] | -0.02 [-0.73, +0.56] |
| late-wbf I+R − RRR | +0.62 [-0.35, +1.76] | -0.46 [-1.22, +0.41] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.63 [-0.35, +1.85] | -0.25 [-0.94, +0.55] |
| late-nms I+R − RRR | +0.73 [-0.17, +1.85] | -0.07 [-0.81, +0.81] |
| RRR − III | +0.21 [-1.36, +1.63] | +1.73 [+0.39, +3.07] |

## Fusion gains, paired within each model: box mAP50-95

Seed-mean Δ box mAP50-95 with a 95% paired-bootstrap CI over test frames (from `analyze.py`).

| A − B | `yolo11m-seg` Δ [95% CI] | `yolo26m-seg` Δ [95% CI] |
|---|---|---|
| IRI − RRR | +0.98 [-0.40, +2.31] | +0.12 [-1.41, +1.80] |
| MIDIR − RRR | +1.48 [+0.27, +2.78] | +2.00 [+0.88, +3.05] |
| MIDIR − MIDRR | +1.62 [+0.69, +2.81] | +1.98 [+0.94, +3.24] |
| MIDRR − RRR | -0.14 [-0.84, +0.58] | +0.01 [-0.80, +0.75] |
| late-wbf I+R − RRR | +1.65 [+0.54, +2.87] | +1.76 [+0.63, +2.70] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.71 [-0.49, +2.03] | +0.47 [-0.60, +1.63] |
| late-nms I+R − RRR | +0.26 [-0.87, +1.49] | +0.82 [-0.37, +1.93] |
| RRR − III | +3.23 [+1.04, +5.52] | +4.30 [+2.02, +6.81] |
