# Fusion results: yolo11m-seg-mr2 @ 1024 px, native-resolution mask scoring

Test split, 109 frames, seeds [0, 1, 2]. Mask and box mAP50-95 in points (mean ± std over seeds). Every row is scored through one evaluator, `fusion/fuse_eval.py`.

## Arms

| Arm | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | per-seed mask |
|---|---:|---:|---:|---|
| III | 13.32 ± 0.63 | 45.49 ± 2.13 | 27.61 ± 1.88 | 13.75, 13.61, 12.59 |
| RRR | 14.73 ± 0.71 | 48.60 ± 0.39 | 31.29 ± 0.47 | 14.17, 15.52, 14.50 |
| IRI | 16.62 ± 0.26 | 52.29 ± 0.53 | 32.71 ± 0.16 | 16.51, 16.92, 16.43 |
| MIDIR | 15.32 ± 2.01 | 49.79 ± 3.18 | 31.65 ± 1.79 | 16.64, 13.01, 16.32 |
| MIDRR | 15.16 ± 0.58 | 48.64 ± 1.64 | 30.75 ± 0.60 | 15.19, 15.72, 14.56 |
| late-wbf I+R | 16.53 ± 0.44 | 52.82 ± 0.85 | 33.00 ± 1.31 | 16.55, 16.96, 16.08 |
| late-wbf R+R (ctrl) | 15.78 ± 0.32 | 50.85 ± 0.57 | 33.03 ± 0.95 | 16.14, 15.52, 15.68 |
| late-wbf I+I (ctrl) | 14.37 ± 0.25 | 48.79 ± 1.15 | 29.31 ± 0.85 | 14.65, 14.23, 14.22 |
| late-nms I+R | 15.27 ± 0.32 | 49.45 ± 0.96 | 30.92 ± 0.70 | 15.09, 15.64, 15.08 |
| late-nms R+R (ctrl) | 15.00 ± 0.14 | 48.71 ± 0.31 | 31.49 ± 0.12 | 15.14, 15.01, 14.86 |
| late-nms I+I (ctrl) | 13.31 ± 0.34 | 45.80 ± 1.24 | 28.00 ± 1.12 | 13.69, 13.03, 13.19 |
| late-wbf I+R class-aware (val-tuned) | 16.33 ± 0.40 | 51.90 ± 0.39 | 33.03 ± 0.96 | 16.47, 16.63, 15.88 |

## Per class, mask mAP50-95

| Arm | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| III | 7.12 ± 0.60 | 14.38 ± 0.74 | 18.88 ± 0.84 | 12.88 ± 1.26 |
| RRR | 3.26 ± 0.19 | 17.66 ± 1.72 | 18.85 ± 1.85 | 19.15 ± 1.46 |
| IRI | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |
| MIDIR | 5.63 ± 1.50 | 17.66 ± 1.90 | 18.57 ± 3.84 | 19.43 ± 1.61 |
| MIDRR | 3.59 ± 0.52 | 17.24 ± 0.34 | 20.09 ± 0.45 | 19.73 ± 1.05 |
| late-wbf I+R | 6.12 ± 0.20 | 18.87 ± 0.56 | 20.72 ± 1.27 | 20.40 ± 1.16 |
| late-wbf R+R (ctrl) | 3.62 ± 0.22 | 19.14 ± 0.52 | 20.10 ± 0.48 | 20.29 ± 1.19 |
| late-wbf I+I (ctrl) | 7.73 ± 0.30 | 15.49 ± 0.39 | 19.65 ± 0.15 | 14.59 ± 0.95 |
| late-nms I+R | 7.10 ± 0.80 | 16.44 ± 1.18 | 19.50 ± 0.66 | 18.03 ± 0.69 |
| late-nms R+R (ctrl) | 3.49 ± 0.14 | 18.05 ± 0.89 | 19.68 ± 0.62 | 18.79 ± 0.82 |
| late-nms I+I (ctrl) | 7.04 ± 0.42 | 14.25 ± 0.33 | 18.63 ± 0.33 | 13.31 ± 0.45 |
| late-wbf I+R class-aware (val-tuned) | 5.76 ± 0.62 | 19.35 ± 0.37 | 20.56 ± 0.90 | 19.64 ± 1.40 |

## Paired comparisons (seed-mean Δ in mask mAP50-95, 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI − RRR | +1.89 | [+0.47, +3.45] | 0.997 | +1.42 | [-0.23, +3.32] |
| IRI − III | +3.30 | [+2.37, +4.37] | 1.000 | +5.10 | [+3.31, +6.93] |
| MIDIR − RRR | +0.59 | [-0.22, +1.50] | 0.913 | +0.36 | [-0.74, +1.55] |
| MIDIR − III | +2.01 | [+0.73, +3.31] | 0.997 | +4.04 | [+2.41, +5.94] |
| MIDRR − RRR | +0.43 | [-0.21, +1.11] | 0.917 | -0.55 | [-1.36, +0.27] |
| MIDRR − III | +1.84 | [+0.14, +3.55] | 0.977 | +3.13 | [+1.09, +5.30] |
| late-wbf I+R − RRR | +1.80 | [+0.80, +2.95] | 1.000 | +1.71 | [+0.40, +2.86] |
| late-wbf I+R − III | +3.21 | [+2.34, +4.29] | 1.000 | +5.39 | [+4.00, +6.64] |
| late-wbf R+R (ctrl) − RRR | +1.05 | [+0.73, +1.39] | 1.000 | +1.74 | [+1.33, +2.14] |
| late-wbf R+R (ctrl) − III | +2.47 | [+0.69, +4.35] | 0.997 | +5.42 | [+3.28, +7.71] |
| late-wbf I+I (ctrl) − RRR | -0.36 | [-2.35, +1.39] | 0.300 | -1.98 | [-4.31, +0.23] |
| late-wbf I+I (ctrl) − III | +1.05 | [+0.75, +1.33] | 1.000 | +1.70 | [+1.26, +2.11] |
| late-nms I+R − RRR | +0.54 | [-0.74, +1.92] | 0.780 | -0.37 | [-1.62, +1.04] |
| late-nms I+R − III | +1.95 | [+1.02, +2.86] | 1.000 | +3.31 | [+2.12, +4.70] |
| late-nms R+R (ctrl) − RRR | +0.27 | [-0.04, +0.60] | 0.947 | +0.20 | [-0.30, +0.77] |
| late-nms R+R (ctrl) − III | +1.69 | [-0.14, +3.60] | 0.967 | +3.88 | [+1.66, +6.42] |
| late-nms I+I (ctrl) − RRR | -1.42 | [-3.35, +0.36] | 0.070 | -3.29 | [-5.50, -0.88] |
| late-nms I+I (ctrl) − III | -0.01 | [-0.29, +0.33] | 0.540 | +0.39 | [-0.04, +0.89] |
| late-wbf I+R class-aware (val-tuned) − RRR | +1.60 | [+0.82, +2.44] | 1.000 | +1.74 | [+0.73, +2.62] |
| late-wbf I+R class-aware (val-tuned) − III | +3.01 | [+1.90, +4.29] | 1.000 | +5.42 | [+3.84, +6.97] |
| RRR − III | +1.41 | [-0.34, +3.32] | 0.937 | +3.68 | [+1.59, +5.91] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.74 | [-0.18, +1.79] | 0.930 | -0.03 | [-1.45, +1.08] |
| late-nms I+R − late-nms R+R (ctrl) | +0.27 | [-1.06, +1.52] | 0.597 | -0.57 | [-2.05, +0.78] |
| MIDIR − MIDRR | +0.16 | [-0.50, +0.88] | 0.630 | +0.91 | [-0.12, +1.88] |
| MIDIR − late-wbf I+R | -1.21 | [-1.78, -0.54] | 0.000 | -1.35 | [-2.22, -0.43] |

## Per-class paired deltas

| A − B | class | Δ | 95% CI |
|---|---|---:|---|
| IRI − RRR | fence_pole | +4.86 | [+0.45, +9.85] |
| IRI − RRR | gantry_sign_pole | +0.19 | [-2.31, +2.65] |
| IRI − RRR | light_pole | +2.22 | [+1.08, +3.42] |
| IRI − RRR | traffic_pole | +0.28 | [-1.78, +2.70] |
| IRI − III | fence_pole | +1.00 | [-0.16, +2.46] |
| IRI − III | gantry_sign_pole | +3.47 | [+1.77, +5.52] |
| IRI − III | light_pole | +2.20 | [+1.00, +3.52] |
| IRI − III | traffic_pole | +6.55 | [+3.34, +10.14] |
| late-wbf I+R − RRR | fence_pole | +2.86 | [+0.12, +6.63] |
| late-wbf I+R − RRR | gantry_sign_pole | +1.22 | [-0.07, +2.52] |
| late-wbf I+R − RRR | light_pole | +1.88 | [+0.90, +2.74] |
| late-wbf I+R − RRR | traffic_pole | +1.24 | [-0.36, +2.97] |
| late-wbf I+R − III | fence_pole | -1.00 | [-2.44, +1.24] |
| late-wbf I+R − III | gantry_sign_pole | +4.49 | [+2.77, +5.92] |
| late-wbf I+R − III | light_pole | +1.85 | [+1.05, +2.62] |
| late-wbf I+R − III | traffic_pole | +7.51 | [+5.17, +9.97] |
| late-nms I+R − RRR | fence_pole | +3.84 | [-0.12, +8.88] |
| late-nms I+R − RRR | gantry_sign_pole | -1.22 | [-2.79, +0.22] |
| late-nms I+R − RRR | light_pole | +0.65 | [-0.34, +1.56] |
| late-nms I+R − RRR | traffic_pole | -1.12 | [-2.43, +0.43] |
| late-nms I+R − III | fence_pole | -0.02 | [-0.85, +1.00] |
| late-nms I+R − III | gantry_sign_pole | +2.05 | [+0.55, +3.45] |
| late-nms I+R − III | light_pole | +0.62 | [-0.01, +1.22] |
| late-nms I+R − III | traffic_pole | +5.15 | [+2.72, +7.62] |
| MIDIR − RRR | fence_pole | +2.37 | [+0.31, +5.44] |
| MIDIR − RRR | gantry_sign_pole | -0.00 | [-1.15, +1.56] |
| MIDIR − RRR | light_pole | -0.28 | [-1.07, +0.47] |
| MIDIR − RRR | traffic_pole | +0.27 | [-1.21, +1.71] |
| MIDIR − III | fence_pole | -1.49 | [-3.66, +1.26] |
| MIDIR − III | gantry_sign_pole | +3.27 | [+1.22, +5.40] |
| MIDIR − III | light_pole | -0.30 | [-1.55, +0.93] |
| MIDIR − III | traffic_pole | +6.54 | [+3.45, +9.56] |
| MIDRR − RRR | fence_pole | +0.32 | [-0.74, +1.74] |
| MIDRR − RRR | gantry_sign_pole | -0.42 | [-1.75, +1.07] |
| MIDRR − RRR | light_pole | +1.24 | [+0.44, +2.01] |
| MIDRR − RRR | traffic_pole | +0.57 | [-0.68, +1.94] |
| MIDRR − III | fence_pole | -3.54 | [-7.35, +0.50] |
| MIDRR − III | gantry_sign_pole | +2.86 | [+0.69, +5.15] |
| MIDRR − III | light_pole | +1.21 | [-0.20, +2.72] |
| MIDRR − III | traffic_pole | +6.84 | [+3.07, +10.40] |
| RRR − III | fence_pole | -3.86 | [-8.92, +0.74] |
| RRR − III | gantry_sign_pole | +3.27 | [+0.82, +5.59] |
| RRR − III | light_pole | -0.03 | [-1.44, +1.35] |
| RRR − III | traffic_pole | +6.27 | [+2.68, +9.73] |

Class-aware weights (weight on the intensity model, 0 = range only, 1 = intensity only; order fence, gantry, light, traffic), per seed, tuned on validation: [0.25, 0.5, 0.75, 0.25]; [0.5, 0.25, 0.25, 0.0]; [0.5, 0.5, 0.25, 0.25]
