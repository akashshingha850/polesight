# Fusion results: yolo11m-seg @ 640 px

Test split, 109 frames, seeds [0, 1, 2]. Mask and box mAP50-95 in points (mean ± std over seeds). Every row is scored through one evaluator, `fusion/fuse_eval.py`.

## Arms

| Arm | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | per-seed mask |
|---|---:|---:|---:|---|
| III | 9.83 ± 0.33 | 24.74 ± 1.28 | 23.32 ± 0.62 | 9.46, 9.93, 10.09 |
| RRR | 10.03 ± 0.27 | 28.70 ± 0.67 | 26.55 ± 0.68 | 9.73, 10.22, 10.15 |
| IRI | 10.64 ± 0.68 | 29.87 ± 1.39 | 27.53 ± 0.71 | 10.77, 9.90, 11.24 |
| IRG | 11.29 ± 0.50 | 30.05 ± 1.01 | 28.08 ± 0.70 | 10.75, 11.74, 11.38 |
| MIDIR | 11.39 ± 0.42 | 30.53 ± 0.41 | 28.03 ± 0.76 | 11.37, 11.82, 10.98 |
| MIDRR | 10.61 ± 0.38 | 28.74 ± 0.58 | 26.41 ± 0.29 | 10.48, 11.03, 10.30 |
| late-wbf I+R | 10.65 ± 0.43 | 29.42 ± 0.66 | 28.20 ± 0.66 | 10.22, 11.08, 10.65 |
| late-wbf R+R (ctrl) | 10.02 ± 0.08 | 28.99 ± 0.23 | 27.49 ± 0.27 | 9.97, 10.11, 9.99 |
| late-wbf I+I (ctrl) | 9.77 ± 0.27 | 25.72 ± 0.39 | 24.45 ± 0.15 | 9.62, 10.08, 9.60 |
| late-nms I+R | 10.77 ± 0.49 | 27.96 ± 1.67 | 26.81 ± 0.67 | 10.24, 11.22, 10.84 |
| late-nms R+R (ctrl) | 9.98 ± 0.29 | 29.35 ± 0.64 | 26.37 ± 0.45 | 9.65, 10.18, 10.11 |
| late-nms I+I (ctrl) | 10.15 ± 0.41 | 25.59 ± 1.22 | 23.68 ± 0.20 | 10.14, 10.57, 9.74 |
| late-wbf I+R class-aware (val-tuned) | 10.41 ± 0.39 | 29.32 ± 0.21 | 27.62 ± 0.71 | 10.14, 10.87, 10.24 |

## Per class, mask mAP50-95

| Arm | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| III | 12.06 ± 1.47 | 10.62 ± 1.74 | 13.09 ± 0.78 | 3.53 ± 0.53 |
| RRR | 6.98 ± 0.77 | 10.09 ± 1.14 | 15.17 ± 0.68 | 7.89 ± 0.55 |
| IRI | 10.69 ± 1.65 | 10.27 ± 1.74 | 14.73 ± 0.96 | 6.86 ± 0.99 |
| IRG | 10.84 ± 0.38 | 10.90 ± 1.93 | 15.93 ± 0.76 | 7.50 ± 0.56 |
| MIDIR | 11.47 ± 1.74 | 10.61 ± 0.73 | 15.97 ± 0.89 | 7.52 ± 0.84 |
| MIDRR | 7.04 ± 1.07 | 11.38 ± 0.25 | 16.00 ± 0.78 | 8.00 ± 1.19 |
| late-wbf I+R | 10.98 ± 1.31 | 10.83 ± 1.43 | 14.18 ± 0.34 | 6.62 ± 0.37 |
| late-wbf R+R (ctrl) | 7.28 ± 0.38 | 10.33 ± 0.98 | 14.63 ± 0.20 | 7.87 ± 0.19 |
| late-wbf I+I (ctrl) | 12.40 ± 0.64 | 10.33 ± 0.93 | 12.68 ± 0.20 | 3.66 ± 0.45 |
| late-nms I+R | 11.77 ± 1.80 | 10.58 ± 1.91 | 14.09 ± 0.69 | 6.63 ± 0.67 |
| late-nms R+R (ctrl) | 6.99 ± 0.29 | 10.27 ± 1.20 | 14.55 ± 0.09 | 8.11 ± 0.20 |
| late-nms I+I (ctrl) | 13.06 ± 1.28 | 10.98 ± 0.31 | 13.00 ± 0.53 | 3.56 ± 0.40 |
| late-wbf I+R class-aware (val-tuned) | 10.35 ± 1.09 | 10.29 ± 0.93 | 13.63 ± 0.76 | 7.40 ± 0.62 |

## Paired comparisons (seed-mean Δ in mask mAP50-95, 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI − RRR | +0.60 | [-0.25, +1.77] | 0.887 | +0.98 | [-0.40, +2.31] |
| IRI − III | +0.81 | [-0.31, +2.25] | 0.927 | +4.21 | [+2.22, +6.46] |
| IRG − RRR | +1.26 | [+0.15, +2.78] | 0.997 | +1.53 | [+0.35, +2.80] |
| IRG − III | +1.46 | [+0.06, +2.79] | 0.980 | +4.76 | [+2.83, +6.78] |
| MIDIR − RRR | +1.36 | [+0.42, +2.26] | 0.997 | +1.48 | [+0.27, +2.78] |
| MIDIR − III | +1.56 | [+0.39, +2.61] | 0.997 | +4.71 | [+2.94, +6.86] |
| MIDRR − RRR | +0.57 | [+0.02, +1.14] | 0.980 | -0.14 | [-0.84, +0.58] |
| MIDRR − III | +0.78 | [-0.85, +2.07] | 0.820 | +3.09 | [+1.17, +5.38] |
| late-wbf I+R − RRR | +0.62 | [-0.35, +1.76] | 0.887 | +1.65 | [+0.54, +2.87] |
| late-wbf I+R − III | +0.82 | [+0.11, +1.56] | 0.983 | +4.88 | [+3.34, +6.50] |
| late-wbf R+R (ctrl) − RRR | -0.01 | [-0.41, +0.38] | 0.413 | +0.94 | [+0.54, +1.31] |
| late-wbf R+R (ctrl) − III | +0.20 | [-1.39, +1.65] | 0.580 | +4.17 | [+1.79, +6.48] |
| late-wbf I+I (ctrl) − RRR | -0.27 | [-1.64, +1.34] | 0.340 | -2.10 | [-4.50, +0.01] |
| late-wbf I+I (ctrl) − III | -0.06 | [-0.41, +0.29] | 0.343 | +1.13 | [+0.86, +1.47] |
| late-nms I+R − RRR | +0.73 | [-0.17, +1.85] | 0.933 | +0.26 | [-0.87, +1.49] |
| late-nms I+R − III | +0.94 | [+0.31, +1.71] | 0.997 | +3.49 | [+2.19, +5.15] |
| late-nms R+R (ctrl) − RRR | -0.05 | [-0.35, +0.29] | 0.353 | -0.18 | [-0.46, +0.31] |
| late-nms R+R (ctrl) − III | +0.15 | [-1.48, +1.64] | 0.563 | +3.05 | [+0.86, +5.48] |
| late-nms I+I (ctrl) − RRR | +0.12 | [-1.38, +1.83] | 0.510 | -2.87 | [-5.21, -0.77] |
| late-nms I+I (ctrl) − III | +0.32 | [-0.12, +0.73] | 0.900 | +0.36 | [-0.08, +0.67] |
| late-wbf I+R class-aware (val-tuned) − RRR | +0.38 | [-0.25, +1.04] | 0.867 | +1.07 | [+0.34, +1.95] |
| late-wbf I+R class-aware (val-tuned) − III | +0.59 | [-0.55, +1.68] | 0.870 | +4.29 | [+2.48, +6.33] |
| RRR − III | +0.21 | [-1.36, +1.63] | 0.627 | +3.23 | [+1.04, +5.52] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.63 | [-0.35, +1.85] | 0.877 | +0.71 | [-0.49, +2.03] |
| late-nms I+R − late-nms R+R (ctrl) | +0.79 | [-0.24, +1.91] | 0.937 | +0.45 | [-0.87, +1.70] |
| MIDIR − MIDRR | +0.78 | [+0.10, +1.73] | 0.987 | +1.62 | [+0.69, +2.81] |
| late-wbf I+R − IRG | -0.64 | [-1.84, +0.48] | 0.120 | +0.12 | [-1.00, +1.17] |
| MIDIR − late-wbf I+R | +0.74 | [-0.13, +1.53] | 0.957 | -0.17 | [-1.13, +1.08] |
| MIDIR − IRG | +0.10 | [-1.01, +1.06] | 0.597 | -0.05 | [-1.17, +1.16] |

## Per-class paired deltas

| A − B | class | Δ | 95% CI |
|---|---|---:|---|
| IRI − RRR | fence_pole | +3.71 | [+1.33, +7.53] |
| IRI − RRR | gantry_sign_pole | +0.18 | [-1.54, +1.57] |
| IRI − RRR | light_pole | -0.45 | [-2.01, +1.11] |
| IRI − RRR | traffic_pole | -1.03 | [-2.92, +0.49] |
| IRI − III | fence_pole | -1.37 | [-4.19, +2.38] |
| IRI − III | gantry_sign_pole | -0.35 | [-2.75, +2.13] |
| IRI − III | light_pole | +1.63 | [+0.51, +3.26] |
| IRI − III | traffic_pole | +3.33 | [+1.00, +5.70] |
| IRG − RRR | fence_pole | +3.86 | [+0.91, +8.74] |
| IRG − RRR | gantry_sign_pole | +0.81 | [-0.83, +2.51] |
| IRG − RRR | light_pole | +0.75 | [-0.91, +2.34] |
| IRG − RRR | traffic_pole | -0.39 | [-2.04, +1.12] |
| IRG − III | fence_pole | -1.22 | [-5.27, +2.95] |
| IRG − III | gantry_sign_pole | +0.28 | [-1.73, +2.18] |
| IRG − III | light_pole | +2.84 | [+1.59, +4.20] |
| IRG − III | traffic_pole | +3.96 | [+1.68, +6.72] |
| late-wbf I+R − RRR | fence_pole | +4.00 | [+0.67, +7.50] |
| late-wbf I+R − RRR | gantry_sign_pole | +0.74 | [-0.58, +2.25] |
| late-wbf I+R − RRR | light_pole | -1.00 | [-2.16, -0.08] |
| late-wbf I+R − RRR | traffic_pole | -1.27 | [-2.47, +0.11] |
| late-wbf I+R − III | fence_pole | -1.08 | [-2.58, +0.30] |
| late-wbf I+R − III | gantry_sign_pole | +0.21 | [-1.04, +1.41] |
| late-wbf I+R − III | light_pole | +1.08 | [+0.32, +1.99] |
| late-wbf I+R − III | traffic_pole | +3.09 | [+1.84, +5.13] |
| late-nms I+R − RRR | fence_pole | +4.79 | [+1.47, +8.41] |
| late-nms I+R − RRR | gantry_sign_pole | +0.49 | [-0.66, +2.10] |
| late-nms I+R − RRR | light_pole | -1.08 | [-2.09, -0.20] |
| late-nms I+R − RRR | traffic_pole | -1.26 | [-2.43, -0.33] |
| late-nms I+R − III | fence_pole | -0.29 | [-1.81, +1.18] |
| late-nms I+R − III | gantry_sign_pole | -0.04 | [-1.19, +1.25] |
| late-nms I+R − III | light_pole | +1.00 | [+0.30, +1.80] |
| late-nms I+R − III | traffic_pole | +3.10 | [+1.56, +5.18] |
| MIDIR − RRR | fence_pole | +4.49 | [+1.82, +6.88] |
| MIDIR − RRR | gantry_sign_pole | +0.51 | [-0.87, +1.82] |
| MIDIR − RRR | light_pole | +0.79 | [-0.46, +1.98] |
| MIDIR − RRR | traffic_pole | -0.37 | [-1.55, +1.28] |
| MIDIR − III | fence_pole | -0.59 | [-4.06, +2.53] |
| MIDIR − III | gantry_sign_pole | -0.02 | [-2.51, +2.23] |
| MIDIR − III | light_pole | +2.88 | [+1.69, +4.42] |
| MIDIR − III | traffic_pole | +3.98 | [+2.44, +6.30] |
| MIDRR − RRR | fence_pole | +0.06 | [-1.11, +1.10] |
| MIDRR − RRR | gantry_sign_pole | +1.29 | [-0.29, +2.82] |
| MIDRR − RRR | light_pole | +0.83 | [-0.18, +2.00] |
| MIDRR − RRR | traffic_pole | +0.11 | [-0.61, +0.92] |
| MIDRR − III | fence_pole | -5.02 | [-10.13, -0.79] |
| MIDRR − III | gantry_sign_pole | +0.76 | [-2.31, +3.27] |
| MIDRR − III | light_pole | +2.91 | [+1.51, +4.66] |
| MIDRR − III | traffic_pole | +4.46 | [+2.35, +7.32] |
| RRR − III | fence_pole | -5.08 | [-9.82, -0.62] |
| RRR − III | gantry_sign_pole | -0.53 | [-2.62, +1.43] |
| RRR − III | light_pole | +2.08 | [+0.83, +3.67] |
| RRR − III | traffic_pole | +4.36 | [+2.23, +7.19] |

Class-aware weights (weight on the intensity model, 0 = range only, 1 = intensity only; order fence, gantry, light, traffic), per seed, tuned on validation: [0.5, 0.25, 0.75, 0.25]; [0.25, 0.25, 0.75, 0.25]; [0.25, 0.0, 0.75, 0.25]
