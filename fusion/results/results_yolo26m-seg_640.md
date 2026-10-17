# Fusion results: yolo26m-seg @ 640 px

Test split, 109 frames, seeds [0, 1, 2]. Mask and box mAP50-95 in points (mean ± std over seeds). Every row is scored through one evaluator, `fusion/fuse_eval.py`.

## Arms

| Arm | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | per-seed mask |
|---|---:|---:|---:|---|
| III | 7.29 ± 0.62 | 19.18 ± 0.82 | 24.96 ± 1.92 | 7.04, 8.00, 6.84 |
| RRR | 9.03 ± 0.38 | 24.28 ± 0.63 | 29.26 ± 0.65 | 8.89, 8.73, 9.46 |
| IRI | 8.66 ± 0.09 | 23.36 ± 1.41 | 29.38 ± 0.33 | 8.74, 8.68, 8.55 |
| MIDIR | 9.28 ± 0.26 | 24.21 ± 1.28 | 31.26 ± 1.62 | 9.53, 9.01, 9.30 |
| MIDRR | 9.01 ± 0.24 | 24.84 ± 1.85 | 29.27 ± 0.50 | 8.96, 8.80, 9.27 |
| late-wbf I+R | 8.57 ± 0.04 | 22.74 ± 0.23 | 31.02 ± 1.23 | 8.61, 8.54, 8.55 |
| late-wbf R+R (ctrl) | 8.82 ± 0.26 | 24.31 ± 1.37 | 30.54 ± 0.24 | 8.54, 8.85, 9.07 |
| late-wbf I+I (ctrl) | 7.37 ± 0.26 | 19.66 ± 0.15 | 26.44 ± 0.91 | 7.44, 7.58, 7.08 |
| late-nms I+R | 8.96 ± 0.26 | 24.05 ± 0.67 | 30.08 ± 0.89 | 8.76, 8.87, 9.25 |
| late-nms R+R (ctrl) | 9.43 ± 0.57 | 25.57 ± 1.16 | 29.95 ± 0.35 | 8.79, 9.67, 9.85 |
| late-nms I+I (ctrl) | 7.84 ± 0.42 | 20.51 ± 0.82 | 25.62 ± 0.80 | 7.93, 8.20, 7.38 |
| late-wbf I+R class-aware (val-tuned) | 8.82 ± 0.31 | 23.76 ± 0.67 | 30.11 ± 0.32 | 8.50, 9.11, 8.85 |

## Per class, mask mAP50-95

| Arm | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| III | 4.39 ± 1.54 | 10.44 ± 0.37 | 10.85 ± 1.04 | 3.50 ± 0.75 |
| RRR | 5.09 ± 0.36 | 12.09 ± 1.33 | 12.97 ± 0.36 | 5.96 ± 0.23 |
| IRI | 5.72 ± 0.46 | 10.60 ± 1.74 | 13.08 ± 1.15 | 5.22 ± 0.24 |
| MIDIR | 5.77 ± 0.98 | 11.55 ± 1.64 | 13.01 ± 0.31 | 6.78 ± 0.69 |
| MIDRR | 5.04 ± 0.69 | 12.47 ± 0.54 | 12.32 ± 0.17 | 6.21 ± 0.09 |
| late-wbf I+R | 5.41 ± 1.24 | 11.33 ± 0.87 | 12.02 ± 0.78 | 5.51 ± 0.54 |
| late-wbf R+R (ctrl) | 5.09 ± 0.83 | 11.92 ± 0.77 | 12.50 ± 0.62 | 5.77 ± 0.35 |
| late-wbf I+I (ctrl) | 4.59 ± 1.11 | 10.32 ± 0.04 | 10.51 ± 0.26 | 4.06 ± 0.38 |
| late-nms I+R | 5.54 ± 1.47 | 12.05 ± 1.63 | 12.45 ± 0.68 | 5.81 ± 0.53 |
| late-nms R+R (ctrl) | 5.44 ± 1.08 | 13.08 ± 1.16 | 12.96 ± 0.11 | 6.26 ± 0.28 |
| late-nms I+I (ctrl) | 4.39 ± 1.27 | 11.51 ± 0.20 | 11.31 ± 0.65 | 4.14 ± 0.37 |
| late-wbf I+R class-aware (val-tuned) | 5.10 ± 0.01 | 12.38 ± 0.96 | 12.10 ± 0.81 | 5.70 ± 0.32 |

## Paired comparisons (seed-mean Δ in mask mAP50-95, 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI − RRR | -0.37 | [-1.42, +1.11] | 0.257 | +0.12 | [-1.41, +1.80] |
| IRI − III | +1.36 | [+0.49, +2.40] | 0.997 | +4.42 | [+2.49, +6.70] |
| MIDIR − RRR | +0.25 | [-0.66, +1.00] | 0.633 | +2.00 | [+0.88, +3.05] |
| MIDIR − III | +1.99 | [+1.00, +2.78] | 1.000 | +6.29 | [+4.41, +8.62] |
| MIDRR − RRR | -0.02 | [-0.73, +0.56] | 0.440 | +0.01 | [-0.80, +0.75] |
| MIDRR − III | +1.72 | [+0.40, +2.87] | 0.997 | +4.31 | [+1.86, +6.78] |
| late-wbf I+R − RRR | -0.46 | [-1.22, +0.41] | 0.160 | +1.76 | [+0.63, +2.70] |
| late-wbf I+R − III | +1.27 | [+0.55, +2.00] | 1.000 | +6.05 | [+4.46, +7.81] |
| late-wbf R+R (ctrl) − RRR | -0.21 | [-0.64, +0.15] | 0.127 | +1.28 | [+0.95, +1.58] |
| late-wbf R+R (ctrl) − III | +1.53 | [+0.20, +2.71] | 0.987 | +5.58 | [+3.18, +8.18] |
| late-wbf I+I (ctrl) − RRR | -1.66 | [-2.99, -0.35] | 0.007 | -2.82 | [-5.35, -0.58] |
| late-wbf I+I (ctrl) − III | +0.07 | [-0.29, +0.41] | 0.613 | +1.47 | [+1.08, +1.84] |
| late-nms I+R − RRR | -0.07 | [-0.81, +0.81] | 0.397 | +0.82 | [-0.37, +1.93] |
| late-nms I+R − III | +1.67 | [+0.95, +2.41] | 1.000 | +5.11 | [+3.38, +6.92] |
| late-nms R+R (ctrl) − RRR | +0.41 | [+0.06, +0.76] | 0.993 | +0.69 | [+0.23, +1.10] |
| late-nms R+R (ctrl) − III | +2.14 | [+0.70, +3.47] | 0.993 | +4.99 | [+2.64, +7.49] |
| late-nms I+I (ctrl) − RRR | -1.19 | [-2.46, +0.30] | 0.060 | -3.64 | [-6.11, -1.35] |
| late-nms I+I (ctrl) − III | +0.54 | [+0.26, +1.01] | 1.000 | +0.65 | [+0.10, +1.13] |
| late-wbf I+R class-aware (val-tuned) − RRR | -0.21 | [-0.57, +0.22] | 0.150 | +0.85 | [+0.32, +1.35] |
| late-wbf I+R class-aware (val-tuned) − III | +1.53 | [+0.38, +2.78] | 1.000 | +5.14 | [+2.98, +7.38] |
| RRR − III | +1.73 | [+0.39, +3.07] | 0.993 | +4.30 | [+2.02, +6.81] |
| late-wbf I+R − late-wbf R+R (ctrl) | -0.25 | [-0.94, +0.55] | 0.307 | +0.47 | [-0.60, +1.63] |
| late-nms I+R − late-nms R+R (ctrl) | -0.47 | [-1.31, +0.47] | 0.147 | +0.12 | [-1.09, +1.31] |
| MIDIR − MIDRR | +0.27 | [-0.49, +0.91] | 0.693 | +1.98 | [+0.94, +3.24] |
| MIDIR − late-wbf I+R | +0.71 | [+0.02, +1.11] | 0.983 | +0.24 | [-0.95, +1.26] |

## Per-class paired deltas

| A − B | class | Δ | 95% CI |
|---|---|---:|---|
| IRI − RRR | fence_pole | +0.63 | [-1.76, +4.12] |
| IRI − RRR | gantry_sign_pole | -1.49 | [-4.23, +1.89] |
| IRI − RRR | light_pole | +0.12 | [-1.36, +1.88] |
| IRI − RRR | traffic_pole | -0.73 | [-2.38, +0.48] |
| IRI − III | fence_pole | +1.33 | [-0.85, +4.12] |
| IRI − III | gantry_sign_pole | +0.16 | [-1.76, +3.32] |
| IRI − III | light_pole | +2.23 | [+1.07, +3.40] |
| IRI − III | traffic_pole | +1.72 | [-0.17, +3.42] |
| late-wbf I+R − RRR | fence_pole | +0.32 | [-1.21, +1.94] |
| late-wbf I+R − RRR | gantry_sign_pole | -0.76 | [-3.00, +1.05] |
| late-wbf I+R − RRR | light_pole | -0.95 | [-1.88, +0.01] |
| late-wbf I+R − RRR | traffic_pole | -0.44 | [-1.47, +1.04] |
| late-wbf I+R − III | fence_pole | +1.02 | [-0.80, +2.54] |
| late-wbf I+R − III | gantry_sign_pole | +0.89 | [-1.02, +2.70] |
| late-wbf I+R − III | light_pole | +1.17 | [+0.20, +2.21] |
| late-wbf I+R − III | traffic_pole | +2.01 | [+1.07, +3.74] |
| late-nms I+R − RRR | fence_pole | +0.45 | [-1.22, +2.89] |
| late-nms I+R − RRR | gantry_sign_pole | -0.05 | [-1.65, +1.63] |
| late-nms I+R − RRR | light_pole | -0.52 | [-1.56, +0.34] |
| late-nms I+R − RRR | traffic_pole | -0.15 | [-0.81, +0.79] |
| late-nms I+R − III | fence_pole | +1.15 | [-0.16, +2.52] |
| late-nms I+R − III | gantry_sign_pole | +1.60 | [+0.00, +3.66] |
| late-nms I+R − III | light_pole | +1.60 | [+0.74, +2.51] |
| late-nms I+R − III | traffic_pole | +2.31 | [+1.02, +3.75] |
| MIDIR − RRR | fence_pole | +0.68 | [-1.07, +2.41] |
| MIDIR − RRR | gantry_sign_pole | -0.54 | [-2.92, +1.64] |
| MIDIR − RRR | light_pole | +0.05 | [-0.96, +1.01] |
| MIDIR − RRR | traffic_pole | +0.83 | [-0.47, +2.04] |
| MIDIR − III | fence_pole | +1.38 | [-0.52, +3.22] |
| MIDIR − III | gantry_sign_pole | +1.11 | [-1.01, +3.47] |
| MIDIR − III | light_pole | +2.17 | [+0.97, +3.54] |
| MIDIR − III | traffic_pole | +3.28 | [+1.32, +5.18] |
| MIDRR − RRR | fence_pole | -0.04 | [-1.55, +1.06] |
| MIDRR − RRR | gantry_sign_pole | +0.38 | [-1.79, +2.48] |
| MIDRR − RRR | light_pole | -0.64 | [-1.29, +0.18] |
| MIDRR − RRR | traffic_pole | +0.25 | [-0.76, +1.22] |
| MIDRR − III | fence_pole | +0.66 | [-2.32, +3.09] |
| MIDRR − III | gantry_sign_pole | +2.03 | [-1.18, +5.07] |
| MIDRR − III | light_pole | +1.47 | [+0.10, +3.14] |
| MIDRR − III | traffic_pole | +2.71 | [+0.75, +4.70] |
| RRR − III | fence_pole | +0.70 | [-2.34, +3.33] |
| RRR − III | gantry_sign_pole | +1.65 | [-1.65, +5.03] |
| RRR − III | light_pole | +2.12 | [+0.63, +3.81] |
| RRR − III | traffic_pole | +2.46 | [+0.75, +4.36] |

Class-aware weights (weight on the intensity model, 0 = range only, 1 = intensity only; order fence, gantry, light, traffic), per seed, tuned on validation: [0.25, 0.0, 0.75, 0.0]; [0.0, 0.25, 0.25, 0.25]; [0.75, 0.0, 0.5, 0.0]
