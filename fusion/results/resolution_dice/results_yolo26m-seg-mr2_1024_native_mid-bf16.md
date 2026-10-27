# Fusion results: yolo26m-seg-mr2 @ 1024 px, native-resolution mask scoring

Test split, 109 frames, seeds [0, 1, 2]. Mask and box mAP50-95 in points (mean ± std over seeds). Every row is scored through one evaluator, `fusion/fuse_eval.py`.

## Arms

| Arm | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | per-seed mask |
|---|---:|---:|---:|---|
| III | 13.92 ± 0.47 | 46.29 ± 1.62 | 28.58 ± 0.38 | 13.47, 14.40, 13.89 |
| RRR | 14.61 ± 2.35 | 46.17 ± 4.17 | 31.08 ± 2.19 | 15.84, 11.90, 16.08 |
| IRI | 16.60 ± 0.43 | 51.01 ± 0.82 | 32.31 ± 0.36 | 16.98, 16.13, 16.69 |
| MIDIR | 15.99 ± 0.87 | 50.69 ± 1.04 | 30.88 ± 0.73 | 15.06, 16.79, 16.13 |
| MIDRR | 15.20 ± 0.67 | 48.13 ± 1.78 | 29.90 ± 0.82 | 14.63, 15.04, 15.94 |
| late-wbf I+R | 16.84 ± 0.77 | 52.37 ± 0.99 | 33.33 ± 0.50 | 17.07, 15.99, 17.46 |
| late-wbf R+R (ctrl) | 16.09 ± 0.62 | 50.18 ± 1.48 | 33.47 ± 0.47 | 15.68, 15.77, 16.80 |
| late-wbf I+I (ctrl) | 14.90 ± 0.11 | 48.96 ± 0.68 | 29.93 ± 0.19 | 14.77, 14.96, 14.97 |
| late-nms I+R | 15.70 ± 0.62 | 50.15 ± 0.70 | 32.24 ± 0.21 | 16.19, 15.00, 15.91 |
| late-nms R+R (ctrl) | 15.50 ± 0.73 | 48.65 ± 1.36 | 32.63 ± 0.39 | 15.03, 15.12, 16.35 |
| late-nms I+I (ctrl) | 14.37 ± 0.31 | 48.19 ± 1.04 | 29.45 ± 0.45 | 14.51, 14.59, 14.01 |
| late-wbf I+R class-aware (val-tuned) | 16.93 ± 0.59 | 51.82 ± 1.58 | 33.13 ± 0.92 | 17.01, 16.30, 17.47 |

## Per class, mask mAP50-95

| Arm | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| III | 6.34 ± 0.49 | 15.62 ± 1.04 | 19.62 ± 0.40 | 14.09 ± 0.59 |
| RRR | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |
| IRI | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |
| MIDIR | 5.75 ± 0.88 | 16.62 ± 1.47 | 20.43 ± 0.70 | 21.17 ± 1.43 |
| MIDRR | 4.00 ± 0.31 | 17.89 ± 0.88 | 19.74 ± 1.02 | 19.18 ± 0.89 |
| late-wbf I+R | 6.49 ± 0.64 | 19.14 ± 0.42 | 20.97 ± 1.67 | 20.76 ± 1.22 |
| late-wbf R+R (ctrl) | 4.87 ± 0.71 | 18.49 ± 1.05 | 19.63 ± 1.46 | 21.35 ± 0.49 |
| late-wbf I+I (ctrl) | 6.88 ± 0.55 | 16.64 ± 0.57 | 20.64 ± 0.27 | 15.45 ± 0.49 |
| late-nms I+R | 6.33 ± 0.22 | 16.97 ± 0.96 | 19.97 ± 1.11 | 19.53 ± 0.93 |
| late-nms R+R (ctrl) | 4.50 ± 0.94 | 17.12 ± 0.83 | 19.17 ± 1.49 | 21.20 ± 0.32 |
| late-nms I+I (ctrl) | 6.32 ± 0.32 | 16.19 ± 1.09 | 19.91 ± 0.23 | 15.06 ± 0.34 |
| late-wbf I+R class-aware (val-tuned) | 6.58 ± 0.49 | 19.00 ± 0.57 | 20.98 ± 1.11 | 21.15 ± 0.76 |

## Paired comparisons (seed-mean Δ in mask mAP50-95, 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI − RRR | +1.99 | [+0.73, +3.61] | 1.000 | +1.22 | [-0.55, +2.83] |
| IRI − III | +2.68 | [+1.57, +3.80] | 1.000 | +3.73 | [+2.26, +5.44] |
| MIDIR − RRR | +1.39 | [+0.45, +2.21] | 1.000 | -0.20 | [-1.65, +1.00] |
| MIDIR − III | +2.08 | [+0.88, +3.31] | 1.000 | +2.30 | [+0.82, +3.92] |
| MIDRR − RRR | +0.60 | [-0.05, +1.30] | 0.960 | -1.18 | [-2.11, -0.41] |
| MIDRR − III | +1.29 | [-0.21, +2.78] | 0.970 | +1.32 | [-0.82, +3.33] |
| late-wbf I+R − RRR | +2.23 | [+1.41, +3.22] | 1.000 | +2.25 | [+0.92, +3.48] |
| late-wbf I+R − III | +2.92 | [+2.12, +3.89] | 1.000 | +4.75 | [+3.56, +5.91] |
| late-wbf R+R (ctrl) − RRR | +1.48 | [+1.19, +1.88] | 1.000 | +2.39 | [+1.98, +2.81] |
| late-wbf R+R (ctrl) − III | +2.17 | [+0.69, +3.76] | 1.000 | +4.89 | [+2.61, +7.20] |
| late-wbf I+I (ctrl) − RRR | +0.29 | [-1.17, +1.74] | 0.613 | -1.15 | [-3.43, +1.01] |
| late-wbf I+I (ctrl) − III | +0.98 | [+0.78, +1.31] | 1.000 | +1.35 | [+1.08, +1.64] |
| late-nms I+R − RRR | +1.09 | [-0.03, +2.17] | 0.973 | +1.16 | [-0.33, +2.68] |
| late-nms I+R − III | +1.78 | [+1.06, +2.64] | 1.000 | +3.66 | [+2.65, +4.89] |
| late-nms R+R (ctrl) − RRR | +0.89 | [+0.46, +1.32] | 1.000 | +1.55 | [+0.93, +2.08] |
| late-nms R+R (ctrl) − III | +1.58 | [+0.22, +3.15] | 0.987 | +4.05 | [+1.91, +6.25] |
| late-nms I+I (ctrl) − RRR | -0.24 | [-1.65, +1.40] | 0.313 | -1.63 | [-3.91, +0.54] |
| late-nms I+I (ctrl) − III | +0.45 | [+0.19, +0.78] | 0.997 | +0.87 | [+0.37, +1.40] |
| late-wbf I+R class-aware (val-tuned) − RRR | +2.32 | [+1.42, +3.18] | 1.000 | +2.05 | [+0.78, +3.19] |
| late-wbf I+R class-aware (val-tuned) − III | +3.01 | [+2.05, +4.00] | 1.000 | +4.55 | [+3.34, +5.70] |
| RRR − III | +0.69 | [-0.73, +2.19] | 0.883 | +2.50 | [+0.35, +4.76] |
| late-wbf I+R − late-wbf R+R (ctrl) | +0.75 | [-0.05, +1.63] | 0.967 | -0.14 | [-1.46, +1.25] |
| late-nms I+R − late-nms R+R (ctrl) | +0.20 | [-0.88, +1.05] | 0.637 | -0.39 | [-1.76, +0.98] |
| MIDIR − MIDRR | +0.79 | [+0.07, +1.53] | 0.983 | +0.98 | [-0.05, +2.12] |
| MIDIR − late-wbf I+R | -0.85 | [-1.62, -0.12] | 0.010 | -2.45 | [-3.42, -1.40] |

## Per-class paired deltas

| A − B | class | Δ | 95% CI |
|---|---|---:|---|
| IRI − RRR | fence_pole | +4.03 | [+0.22, +8.54] |
| IRI − RRR | gantry_sign_pole | +1.13 | [-0.99, +3.49] |
| IRI − RRR | light_pole | +2.67 | [+1.73, +3.65] |
| IRI − RRR | traffic_pole | +0.14 | [-1.97, +2.55] |
| IRI − III | fence_pole | +1.29 | [+0.17, +2.92] |
| IRI − III | gantry_sign_pole | +2.20 | [+0.38, +4.64] |
| IRI − III | light_pole | +1.62 | [+0.68, +2.69] |
| IRI − III | traffic_pole | +5.63 | [+2.06, +9.03] |
| late-wbf I+R − RRR | fence_pole | +2.90 | [+0.75, +6.42] |
| late-wbf I+R − RRR | gantry_sign_pole | +2.45 | [+1.18, +3.45] |
| late-wbf I+R − RRR | light_pole | +2.39 | [+1.63, +3.18] |
| late-wbf I+R − RRR | traffic_pole | +1.19 | [-0.92, +3.28] |
| late-wbf I+R − III | fence_pole | +0.16 | [-0.88, +1.78] |
| late-wbf I+R − III | gantry_sign_pole | +3.52 | [+2.26, +5.06] |
| late-wbf I+R − III | light_pole | +1.34 | [+0.69, +2.07] |
| late-wbf I+R − III | traffic_pole | +6.67 | [+4.48, +8.71] |
| late-nms I+R − RRR | fence_pole | +2.74 | [-0.01, +6.27] |
| late-nms I+R − RRR | gantry_sign_pole | +0.28 | [-1.21, +1.48] |
| late-nms I+R − RRR | light_pole | +1.39 | [+0.54, +2.09] |
| late-nms I+R − RRR | traffic_pole | -0.05 | [-2.21, +2.31] |
| late-nms I+R − III | fence_pole | -0.01 | [-0.61, +0.78] |
| late-nms I+R − III | gantry_sign_pole | +1.34 | [-0.09, +3.23] |
| late-nms I+R − III | light_pole | +0.35 | [-0.31, +1.11] |
| late-nms I+R − III | traffic_pole | +5.44 | [+3.49, +7.62] |
| MIDIR − RRR | fence_pole | +2.16 | [+0.06, +5.23] |
| MIDIR − RRR | gantry_sign_pole | -0.06 | [-1.99, +1.19] |
| MIDIR − RRR | light_pole | +1.85 | [+1.08, +2.71] |
| MIDIR − RRR | traffic_pole | +1.60 | [+0.21, +2.91] |
| MIDIR − III | fence_pole | -0.59 | [-1.92, +1.06] |
| MIDIR − III | gantry_sign_pole | +1.00 | [-0.83, +2.68] |
| MIDIR − III | light_pole | +0.81 | [-0.40, +2.05] |
| MIDIR − III | traffic_pole | +7.08 | [+3.23, +10.43] |
| MIDRR − RRR | fence_pole | +0.41 | [-0.36, +2.05] |
| MIDRR − RRR | gantry_sign_pole | +1.21 | [-0.26, +2.61] |
| MIDRR − RRR | light_pole | +1.16 | [+0.20, +1.92] |
| MIDRR − RRR | traffic_pole | -0.39 | [-1.57, +0.81] |
| MIDRR − III | fence_pole | -2.33 | [-4.90, +0.47] |
| MIDRR − III | gantry_sign_pole | +2.27 | [+0.04, +4.71] |
| MIDRR − III | light_pole | +0.12 | [-1.38, +1.81] |
| MIDRR − III | traffic_pole | +5.09 | [+1.22, +8.67] |
| RRR − III | fence_pole | -2.75 | [-6.31, +0.54] |
| RRR − III | gantry_sign_pole | +1.07 | [-0.87, +3.37] |
| RRR − III | light_pole | -1.05 | [-2.11, +0.22] |
| RRR − III | traffic_pole | +5.49 | [+1.80, +8.95] |

Class-aware weights (weight on the intensity model, 0 = range only, 1 = intensity only; order fence, gantry, light, traffic), per seed, tuned on validation: [0.75, 0.25, 0.25, 0.25]; [0.5, 0.75, 1.0, 0.25]; [0.5, 0.5, 0.25, 0.25]
