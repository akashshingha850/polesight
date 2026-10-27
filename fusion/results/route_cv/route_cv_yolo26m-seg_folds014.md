# Route-grouped cross-validation: yolo26m-seg @ 1024 px

Out-of-fold native mask / box mAP50-95 over all 698 frames: each frame is scored once, by the fold model that never saw its route (`fusion/build_cv_splits.py`, `fusion/cv_eval.py`). Seeds [0]: each seed's folds are pooled; values are seed means, deltas are seed-mean deltas with paired 95% bootstrap CIs over the frames (one draw rescoring every seed of both arms).

## Pooled over all routes

| Arm | Mask | Mask per seed | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 11.42 | 11.42 | 19.52 | 2.35 | 12.42 | 20.90 | 9.99 |
| RRR-mr2 | 10.28 | 10.28 | 18.55 | 1.18 | 11.94 | 20.27 | 7.71 |
| IRI-mr1-p2-bc | 10.50 | 10.50 | 19.48 | 2.94 | 13.27 | 17.67 | 8.13 |
| RRR-mr1-p2-bc | 9.54 | 9.54 | 19.28 | 1.10 | 13.21 | 16.35 | 7.48 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | Δ per seed | P(Δ>0) | Box Δ [95% CI] | fence_pole Δ [95% CI] |
|---|---|---|---|---:|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | mask head, IRI | -0.92 [-1.81, -0.25] | -0.92 | 0.003 | -0.05 [-1.27, +0.94] | +0.59 [+0.15, +0.92] |
| RRR-mr1-p2-bc − RRR-mr2 | mask head, RRR | -0.74 [-1.48, -0.04] | -0.74 | 0.020 | +0.73 [-0.20, +1.65] | -0.08 [-0.37, +0.18] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | intensity, best recipe | +0.96 [+0.18, +1.71] | +0.96 | 0.993 | +0.19 [-0.89, +1.30] | +1.84 [+1.27, +2.48] |
| IRI-mr2 − RRR-mr2 | intensity, stock head | +1.14 [+0.27, +1.98] | +1.14 | 0.997 | +0.97 [-0.25, +2.14] | +1.17 [+0.55, +1.86] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | +0.59 [+0.15, +0.92] | +0.84 [-1.44, +2.96] | -3.23 [-4.65, -1.97] | -1.87 [-3.33, -0.62] |
| RRR-mr1-p2-bc − RRR-mr2 | -0.08 [-0.37, +0.18] | +1.27 [-0.83, +3.23] | -3.92 [-5.19, -2.90] | -0.23 [-1.50, +0.86] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | +1.84 [+1.27, +2.48] | +0.05 [-2.36, +2.33] | +1.32 [+0.40, +2.16] | +0.64 [-1.03, +2.24] |
| IRI-mr2 − RRR-mr2 | +1.17 [+0.55, +1.86] | +0.48 [-2.15, +2.43] | +0.63 [-0.18, +1.56] | +2.28 [+0.78, +3.88] |

## Per fold (held-out routes), native mask, seed mean

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| IRI-mr2 | 19.78 | 3.11 | 15.79 |
| RRR-mr2 | 15.65 | 3.10 | 12.17 |
| IRI-mr1-p2-bc | 16.35 | 3.79 | 15.71 |
| RRR-mr1-p2-bc | 13.47 | 3.79 | 13.00 |

## Per fold, fence_pole mask (only folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| IRI-mr2 | 2.89 | 1.99 | 12.70 |
| RRR-mr2 | 1.99 | 1.31 | 0.00 |
| IRI-mr1-p2-bc | 3.04 | 2.77 | 15.40 |
| RRR-mr1-p2-bc | 1.34 | 1.33 | 0.00 |

Zero-validation epochs in the fold models used: none
