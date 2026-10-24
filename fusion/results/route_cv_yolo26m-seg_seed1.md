# Route-grouped cross-validation: yolo26m-seg @ 1024 px

Out-of-fold native mask / box mAP50-95 over all 1088 frames: each frame is scored once, by the fold model that never saw its route (`fusion/build_cv_splits.py`, `fusion/cv_eval.py`). Seeds [1]: each seed's folds are pooled; values are seed means, deltas are seed-mean deltas with paired 95% bootstrap CIs over the frames (one draw rescoring every seed of both arms).

## Pooled over all routes

| Arm | Mask | Mask per seed | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 10.59 | 10.59 | 22.45 | 3.12 | 11.28 | 14.87 | 13.08 |
| RRR-mr2 | 10.14 | 10.14 | 23.28 | 1.15 | 12.44 | 13.61 | 13.37 |
| IRI-mr1-p2-bc | 11.46 | 11.46 | 22.82 | 2.81 | 12.48 | 16.09 | 14.47 |
| RRR-mr1-p2-bc | 11.01 | 11.01 | 23.16 | 1.08 | 13.75 | 14.82 | 14.37 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | Δ per seed | P(Δ>0) | Box Δ [95% CI] | fence_pole Δ [95% CI] |
|---|---|---|---|---:|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | mask head, IRI | +0.87 [+0.44, +1.40] | +0.87 | 1.000 | +0.37 [-0.20, +0.89] | -0.31 [-0.82, +0.42] |
| RRR-mr1-p2-bc − RRR-mr2 | mask head, RRR | +0.86 [+0.49, +1.23] | +0.86 | 1.000 | -0.13 [-0.71, +0.41] | -0.07 [-0.37, +0.28] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | intensity, best recipe | +0.45 [-0.09, +1.05] | +0.45 | 0.947 | -0.34 [-1.11, +0.34] | +1.73 [+0.84, +2.84] |
| IRI-mr2 − RRR-mr2 | intensity, stock head | +0.45 [+0.03, +0.85] | +0.45 | 0.983 | -0.84 [-1.52, -0.09] | +1.98 [+1.26, +2.68] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | -0.31 [-0.82, +0.42] | +1.19 [-0.03, +2.49] | +1.21 [+0.54, +1.93] | +1.39 [+0.66, +2.17] |
| RRR-mr1-p2-bc − RRR-mr2 | -0.07 [-0.37, +0.28] | +1.31 [+0.31, +2.31] | +1.21 [+0.56, +1.85] | +1.00 [+0.25, +1.70] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | +1.73 [+0.84, +2.84] | -1.27 [-2.40, +0.00] | +1.27 [+0.49, +2.07] | +0.10 [-0.92, +1.28] |
| IRI-mr2 − RRR-mr2 | +1.98 [+1.26, +2.68] | -1.15 [-2.16, -0.04] | +1.26 [+0.72, +1.76] | -0.29 [-1.30, +0.67] |

## Per fold (held-out routes), native mask, seed mean

| Arm | 0: Hava_E18 | 1: vt7 | 2: alakylantie/University-tuira-isko | 3: x200go, alakylantie/isko-university | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 20.34 | 3.79 | 12.44 | 15.42 | 17.47 |
| RRR-mr2 | 16.66 | 2.87 | 13.03 | 15.65 | 12.16 |
| IRI-mr1-p2-bc | 16.67 | 3.75 | 14.88 | 17.23 | 19.10 |
| RRR-mr1-p2-bc | 14.42 | 4.18 | 15.55 | 16.56 | 13.36 |

## Per fold, fence_pole mask (only folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| IRI-mr2 | 2.99 | 2.94 | 15.11 |
| RRR-mr2 | 1.26 | 1.48 | 0.04 |
| IRI-mr1-p2-bc | 3.17 | 2.13 | 22.18 |
| RRR-mr1-p2-bc | 1.48 | 1.26 | 0.00 |

Folds where a collapsed fp16 run was replaced by its bf16 rerun: IRI-mr2 fold s1 0 → `yolo26m-seg_IRI-mr2-cv0-bf16_1024_s1`

Zero-validation epochs in the fold models used: none
