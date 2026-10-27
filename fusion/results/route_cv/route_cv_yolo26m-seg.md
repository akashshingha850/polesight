# Route-grouped cross-validation: yolo26m-seg @ 1024 px

Out-of-fold native mask / box mAP50-95 over all 1088 frames: each frame is scored once, by the fold model that never saw its route (`fusion/build_cv_splits.py`, `fusion/cv_eval.py`). Seeds [0, 1]: each seed's folds are pooled; values are seed means, deltas are seed-mean deltas with paired 95% bootstrap CIs over the frames (one draw rescoring every seed of both arms).

## Pooled over all routes

| Arm | Mask | Mask per seed | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 10.67 | 10.75, 10.59 | 22.39 | 2.72 | 11.53 | 14.86 | 13.56 |
| RRR-mr2 | 10.17 | 10.19, 10.14 | 22.99 | 1.13 | 12.46 | 13.61 | 13.47 |
| IRI-mr1-p2-bc | 11.28 | 11.10, 11.46 | 23.09 | 2.87 | 11.78 | 16.13 | 14.35 |
| RRR-mr1-p2-bc | 10.90 | 10.80, 11.01 | 23.02 | 1.07 | 13.49 | 14.70 | 14.35 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | Δ per seed | P(Δ>0) | Box Δ [95% CI] | fence_pole Δ [95% CI] |
|---|---|---|---|---:|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | mask head, IRI | +0.61 [+0.35, +0.95] | +0.35, +0.87 | 1.000 | +0.70 [+0.32, +1.06] | +0.14 [-0.13, +0.48] |
| RRR-mr1-p2-bc − RRR-mr2 | mask head, RRR | +0.74 [+0.47, +1.06] | +0.61, +0.86 | 1.000 | +0.03 [-0.35, +0.39] | -0.06 [-0.26, +0.17] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | intensity, best recipe | +0.38 [-0.07, +0.85] | +0.30, +0.45 | 0.953 | +0.07 [-0.59, +0.68] | +1.80 [+1.13, +2.54] |
| IRI-mr2 − RRR-mr2 | intensity, stock head | +0.50 [+0.19, +0.87] | +0.56, +0.45 | 1.000 | -0.61 [-1.19, -0.05] | +1.59 [+1.01, +2.22] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | +0.14 [-0.13, +0.48] | +0.25 [-0.50, +1.05] | +1.27 [+0.72, +1.82] | +0.79 [+0.17, +1.36] |
| RRR-mr1-p2-bc − RRR-mr2 | -0.06 [-0.26, +0.17] | +1.03 [+0.28, +1.85] | +1.09 [+0.51, +1.68] | +0.89 [+0.37, +1.52] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | +1.80 [+1.13, +2.54] | -1.71 [-2.62, -0.68] | +1.43 [+0.78, +2.09] | -0.01 [-1.09, +0.94] |
| IRI-mr2 − RRR-mr2 | +1.59 [+1.01, +2.22] | -0.93 [-1.69, -0.08] | +1.25 [+0.75, +1.77] | +0.09 [-0.74, +0.98] |

## Per fold (held-out routes), native mask, seed mean

| Arm | 0: Hava_E18 | 1: vt7 | 2: alakylantie/University-tuira-isko | 3: x200go, alakylantie/isko-university | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 20.06 | 3.45 | 13.30 | 15.47 | 16.63 |
| RRR-mr2 | 16.15 | 2.98 | 12.99 | 15.47 | 12.16 |
| IRI-mr1-p2-bc | 16.51 | 3.77 | 14.53 | 17.52 | 17.41 |
| RRR-mr1-p2-bc | 13.95 | 3.99 | 15.36 | 16.84 | 13.18 |

## Per fold, fence_pole mask (only folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| IRI-mr2 | 2.94 | 2.47 | 13.91 |
| RRR-mr2 | 1.63 | 1.40 | 0.02 |
| IRI-mr1-p2-bc | 3.10 | 2.45 | 18.79 |
| RRR-mr1-p2-bc | 1.41 | 1.29 | 0.00 |

Folds where a collapsed fp16 run was replaced by its bf16 rerun: IRI-mr2 fold s1 0 → `yolo26m-seg_IRI-mr2-cv0-bf16_1024_s1`; RRR-mr2 fold s0 2 → `yolo26m-seg_RRR-mr2-cv2-bf16_1024_s0`; RRR-mr1-p2-bc fold s0 3 → `yolo26m-seg_RRR-mr1-p2-bc-cv3-bf16_1024_s0`

Zero-validation epochs in the fold models used: none
