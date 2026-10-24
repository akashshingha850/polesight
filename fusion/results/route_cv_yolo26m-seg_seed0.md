# Route-grouped cross-validation: yolo26m-seg @ 1024 px

Out-of-fold native mask / box mAP50-95 over all 1088 frames: each frame is scored once, by the fold model that never saw its route (`fusion/build_cv_splits.py`, `fusion/cv_eval.py`). Seeds [0]: each seed's folds are pooled; values are seed means, deltas are seed-mean deltas with paired 95% bootstrap CIs over the frames (one draw rescoring every seed of both arms).

## Pooled over all routes

| Arm | Mask | Mask per seed | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 10.75 | 10.75 | 22.33 | 2.32 | 11.77 | 14.85 | 14.04 |
| RRR-mr2 | 10.19 | 10.19 | 22.70 | 1.11 | 12.48 | 13.60 | 13.56 |
| IRI-mr1-p2-bc | 11.10 | 11.10 | 23.35 | 2.92 | 11.07 | 16.18 | 14.23 |
| RRR-mr1-p2-bc | 10.80 | 10.80 | 22.88 | 1.06 | 13.23 | 14.58 | 14.33 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | Δ per seed | P(Δ>0) | Box Δ [95% CI] | fence_pole Δ [95% CI] |
|---|---|---|---|---:|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | mask head, IRI | +0.35 [-0.08, +0.72] | +0.35 | 0.953 | +1.02 [+0.45, +1.50] | +0.60 [+0.18, +1.01] |
| RRR-mr1-p2-bc − RRR-mr2 | mask head, RRR | +0.61 [+0.28, +1.04] | +0.61 | 1.000 | +0.18 [-0.38, +0.64] | -0.05 [-0.34, +0.24] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | intensity, best recipe | +0.30 [-0.16, +0.84] | +0.30 | 0.900 | +0.47 [-0.19, +1.11] | +1.87 [+1.31, +2.49] |
| IRI-mr2 − RRR-mr2 | intensity, stock head | +0.56 [+0.15, +1.06] | +0.56 | 0.997 | -0.37 [-1.14, +0.31] | +1.21 [+0.67, +1.93] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| IRI-mr1-p2-bc − IRI-mr2 | +0.60 [+0.18, +1.01] | -0.70 [-1.84, +0.30] | +1.33 [+0.63, +1.91] | +0.19 [-0.67, +0.87] |
| RRR-mr1-p2-bc − RRR-mr2 | -0.05 [-0.34, +0.24] | +0.74 [-0.15, +1.83] | +0.98 [+0.32, +1.71] | +0.77 [+0.02, +1.59] |
| IRI-mr1-p2-bc − RRR-mr1-p2-bc | +1.87 [+1.31, +2.49] | -2.15 [-3.28, -0.96] | +1.60 [+0.93, +2.34] | -0.11 [-1.34, +1.05] |
| IRI-mr2 − RRR-mr2 | +1.21 [+0.67, +1.93] | -0.71 [-1.73, +0.47] | +1.24 [+0.67, +1.89] | +0.48 [-0.46, +1.67] |

## Per fold (held-out routes), native mask, seed mean

| Arm | 0: Hava_E18 | 1: vt7 | 2: alakylantie/University-tuira-isko | 3: x200go, alakylantie/isko-university | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| IRI-mr2 | 19.78 | 3.11 | 14.16 | 15.52 | 15.79 |
| RRR-mr2 | 15.65 | 3.10 | 12.95 | 15.30 | 12.17 |
| IRI-mr1-p2-bc | 16.35 | 3.79 | 14.17 | 17.81 | 15.71 |
| RRR-mr1-p2-bc | 13.47 | 3.79 | 15.17 | 17.13 | 13.00 |

## Per fold, fence_pole mask (only folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| IRI-mr2 | 2.89 | 1.99 | 12.70 |
| RRR-mr2 | 1.99 | 1.31 | 0.00 |
| IRI-mr1-p2-bc | 3.04 | 2.77 | 15.40 |
| RRR-mr1-p2-bc | 1.34 | 1.33 | 0.00 |

Folds where a collapsed fp16 run was replaced by its bf16 rerun: RRR-mr2 fold s0 2 → `yolo26m-seg_RRR-mr2-cv2-bf16_1024_s0`; RRR-mr1-p2-bc fold s0 3 → `yolo26m-seg_RRR-mr1-p2-bc-cv3-bf16_1024_s0`

Zero-validation epochs in the fold models used: none
