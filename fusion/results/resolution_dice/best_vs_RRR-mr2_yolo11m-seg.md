# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 14.73 ± 0.71 | 56.58 ± 1.13 | 48.60 ± 0.39 | 31.29 ± 0.47 |
| IRI-mr2@1024 | 16.62 ± 0.26 | 59.92 ± 0.29 | 52.29 ± 0.53 | 32.71 ± 0.16 |
| RRR-mr2-dice1@1024 | 15.38 ± 0.40 | 57.00 ± 1.14 | 49.35 ± 1.10 | 31.85 ± 0.65 |
| IRI-mr2-dice1@1024 | 15.89 ± 0.59 | 58.74 ± 0.97 | 50.44 ± 2.17 | 31.83 ± 0.68 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 3.26 ± 0.19 | 17.66 ± 1.72 | 18.85 ± 1.85 | 19.15 ± 1.46 |
| IRI-mr2@1024 | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |
| RRR-mr2-dice1@1024 | 3.59 ± 0.54 | 19.11 ± 1.10 | 19.78 ± 0.47 | 19.04 ± 1.47 |
| IRI-mr2-dice1@1024 | 7.09 ± 0.52 | 16.41 ± 0.41 | 20.63 ± 0.51 | 19.45 ± 1.46 |

## Paired deltas vs `RRR-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2@1024 − RRR-mr2@1024 | +1.89 | [+0.47, +3.45] | 0.997 | +1.42 | [-0.23, +3.32] |
| RRR-mr2-dice1@1024 − RRR-mr2@1024 | +0.65 | [+0.07, +1.31] | 0.980 | +0.56 | [-0.19, +1.58] |
| IRI-mr2-dice1@1024 − RRR-mr2@1024 | +1.16 | [-0.11, +2.56] | 0.960 | +0.54 | [-1.01, +2.16] |
