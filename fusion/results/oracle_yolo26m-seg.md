# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | coarse mask | native mask | gt mask | box mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|
| RRR@640 | 9.03 ± 0.38 | 4.53 ± 0.32 | 53.40 ± 0.17 | 1.01 ± 0.10 | 19.39 ± 0.42 | 29.26 ± 0.65 |
| III@640 | 7.29 ± 0.62 | 3.22 ± 0.34 | 49.45 ± 3.60 | 1.19 ± 0.07 | 16.19 ± 1.32 | 24.96 ± 1.92 |
| IRI@640 | 8.66 ± 0.09 | 4.36 ± 0.35 | 56.44 ± 1.24 | 1.70 ± 0.05 | 19.74 ± 1.69 | 29.38 ± 0.33 |
| MIDIR@640 | 9.28 ± 0.26 | 4.80 ± 0.44 | 57.32 ± 1.43 | 1.43 ± 0.09 | 20.65 ± 0.89 | 31.26 ± 1.62 |
| MIDRR@640 | 9.01 ± 0.24 | 4.59 ± 0.52 | 53.60 ± 1.62 | 1.11 ± 0.13 | 19.53 ± 1.94 | 29.27 ± 0.50 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@640 | 1.06 ± 0.16 | 5.67 ± 0.88 | 1.63 ± 0.30 | 9.76 ± 0.21 |
| III@640 | 1.67 ± 0.39 | 4.72 ± 0.59 | 1.12 ± 0.06 | 5.38 ± 0.77 |
| IRI@640 | 2.06 ± 0.18 | 5.07 ± 1.08 | 1.48 ± 0.13 | 8.82 ± 0.38 |
| MIDIR@640 | 1.90 ± 0.34 | 5.26 ± 0.75 | 1.54 ± 0.09 | 10.51 ± 1.14 |
| MIDRR@640 | 1.23 ± 0.51 | 5.66 ± 0.53 | 1.51 ± 0.13 | 9.96 ± 1.04 |

## Paired deltas vs `RRR@640` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| III@640 − RRR@640 | -1.31 | [-1.94, -0.64] | 0.000 | -4.30 | [-6.81, -2.02] |
| IRI@640 − RRR@640 | -0.17 | [-0.80, +0.57] | 0.360 | +0.12 | [-1.41, +1.80] |
| MIDIR@640 − RRR@640 | +0.27 | [-0.18, +0.79] | 0.890 | +2.00 | [+0.88, +3.05] |
| MIDRR@640 − RRR@640 | +0.06 | [-0.32, +0.43] | 0.670 | +0.01 | [-0.80, +0.75] |
