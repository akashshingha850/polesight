# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | coarse mask | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|
| RRR@640 | 9.03 ± 0.38 | 4.53 ± 0.32 | 53.40 ± 0.17 | 19.39 ± 0.42 | 29.26 ± 0.65 |
| RRR-mr2@640 | 7.02 ± 0.33 | 7.23 ± 0.42 | 53.64 ± 0.67 | 31.78 ± 0.65 | 29.73 ± 0.24 |
| RRR@1024 | 13.03 ± 0.31 | 12.47 ± 0.67 | 55.47 ± 0.50 | 41.71 ± 0.28 | 31.34 ± 0.23 |
| RRR-mr2@1024 | 11.97 ± 0.07 | 14.61 ± 2.35 | 54.60 ± 2.51 | 46.17 ± 4.17 | 31.08 ± 2.19 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@640 | 1.06 ± 0.16 | 5.67 ± 0.88 | 1.63 ± 0.30 | 9.76 ± 0.21 |
| RRR-mr2@640 | 1.71 ± 0.09 | 9.79 ± 1.03 | 6.08 ± 0.22 | 11.33 ± 0.46 |
| RRR@1024 | 3.64 ± 0.53 | 15.63 ± 1.72 | 12.59 ± 1.11 | 18.04 ± 0.58 |
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |

## Paired deltas vs `RRR@640` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@640 − RRR@640 | +2.70 | [+1.92, +3.56] | 1.000 | +0.47 | [-0.61, +1.48] |
| RRR@1024 − RRR@640 | +7.94 | [+6.64, +9.58] | 1.000 | +2.08 | [+0.56, +3.65] |
| RRR-mr2@1024 − RRR@640 | +10.08 | [+8.67, +11.75] | 1.000 | +1.82 | [+0.61, +3.27] |
