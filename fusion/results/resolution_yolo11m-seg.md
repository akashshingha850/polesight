# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | coarse mask | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|
| RRR@640 | 10.03 ± 0.27 | 3.88 ± 0.18 | 51.00 ± 0.80 | 16.77 ± 0.62 | 26.55 ± 0.68 |
| RRR-mr2@640 | 8.13 ± 0.81 | 6.19 ± 0.71 | 51.26 ± 0.38 | 27.70 ± 2.12 | 26.33 ± 0.82 |
| RRR@1024 | 14.20 ± 0.45 | 12.38 ± 0.21 | 57.37 ± 1.19 | 42.78 ± 0.82 | 31.28 ± 0.39 |
| RRR-mr2@1024 | 12.12 ± 0.85 | 14.73 ± 0.71 | 56.58 ± 1.13 | 48.60 ± 0.39 | 31.29 ± 0.47 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@640 | 0.66 ± 0.17 | 5.22 ± 0.37 | 1.53 ± 0.14 | 8.11 ± 0.54 |
| RRR-mr2@640 | 0.97 ± 0.10 | 8.15 ± 1.06 | 5.31 ± 0.71 | 10.35 ± 1.09 |
| RRR@1024 | 4.10 ± 0.70 | 15.22 ± 0.51 | 12.70 ± 0.55 | 17.49 ± 1.10 |
| RRR-mr2@1024 | 3.26 ± 0.19 | 17.66 ± 1.72 | 18.85 ± 1.85 | 19.15 ± 1.46 |

## Paired deltas vs `RRR@640` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@640 − RRR@640 | +2.31 | [+1.39, +3.20] | 1.000 | -0.22 | [-0.90, +0.53] |
| RRR@1024 − RRR@640 | +8.49 | [+6.94, +10.34] | 1.000 | +4.73 | [+3.18, +6.30] |
| RRR-mr2@1024 − RRR@640 | +10.85 | [+9.28, +12.66] | 1.000 | +4.74 | [+3.36, +6.10] |
