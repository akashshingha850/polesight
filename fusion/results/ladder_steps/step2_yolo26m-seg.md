# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR@1024 | 12.47 ± 0.67 | 41.71 ± 0.28 | 31.34 ± 0.23 |
| RRR-mr2@1024 | 14.61 ± 2.35 | 46.17 ± 4.17 | 31.08 ± 2.19 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@1024 | 3.64 ± 0.53 | 15.63 ± 1.72 | 12.59 ± 1.11 | 18.04 ± 0.58 |
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |

## Paired deltas vs `RRR@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − RRR@1024 | +2.13 | [+1.36, +3.00] | 1.000 | -0.25 | [-1.20, +0.92] |
