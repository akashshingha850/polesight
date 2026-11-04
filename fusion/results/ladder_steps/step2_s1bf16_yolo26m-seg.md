# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR@1024 | 12.47 ± 0.67 | 41.71 ± 0.28 | 31.34 ± 0.23 |
| RRR-mr2@1024 | 15.60 ± 0.64 | 48.15 ± 1.13 | 31.17 ± 2.04 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@1024 | 3.64 ± 0.53 | 15.63 ± 1.72 | 12.59 ± 1.11 | 18.04 ± 0.58 |
| RRR-mr2@1024 | 4.18 ± 0.78 | 18.24 ± 0.29 | 20.42 ± 0.83 | 19.54 ± 1.05 |

## Paired deltas vs `RRR@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − RRR@1024 | +3.12 | [+2.18, +4.06] | 1.000 | -0.17 | [-1.07, +0.86] |
