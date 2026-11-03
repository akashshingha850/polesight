# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR@640 | 4.53 ± 0.32 | 19.39 ± 0.42 | 29.26 ± 0.65 |
| RRR@1024 | 12.47 ± 0.67 | 41.71 ± 0.28 | 31.34 ± 0.23 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@640 | 1.06 ± 0.16 | 5.67 ± 0.88 | 1.63 ± 0.30 | 9.76 ± 0.21 |
| RRR@1024 | 3.64 ± 0.53 | 15.63 ± 1.72 | 12.59 ± 1.11 | 18.04 ± 0.58 |

## Paired deltas vs `RRR@640` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR@1024 − RRR@640 | +7.94 | [+6.64, +9.58] | 1.000 | +2.08 | [+0.56, +3.65] |
