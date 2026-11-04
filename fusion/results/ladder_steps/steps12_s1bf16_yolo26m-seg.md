# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR@640 | 4.53 ± 0.32 | 19.39 ± 0.42 | 29.26 ± 0.65 |
| RRR-mr2@1024 | 15.60 ± 0.64 | 48.15 ± 1.13 | 31.17 ± 2.04 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR@640 | 1.06 ± 0.16 | 5.67 ± 0.88 | 1.63 ± 0.30 | 9.76 ± 0.21 |
| RRR-mr2@1024 | 4.18 ± 0.78 | 18.24 ± 0.29 | 20.42 ± 0.83 | 19.54 ± 1.05 |

## Paired deltas vs `RRR@640` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − RRR@640 | +11.07 | [+9.34, +12.96] | 1.000 | +1.91 | [+0.53, +3.47] |
