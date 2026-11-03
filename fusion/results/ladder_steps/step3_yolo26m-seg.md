# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR-mr2@1024 | 14.61 ± 2.35 | 46.17 ± 4.17 | 31.08 ± 2.19 |
| IRI-mr2@1024 | 16.60 ± 0.43 | 51.01 ± 0.82 | 32.31 ± 0.36 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |

## Paired deltas vs `RRR-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2@1024 − RRR-mr2@1024 | +1.99 | [+0.73, +3.61] | 1.000 | +1.22 | [-0.55, +2.83] |
