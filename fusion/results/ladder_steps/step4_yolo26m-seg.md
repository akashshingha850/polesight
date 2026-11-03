# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| IRI-mr2@1024 | 16.60 ± 0.43 | 51.01 ± 0.82 | 32.31 ± 0.36 |
| IRI-mr2-p2@1024 | 18.24 ± 0.19 | 53.75 ± 0.89 | 32.52 ± 0.26 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |
| IRI-mr2-p2@1024 | 8.05 ± 0.53 | 19.65 ± 0.95 | 24.46 ± 0.06 | 20.79 ± 1.13 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2-p2@1024 − IRI-mr2@1024 | +1.64 | [+0.77, +2.28] | 1.000 | +0.22 | [-1.00, +1.08] |
