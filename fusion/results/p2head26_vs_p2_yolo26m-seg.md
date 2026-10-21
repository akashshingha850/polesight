# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| IRI-mr2-p2@1024 | 18.24 ± 0.19 | 53.75 ± 0.89 | 32.52 ± 0.26 |
| IRI-mr1-p2-bc@1024 | 19.46 ± 0.23 | 54.03 ± 0.53 | 32.50 ± 0.08 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2-p2@1024 | 8.05 ± 0.53 | 19.65 ± 0.95 | 24.46 ± 0.06 | 20.79 ± 1.13 |
| IRI-mr1-p2-bc@1024 | 8.59 ± 0.26 | 19.29 ± 0.58 | 26.69 ± 0.09 | 23.26 ± 0.91 |

## Paired deltas vs `IRI-mr2-p2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr1-p2-bc@1024 − IRI-mr2-p2@1024 | +1.22 | [+0.30, +2.18] | 1.000 | -0.02 | [-0.83, +0.91] |
