# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2, 3, 4], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.72 ± 0.28 | 59.62 ± 0.59 | 52.21 ± 0.39 | 32.71 ± 0.18 |
| IRI-mr1-p2-bc@1024 | 18.88 ± 0.44 | 59.25 ± 0.50 | 53.88 ± 0.88 | 32.06 ± 0.51 |
| RRR-mr1-p2-bc@1024 | 18.32 ± 0.34 | 56.61 ± 0.52 | 51.54 ± 1.03 | 31.34 ± 0.60 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 7.58 ± 0.81 | 18.39 ± 0.92 | 21.35 ± 0.66 | 19.58 ± 0.46 |
| IRI-mr1-p2-bc@1024 | 6.88 ± 1.24 | 20.71 ± 0.37 | 26.84 ± 0.58 | 21.09 ± 0.72 |
| RRR-mr1-p2-bc@1024 | 4.28 ± 0.70 | 20.17 ± 0.87 | 26.15 ± 0.63 | 22.68 ± 1.59 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr1-p2-bc@1024 − IRI-mr2@1024 | +2.16 | [+1.08, +3.34] | 1.000 | -0.65 | [-1.59, +0.52] |
| RRR-mr1-p2-bc@1024 − IRI-mr2@1024 | +1.60 | [-0.04, +3.39] | 0.967 | -1.38 | [-2.93, +0.19] |
