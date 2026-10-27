# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | proto mask | pad1 mask | tol1 mask | low mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.60 ± 0.43 | 58.07 ± 1.14 | 30.61 ± 0.79 | 14.62 ± 0.36 | 28.51 ± 0.36 | 61.92 ± 0.68 | 51.01 ± 0.82 | 32.31 ± 0.36 |
| IRI-mr2-p2@1024 | 18.24 ± 0.19 | 58.35 ± 0.74 | 38.76 ± 0.62 | 16.29 ± 0.19 | 29.86 ± 0.15 | 63.00 ± 0.71 | 53.75 ± 0.89 | 32.52 ± 0.26 |
| IRI-mr1-p2-bc@1024 | 19.46 ± 0.23 | 59.21 ± 0.45 | 40.27 ± 0.80 | 18.63 ± 0.38 | 30.74 ± 0.34 | 63.49 ± 0.80 | 54.03 ± 0.53 | 32.50 ± 0.08 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |
| IRI-mr2-p2@1024 | 8.05 ± 0.53 | 19.65 ± 0.95 | 24.46 ± 0.06 | 20.79 ± 1.13 |
| IRI-mr1-p2-bc@1024 | 8.59 ± 0.26 | 19.29 ± 0.58 | 26.69 ± 0.09 | 23.26 ± 0.91 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2-p2@1024 − IRI-mr2@1024 | +1.64 | [+0.77, +2.28] | 1.000 | +0.22 | [-1.00, +1.08] |
| IRI-mr1-p2-bc@1024 − IRI-mr2@1024 | +2.86 | [+1.79, +3.71] | 1.000 | +0.20 | [-0.82, +0.93] |
