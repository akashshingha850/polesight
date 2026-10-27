# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | proto mask | pad1 mask | tol1 mask | low mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IRI-mr2-p2@1024 | 18.11 ± 0.48 | 60.08 ± 1.44 | 43.38 ± 0.94 | 16.58 ± 0.46 | 29.88 ± 0.55 | 64.03 ± 1.36 | 53.67 ± 0.92 | 33.09 ± 0.62 |
| IRI-mr2-p2-bc@1024 | 18.00 ± 0.26 | 59.20 ± 0.78 | 42.02 ± 0.60 | 16.63 ± 0.35 | 29.83 ± 0.36 | 63.80 ± 0.59 | 53.70 ± 0.32 | 32.95 ± 0.55 |
| IRI-mr1-p2-bc@1024 | 19.13 ± 0.14 | 59.15 ± 0.56 | 42.66 ± 0.48 | 18.08 ± 0.35 | 30.10 ± 0.33 | 63.80 ± 0.42 | 54.07 ± 1.13 | 32.22 ± 0.36 |
| IRI-mr2@1024 | 16.62 ± 0.26 | 59.92 ± 0.29 | 34.87 ± 0.46 | 14.37 ± 0.22 | 29.04 ± 0.24 | 63.80 ± 0.24 | 52.29 ± 0.53 | 32.71 ± 0.16 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2-p2@1024 | 7.31 ± 0.78 | 20.33 ± 0.85 | 24.66 ± 0.80 | 20.16 ± 0.97 |
| IRI-mr2-p2-bc@1024 | 7.76 ± 0.53 | 18.77 ± 0.63 | 23.63 ± 0.69 | 21.86 ± 0.28 |
| IRI-mr1-p2-bc@1024 | 7.59 ± 1.02 | 20.62 ± 0.22 | 26.94 ± 0.60 | 21.38 ± 0.82 |
| IRI-mr2@1024 | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |

## Paired deltas vs `IRI-mr2-p2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2-p2-bc@1024 − IRI-mr2-p2@1024 | -0.11 | [-0.98, +0.60] | 0.410 | -0.14 | [-1.06, +0.71] |
| IRI-mr1-p2-bc@1024 − IRI-mr2-p2@1024 | +1.02 | [+0.06, +2.00] | 0.983 | -0.87 | [-1.81, +0.04] |
| IRI-mr2@1024 − IRI-mr2-p2@1024 | -1.49 | [-2.27, -0.73] | 0.000 | -0.38 | [-1.29, +0.50] |
