# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | gt_crop_pad2 mask | proto mask | pad1 mask | pad2 mask | tol1 mask | low mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.62 ± 0.26 | 59.92 ± 0.29 | 57.58 ± 0.40 | 34.87 ± 0.46 | 14.37 ± 0.22 | 10.51 ± 0.05 | 29.04 ± 0.24 | 63.80 ± 0.24 | 52.29 ± 0.53 | 32.71 ± 0.16 |
| IRI-mr2-s2@1024 | 17.06 ± 0.15 | 59.17 ± 0.95 | 57.41 ± 0.98 | 39.49 ± 0.61 | 15.39 ± 0.38 | 11.94 ± 0.25 | 28.91 ± 0.43 | 62.73 ± 0.58 | 52.42 ± 0.45 | 31.84 ± 0.21 |
| IRI-mr2-p2@1024 | 18.11 ± 0.48 | 60.08 ± 1.44 | 57.75 ± 1.73 | 43.38 ± 0.94 | 16.58 ± 0.46 | 13.37 ± 0.60 | 29.88 ± 0.55 | 64.03 ± 1.36 | 53.67 ± 0.92 | 33.09 ± 0.62 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |
| IRI-mr2-s2@1024 | 7.50 ± 0.22 | 19.20 ± 0.96 | 22.62 ± 0.63 | 18.93 ± 0.99 |
| IRI-mr2-p2@1024 | 7.31 ± 0.78 | 20.33 ± 0.85 | 24.66 ± 0.80 | 20.16 ± 0.97 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2-s2@1024 − IRI-mr2@1024 | +0.44 | [-0.24, +1.23] | 0.883 | -0.87 | [-1.79, +0.03] |
| IRI-mr2-p2@1024 − IRI-mr2@1024 | +1.49 | [+0.73, +2.27] | 1.000 | +0.38 | [-0.50, +1.29] |
