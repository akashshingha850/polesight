# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | pad1 mask | pad2 mask | gt mask | gt_crop mask | gt_crop_pad2 mask | grid4 mask | grid2 mask | proto mask | rowline mask | tol1 mask | gt_tol1 mask | low mask | gt_low mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.62 ± 0.26 | 14.37 ± 0.22 | 10.51 ± 0.05 | 59.92 ± 0.29 | 50.89 ± 0.67 | 57.58 ± 0.40 | 15.29 ± 0.74 | 47.04 ± 0.55 | 34.87 ± 0.46 | 15.62 ± 0.11 | 29.04 ± 0.24 | 60.84 ± 0.32 | 63.80 ± 0.24 | 66.94 ± 0.32 | 52.29 ± 0.53 | 32.71 ± 0.16 |
| RRR-mr2@1024 | 14.73 ± 0.71 | 12.62 ± 1.24 | 9.03 ± 0.91 | 56.58 ± 1.13 | 48.45 ± 1.39 | 54.90 ± 0.94 | 13.70 ± 0.09 | 44.17 ± 0.87 | 31.97 ± 1.13 | 13.71 ± 0.64 | 26.30 ± 0.74 | 57.26 ± 1.14 | 59.56 ± 1.04 | 62.70 ± 1.25 | 48.60 ± 0.39 | 31.29 ± 0.47 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |
| RRR-mr2@1024 | 3.26 ± 0.19 | 17.66 ± 1.72 | 18.85 ± 1.85 | 19.15 ± 1.46 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − IRI-mr2@1024 | -1.89 | [-3.45, -0.47] | 0.003 | -1.42 | [-3.32, +0.23] |
