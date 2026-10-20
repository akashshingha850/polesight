# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | pad1 mask | pad2 mask | gt mask | gt_crop mask | gt_crop_pad2 mask | grid4 mask | grid2 mask | proto mask | rowline mask | tol1 mask | gt_tol1 mask | low mask | gt_low mask | native mask AP50 | box |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.60 ± 0.43 | 14.62 ± 0.36 | 10.54 ± 0.42 | 58.07 ± 1.14 | 49.51 ± 1.02 | 55.98 ± 0.72 | 13.99 ± 0.98 | 45.12 ± 0.94 | 30.61 ± 0.79 | 15.62 ± 0.38 | 28.51 ± 0.36 | 58.87 ± 1.12 | 61.92 ± 0.68 | 64.70 ± 0.89 | 51.01 ± 0.82 | 32.31 ± 0.36 |
| RRR-mr2@1024 | 14.61 ± 2.35 | 11.62 ± 2.70 | 8.25 ± 1.99 | 54.60 ± 2.51 | 47.62 ± 1.78 | 53.26 ± 2.57 | 13.01 ± 0.55 | 42.24 ± 1.63 | 27.32 ± 3.21 | 13.55 ± 1.46 | 25.71 ± 2.69 | 55.22 ± 2.41 | 56.75 ± 2.98 | 60.10 ± 2.24 | 46.17 ± 4.17 | 31.08 ± 2.19 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − IRI-mr2@1024 | -1.99 | [-3.61, -0.73] | 0.000 | -1.22 | [-2.83, +0.55] |
