# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 14.61 ± 2.35 | 54.60 ± 2.51 | 46.17 ± 4.17 | 31.08 ± 2.19 |
| IRI-mr2@1024 | 16.60 ± 0.43 | 58.07 ± 1.14 | 51.01 ± 0.82 | 32.31 ± 0.36 |
| RRR-mr2-dice1@1024 | 15.78 ± 0.24 | 56.86 ± 0.88 | 50.03 ± 0.13 | 32.28 ± 0.18 |
| IRI-mr2-dice1@1024 | 16.83 ± 1.05 | 58.04 ± 1.52 | 51.17 ± 2.00 | 32.30 ± 1.37 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |
| RRR-mr2-dice1@1024 | 4.68 ± 0.21 | 18.60 ± 0.90 | 19.69 ± 0.59 | 20.15 ± 0.99 |
| IRI-mr2-dice1@1024 | 7.49 ± 0.98 | 18.24 ± 1.31 | 21.44 ± 0.62 | 20.16 ± 1.57 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2@1024 − IRI-mr2@1024 | -1.99 | [-3.61, -0.73] | 0.000 | -1.22 | [-2.83, +0.55] |
| RRR-mr2-dice1@1024 − IRI-mr2@1024 | -0.82 | [-2.26, +0.47] | 0.087 | -0.03 | [-1.54, +1.38] |
| IRI-mr2-dice1@1024 − IRI-mr2@1024 | +0.23 | [-0.39, +0.72] | 0.720 | -0.01 | [-1.08, +0.93] |
