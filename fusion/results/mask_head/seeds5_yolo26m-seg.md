# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2, 3, 4], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.69 ± 0.42 | 58.09 ± 1.73 | 51.62 ± 1.71 | 32.40 ± 0.70 |
| IRI-mr1-p2-bc@1024 | 19.43 ± 0.31 | 58.98 ± 0.54 | 54.18 ± 0.50 | 32.70 ± 0.27 |
| RRR-mr1-p2-bc@1024 | 18.63 ± 0.26 | 55.94 ± 0.89 | 51.10 ± 1.27 | 32.06 ± 0.61 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 7.62 ± 0.48 | 18.27 ± 1.01 | 21.32 ± 0.41 | 19.55 ± 0.58 |
| IRI-mr1-p2-bc@1024 | 8.31 ± 0.73 | 19.97 ± 1.23 | 26.21 ± 0.72 | 23.23 ± 0.65 |
| RRR-mr1-p2-bc@1024 | 4.64 ± 0.72 | 20.46 ± 0.81 | 26.69 ± 0.70 | 22.72 ± 0.84 |

## Paired deltas vs `IRI-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr1-p2-bc@1024 − IRI-mr2@1024 | +2.74 | [+1.71, +3.43] | 1.000 | +0.30 | [-0.53, +0.96] |
| RRR-mr1-p2-bc@1024 − IRI-mr2@1024 | +1.93 | [+0.20, +3.48] | 0.980 | -0.34 | [-1.98, +1.28] |
