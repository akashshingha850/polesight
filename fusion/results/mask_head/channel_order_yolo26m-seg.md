# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| IRI-mr1-p2-bc@1024 | 19.56 ± 0.21 | 53.89 ± 0.67 | 32.55 ± 0.00 |
| RIR-mr1-p2-bc@1024 | 18.91 ± 1.02 | 53.37 ± 0.72 | 32.04 ± 0.43 |
| RRR-mr1-p2-bc@1024 | 18.86 ± 0.15 | 52.37 ± 0.21 | 32.70 ± 0.11 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr1-p2-bc@1024 | 8.73 ± 0.14 | 19.08 ± 0.64 | 26.64 ± 0.02 | 23.78 ± 0.09 |
| RIR-mr1-p2-bc@1024 | 7.69 ± 0.20 | 20.36 ± 0.40 | 26.38 ± 1.50 | 21.20 ± 1.99 |
| RRR-mr1-p2-bc@1024 | 5.28 ± 0.23 | 20.46 ± 0.99 | 26.59 ± 0.36 | 23.09 ± 1.00 |

## Paired deltas vs `IRI-mr1-p2-bc@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RIR-mr1-p2-bc@1024 − IRI-mr1-p2-bc@1024 | -0.65 | [-1.60, +0.29] | 0.107 | -0.51 | [-1.68, +0.40] |
| RRR-mr1-p2-bc@1024 − IRI-mr1-p2-bc@1024 | -0.70 | [-2.26, +0.82] | 0.177 | +0.16 | [-1.82, +2.20] |
