# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | gt mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 14.61 ± 2.35 | 54.60 ± 2.51 | 46.17 ± 4.17 | 31.08 ± 2.19 |
| RRR-mr2-dice1@1024 | 15.78 ± 0.24 | 56.86 ± 0.88 | 50.03 ± 0.13 | 32.28 ± 0.18 |
| IRI-mr2-dice1@1024 | 16.83 ± 1.05 | 58.04 ± 1.52 | 51.17 ± 2.00 | 32.30 ± 1.37 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 3.59 ± 1.68 | 16.69 ± 2.98 | 18.58 ± 3.95 | 19.57 ± 1.00 |
| RRR-mr2-dice1@1024 | 4.68 ± 0.21 | 18.60 ± 0.90 | 19.69 ± 0.59 | 20.15 ± 0.99 |
| IRI-mr2-dice1@1024 | 7.49 ± 0.98 | 18.24 ± 1.31 | 21.44 ± 0.62 | 20.16 ± 1.57 |

## Paired deltas vs `RRR-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| RRR-mr2-dice1@1024 − RRR-mr2@1024 | +1.17 | [+0.48, +1.85] | 1.000 | +1.20 | [+0.25, +2.06] |
| IRI-mr2-dice1@1024 − RRR-mr2@1024 | +2.23 | [+0.81, +3.68] | 1.000 | +1.21 | [-0.81, +3.15] |
