# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2, 3, 4], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR-mr1-p2-bc@1024 | 18.63 ± 0.26 | 51.10 ± 1.27 | 32.06 ± 0.61 |
| IRI-mr1-p2-bc@1024 | 19.43 ± 0.31 | 54.18 ± 0.50 | 32.70 ± 0.27 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr1-p2-bc@1024 | 4.64 ± 0.72 | 20.46 ± 0.81 | 26.69 ± 0.70 | 22.72 ± 0.84 |
| IRI-mr1-p2-bc@1024 | 8.31 ± 0.73 | 19.97 ± 1.23 | 26.21 ± 0.72 | 23.23 ± 0.65 |

## Paired deltas vs `RRR-mr1-p2-bc@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr1-p2-bc@1024 − RRR-mr1-p2-bc@1024 | +0.80 | [-0.46, +2.02] | 0.897 | +0.63 | [-0.96, +2.20] |
