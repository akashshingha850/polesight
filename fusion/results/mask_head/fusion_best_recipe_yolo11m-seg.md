# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2, 3, 4], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR-mr1-p2-bc@1024 | 18.32 ± 0.34 | 51.54 ± 1.03 | 31.34 ± 0.60 |
| IRI-mr1-p2-bc@1024 | 18.88 ± 0.44 | 53.88 ± 0.88 | 32.06 ± 0.51 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr1-p2-bc@1024 | 4.28 ± 0.70 | 20.17 ± 0.87 | 26.15 ± 0.63 | 22.68 ± 1.59 |
| IRI-mr1-p2-bc@1024 | 6.88 ± 1.24 | 20.71 ± 0.37 | 26.84 ± 0.58 | 21.09 ± 0.72 |

## Paired deltas vs `RRR-mr1-p2-bc@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr1-p2-bc@1024 − RRR-mr1-p2-bc@1024 | +0.56 | [-0.43, +1.54] | 0.847 | +0.72 | [-0.71, +2.19] |
