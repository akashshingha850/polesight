# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR-mr2@1024 | 15.96 ± 0.17 | 48.52 ± 1.32 | 32.31 ± 0.75 |
| IRI-mr2@1024 | 16.84 ± 0.20 | 51.44 ± 0.49 | 32.20 ± 0.44 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 4.50 ± 0.79 | 18.41 ± 0.06 | 20.85 ± 0.51 | 20.08 ± 0.69 |
| IRI-mr2@1024 | 7.63 ± 0.75 | 18.45 ± 0.24 | 21.40 ± 0.52 | 19.87 ± 0.33 |

## Paired deltas vs `RRR-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2@1024 − RRR-mr2@1024 | +0.87 | [-0.46, +2.36] | 0.913 | -0.10 | [-1.66, +1.56] |
