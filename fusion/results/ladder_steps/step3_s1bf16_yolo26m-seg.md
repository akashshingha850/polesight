# Native-resolution scoring and mask-head oracles: yolo26m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| RRR-mr2@1024 | 15.60 ± 0.64 | 48.15 ± 1.13 | 31.17 ± 2.04 |
| IRI-mr2@1024 | 16.60 ± 0.43 | 51.01 ± 0.82 | 32.31 ± 0.36 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| RRR-mr2@1024 | 4.18 ± 0.78 | 18.24 ± 0.29 | 20.42 ± 0.83 | 19.54 ± 1.05 |
| IRI-mr2@1024 | 7.62 ± 0.53 | 17.82 ± 1.11 | 21.25 ± 0.45 | 19.71 ± 0.35 |

## Paired deltas vs `RRR-mr2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2@1024 − RRR-mr2@1024 | +1.00 | [-0.13, +2.50] | 0.940 | +1.14 | [-0.45, +2.64] |
