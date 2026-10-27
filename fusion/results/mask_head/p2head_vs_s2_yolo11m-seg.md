# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | native mask AP50 | box |
|---|---:|---:|---:|
| IRI-mr2-s2@1024 | 17.06 ± 0.15 | 52.42 ± 0.45 | 31.84 ± 0.21 |
| IRI-mr2-p2@1024 | 18.11 ± 0.48 | 53.67 ± 0.92 | 33.09 ± 0.62 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2-s2@1024 | 7.50 ± 0.22 | 19.20 ± 0.96 | 22.62 ± 0.63 | 18.93 ± 0.99 |
| IRI-mr2-p2@1024 | 7.31 ± 0.78 | 20.33 ± 0.85 | 24.66 ± 0.80 | 20.16 ± 0.97 |

## Paired deltas vs `IRI-mr2-s2@1024` (native mask, box; 95% bootstrap CI over test frames)

| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |
|---|---:|---|---:|---:|---|
| IRI-mr2-p2@1024 − IRI-mr2-s2@1024 | +1.05 | [+0.41, +1.86] | 0.997 | +1.25 | [+0.16, +2.36] |
