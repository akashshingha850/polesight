# Native-resolution scoring and mask-head oracles: yolo11m-seg

Test split, seeds [0, 1, 2], mean ± std over seeds, points of mAP50-95. `coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; `gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); `box` fills each detection's box. See `fusion/oracle_eval.py`.

| Cell | native mask | sam mask | native mask AP50 | box |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 16.62 ± 0.26 | 8.92 ± 0.30 | 52.29 ± 0.53 | 32.71 ± 0.16 |

## Native mask per class

| Cell | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|
| IRI-mr2@1024 | 8.13 ± 0.42 | 17.85 ± 0.47 | 21.07 ± 0.64 | 19.43 ± 0.58 |
