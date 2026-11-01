# TTPLA: stock YOLO26 head vs the PoleSight recipe

yolo26m-seg at 1024 px on TTPLA (1024×576 RGB, `build_ttpla.py`), test split (220 images), 3 seeds. Grid: Ultralytics' own mask score; the other mask columns are pycocotools on native 1024×576 masks (loose: IoU 0.25:0.50; tol1: masks dilated 1 px). See `fusion/ttpla_eval.py`.

| Arm | Grid mask | Mask mAP50-95 | mAP50 | Loose | 1-px tolerant | Box (grid) |
|---|---:|---:|---:|---:|---:|---:|
| stock head, mask_ratio 2 | 38.98 ± 1.28 | 36.15 ± 1.11 | 63.55 ± 2.65 | 69.96 ± 2.43 | 42.05 ± 1.45 | 54.34 ± 1.93 |
| stride-2 P2 head, mask_ratio 1, box-cropped loss | 31.19 ± 0.72 | 35.42 ± 0.97 | 61.18 ± 0.42 | 68.11 ± 0.47 | 40.92 ± 1.20 | 54.62 ± 1.82 |

| Paired difference (best − stock) | -7.79 [-9.13, -6.76] | -0.74 [-1.94, -0.02] | -2.37 [-4.07, +0.54] | -1.85 [-3.50, +0.38] | -1.13 [-2.40, -0.18] | +0.28 [-1.29, +1.61] |

(range over the 3 seed pairs in brackets)

| Class (pycocotools mask mAP50-95) | stock head, mask_ratio 2 | stride-2 P2 head, mask_ratio 1, box-cropped loss |
|---|---:|---:|
| cable | 14.91 ± 0.31 | 13.14 ± 0.38 |
| tower_lattice | 65.62 ± 0.50 | 65.25 ± 0.73 |
| tower_tucohy | 44.06 ± 4.44 | 45.78 ± 1.94 |
| tower_wooden | 20.03 ± 0.56 | 17.49 ± 1.66 |
