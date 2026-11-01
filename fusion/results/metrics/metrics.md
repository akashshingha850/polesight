# Mask metrics beyond COCO mAP50-95, and the label-noise ceiling

Test split (109 frames), pycocotools segm (maxDets 300) on the shared native ground truth, in points; seed mean ± sd. Loose = AP over IoU 0.25:0.50; tol1 = mAP50-95 after dilating predicted and ground-truth masks by 1 px. See `fusion/metrics_eval.py`.

| Pipeline | Seeds | mAP50-95 | mAP50 | Loose (IoU .25:.50) | 1-px tolerant |
|---|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px | 3 | 4.29 ± 0.31 | 18.57 ± 0.35 | 36.91 ± 1.54 | 10.84 ± 0.77 |
| YOLO26m-seg best recipe (IRI, 1024, P2 head, box-cropped loss) | 5 | 18.94 ± 0.31 | 53.43 ± 0.49 | 62.63 ± 0.71 | 30.17 ± 0.31 |
| + refiner | 5 | 23.62 ± 0.39 | 57.00 ± 0.88 | 64.24 ± 0.85 | 33.95 ± 0.46 |
| RF-DETR-Seg Medium 1248² | 3 | 24.17 ± 0.25 | 59.42 ± 1.59 | 67.39 ± 1.26 | 35.87 ± 0.52 |
| + class-gated refiner | 3 | 26.23 ± 0.51 | 61.48 ± 1.21 | 68.44 ± 1.08 | 37.37 ± 0.63 |
| Box fusion RF-DETR 1248² + 1008², refiner | 1 | 26.85 | 64.16 | 71.40 | 38.55 |

## Label-noise ceiling: the ground truth as predictions

| Predictions | mAP50-95 | mAP50 | Loose | 1-px tolerant | fence_pole | gantry_sign_pole | light_pole | traffic_pole (mAP50-95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth (identity) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Ground truth moved 1 px right | 27.32 | 71.41 | 85.88 | 54.47 | 8.82 | 54.38 | 14.20 | 31.87 |
| Ground truth grown by 1 px | 13.17 | 59.36 | 85.36 | 36.11 | 5.23 | 23.48 | 7.59 | 16.39 |
