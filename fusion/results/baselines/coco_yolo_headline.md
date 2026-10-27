# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo11m-seg_IRI-mr2_1024_s0 | 16.51 | 15.82 | -0.69 | 52.83 | 51.55 |
| yolo11m-seg_IRI-mr2_1024_s1 | 16.92 | 16.16 | -0.76 | 52.28 | 50.88 |
| yolo11m-seg_IRI-mr2_1024_s2 | 16.43 | 15.69 | -0.74 | 51.77 | 50.43 |
| yolo11m-seg_IRI-mr2_1024_s3 | 16.67 | 15.96 | -0.72 | 52.07 | 50.74 |
| yolo11m-seg_IRI-mr2_1024_s4 | 17.09 | 16.36 | -0.73 | 52.08 | 50.80 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s0 | 19.02 | 18.41 | -0.61 | 55.29 | 54.28 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s1 | 19.09 | 18.17 | -0.92 | 53.86 | 52.50 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s2 | 19.29 | 18.56 | -0.73 | 53.05 | 51.87 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s3 | 18.86 | 18.20 | -0.66 | 53.95 | 52.90 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s4 | 18.14 | 17.25 | -0.89 | 53.23 | 51.90 |
| yolo26m-seg_IRI-mr2_1024_s0 | 16.98 | 16.51 | -0.47 | 51.10 | 50.29 |
| yolo26m-seg_IRI-mr2_1024_s1 | 16.13 | 15.61 | -0.52 | 50.15 | 49.33 |
| yolo26m-seg_IRI-mr2_1024_s2 | 16.69 | 16.24 | -0.45 | 51.79 | 51.09 |
| yolo26m-seg_IRI-mr2_1024_s3 | 16.47 | 16.01 | -0.46 | 50.58 | 49.88 |
| yolo26m-seg_IRI-mr2_1024_s4 | 17.19 | 16.82 | -0.37 | 54.47 | 53.81 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.71 | 19.18 | -0.52 | 54.36 | 53.53 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s1 | 19.26 | 18.77 | -0.49 | 54.31 | 53.56 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s2 | 19.41 | 18.94 | -0.47 | 53.41 | 52.71 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s3 | 19.02 | 18.53 | -0.49 | 54.04 | 53.27 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s4 | 19.76 | 19.30 | -0.46 | 54.78 | 54.06 |
