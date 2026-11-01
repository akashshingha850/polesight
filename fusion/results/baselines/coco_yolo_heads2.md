# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-s2-bc_1024_s0 | 19.08 | 18.54 | -0.54 | 53.71 | 52.89 |
| yolo26m-seg_IRI-mr1-s2-bc_1024_s1 | 18.35 | 17.84 | -0.51 | 52.53 | 51.73 |
| yolo26m-seg_IRI-mr1-s2-bc_1024_s2 | 19.41 | 19.03 | -0.39 | 54.00 | 53.38 |
| yolo26m-seg_IRI-mr1-p1-bc_1024_s0 | 19.62 | 19.21 | -0.41 | 56.41 | 55.76 |
| yolo26m-seg_IRI-mr1-p1-bc_1024_s1 | 19.43 | 18.91 | -0.52 | 55.25 | 54.43 |
| yolo26m-seg_IRI-mr1-p1-bc_1024_s2 | 19.28 | 18.81 | -0.46 | 54.14 | 53.47 |
| yolo26m-seg_IRI-mr1-p2-nm16-bc_1024_s0 | 19.04 | 18.60 | -0.44 | 52.15 | 51.45 |
| yolo26m-seg_IRI-mr1-p2-nm16-bc_1024_s1 | 19.15 | 18.63 | -0.52 | 53.92 | 53.16 |
| yolo26m-seg_IRI-mr1-p2-nm16-bc_1024_s2 | 19.26 | 18.74 | -0.51 | 52.84 | 52.05 |
| yolo26m-seg_IRI-mr1-p2-nm64-bc_1024_s0 | 19.58 | 19.05 | -0.53 | 54.65 | 53.85 |
| yolo26m-seg_IRI-mr1-p2-nm64-bc_1024_s1 | 20.33 | 19.83 | -0.50 | 54.93 | 54.16 |
| yolo26m-seg_IRI-mr1-p2-nm64-bc-bf16_1024_s2 | 18.45 | 18.04 | -0.41 | 53.19 | 52.44 |
| yolo26m-seg_IRI-mr1-p2-bc-fo3_1024_s0 | 17.96 | 17.53 | -0.42 | 52.80 | 52.13 |
| yolo26m-seg_IRI-mr1-p2-bc-fo3_1024_s1 | 18.85 | 18.46 | -0.39 | 53.82 | 53.16 |
| yolo26m-seg_IRI-mr1-p2-bc-fo3_1024_s2 | 18.88 | 18.46 | -0.42 | 53.64 | 53.01 |
| yolo26m-seg_IRI-mr1-p2_1024_s0 | 19.82 | 19.32 | -0.50 | 54.55 | 53.82 |
