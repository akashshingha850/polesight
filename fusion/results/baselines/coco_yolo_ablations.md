# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-w64-bc_1024_s0 | 19.30 | 18.79 | -0.51 | 54.94 | 54.27 |
| yolo26m-seg_IRI-mr1-p2-w64-bc_1024_s1 | 18.49 | 17.96 | -0.54 | 52.13 | 51.30 |
| yolo26m-seg_IRI-mr1-p2-w64-bc_1024_s2 | 18.98 | 18.51 | -0.47 | 52.24 | 51.53 |
| yolo26m-seg_IRI-mr1-p2-w256-bc_1024_s0 | 18.84 | 18.33 | -0.50 | 53.47 | 52.74 |
| yolo26m-seg_IRI-mr1-p2-w256-bc_1024_s1 | 19.56 | 19.03 | -0.53 | 53.83 | 53.05 |
| yolo26m-seg_IRI-mr1-p2-w256-bc_1024_s2 | 19.41 | 18.90 | -0.51 | 52.15 | 51.38 |
| yolo26m-seg_IRI-mr1-p2-bc-g24_1024_s0 | 18.38 | 17.89 | -0.48 | 53.05 | 52.27 |
| yolo26m-seg_IRI-mr1-p2-bc-g24-bf16_1024_s1 | 18.58 | 18.11 | -0.48 | 54.47 | 53.73 |
| yolo26m-seg_IRI-mr1-p2-bc-g24_1024_s2 | 18.99 | 18.46 | -0.53 | 52.04 | 51.25 |
