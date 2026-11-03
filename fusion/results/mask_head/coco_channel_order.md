# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.71 | 19.18 | -0.52 | 54.36 | 53.53 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s1 | 19.26 | 18.77 | -0.49 | 54.31 | 53.56 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s2 | 19.41 | 18.94 | -0.47 | 53.41 | 52.71 |
| yolo26m-seg_RIR-mr1-p2-bc_1024_s0 | 19.63 | 19.18 | -0.45 | 53.88 | 53.23 |
| yolo26m-seg_RIR-mr1-p2-bc-bf16_1024_s1 | 18.69 | 18.22 | -0.47 | 53.32 | 52.53 |
| yolo26m-seg_RIR-mr1-p2-bc_1024_s2 | 18.19 | 17.73 | -0.46 | 52.86 | 52.12 |
| yolo26m-seg_RRR-mr1-p2-bc_1024_s0 | 18.75 | 18.17 | -0.58 | 52.22 | 51.43 |
| yolo26m-seg_RRR-mr1-p2-bc_1024_s1 | 18.63 | 18.09 | -0.54 | 51.01 | 50.30 |
| yolo26m-seg_RRR-mr1-p2-bc_1024_s2 | 18.96 | 18.44 | -0.52 | 52.52 | 51.77 |
