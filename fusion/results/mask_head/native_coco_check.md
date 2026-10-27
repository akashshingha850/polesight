# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo11m-seg_RRR-mr2_1024_s0 | 14.17 | 13.77 | -0.39 | 48.73 | 48.01 |
| yolo11m-seg_IRI-mr2_1024_s0 | 16.51 | 15.82 | -0.69 | 52.83 | 51.55 |
| yolo11m-seg_IRI-mr1-p2-bc_1024_s0 | 19.02 | 18.41 | -0.61 | 55.29 | 54.28 |
| yolo26m-seg_RRR-mr2_1024_s0 | 15.84 | 15.35 | -0.49 | 47.58 | 46.84 |
| yolo26m-seg_IRI-mr2_1024_s0 | 16.98 | 16.51 | -0.47 | 51.10 | 50.29 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.71 | 19.18 | -0.52 | 54.36 | 53.53 |
