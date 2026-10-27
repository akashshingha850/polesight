# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26l-seg_IRI-mr1-p2-bc_1024_s0 | 19.16 | 18.70 | -0.46 | 54.25 | 53.51 |
| yolo26x-seg_IRI-mr1-p2-bc_1024_s0 | 18.93 | 18.44 | -0.49 | 52.67 | 51.89 |
