# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc-ens5_1024_s0 | 21.14 | 21.00 | -0.14 | 57.80 | 57.47 |
| yolo26m-seg_IRI-mr1-p2-bc-ens3_1024_s0 | 20.85 | 20.62 | -0.23 | 57.31 | 56.90 |
| yolo26mlx-seg_IRI-mr1-p2-bc-ens3_1024_s0 | 21.44 | 21.22 | -0.22 | 58.39 | 58.01 |
