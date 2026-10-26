# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc-ens3_1024_s1 | 20.56 | 20.34 | -0.22 | 56.77 | 56.39 |
| yolo26mlx-seg_IRI-mr1-p2-bc-ens7_1024_s0 | 21.46 | 21.36 | -0.10 | 58.74 | 58.47 |
| yolo26mlx-seg_IRI-mr1-p2-bc-ens3_1024_s1 | 20.97 | 20.76 | -0.21 | 58.10 | 57.70 |
