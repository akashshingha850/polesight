# Native mask metric vs pycocotools

Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.

| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |
|---|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s0 | 20.18 | 19.84 | -0.33 | 55.22 | 54.69 |
| yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s1 | 20.01 | 19.69 | -0.32 | 54.70 | 54.16 |
| yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s2 | 19.70 | 19.40 | -0.30 | 54.64 | 54.10 |
| yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s3 | 19.64 | 19.31 | -0.33 | 55.62 | 55.09 |
| yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s4 | 20.35 | 20.07 | -0.28 | 56.99 | 56.49 |
| yolo26m-seg_IRI-mr1-p2-bc-ens5tta_1024_s0 | 21.75 | 21.68 | -0.07 | 59.03 | 58.77 |
