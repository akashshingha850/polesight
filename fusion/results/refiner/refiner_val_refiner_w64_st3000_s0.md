# Mask refiner on detector boxes (val split)

Refiner `fusion/runs_refiner/refiner_w64_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.19 | 24.14 | +4.95 | 7.90 | 27.73 | 31.87 | 29.06 |
