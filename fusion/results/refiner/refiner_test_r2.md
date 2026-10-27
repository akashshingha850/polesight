# Mask refiner on detector boxes (test split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s2`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.18 | 23.98 | +4.80 | 10.57 | 22.35 | 35.46 | 27.57 |
