# Mask refiner on detector boxes (val split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1248_0 | — | 26.38 | — | 7.30 | 32.98 | 32.47 | 32.76 |
