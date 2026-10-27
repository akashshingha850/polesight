# Mask refiner on detector boxes (test split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| md0 | — | 24.48 | — | 10.04 | 22.54 | 34.56 | 30.77 |
| md1 | — | 22.23 | — | 8.51 | 20.21 | 33.11 | 27.11 |
| md2 | — | 22.18 | — | 7.40 | 20.84 | 33.97 | 26.50 |
