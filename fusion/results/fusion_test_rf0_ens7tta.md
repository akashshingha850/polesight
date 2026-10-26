# Mask refiner on detector boxes (test split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rf0_ens7tta | — | 26.66 | — | 12.13 | 26.25 | 35.70 | 32.56 |
