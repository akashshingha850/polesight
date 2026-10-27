# Mask refiner on detector boxes (test split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rf3_ens7tta_k100 | — | 26.74 | — | 12.31 | 26.86 | 35.58 | 32.20 |
