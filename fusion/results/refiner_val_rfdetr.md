# Mask refiner on detector boxes (val split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rfdetr_seg_medium-sq-r1008_IRI_s0 | — | 26.26 | — | 7.94 | 33.84 | 32.75 | 30.50 |
| rfdetr_seg_medium-sq-r1008_IRI_s1 | — | 26.92 | — | 7.56 | 32.72 | 32.84 | 34.56 |
| rfdetr_seg_medium-sq-r1008_IRI_s2 | — | 26.47 | — | 8.53 | 31.35 | 33.41 | 32.60 |
