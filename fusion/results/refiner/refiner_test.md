# Mask refiner on detector boxes (test split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Same detections, two sets of masks: the detector's own and the refiner's. pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.

| Detector | Detector masks | Refined masks | Δ | fence_pole | gantry_sign_pole | light_pole | traffic_pole (refined) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rfdetr_seg_medium-sq-r1008_IRI_s0 | — | 25.35 | — | 11.97 | 24.90 | 34.01 | 30.54 |
| rfdetr_seg_medium-sq-r1008_IRI_s1 | — | 25.17 | — | 10.93 | 25.21 | 34.81 | 29.71 |
| rfdetr_seg_medium-sq-r1008_IRI_s2 | — | 24.84 | — | 11.50 | 24.82 | 35.07 | 27.99 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s0 | 19.18 | 23.61 | +4.43 | 9.83 | 21.02 | 35.44 | 28.15 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s1 | 18.77 | 23.52 | +4.75 | 10.65 | 21.92 | 34.64 | 26.86 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s2 | 18.94 | 23.44 | +4.51 | 9.70 | 21.33 | 34.85 | 27.90 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s3 | 18.53 | 23.27 | +4.74 | 8.99 | 21.88 | 34.39 | 27.80 |
| yolo26m-seg_IRI-mr1-p2-bc_1024_s4 | 19.30 | 24.28 | +4.98 | 11.02 | 23.35 | 34.47 | 28.30 |
| yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024_s0 | 21.91 | 25.58 | +3.67 | 11.83 | 24.50 | 36.01 | 30.00 |
