# Class-gated mask refiner on RF-DETR-Seg (released split)

Refiner `fusion/runs_refiner/refiner_w32_st3000-mi_s0`. Per run, each class keeps the refined masks only if they beat the detector's own masks on the valid split; test mask mAP50-95 (pycocotools, native GT). Same detections in every column. See `fusion/gate_eval.py`.

| Run | Refined classes (chosen on valid) | Own masks | Refine all | Class-gated |
|---|---|---:|---:|---:|
| rfdetr_seg_medium-sq-r1248_IRI_s0 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 23.91 | 26.03 | 26.03 |
| rfdetr_seg_medium-sq-r1248_IRI_s1 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 24.41 | 27.01 | 27.01 |
| rfdetr_seg_medium-sq-r1248_IRI_s2 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 24.18 | 26.35 | 26.35 |
| **Mean ± sd** | | 24.17 ± 0.25 | 26.46 ± 0.50 | **26.46 ± 0.50** |

| Class (seed mean) | Own masks | Refine all | Class-gated |
|---|---:|---:|---:|
| fence_pole | 10.92 | 11.80 | 11.80 |
| gantry_sign_pole | 28.24 | 29.30 | 29.30 |
| light_pole | 31.67 | 35.55 | 35.55 |
| traffic_pole | 25.85 | 29.20 | 29.20 |
