# Class-gated mask refiner on RF-DETR-Seg (released split)

Refiner `fusion/runs_refiner/refiner_w32_st3000-mi_s1`. Per run, each class keeps the refined masks only if they beat the detector's own masks on the valid split; test mask mAP50-95 (pycocotools, native GT). Same detections in every column. See `fusion/gate_eval.py`.

| Run | Refined classes (chosen on valid) | Own masks | Refine all | Class-gated |
|---|---|---:|---:|---:|
| rfdetr_seg_medium-sq-r1248_IRI_s0 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 23.91 | 26.23 | 26.23 |
| rfdetr_seg_medium-sq-r1248_IRI_s1 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 24.41 | 27.27 | 27.27 |
| rfdetr_seg_medium-sq-r1248_IRI_s2 | fence_pole, light_pole, traffic_pole | 24.18 | 26.53 | 26.21 |
| **Mean ± sd** | | 24.17 ± 0.25 | 26.68 ± 0.54 | **26.57 ± 0.61** |

| Class (seed mean) | Own masks | Refine all | Class-gated |
|---|---:|---:|---:|
| fence_pole | 10.92 | 11.90 | 11.90 |
| gantry_sign_pole | 28.24 | 29.53 | 29.10 |
| light_pole | 31.67 | 35.75 | 35.75 |
| traffic_pole | 25.85 | 29.54 | 29.54 |
