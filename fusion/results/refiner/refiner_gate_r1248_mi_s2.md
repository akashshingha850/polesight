# Class-gated mask refiner on RF-DETR-Seg (released split)

Refiner `fusion/runs_refiner/refiner_w32_st3000-mi_s2`. Per run, each class keeps the refined masks only if they beat the detector's own masks on the valid split; test mask mAP50-95 (pycocotools, native GT). Same detections in every column. See `fusion/gate_eval.py`.

| Run | Refined classes (chosen on valid) | Own masks | Refine all | Class-gated |
|---|---|---:|---:|---:|
| rfdetr_seg_medium-sq-r1248_IRI_s0 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 23.91 | 26.38 | 26.38 |
| rfdetr_seg_medium-sq-r1248_IRI_s1 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 24.41 | 27.40 | 27.40 |
| rfdetr_seg_medium-sq-r1248_IRI_s2 | fence_pole, gantry_sign_pole, light_pole, traffic_pole | 24.18 | 26.68 | 26.68 |
| **Mean ± sd** | | 24.17 ± 0.25 | 26.82 ± 0.53 | **26.82 ± 0.53** |

| Class (seed mean) | Own masks | Refine all | Class-gated |
|---|---:|---:|---:|
| fence_pole | 10.92 | 11.96 | 11.96 |
| gantry_sign_pole | 28.24 | 30.19 | 30.19 |
| light_pole | 31.67 | 35.94 | 35.94 |
| traffic_pole | 25.85 | 29.18 | 29.18 |
