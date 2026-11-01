# Class-gated mask refiner on RF-DETR-Seg (released split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Per run, each class keeps the refined masks only if they beat the detector's own masks on the valid split; test mask mAP50-95 (pycocotools, native GT). Same detections in every column. See `fusion/gate_eval.py`.

| Run | Refined classes (chosen on valid) | Own masks | Refine all | Class-gated |
|---|---|---:|---:|---:|
| rfdetr_seg_medium-sq-r1248_IRI_s0 | fence_pole, light_pole, traffic_pole | 23.91 | 25.11 | 25.82 |
| rfdetr_seg_medium-sq-r1248_IRI_s1 | fence_pole, light_pole, traffic_pole | 24.41 | 26.33 | 26.81 |
| rfdetr_seg_medium-sq-r1248_IRI_s2 | fence_pole, light_pole, traffic_pole | 24.18 | 26.00 | 26.06 |
| **Mean ± sd** | | 24.17 ± 0.25 | 25.81 ± 0.63 | **26.23 ± 0.51** |

| Class (seed mean) | Own masks | Refine all | Class-gated |
|---|---:|---:|---:|
| fence_pole | 10.92 | 11.88 | 11.88 |
| gantry_sign_pole | 28.24 | 26.58 | 28.24 |
| light_pole | 31.67 | 35.47 | 35.47 |
| traffic_pole | 25.85 | 29.33 | 29.33 |
