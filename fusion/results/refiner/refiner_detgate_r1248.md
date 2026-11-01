# Per-detection refiner gate on RF-DETR-Seg 1248² (released split)

Refiner `fusion/runs_refiner/refiner_w32_st3000_s0`. Test mask mAP50-95 (pycocotools, native GT), same detections in every column; the gates are fitted on valid (10243 matched detections, three seeds pooled). See `fusion/detgate_eval.py`.

| Run | Own masks | Refine all | Class gate | Per-detection gate, logistic | Per-detection gate, trees | Oracle (upper bound) | Refined share (logistic / trees) | Accuracy on matched (logistic / trees) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rfdetr_seg_medium-sq-r1248_IRI_s0 | 23.91 | 25.11 | 25.82 | 25.35 | 25.79 | 28.34 | 0.99 / 0.91 | 0.67 / 0.65 |
| rfdetr_seg_medium-sq-r1248_IRI_s1 | 24.41 | 26.33 | 26.81 | 26.38 | 26.79 | 29.25 | 0.98 / 0.90 | 0.65 / 0.62 |
| rfdetr_seg_medium-sq-r1248_IRI_s2 | 24.18 | 26.00 | 26.06 | 26.11 | 26.15 | 28.53 | 0.99 / 0.90 | 0.69 / 0.65 |
| **Mean ± sd** | 24.17 ± 0.25 | 25.81 ± 0.63 | 26.23 ± 0.51 | 25.95 ± 0.53 | 26.24 ± 0.51 | 28.70 ± 0.48 | | |

| Class (seed mean) | Own | Refine all | Class gate | Logistic gate | Tree gate | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| fence_pole | 10.92 | 11.88 | 11.88 | 11.88 | 11.93 | 13.99 |
| gantry_sign_pole | 28.24 | 26.58 | 28.24 | 26.89 | 28.48 | 30.78 |
| light_pole | 31.67 | 35.47 | 35.47 | 35.70 | 34.93 | 38.89 |
| traffic_pole | 25.85 | 29.33 | 29.33 | 29.33 | 29.62 | 31.15 |

Logistic gate weights (standardised features; positive = favours the refined mask): fence_pole +0.16, gantry_sign_pole -0.36, light_pole -0.25, traffic_pole +0.44, log w +0.08, log h +0.03, score -0.10, IoU(own, refined) -0.48, log area own -0.09, log area refined +0.09, bias +0.87
