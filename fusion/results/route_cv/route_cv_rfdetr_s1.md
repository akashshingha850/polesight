# Route-grouped cross-validation on pycocotools: RF-DETR-Seg vs YOLO26, with the mask refiner

Out-of-fold mask / box mAP50-95 (pycocotools, segm, maxDets 300, native GT) over all 1088 frames: each frame is scored once, by fold models (detector and refiner) that never saw its route (`fusion/experiments/19_route_cv_rfdetr.py`, `fusion/cv_coco_eval.py`). Seed 1. RF-DETR-Seg Medium at 1248² (square); YOLO26 = yolo26m-seg best recipe (p2 + mr1 + box-crop, 1024 px, experiment 10's runs). Deltas: paired 1000-draw bootstrap over frames, 95% CI.

## Pooled over all routes

| Arm | Mask | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26 IRI | 11.02 | 21.99 | 2.63 | 12.06 | 15.35 | 14.03 |
| YOLO26 IRI + refiner | 14.78 | 21.99 | 3.41 | 16.39 | 22.09 | 17.23 |
| YOLO26 RRR | 10.51 | 22.48 | 1.03 | 13.31 | 13.92 | 13.79 |
| RF-DETR IRI | 15.60 | 27.59 | 3.22 | 21.37 | 21.98 | 15.82 |
| RF-DETR IRI + refiner | 16.21 | 27.59 | 3.65 | 19.30 | 23.96 | 17.94 |
| RF-DETR IRI + class-gated refiner | 16.73 | 27.59 | 3.65 | 21.37 | 23.96 | 17.94 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | P(Δ>0) | Box Δ | fence_pole Δ [95% CI] |
|---|---|---|---:|---:|---|
| RF-DETR IRI + refiner − YOLO26 IRI + refiner | RF-DETR vs YOLO26, both refined | +1.43 [+0.88, +2.03] | 1.000 | +5.60 | +0.24 [-0.76, +1.13] |
| RF-DETR IRI − YOLO26 IRI | RF-DETR vs YOLO26, own masks | +4.58 [+3.97, +5.24] | 1.000 | +5.60 | +0.59 [-0.31, +1.59] |
| RF-DETR IRI + refiner − RF-DETR IRI | refiner on RF-DETR | +0.62 [+0.28, +0.94] | 1.000 | +0.00 | +0.43 [+0.06, +0.76] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI | class-gated refiner on RF-DETR | +1.13 [+0.89, +1.36] | 1.000 | +0.00 | +0.43 [+0.06, +0.76] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI + refiner | gate vs refining every class | +0.52 [+0.31, +0.74] | 1.000 | +0.00 | +0.00 [+0.00, +0.00] |
| YOLO26 IRI + refiner − YOLO26 IRI | refiner on YOLO26 | +3.76 [+3.44, +4.12] | 1.000 | +0.00 | +0.78 [+0.32, +1.33] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| RF-DETR IRI + refiner − YOLO26 IRI + refiner | +0.24 [-0.76, +1.13] | +2.92 [+1.77, +4.34] | +1.87 [+1.35, +2.38] | +0.71 [-0.60, +1.99] |
| RF-DETR IRI − YOLO26 IRI | +0.59 [-0.31, +1.59] | +9.32 [+7.83, +10.95] | +6.63 [+5.88, +7.41] | +1.79 [+0.53, +3.17] |
| RF-DETR IRI + refiner − RF-DETR IRI | +0.43 [+0.06, +0.76] | -2.07 [-2.95, -1.24] | +1.98 [+1.44, +2.59] | +2.12 [+1.46, +2.72] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI | +0.43 [+0.06, +0.76] | +0.00 [+0.00, +0.00] | +1.98 [+1.44, +2.59] | +2.12 [+1.46, +2.72] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI + refiner | +0.00 [+0.00, +0.00] | +2.07 [+1.24, +2.95] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| YOLO26 IRI + refiner − YOLO26 IRI | +0.78 [+0.32, +1.33] | +4.33 [+3.39, +5.23] | +6.74 [+6.06, +7.46] | +3.20 [+2.70, +3.85] |

## Per fold (held-out routes), mask

| Arm | 0: Hava_E18 | 1: vt7 | 2: alakylantie/University-tuira-isko | 3: x200go, alakylantie/isko-university | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| YOLO26 IRI | 16.23 | 3.23 | 14.40 | 16.77 | 18.46 |
| YOLO26 IRI + refiner | 20.11 | 3.96 | 21.52 | 20.04 | 23.58 |
| YOLO26 RRR | 14.07 | 3.58 | 14.79 | 16.13 | 12.84 |
| RF-DETR IRI | 27.76 | 5.20 | 19.64 | 18.96 | 28.13 |
| RF-DETR IRI + refiner | 23.88 | 5.17 | 22.59 | 20.78 | 26.56 |
| RF-DETR IRI + class-gated refiner | 26.74 | 5.64 | 23.04 | 20.77 | 28.13 |

## Per fold, fence_pole mask (folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| YOLO26 IRI | 2.91 | 1.80 | 22.15 |
| YOLO26 IRI + refiner | 3.83 | 2.28 | 31.57 |
| YOLO26 RRR | 1.45 | 1.07 | 0.00 |
| RF-DETR IRI | 4.71 | 2.03 | 29.20 |
| RF-DETR IRI + refiner | 5.52 | 2.16 | 31.45 |
| RF-DETR IRI + class-gated refiner | 5.52 | 2.16 | 31.45 |

Class-gated refiner, classes refined per fold (chosen on the fold's valid split): 0: fence_pole, light_pole, traffic_pole; 1: fence_pole, light_pole, traffic_pole; 2: fence_pole, light_pole, traffic_pole; 3: fence_pole, light_pole, traffic_pole; 4: fence_pole, light_pole, traffic_pole

Not scored (runs missing): YOLO26 RRR + refiner, RF-DETR RRR, RF-DETR RRR + refiner
