# Route-grouped cross-validation on pycocotools: RF-DETR-Seg vs YOLO26, with the mask refiner

Out-of-fold mask / box mAP50-95 (pycocotools, segm, maxDets 300, native GT) over all 1088 frames: each frame is scored once, by fold models (detector and refiner) that never saw its route (`fusion/experiments/19_route_cv_rfdetr.py`, `fusion/cv_coco_eval.py`). Seed 0. RF-DETR-Seg Medium at 1248² (square); YOLO26 = yolo26m-seg best recipe (p2 + mr1 + box-crop, 1024 px, experiment 10's runs). Deltas: paired 1000-draw bootstrap over frames, 95% CI.

## Pooled over all routes

| Arm | Mask | Box | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26 IRI | 10.55 | 22.83 | 2.61 | 10.49 | 15.41 | 13.68 |
| YOLO26 IRI + refiner | 14.85 | 22.83 | 3.01 | 16.01 | 23.32 | 17.06 |
| YOLO26 RRR | 10.29 | 22.23 | 0.89 | 12.80 | 13.63 | 13.82 |
| YOLO26 RRR + refiner | 11.66 | 22.23 | 1.16 | 17.80 | 11.82 | 15.87 |
| RF-DETR IRI | 15.44 | 28.00 | 4.60 | 20.22 | 21.26 | 15.69 |
| RF-DETR IRI + refiner | 16.35 | 28.00 | 4.28 | 18.08 | 24.55 | 18.49 |
| RF-DETR IRI + class-gated refiner | 16.87 | 28.00 | 4.52 | 19.93 | 24.55 | 18.49 |
| RF-DETR RRR | 15.14 | 28.36 | 0.75 | 23.54 | 18.74 | 17.53 |
| RF-DETR RRR + refiner | 12.55 | 28.36 | 0.94 | 20.22 | 11.99 | 17.05 |

## Paired comparisons (pooled frames)

| A − B | Question | Mask Δ [95% CI] | P(Δ>0) | Box Δ | fence_pole Δ [95% CI] |
|---|---|---|---:|---:|---|
| RF-DETR IRI + refiner − YOLO26 IRI + refiner | RF-DETR vs YOLO26, both refined | +1.50 [+0.94, +1.99] | 1.000 | +5.18 | +1.27 [+0.62, +1.95] |
| RF-DETR IRI − YOLO26 IRI | RF-DETR vs YOLO26, own masks | +4.90 [+4.26, +5.44] | 1.000 | +5.18 | +1.99 [+1.08, +2.83] |
| RF-DETR IRI + refiner − RF-DETR IRI | refiner on RF-DETR | +0.91 [+0.57, +1.27] | 1.000 | +0.00 | -0.32 [-0.74, +0.19] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI | class-gated refiner on RF-DETR | +1.43 [+1.18, +1.69] | 1.000 | +0.00 | -0.08 [-0.22, +0.09] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI + refiner | gate vs refining every class | +0.52 [+0.28, +0.74] | 1.000 | +0.00 | +0.24 [-0.21, +0.63] |
| YOLO26 IRI + refiner − YOLO26 IRI | refiner on YOLO26 | +4.30 [+3.93, +4.70] | 1.000 | +0.00 | +0.40 [-0.01, +0.86] |
| RF-DETR IRI + refiner − RF-DETR RRR + refiner | intensity, RF-DETR + refiner | +3.80 [+3.17, +4.37] | 1.000 | -0.35 | +3.33 [+2.34, +4.59] |
| RF-DETR IRI − RF-DETR RRR | intensity, RF-DETR | +0.30 [-0.25, +0.85] | 0.855 | -0.35 | +3.85 [+2.82, +4.99] |
| YOLO26 IRI + refiner − YOLO26 RRR + refiner | intensity, YOLO26 + refiner | +3.19 [+2.61, +3.79] | 1.000 | +0.59 | +1.85 [+1.19, +2.79] |

## Per-class Δ (pooled)

| A − B | fence_pole | gantry_sign_pole | light_pole | traffic_pole |
|---|---|---|---|---|
| RF-DETR IRI + refiner − YOLO26 IRI + refiner | +1.27 [+0.62, +1.95] | +2.07 [+0.69, +3.34] | +1.23 [+0.61, +1.82] | +1.43 [+0.12, +2.68] |
| RF-DETR IRI − YOLO26 IRI | +1.99 [+1.08, +2.83] | +9.73 [+7.99, +11.29] | +5.85 [+5.09, +6.66] | +2.02 [+0.85, +3.16] |
| RF-DETR IRI + refiner − RF-DETR IRI | -0.32 [-0.74, +0.19] | -2.14 [-2.99, -1.33] | +3.29 [+2.61, +3.85] | +2.80 [+2.21, +3.50] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI | -0.08 [-0.22, +0.09] | -0.29 [-0.59, -0.05] | +3.29 [+2.61, +3.85] | +2.80 [+2.21, +3.50] |
| RF-DETR IRI + class-gated refiner − RF-DETR IRI + refiner | +0.24 [-0.21, +0.63] | +1.85 [+1.04, +2.66] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| YOLO26 IRI + refiner − YOLO26 IRI | +0.40 [-0.01, +0.86] | +5.52 [+4.55, +6.65] | +7.91 [+7.15, +8.59] | +3.39 [+2.85, +3.99] |
| RF-DETR IRI + refiner − RF-DETR RRR + refiner | +3.33 [+2.34, +4.59] | -2.14 [-3.36, -0.96] | +12.57 [+11.25, +13.78] | +1.44 [+0.20, +2.59] |
| RF-DETR IRI − RF-DETR RRR | +3.85 [+2.82, +4.99] | -3.32 [-4.59, -2.03] | +2.52 [+1.77, +3.22] | -1.84 [-3.09, -0.77] |
| YOLO26 IRI + refiner − YOLO26 RRR + refiner | +1.85 [+1.19, +2.79] | -1.78 [-2.90, -0.37] | +11.50 [+10.24, +12.59] | +1.19 [+0.04, +2.24] |

## Per fold (held-out routes), mask

| Arm | 0: Hava_E18 | 1: vt7 | 2: alakylantie/University-tuira-isko | 3: x200go, alakylantie/isko-university | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| YOLO26 IRI | 15.97 | 3.26 | 13.52 | 17.24 | 15.09 |
| YOLO26 IRI + refiner | 22.03 | 3.52 | 21.50 | 20.45 | 20.99 |
| YOLO26 RRR | 13.01 | 3.35 | 14.42 | 16.76 | 12.54 |
| YOLO26 RRR + refiner | 10.32 | 3.60 | 17.82 | 20.44 | 11.89 |
| RF-DETR IRI | 28.37 | 5.95 | 19.31 | 19.10 | 28.11 |
| RF-DETR IRI + refiner | 25.36 | 5.35 | 23.34 | 20.63 | 27.09 |
| RF-DETR IRI + class-gated refiner | 28.62 | 5.42 | 23.99 | 20.59 | 28.38 |
| RF-DETR RRR | 24.91 | 5.46 | 20.70 | 21.91 | 17.19 |
| RF-DETR RRR + refiner | 14.82 | 4.32 | 19.40 | 20.70 | 13.04 |

## Per fold, fence_pole mask (folds with fence poles in the test routes)

| Arm | 0: Hava_E18 | 1: vt7 | 4: vt22, Knuutilanranta |
|---|---:|---:|---:|
| YOLO26 IRI | 2.79 | 2.35 | 15.29 |
| YOLO26 IRI + refiner | 4.12 | 2.51 | 23.53 |
| YOLO26 RRR | 1.29 | 1.01 | 0.00 |
| YOLO26 RRR + refiner | 1.11 | 1.40 | 0.00 |
| RF-DETR IRI | 5.03 | 3.67 | 34.95 |
| RF-DETR IRI + refiner | 4.40 | 3.38 | 40.06 |
| RF-DETR IRI + class-gated refiner | 4.40 | 3.67 | 40.06 |
| RF-DETR RRR | 1.13 | 0.55 | 0.00 |
| RF-DETR RRR + refiner | 1.00 | 1.08 | 0.01 |

Class-gated refiner, classes refined per fold (chosen on the fold's valid split): 0: fence_pole, light_pole, traffic_pole; 1: gantry_sign_pole, light_pole, traffic_pole; 2: fence_pole, light_pole, traffic_pole; 3: fence_pole, light_pole, traffic_pole; 4: fence_pole, light_pole, traffic_pole

YOLO folds where a collapsed fp16 run was replaced by its bf16 rerun: RRR-mr1-p2-bc fold s0 3 → `yolo26m-seg_RRR-mr1-p2-bc-cv3-bf16_1024_s0`
