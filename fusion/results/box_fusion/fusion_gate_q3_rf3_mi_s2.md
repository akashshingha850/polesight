# Class-gated refiner inside box fusion (RF-DETR-Seg 1248² + 1008², 3 seeds each)

Refiner `fusion/runs_refiner/refiner_w32_st3000-mi_s2`. Fused boxes as experiment 17 (`refine_eval.py --fuse q3_rf3`); the fused detector masks are the score-weighted mean of the cluster members' own masks. Refined classes, chosen on valid: fence_pole, gantry_sign_pole, light_pole, traffic_pole. pycocotools mask mAP50-95, native GT. See `fusion/fusion_gate_eval.py`.

| Split | Fused detector masks | Refine all | Class-gated | fence_pole (gated) | gantry_sign_pole (gated) | light_pole (gated) | traffic_pole (gated) |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid | 27.36 | 29.84 | **29.84** | 9.50 | 40.07 | 34.72 | 35.05 |
| test | 25.45 | 28.02 | **28.02** | 12.43 | 31.79 | 36.85 | 31.01 |
