# Baselines and mask-head ablations (pycocotools, native ground truth)

Test split (109 frames), packed early-fusion `IRI` input, native 1024×128. Mask mAP in points, mean ± std over seeds, scored by pycocotools (segm, maxDets 300) against the same native ground truth for every framework (`fusion/coco_native.py`; pycocotools is ≈ 0.5 below `fuse_eval.py`'s native score, `results/mask_head/native_coco_check.md`). Δ is against YOLO26m-seg best recipe (unpaired seed means). Latency: batch 1, end to end, fp32. See `fusion/compare_baselines.py`.

| Model | Seeds | Mask mAP50-95 | Δ vs YOLO26 best | Mask mAP50 | fence_pole | gantry_sign_pole | light_pole | traffic_pole | Params (M) | ms / image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mask R-CNN R50-FPN + PointRend (MMDetection) | 3 | 13.30 ± 0.54 | -5.64 | 40.69 | 1.51 | 16.90 | 21.79 | 13.01 | 55.9 | 14.7 |
| RTMDet-Ins-m (MMDetection) | 3 | 4.49 ± 0.26 | -14.45 | 17.64 | 0.69 | 6.19 | 1.59 | 9.50 | 27.5 | 15.6 |
| RTMDet-Ins-m + stride-2 P2 prototypes, box-cropped loss (mmdet/s2_head.py) | 3 | 12.52 ± 0.73 | -6.43 | 39.81 | 2.40 | 19.30 | 9.83 | 18.53 | 28.0 | 25.3 |
| Mask2Former R50 (MMDetection) | 3 | 14.68 ± 0.33 | -4.27 | 46.19 | 6.50 | 18.17 | 19.91 | 14.12 | 44.0 | 27.0 |
| Mask DINO R50 (official code) | 3 | 16.11 ± 0.78 | -2.83 | 48.77 | 5.91 | 18.41 | 22.06 | 18.08 | 43.8 | 115.8 |
| RF-DETR-Seg Medium | 1 | 1.88 ± 0.00 | -17.06 | 7.25 | 0.05 | 2.51 | 0.64 | 4.35 | 35.4 | 12.6 |
| RF-DETR-Seg Medium, stock square resize | 1 | 8.34 ± 0.00 | -10.61 | 31.68 | 1.83 | 14.24 | 7.49 | 9.79 | 35.4 | 12.2 |
| RF-DETR-Seg Medium, stock square resize at 1008 | 3 | 22.23 ± 0.43 | +3.28 | 57.37 | 10.17 | 25.48 | 29.22 | 24.04 | 37.6 | 39.8 |
| RF-DETR-Seg XLarge, stock square resize at 1008 | 1 | 22.10 ± 0.00 | +3.16 | 56.16 | 11.26 | 26.49 | 29.46 | 21.19 | 39.5 | 45.0 |
| RF-DETR-Seg Medium, stock square resize at 1248 | 3 | 24.17 ± 0.25 | +5.23 | 59.42 | 10.92 | 28.24 | 31.67 | 25.85 | 39.0 | 80.1 |
| RF-DETR-Seg Medium, stock square resize at 1488 | 1 | 24.62 ± 0.00 | +5.67 | 57.66 | 10.44 | 27.72 | 33.36 | 26.95 | 40.8 | 156.8 |
| YOLO11m-seg, stock head | 5 | 16.00 ± 0.27 | -2.95 | 50.88 | 7.46 | 17.49 | 20.16 | 18.88 | 22.3 | 6.0 |
| YOLO26m-seg, stock head | 5 | 16.24 ± 0.46 | -2.71 | 50.88 | 7.62 | 17.78 | 20.59 | 18.96 | 23.5 | 6.2 |
| YOLO11m-seg, best recipe | 5 | 18.12 ± 0.51 | -0.83 | 52.69 | 6.70 | 19.86 | 25.56 | 20.35 | 22.7 | 6.3 |
| YOLO26m-seg, best recipe | 5 | 18.94 ± 0.31 | — | 53.43 | 8.27 | 19.39 | 25.43 | 22.69 | 23.9 | 6.5 |
| YOLO26l-seg, best recipe | 1 | 18.70 ± 0.00 | -0.24 | 53.51 | 7.99 | 21.82 | 24.54 | 20.45 | 28.2 | 8.0 |
| YOLO26x-seg, best recipe (batch 8) | 1 | 18.44 ± 0.00 | -0.50 | 51.89 | 7.82 | 19.73 | 24.06 | 22.16 | 63.2 | 8.3 |
| Ensemble: 3 YOLO26m seeds (WBF; 2 seed subsets) | 2 | 20.48 ± 0.20 | +1.54 | 56.64 | 9.03 | 20.59 | 27.36 | 24.95 | 71.6 | 19.7 |
| Ensemble: 5 YOLO26m seeds (WBF) | 1 | 21.00 ± 0.00 | +2.05 | 57.47 | 9.32 | 21.34 | 27.98 | 25.35 | 119.3 | 32.7 |
| Ensemble: YOLO26 m + l + x (WBF; 2 m seeds) | 2 | 20.99 ± 0.33 | +2.04 | 57.85 | 8.99 | 23.14 | 27.41 | 24.42 | 115.3 | 22.8 |
| Ensemble: 5 YOLO26m seeds + l + x (WBF) | 1 | 21.36 ± 0.00 | +2.42 | 58.47 | 9.26 | 22.82 | 27.58 | 25.78 | 210.7 | 49.0 |
| YOLO26m-seg best recipe + flip TTA | 5 | 19.66 ± 0.31 | +0.72 | 54.91 | 9.16 | 20.08 | 26.28 | 23.12 | 23.9 | 13.0 |
| Ensemble: 5 YOLO26m seeds, + flip TTA | 1 | 21.68 ± 0.00 | +2.73 | 58.77 | 9.93 | 22.11 | 28.59 | 26.09 | 119.3 | 65.4 |
| Ensemble: 5 YOLO26m seeds + l + x, + flip TTA | 1 | 21.91 ± 0.00 | +2.97 | 59.50 | 9.97 | 23.20 | 28.75 | 25.73 | 210.7 | 98.0 |
|   ablation: stride-2 stage width 64 (default 128) | 3 | 18.42 ± 0.42 | -0.52 | 52.36 | 8.07 | 19.21 | 25.71 | 20.69 | 23.7 | 6.5 |
|   ablation: stride-2 stage width 256 | 3 | 18.75 ± 0.37 | -0.19 | 52.39 | 8.34 | 19.34 | 25.24 | 22.10 | 24.4 | 7.0 |
|   ablation: box-crop grid 24 (default 48) (seed 1 bf16 rerun) | 3 | 18.15 ± 0.29 | -0.79 | 52.42 | 7.84 | 19.85 | 24.57 | 20.34 | 23.9 | 6.6 |
|   ablation: no P2 lateral (stride 2 from the stride-4 path only) | 3 | 18.47 ± 0.60 | -0.48 | 52.67 | 7.73 | 19.97 | 25.08 | 21.09 | 23.8 | 6.6 |
|   ablation: + a stride-1 stage (32 channels) | 3 | 18.98 ± 0.21 | +0.03 | 54.55 | 8.50 | 18.55 | 26.41 | 22.45 | 23.9 | 6.9 |
|   ablation: 16 prototypes (default 32) | 3 | 18.66 ± 0.07 | -0.29 | 52.22 | 7.63 | 18.50 | 25.36 | 23.13 | 23.8 | 6.7 |
|   ablation: 64 prototypes (seed 2 bf16 rerun) | 3 | 18.98 ± 0.90 | +0.03 | 53.48 | 7.94 | 20.89 | 25.17 | 21.90 | 23.9 | 6.6 |
|   ablation: full-resolution targets, stock loss (no box crop; batch 8) | 1 | 19.32 ± 0.00 | +0.37 | 53.82 | 8.50 | 19.67 | 26.51 | 22.59 | 23.9 | 6.6 |
|   fence-pole frames repeated 3x (same optimiser steps) | 3 | 18.15 ± 0.53 | -0.79 | 52.77 | 7.17 | 18.59 | 25.73 | 21.11 | 23.9 | 6.6 |
