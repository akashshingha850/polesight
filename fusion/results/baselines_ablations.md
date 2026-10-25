# Baselines and mask-head ablations (pycocotools, native ground truth)

Test split (109 frames), packed early-fusion `IRI` input, native 1024×128. Mask mAP in points, mean ± std over seeds, scored by pycocotools (segm, maxDets 300) against the same native ground truth for every framework (`fusion/coco_native.py`; pycocotools is ≈ 0.5 below `fuse_eval.py`'s native score, `results/native_coco_check.md`). Δ is against YOLO26m-seg best recipe (unpaired seed means). Latency: batch 1, end to end, fp32. See `fusion/compare_baselines.py`.

| Model | Seeds | Mask mAP50-95 | Δ vs YOLO26 best | Mask mAP50 | fence_pole | gantry_sign_pole | light_pole | traffic_pole | Params (M) | ms / image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mask R-CNN R50-FPN + PointRend (MMDetection) | 3 | 13.30 ± 0.54 | -5.64 | 40.69 | 1.51 | 16.90 | 21.79 | 13.01 | 55.9 | 14.7 |
| RTMDet-Ins-m (MMDetection) | 3 | 4.49 ± 0.26 | -14.45 | 17.64 | 0.69 | 6.19 | 1.59 | 9.50 | 27.5 | 15.6 |
| YOLO11m-seg, stock head | 5 | 16.00 ± 0.27 | -2.95 | 50.88 | 7.46 | 17.49 | 20.16 | 18.88 | 22.3 | 6.0 |
| YOLO26m-seg, stock head | 5 | 16.24 ± 0.46 | -2.71 | 50.88 | 7.62 | 17.78 | 20.59 | 18.96 | 23.5 | 6.2 |
| YOLO11m-seg, best recipe | 5 | 18.12 ± 0.51 | -0.83 | 52.69 | 6.70 | 19.86 | 25.56 | 20.35 | 22.7 | 6.4 |
| YOLO26m-seg, best recipe | 5 | 18.94 ± 0.31 | — | 53.43 | 8.27 | 19.39 | 25.43 | 22.69 | 23.9 | 6.5 |
|   ablation: stride-2 stage width 64 (default 128) | 3 | 18.42 ± 0.42 | -0.52 | 52.36 | 8.07 | 19.21 | 25.71 | 20.69 | 23.7 | 6.4 |
|   ablation: stride-2 stage width 256 | 3 | 18.75 ± 0.37 | -0.19 | 52.39 | 8.34 | 19.34 | 25.24 | 22.10 | 24.4 | 6.8 |
|   ablation: box-crop grid 24 (default 48) (seed 1 bf16 rerun) | 3 | 18.15 ± 0.29 | -0.79 | 52.42 | 7.84 | 19.85 | 24.57 | 20.34 | 23.9 | 6.7 |
