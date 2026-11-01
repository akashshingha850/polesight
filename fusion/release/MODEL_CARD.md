# PoleSight segmentation models

Instance-segmentation models for roadside poles in LiDAR range images, trained on the PoleSight dataset (CC BY 4.0). They accompany the model-side follow-up to the IVCNZ 2026 PoleSight paper; every number below is reproduced by the code in this repository (`fusion/`, see `fusion/RESULTS.md`).

## Models in the archive

| File | What it is | Test mask mAP50-95 | Licence of the weights |
|---|---|---:|---|
| `yolo26m-seg_p2_boxcrop_IRI_1024.pt` | YOLO26m-seg with the stride-2 P2 prototype head and box-cropped loss (seed 0) | 18.94 ± 0.31 (5 seeds) | AGPL-3.0 (fine-tuned from Ultralytics weights) |
| `rfdetr-seg-medium_1248_IRI_s{0,1,2}.pth` | RF-DETR-Seg Medium at 1248² | 24.17 ± 0.25 (3 seeds) | Apache-2.0 (fine-tuned from RF-DETR Medium) |
| `rfdetr-seg-medium_1008_IRI_s{0,1,2}.pth` | RF-DETR-Seg Medium at 1008², the second box-fusion member | 22.23 ± 0.43 (3 seeds) | Apache-2.0 |
| `refiner_w32_IRI.pt` | Crop U-Net mask refiner (1.9 M parameters), applied to any detector's boxes | +1.6 to +4.7 over the detector's masks | MIT (trained from scratch) |
| `refiner_w32_mask-input_IRI.pt` | The same refiner with the detector's own mask as a fifth input channel (trained on out-of-fold RF-DETR 1248² masks); used on RF-DETR boxes and masks | 26.46 ± 0.50 on RF-DETR 1248² (+2.3) | MIT |

Best pipeline: the six RF-DETR models' boxes and masks fused, then the mask-input refiner on every fused box, with the fused mask as its extra input: **27.66** test mask mAP50-95 (`fusion/fusion_gate_eval.py --refiner fusion/runs_refiner/refiner_w32_st3000-mi_s0`). With the plain refiner on light, traffic and fence poles only (classes chosen on valid) it is 27.29.

Scores are pycocotools segm mAP50-95 (maxDets 300) against native-resolution 1024×128 ground truth (`fusion/coco_native.py`), not Ultralytics' default mask grid, which overstates thin-object masks about 2×.

## Input

Packed 3-channel 8-bit images `[intensity, range, intensity]` (`IRI`) at 1024×128, encoded by `fusion/build_fusion_data.py` with the constants in `fusion/data/encoding.json` (intensity linear and range log, both clipped to the training split's 0.5/99.5 percentiles; no return = 255). The models will not work on raw 16-bit frames or on other encodings.

Classes: `fence_pole`, `gantry_sign_pole`, `light_pole`, `traffic_pole`.

## Intended use and limits

- Research on thin-object instance segmentation in LiDAR range images, and pole inventories from mobile mapping, with a person checking the output.
- **Unseen routes are harder.** In route-grouped cross-validation the best detector + refiner scores 16.9 instead of 26 (`fusion/RESULTS.md`, experiment 19). Fence poles and gantry-sign poles on unseen roads are often missed.
- **Mask mAP50-95 is limited by label noise.** The ground truth itself, moved by one pixel, scores 27.3. Pole positions are more reliable than mask boundaries: the median localisation error of the best pipeline is about 6 cm (`fusion/results/metrics/eval_3d.md`).
- Seven survey routes from one acquisition setup; other sensors, mounting heights or climates are untested. The YOLO head recipe did not help on a 2D power-line dataset with taller frames (TTPLA, experiment 22), so do not expect it to carry over to other image geometries.

## Reproduce

```bash
python fusion/run_queue.py fusion/experiments/09_seeds_and_fusion_check.py   # YOLO best recipe
python fusion/run_queue.py fusion/experiments/17_rfdetr_scale.py            # RF-DETR 1248²
python fusion/run_queue.py fusion/experiments/22_heads_transfer_and_fence.py # out-of-fold RF-DETR + mask-input refiner
bash fusion/experiments/score.sh 22                                           # scoring
```

## Citation

Cite the PoleSight dataset (`CITATION.cff`) and the model paper once it is out.
