# Outline: the model paper

Draft outline for the model-side follow-up to the IVCNZ 2026 PoleSight paper. Each section names the evidence (RESULTS.md section, result file, figure) it rests on. The RangeGen extension is a separate paper and is not covered. The format is open; the last section says what a short and a long version keep.

**Working title.** *Thin poles, coarse masks: scoring and segmenting roadside poles in LiDAR range images* (alternative: *Mask resolution, not detection, limits pole instance segmentation in LiDAR range images*).

**One-sentence claim.** On PoleSight, the standard YOLO mask scoring is unreliable for thin poles (it overstates 640-px models 2–4.5×, understates the final model about 4× on the same grid, and scores a perfect mask 5.6 to 27.2 depending on resampling) and hides that mask resolution, not detection, is the bottleneck; a stride-2 prototype head and a crop refiner that sees the detector's mask raise mask mAP50-95 from about 4 to 27.7, beyond the 27.3 that the ground truth itself scores when moved by one pixel; the ranking holds on unseen routes (two seeds).

## 1. Introduction

- Thin, few-pixel-wide objects in range images; PoleSight (cite IVCNZ) gave YOLO baselines at 11.9 mask mAP under Ultralytics scoring.
- Contributions: (1) native-frame scoring and the 1-px label-noise ceiling; (2) an oracle decomposition showing the mask grid is the limit; (3) a stride-2 P2 head (it also lifts RTMDet-Ins 4.5 → 12.5), and a crop refiner that takes the detector's mask as input; (4) a comparison with five other segmenters at the same scorer, with cost; (5) route-grouped cross-validation and a diagnosis of where models fail; (6) 3D point-level and per-pole localisation scores.

## 2. Related work

- Range-image perception (from the IVCNZ paper, shortened).
- Instance segmentation of thin structures; prototype heads (YOLACT/YOLO), query-based (Mask2Former, Mask DINO, RF-DETR), point-based refinement (PointRend), crop refiners. Literature notes: [docs/README.md](README.md).
- Boundary-sensitive and tolerant metrics (Boundary IoU and similar).

## 3. Data and protocol

- PoleSight in one paragraph (cite IVCNZ; 1,088 frames, 6,121 instances, 870/109/109).
- Packed `IRI` input (intensity, range, intensity) and its encoding.
- **Scoring at the native frame** vs the Ultralytics imgsz/4 grid; pycocotools cross-check. Evidence: RESULTS.md exp 02, `results/mask_head/native_coco_check.md`. **Figure: `figures/scoring`** (the grid mis-ranks mask_ratio settings).
- **The IVCNZ baselines re-scored** (Table: `results/ivcnz/ivcnz_native.md`, exp 20).
- Seeds, paired bootstrap, route-grouped folds.

## 4. Where the mask points go

- Oracle decomposition on the stock head. **Figure: `figures/oracles`** (perfect masks 58; through a stride-4 grid 14; stride-2 grid 45). Evidence: RESULTS.md "Step 1 diagnostics".
- Resolution and mask grid: 640 → 1024 px, mask_ratio 2 (+10).

## 5. Method

- Stride-2 P2 prototype head; box-cropped full-resolution mask loss, which on YOLO26 is a memory device rather than an accuracy gain (exp 06–09; ablations exp 12, 22).
- The same head on RTMDet-Ins (exp 22, `mmdet/s2_head.py`).
- Crop refiner (U-Net on 96×96 box crops, 1.9 M parameters). Plain version gated per class on valid (exp 15, 19); the main version takes the detector's mask as a fifth channel, trained on out-of-fold detector masks, and needs no gate (exp 22).
- Box fusion of several detectors' boxes and masks before the refiner (exp 16–17, 21–22), as an upper bound at higher cost.

## 6. Results

- **Main table** (test, pycocotools, seeds): IVCNZ recipe 3.8 → YOLO best 18.9 → + refiner 23.6 → RF-DETR 1248² 24.2 → + mask-input refiner 26.5 → box fusion + mask-input refiner 27.7. Same rows under mAP50, loose and 1-px tolerant AP, with the label-noise ceiling: `results/metrics/metrics.md`, **Figure: `figures/metrics`**.
- Other segmenters at the same scorer: PointRend, RTMDet-Ins, Mask2Former, Mask DINO, RF-DETR (`results/baselines/baselines_ablations.md`).
- Cost: params, GFLOPs, latency, training (`results/baselines/cost.md`).
- Head ablations, parts 1–2 (`results/baselines/baselines_ablations.md`): stride 2 is enough, P2 lateral +0.5, 32 prototypes; and refiner gates (`results/refiner/`).
- **3D**: point-mask AP and pole localisation (`results/metrics/eval_3d.md`; best class-gated fusion 35.1 point AP, median error 6 cm).
- Intensity vs range: a per-class effect (fence poles), and the refiner needs intensity (exp 09–11, 19).
- **Figure: `figures/qualitative`**.

## 7. Generalisation to unseen routes

- Route-grouped 5-fold CV, YOLO26 and RF-DETR + refiner (2 seeds each): ranking holds, ≈ 9-point drop (exp 10–11, 19, 21). **Figure: `figures/route_cv`**.
- Diagnosis: vt7 and fence poles are detection misses; input statistics do not explain them; vt7 is weak even in-distribution (`results/diagnostics/route_shift.md`). Oversampling fence-pole frames lowers fence AP (exp 22): the gap needs data from more routes.

## 8. Discussion and limitations

- mAP50-95 on few-pixel objects measures 1-px agreement (shifted ground truth scores 27.3); report tolerant and loose AP alongside.
- **Where the fix applies**: on TTPLA (2D power lines, 576-row frames) the recipe is 0.7 below the stock head (`results/ttpla/ttpla.md`); the fix is for very short frames. State it as a limit, with the box-crop grid hypothesis.
- vt7 labels under audit; the mask-input refiner is one seed; RangeGen-generated frames not used here.

## 9. Conclusion

## What each format keeps

| Section | Short conference (4–6 p.) | Long conference / journal |
|---|---|---|
| 3 Protocol, IVCNZ re-scoring | Yes, compact | Yes |
| 4 Oracles | One figure | Figure + resolution curve |
| 5 Method | Head + mask-input refiner | + gates, box fusion, head ablations, RTMDet-Ins |
| 6 Results | Main table + metrics figure | + all baselines, cost, intensity, qualitative |
| 7 Route CV | One paragraph + figure | Full, with diagnosis and the oversampling negative |
| 3D, TTPLA | One sentence each | 3D table; TTPLA as a limit |
