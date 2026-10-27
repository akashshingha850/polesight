# Roadmap: from current results to a paper

Status of the PoleSight fusion and mask-head work, what a paper still needs, and the remaining research ideas. The current status and how to reproduce it are in [README.md](README.md); every result is in [RESULTS.md](RESULTS.md); the literature behind the plan is indexed in [docs/README.md](docs/README.md).

**Current best on the released split** (RESULTS.md "Five seeds, fusion at the best recipe", 5 seeds; across held-out routes all arms score ≈ 10–11, RESULTS.md "Route-grouped cross-validation"):
- yolo26m-seg, early fusion `IRI`, 1024 px, stride-2 P2 prototype head, full-resolution mask targets with the box-cropped loss: **19.43 ± 0.31 native mask mAP50-95** (5 seeds; 19.46 on 3).
- yolo11m-seg with the same recipe: 18.88 ± 0.44 (5 seeds).
- With the second-stage refiner and RF-DETR-Seg box fusion the best pipeline reaches 26.85 test mask (pycocotools; chosen on valid), single RF-DETR 1248² 24.17 ± 0.25 (RESULTS.md "RF-DETR scale").
- The stock head scores 16.6 on both families, and the 640-px range-only baseline scores 3.9 / 4.5.

## What is already solid

- [x] **Measurement finding.** Ultralytics' default mask scoring (imgsz/4 grid) overstates thin-object mask quality about 2× and mis-ranks settings. The native-resolution scorer was cross-checked against pycocotools on the same masks (step 1).
- [x] **Oracle decomposition of the mask error.** Crop, grid, prototype basis and coefficients. It motivates the method instead of trial and error.
- [x] **Method.** A stride-2 P2 prototype head plus a box-cropped full-resolution mask loss: +2.9 native mask on two families, with paired intervals that exclude 0.
- [x] **Fusion study with matched controls.** R+R ensembles, an architecture- and budget-matched mid-fusion control, and bf16 to remove fp16 failures.
- [x] **Reproducibility.** Pinned environment, one job list per experiment, `score.sh`, deterministic runs, documented deviations.

## Step 1: robustness of the headline (done; RESULTS.md "Five seeds, fusion at the best recipe")

- [x] Native metric vs pycocotools on the same masks (`check_native_coco.py` → `results/mask_head/native_coco_check.md`).
- [x] Intensity contribution at the best recipe (experiment 09). IRI − RRR = +0.56 [−0.43, +1.54] (yolo11) / +0.80 [−0.46, +2.02] (yolo26): **not significant overall**, but fence_pole +2.6 / +3.7. Fusion becomes a per-class claim.
- [x] 5 seeds for the headline cells (experiment 09). Best − stock = +2.16 [+1.08, +3.34] (yolo11) / +2.74 [+1.71, +3.43] (yolo26); best cells 18.88 ± 0.44 / 19.43 ± 0.31.
- [x] RESULTS.md section and this file updated with the results.

## Step 2: generalisation within PoleSight (2–3 days)

- [x] **Route-level cross-validation** (experiment 10, RESULTS.md "Route-grouped cross-validation"). yolo26m-seg, 5 folds, 1 seed. Out of fold: native mask ≈ 10–11 (vs 16–19 on the released split). Seed 0 only: mask-head gain +0.35 (IRI, n.s.) / +0.61 (RRR); see the 2-seed result below. Intensity helps **fence_pole +1.2 to +1.9 on every fold with fence poles**, resolving the vt7 confound as a class effect.
- [x] Second seed for the route CV (experiment 11). Pooled scores agree within 0.36 across seeds, while per-fold scores differ by up to 3.4. With 2 seeds: mask-head gain **+0.61 [+0.35, +0.95] (IRI) / +0.74 [+0.47, +1.06] (RRR)**, fence-pole intensity gain +1.6 / +1.8, best cross-route model IRI best recipe 11.28 (stock RRR 10.17).
- [ ] Route-shift remedies, now the main open problem: more varied training routes, photometric and range augmentation, and per-route normalisation of intensity.
- [ ] Per-class and per-route breakdown of the best recipe, with a failure analysis (fence poles are still ≈ 8–9 native mask).

## Step 3: baselines, ablations, cost (experiment 12 done; RESULTS.md "Baselines and ablations")

- [x] **Other instance segmenters at native scoring** (experiment 12, pycocotools on shared native RLE ground truth). Mask R-CNN + PointRend 13.30 ± 0.54 and RTMDet-Ins-m 4.49 ± 0.26 (its stride-8 prototypes miss thin shafts; box 30.2), against YOLO26 best recipe 18.94 ± 0.31.
- [x] Mask2Former / RF-DETR-Seg on the same scorer (experiment 14; Mask DINO not run).
- [ ] Optional: RTMDet-Ins with a stride-2 mask branch, to show the head transfers beyond YOLO.
- [x] **Head ablations, part 1** (experiment 12, yolo26, 3 seeds): stride-2 width 64 / 256 = −0.52 / −0.19 (n.s.); box-crop grid 24 = −0.79 (p = 0.02); grid 96 does not fit 48 GB. Defaults (128, 48) kept.
- [ ] Head ablations, part 2: stride 2 vs 1; P2 lateral source; number of prototypes; mask_ratio 1 vs 2 without the box-cropped loss (07 already has the mr2 control).
- [x] **Cost table, part 1:** parameters and batch-1 end-to-end latency (`results/baselines/baselines_ablations.md`): YOLO26 best 23.9 M / 6.5 ms vs stock 23.5 M / 6.2 ms; PointRend 55.9 M / 14.7 ms; RTMDet-Ins-m 27.5 M / 15.6 ms.
- [ ] Cost table, part 2: GFLOPs (stock 112.9 vs p2 153.6 for yolo11 at 1024×160), training memory and time.
- [ ] **Metric section:** tolerant (1-px) AP, AP@[.25:.5], skeleton-F1, width-binned AP and the label-noise ceiling next to COCO mAP50-95. Most modes already exist in `fuse_eval.py`; skeleton-F1 and width bins do not.

## Best model on the unchanged dataset (experiments 13–14, RESULTS.md "Model screen")

- [x] Larger YOLO26 at the best recipe: `yolo26l-seg` 18.70, `yolo26x-seg` (batch 8) 18.44 vs `yolo26m-seg` 19.18 (seed 0). No gain; no more seeds.
- [x] Non-YOLO screen: Mask2Former R50 14.68 ± 0.33 (3 seeds); RF-DETR-Seg Medium 8.34 at its stock 432² (1.88 with an aspect-preserving resize).
- [x] RF-DETR-Seg Medium at 1008²: **22.23 ± 0.43 mask / 38.5 ± 0.9 box** (3 seeds), the best single model.
- [x] Test-time: flip TTA +0.72 on every seed; ensembles up to 21.91 (5 m seeds + l + x, with flips, 14 passes) vs 18.94 single.
- [x] Second-stage crop refiner (experiment 15): a 1.9 M U-Net on upsampled box crops, trained on jittered GT boxes (no out-of-fold runs). Test: YOLO26m 18.94 → **23.62 ± 0.39** (+4.68, every seed); best ensemble 21.91 → **25.58**.
- [x] Refiner on RF-DETR-Seg 1008² boxes: 22.23 → 25.12 ± 0.26 (3 seeds).
- [x] Cross-framework box fusion before the refiner (experiment 16): 3 RF-DETR seeds + YOLO ensemble → **26.83** test (27.64 valid); RF-DETR + one YOLO26m → 26.06 at 2 passes.
- [x] Refiner box cap (`--max-det 100`, chosen on valid): refiner ≈ 18 ms instead of 35–55 at ≤ 0.1 mask; RF-DETR + YOLO26m + refiner 26.0 at ≈ 63 ms.
- [x] RF-DETR-Seg scale (experiment 17): XLarge at 1008 level with Medium (22.10); Medium at 1248 **24.17 ± 0.25** (3 seeds), 25.81 with the refiner; fused with 1008 seeds 26.85 test (28.01 valid).
- [ ] Medium at an even higher resolution (e.g. 1488), only if the 1248 gain after the refiner (+0.7) justifies ≈ 2× more latency.
- [ ] Refiner follow-ups: feed the detector's soft mask as an input (needs out-of-fold detector runs), refiner ensembles, route CV of the refiner.

## Step 4: external validity (1–2 weeks)

- [ ] **A second dataset** with thin instances. Preferably LiDAR range or intensity images (pole / sign instances); otherwise a 2D thin-object set (e.g. TTPLA power lines) to show the head is not PoleSight-specific.
- [ ] Optional, strong for a remote-sensing venue: **3D evaluation.** Back-project the predicted masks to the point cloud and report per-pole 3D precision, recall and F1, with and without range-consistency cleanup.

## Writing and release

- [ ] Figures: qualitative masks (stock vs best, native resolution), the oracle decomposition bar chart, resolution and mask-grid curves.
- [ ] Release the best checkpoints with a model card, and archive `results/` (e.g. Zenodo) to match the dataset release.
- [ ] Target venue: an applied journal or workshop now (Remote Sensing, Sensors). After steps 2–3: ISPRS Journal, IEEE TGRS/JSTARS or RA-L. A top CV venue needs step 4 and probably a stronger method.

## Research backlog (method improvements, not needed for a first paper)

Ordered by the [mask-head report](docs/mask_head/bottleneck_solutions_report.md) and the step-1 diagnostics. The remaining gap: prototype oracle ≈ 40 and GT-mask oracle ≈ 59, against 19.5 achieved.

- [ ] **`rect` training at 1024×128.** The mosaic canvas is mostly padding; this changes augmentation, so compare as its own arm.
- [x] ~~Crop U-Net refiner~~: done without the YOLO soft mask input (experiment 15, +4.7). The soft-mask variant is in the best-model list.
- [ ] **Fine-tuned SAM decoder with a high-resolution branch** (ELE-SAM style). Zero-shot SAM 2.1 halves the score (8.9 vs 16.6), so only a fine-tuned decoder is worth testing.
- [ ] **YOLO26 semantic branch (D4).** Its targets are nearest-downsampled to stride 8, which erases shafts. Test max-pool targets, or turn the branch off.
- [ ] Re-check crop padding on the sharper heads: it still costs ≈ 1 point at 1 px on the best recipe.
- [ ] ~~Mid fusion on the best recipe~~: deprioritised. Step 1 showed no significant overall intensity gain at the best recipe, so a heavier fusion is unlikely to pay. Revisit only for fence poles.
- [ ] Isotropic 2048×256 input, if memory allows with the box-cropped loss.

## Known issues to state in a paper

- fp16 AMP produces occasional NaN steps. One 640-px yolo26 `IRG` seed diverges deterministically. bf16 fixes the two-stream fine-tunes.
- The yolo11 640-px ladder ran on a different GPU (RTX 4500 Ada) from everything else (RTX 6000 Ada).
- Absolute mask mAP50-95 is low (≈ 19), because 1-px label noise alone costs ≈ 60–70 points on few-pixel-wide objects. Report the tolerant and loose-IoU metrics alongside it.
