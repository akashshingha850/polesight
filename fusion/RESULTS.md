# Results: every experiment, in order

All results of the fusion and mask-head work on PoleSight. The entry point (what to run, where the code is) is [README.md](README.md); what is still open is in [ROADMAP.md](ROADMAP.md); the literature is indexed in [docs/README.md](docs/README.md).

## How to read this file

- **Start with the table below.** It lists every experiment with its headline and a link to its section.
- **Sections are chronological and kept as run.** The early ones (640 px, Ultralytics' coarse mask grid) are superseded by the native-resolution sections, and say so. Where a later section corrects an earlier one, the earlier one points forward.
- **Scorers.** Experiments 01–11 report *native* mask mAP50-95 from `fuse_eval.py` (or the coarse Ultralytics grid, marked "coarse"). From experiment 12 on, rows are scored by pycocotools on the same native ground truth, which runs about 0.5 lower on the same masks (YOLO26 best recipe: 19.43 native, 18.94 pycocotools). Compare numbers within one scorer.
- **Units.** Points of mAP50-95 on the 109 test frames; ± is the seed standard deviation; intervals are paired bootstrap over the test frames.

## Summary of experiments

| # | Question | Headline | Section |
|---|---|---|---|
| 01 | Does intensity + range fusion beat range alone at 640 px? | Mid fusion +1.36 coarse mask (yolo11); not on yolo26. **Superseded** by native scoring | [640 px ladder](#640-px-ladder-yolo11m-seg), [YOLO26 vs YOLO11](#yolo26m-seg-vs-yolo11m-seg) |
| 02 | How much do resolution and the mask grid matter? | 640 → 1024 px with `mask_ratio` 2: 3.9 → 14.7 native (+10.9) | [Mask scoring, oracles, resolution](#mask-scoring-at-native-resolution-oracles-and-resolution--mask-grid) |
| 03 | Dice loss; fusion re-measured at 1024 | Early fusion `IRI` 16.62 (+1.89 over range); Dice +0.7 to +1.2 on range only | [Round 2](#round-2-at-1024-px--mask_ratio-2-dice-mask-loss-and-fusion-re-measured) |
| 04 | `IRI` + Dice; bf16 mid fusion | Dice does not stack with fusion; bf16 fixes mid fusion (+1.5 over its control) | [Round 3](#round-3-at-1024-px--mask_ratio-2-early-fusion--dice-and-bf16-mid-fusion) |
| 05 | The yolo26 column at 1024 | Both families tie at 16.6; early fusion is the best fusion level | [Round 4](#round-4-the-yolo26m-seg-column-at-1024--mr2) |
| – | Where do the mask points go? (no training) | Grid resolution is the limit: perfect masks on a stride-2 grid score 47 vs 15 at stride 4 | [Step 1 diagnostics](#step-1-diagnostics-where-the-mask-points-go-existing-checkpoints-no-training) |
| 06 | Stride-2 prototype head (yolo11) | 18.11 (+1.49 over stock) | [Stride-2 head](#stride-2-prototype-head-report-step-4) |
| 07 | Box-cropped loss, full-resolution targets | **19.13** (+2.51 over stock) | [Box-cropped loss](#box-cropped-loss-and-full-resolution-mask-targets-report-step-3-on-the-p2-head) |
| 08 | The same head on yolo26 | **19.46**; the two families tie | [YOLO26 stride-2](#yolo26-with-the-stride-2-head-experiment-08) |
| 09 | 5 seeds; is intensity still needed at the best recipe? | 18.88 / **19.43** (5 seeds). Intensity overall +0.6 / +0.8 (n.s.); fence_pole +2.6 / +3.7 | [Five seeds](#five-seeds-fusion-at-the-best-recipe-metric-check-experiment-09) |
| 10–11 | Does it hold on unseen routes? | Route CV (5 folds, 2 seeds): ≈ 10–11 for every arm. Head gain +0.6 / +0.7; intensity on fence poles +1.6 to +1.8 | [Route CV](#route-grouped-cross-validation-experiment-10) |
| 12 | Other segmenters; head ablations | Beats PointRend (13.3) and RTMDet-Ins (4.5) at under half the latency; head defaults hold | [Baselines and ablations](#baselines-and-ablations-experiment-12) |
| 13–14 | Best model on the unchanged dataset | YOLO26-l/x no gain; Mask2Former 14.7; **RF-DETR-Seg at 1008² 22.23**; ensembles up to 21.91 | [Model screen](#model-screen-experiments-1314) |
| 15 | Second-stage mask refiner | YOLO26 18.94 → **23.62** (+4.7, every seed); RF-DETR 22.23 → 25.12 | [Mask refiner](#mask-refiner-experiment-15) |
| 16 | Fuse RF-DETR and YOLO boxes before the refiner | 26.83; two models give 26.06; refiner cap of 100 boxes saves 2/3 of its time | [Box fusion](#cross-framework-box-fusion-experiment-16) |
| 17 | RF-DETR scale: size or resolution? | Resolution: Medium at 1248² 24.17 ± 0.25; with refiner and fusion 26.85 (27.53 unselected) | [RF-DETR scale](#rf-detr-scale-model-size-vs-input-resolution-experiment-17) |
| 18 | Mask DINO R50, the last non-YOLO model | 16.11 ± 0.78 (Mask2Former 14.68); 22.96 with the refiner; no gain in box fusion | [Mask DINO](#mask-dino-experiment-18) |
| 19 | Do RF-DETR and the refiner hold on unseen routes? Range-only control; route-shift diagnosis | Out of fold RF-DETR + refiner 16.35, +1.50 [+0.94, +1.99] over YOLO26 + refiner; a range-only refiner hurts (light poles −6.7); vt7 and fence poles are detection misses; a class-gated refiner gives 16.87 out of fold and **26.23 ± 0.51** on the released split | [Route CV of RF-DETR](#route-grouped-cross-validation-of-rf-detr--refiner-experiment-19) |
| 20 | Model-paper P1: metrics, cost, label audit, IVCNZ baselines at the native frame | IVCNZ recipe scores 1.7–3.9 (pycocotools, all 15 models; grid overstates 2.1–4.5×); a 1-px shifted ground truth scores 27.3, the level of the best pipeline; vt7 is weak even in-distribution | [Metrics, cost, IVCNZ](#metrics-cost-label-audit-and-the-ivcnz-baselines-at-the-native-frame-experiment-20) |
| 21 | Model-paper P2: second seed of the RF-DETR route CV; refiner gates; 3D evaluation | Route CV seed 1 repeats seed 0 (RF-DETR + refiner +1.43 [+0.88, +2.03] over YOLO26 + refiner); a per-detection gate ties the class gate; the class gate inside box fusion gives 27.29; matched poles are placed within a median 6–7 cm | [Route CV seed 2](#route-cross-validation-second-seed), [Refiner gates](#gating-the-refiner-per-detection), [3D](#3d-evaluation-points-and-pole-positions) |
| 22 | Model-paper P2/P3: head ablations, the head on RTMDet-Ins, fence oversampling, RF-DETR 1488², a mask-input refiner, TTPLA | Head defaults hold (stride 2, P2 lateral, 32 prototypes); RTMDet-Ins 4.49 → 12.52 with the same head; fence oversampling hurts fence poles; 1488² +0.7 for 2× latency; **a refiner that sees the detector mask: 26.46 single model, 27.66 in box fusion**; the recipe does not transfer to TTPLA (−0.7) | [Head ablations](#head-ablations-part-2), [RTMDet-Ins](#the-head-on-a-second-segmenter-rtmdet-ins-with-stride-2-prototypes), [Mask-input refiner](#a-refiner-that-sees-the-detector-mask), [TTPLA](#a-second-dataset-ttpla) |
| 23 | Does the channel order of early fusion matter (`[R, I, R]` against `[I, R, I]`)? | No measurable difference: RIR 18.84 ± 0.73 against IRI 19.46 ± 0.23 native, paired −0.65 [−1.60, +0.29] on seeds 0 and 2; IRI kept | [Channel order](#channel-order-iri-or-rir-experiment-23) |
| 24 | Is the 27.66 pipeline stable across refiner seeds? | 27.92 ± 0.23 over three refiner seeds (27.66, 28.09, 28.02); single RF-DETR + refiner 26.65 ± 0.48 | [Three refiner seeds](#three-refiner-seeds-experiment-24) |
| 25 | Rerun of the collapsed fp16 seed in the YOLO26 ladder (`RRR-mr2@1024`, seed 1) | bf16 seed 1: 14.87 (fp16: 11.90). Ladder step 2 +3.12 [+2.18, +4.06] (was +2.13); early fusion +1.00 [−0.13, +2.50], n.s. (was +1.99) | [Ladder rerun](#rerun-of-the-collapsed-ladder-seed-experiment-25) |
| 26 | Can the ladder be compared with the IVCNZ paper on its own scorer? | No: native 4.53 → 19.46, but the paper's 160×20 grid 9.03 → 4.66. The grid cannot rank these models, so the native frame stays the scorer. Validator column corrected by experiment 27 | [Ladder on the IVCNZ scorer](#the-ladder-under-the-ivcnz-mask-scorer-experiment-26) |
| 27 | Audit of the grid scorer: does the evidence of experiment 26 hold? | The `eval.json` scores of stride-2 runs are wrong (8.41 and 6.61; 17.82 and 14.80 on matching ground truth), because `mask_ratio` was dropped. The conclusion holds on the fixed grid: a perfect mask scores 5.6 to 27.2 there, depending only on resampling. Moved 1 px, 57% of poles pass IoU 0.75 on the grid, 17% native | [Scorer audit](#audit-of-the-grid-scorer-experiment-27) |

## Findings that survived

1. **Measure at the native frame.** Ultralytics' mask grid is unreliable for thin objects. It overstates the 640-px models 2–4.5×, understates the final recipe about 4× on the paper's fixed grid (4.66 against 19.46), scores a perfect mask anywhere from 5.6 to 27.2 on that grid, and gives one checkpoint 6.6 to 14.8 depending only on how the ground truth reaches its grid (experiments 26 and 27).
2. **Mask resolution, not detection and not fusion, sets the score.** Native width and a finer mask grid gave +11; the stride-2 P2 head with full-resolution targets +2.5 to +2.9; a second-stage refiner +4.7. The same head lifts RTMDet-Ins from 4.5 to 12.5 (experiment 22), so the diagnosis is not YOLO-specific. It is specific to very short frames: on TTPLA (576 rows) the recipe does not help.
3. **Intensity helps specific classes robustly.** For detection masks the overall gain is small and not significant once the mask head is fixed. For `fence_pole` it is +1.6 to +1.8 on unseen routes (YOLO26) and +3.9 (RF-DETR). The crop refiner needs intensity: without it, light-pole masks lose 7 to 12 points and the pipeline loses 3.2 to 3.8 on unseen routes (experiment 19).
4. **Route shift is the largest open gap.** Held-out routes score ≈ 10–11 against 16–19 on the released split (YOLO26), and 16.35 against 25.81 for the best RF-DETR + refiner pipeline. The model ranking holds out of fold (experiment 19).
5. **Resolution beats capacity.** Larger YOLO26 and a larger RF-DETR do not help; a higher input resolution does.
6. **Detectors and boxes combine.** Fusing the boxes of several detectors before the refiner gives the best results measured: 27.66 with six RF-DETR models and a refiner that also sees the fused detector mask (experiment 22).
7. **Resampling does not fix route shift.** Repeating the training frames with fence poles lowers the fence-pole score (experiment 22); the gap needs data from more routes.

---

## Setup of the 640-px fusion ladder (experiment 01)

This describes the first ladder (`yolo11m-seg`, 640 px). Later experiments change the resolution, the head and the loss, as their sections say.

### Model

All arms use **YOLO11m-seg** (Ultralytics 8.4.19), initialised from the COCO checkpoint `yolo11m-seg.pt`: 22.4 M parameters, 112.9 GFLOPs at 640 px. The two-stream model has 34.3 M parameters. One model scale was chosen for the whole ladder, for speed, as `fusion.md` §4 recommends; it is not claimed to be the best scale.

Training recipe = the published baseline (`configs/train_default.yaml`): 100 epochs, batch 16, `optimizer=auto` (AdamW), stock augmentation, `deterministic=True`, 640 px, `cache=True`. Changes, applied to every arm including the controls:

| Change | Why |
|---|---|
| Data read from packed 8-bit PNGs (`build_fusion_data.py`) | Stock loading reads the 16-bit PNGs with `IMREAD_COLOR`, collapsing them to ~167 levels in three identical channels |
| `hsv_h = hsv_s = hsv_v = 0` | On packed input HSV jitter remixes the modalities per sample ([fusion_sota.md §1.3](docs/fusion_sota.md)) |
| Seeds 0, 1, 2 | One seed per cell cannot resolve gains below ~1 point |

Pretrained weights are used as they are; no 4-channel input is used, so the stem initialisation problem in fusion_sota.md §1.2 does not arise.

### Methods

| Arm | Fusion level | What it is | Research basis |
|---|---|---|---|
| `III`, `RRR` | none | Single-modality controls, same 8-bit encoding as the fused rows | Tier 0 |
| `IRI` | early | Channels `[I, R, I]` into the unmodified 3-channel model | fusion.md Approach A; E1 |
| `IRG` | early | `[I, R, ∂R/∂col]`: third channel is the horizontal gradient of log-range (edges of thin vertical poles) | fusion_sota.md E2 |
| late-WBF `I+R` | decision | One `III` and one `RRR` model, predictions fused at test time with Weighted Boxes Fusion. WBF has no mask counterpart, so a fused mask is the score-weighted mean of the members' mask probabilities, thresholded at 0.5. At most one detection per model per cluster, so fusing a model with itself returns it | fusion.md Approach D; Tier 2; ProbEn/WBF |
| late-NMS `I+R` | decision | Pool both models' detections, class-wise NMS (IoU 0.7). The plain ensemble | Tier 2 |
| late-WBF class-aware | decision | As late-WBF with a per-class modality weight (0, .25, .5, .75, 1) tuned on the **validation** split | fusion.md Approach E |
| `MIDIR` | mid | Two-stream YOLO11m-seg, see below | fusion_sota.md Tier 3, fusion option 1 |
| `MIDRR` | mid, control | Same architecture, both streams fed range | fusion_sota.md §4, "R ⊕ R" control |

### Encoding (`build_fusion_data.py`)

Both renderings are pixel-registered (one spherical projection), so channels are packed per pixel. Constants are measured on the train split only (`fusion/data/encoding.json`).

- No-return pixels (intensity = 65535, about half of each frame) → 255 in every image channel; 128 in the gradient channel.
- Intensity: linear between the 0.5 / 99.5 percentiles of valid pixels → 0–254.
- Range: log between the same percentiles → 0–254 (spends levels where the poles are: close range).
- Gradient: central difference of log-range along columns, scaled by the train 99.5th percentile of |g|, 128 = flat; 0 where a neighbour is no-return.

### Two-stream mid-level fusion (`dual_stream.py`)

- **Main stream:** the stock YOLO11m-seg (backbone, neck, head), fed the range channel.
- **Aux stream:** a copy of backbone layers 0–10, fed the intensity channel.
- **Fusion:** at P3, P4, P5 (after layers 4, 6, 10) `x ← x + Conv1x1([x, aux])`, zero-initialised. At step 0 the model is exactly the range model (checked: max output difference 0.0).
- **Warm start:** main stream from the `RRR` checkpoint of the same seed, aux backbone from the `III` checkpoint of the same seed. Only the three fusion convolutions are new.
- **Fine-tune:** 50 epochs, AdamW, lr0 0.0005, 1 warm-up epoch, colour augmentation off.
- **Control `MIDRR`:** aux stream = the `RRR` backbone of the *next* seed, both streams fed range. A mid-fusion model has seen 100 + 50 epochs and has 1.5× the parameters, so the claim "two modalities help" is only supported against this control, not against the 100-epoch rows alone.

### Evaluation

- **One scorer.** `fuse_eval.py` scores every row, single, early, late and mid, through Ultralytics' own validator pieces (dataloader, NMS, mask IoU, matching) and keeps per-image TP matrices. Checked against `model.val`: identical to four decimals for single models (5.3372 / 15.986) and for the two-stream checkpoint (10.247); fusing a model with itself returns it for both WBF and NMS.
- **Split and metric.** The 109 test frames, mask mAP50-95 (box mAP and per-class alongside), the same split and metric as `results/`.
- **Statistics.** Mean ± std over seeds. Headline comparisons use a paired bootstrap over the test frames: one resample of the 109 frames is scored for every seed of both arms, and the statistic is the seed-mean difference. The interval covers test-set sampling; training variance is the seed spread.
- **Controls.** `III`/`RRR` at the same encoding; same-modality late ensembles (`R+R`, `I+I`, different seeds); `MIDRR`.

---

## 640 px ladder, yolo11m-seg

`yolo11m-seg`, 640 px, test split (109 frames), seeds 0–2, mean ± std, points of mAP50-95. Δ is the seed-mean difference with a 95% paired-bootstrap interval over test frames.

| Arm | Mask mAP50-95 | Box mAP50-95 | Params | Inference |
|---|---:|---:|---:|---:|
| `III` intensity only | 9.83 ± 0.33 | 23.32 ± 0.62 | 22.4 M | 1.1 ms |
| `RRR` range only (best single modality) | 10.03 ± 0.27 | 26.55 ± 0.68 | 22.4 M | 1.1 ms |
| `IRI` early fusion | 10.64 ± 0.68 | 27.53 ± 0.71 | 22.4 M | 1.0 ms |
| `IRG` early fusion + range gradient | 11.29 ± 0.50 | 28.08 ± 0.70 | 22.4 M | 1.0 ms |
| late WBF `I+R` | 10.65 ± 0.43 | 28.20 ± 0.66 | 2 × 22.4 M | 2 models |
| late WBF `R+R` (control) | 10.02 ± 0.08 | 27.49 ± 0.27 | 2 × 22.4 M | 2 models |
| **`MIDIR` two-stream mid fusion** | **11.39 ± 0.42** | 28.03 ± 0.76 | 34.3 M | 1.6 ms |
| `MIDRR` mid fusion control (range twice) | 10.61 ± 0.38 | 26.41 ± 0.29 | 34.3 M | 1.5 ms |

Inference time is the Ultralytics validator's per-image model time at batch 16, measured on an RTX 4500 Ada in the first round of these runs (same architectures).

### Findings

1. **Mid fusion and early fusion with the range gradient give the mask gains that hold up.** `MIDIR − RRR` = **+1.36 [+0.42, +2.26]** and `MIDIR − MIDRR` = **+0.78 [+0.10, +1.73]**, higher at all three seeds (11.37, 11.82, 10.98 against 10.48, 11.03, 10.30 for the control). The control matters: the fused model has 1.5× the parameters and 150 epochs of training, and `MIDRR − RRR` is +0.57 [+0.02, +1.14], so about 40% of the mid-fusion gain is extra capacity and epochs. `IRG − RRR` = **+1.26 [+0.15, +2.78]** from a single model at no extra inference cost. Mid fusion costs about 1.5× the inference time of the single model.
2. **Plain early fusion and late fusion do not show a mask gain over range alone.** `IRI − RRR` +0.60 [−0.25, +1.77], late WBF `I+R − RRR` +0.62 [−0.35, +1.76]. Both intervals include zero. `MIDIR` is not significantly better than late WBF (+0.74 [−0.13, +1.53]) or `IRG` (+0.10 [−1.01, +1.06]), so the evidence does not separate mid fusion from `IRG`.
3. **Box mAP improves with fusion, by +1 to +1.7 points over range** (`MIDIR` +1.48 [+0.27, +2.78], late WBF +1.65 [+0.54, +2.87], `IRG` +1.53 [+0.35, +2.80]; `IRI` +0.98 [−0.40, +2.31] does not exclude 0). Part of the late-fusion box gain is ensembling: two range models already give +0.94.
4. **The modalities complement each other on `fence_pole`, where range alone is weakest.** `fence_pole` mask AP: intensity 12.1, range 7.0. Every fusion arm recovers most of it: `MIDIR` 11.5 (Δ vs range +4.49 [+1.82, +6.88]), late WBF 11.0 (+4.00 [+0.67, +7.50]), `IRI` (+3.71 [+1.33, +7.53]), `IRG` (+3.86 [+0.91, +8.74]). The other classes are flat within their intervals. This agrees with the per-class reversal in [results/result.md](../results/result.md).
5. **Per-class modality weights tuned on validation did not help** (mask Δ vs range +0.38 [−0.25, +1.04], below plain WBF): 109 validation frames are too few, as `fusion.md` warned.
6. **Two modalities that share their returns still carry something extra.** The same-modality ensembles (`I+I`, `R+R`) change mask by −0.1 to +0.3 points, while `MIDIR − MIDRR` is +0.78, so the gain is not only an ensembling or capacity effect.

### How far to trust this

- Intervals cover sampling of the 109 test frames. Training variance is only the 3-seed spread, so a different set of seeds could move a mean by a few tenths.
- About 20 comparisons are reported without a multiplicity correction. The `MIDIR` comparisons were the pre-specified Tier 3 test; the others are supporting.
- The mid-fusion recipe (50 epochs, lr0 0.0005, zero-initialised fusion at P3–P5, one fusion operator) was fixed before the runs and not tuned. Neither the warm start nor the fusion operator was ablated, and the other Tier 3 fusion modules (CMX-style, cross-attention) were not tried.
- Absolute mask mAP is about 11, so a 1-point gain is about 10% relative but small in absolute terms.
- Only one model scale and the published 640 px setting were run. If native-resolution training changes how much each modality contributes, the ranking may move.

## YOLO26m-seg vs YOLO11m-seg

The whole ladder was re-run with `yolo26m-seg` (Ultralytics 8.4.19, COCO checkpoint `yolo26m-seg.pt`, NMS-free end-to-end head). The data, encoding, recipe, seeds and evaluator are all unchanged. `optimizer=auto` resolves to AdamW for both families, because 5.5k iterations is below the 10k MuSGD threshold. The two-stream model needs no change, because YOLO26's backbone exposes P3/P4/P5 at the same layer indices (4, 6, 10). It has 38.9 M parameters, and with zero-initialised fusers it again matches the range model exactly at step 0. Full tables: [results/ladder_640/compare_640.md](results/ladder_640/compare_640.md), and per model [results/ladder_640/results_yolo26m-seg_640.md](results/ladder_640/results_yolo26m-seg_640.md).

| Arm | Mask, YOLO11 | Mask, YOLO26 | Box, YOLO11 | Box, YOLO26 |
|---|---:|---:|---:|---:|
| III | 9.83 ± 0.33 | 7.29 ± 0.62 | 23.32 ± 0.62 | 24.96 ± 1.92 |
| RRR | 10.03 ± 0.27 | 9.03 ± 0.38 | 26.55 ± 0.68 | 29.26 ± 0.65 |
| IRI | 10.64 ± 0.68 | 8.66 ± 0.09 | 27.53 ± 0.71 | 29.38 ± 0.33 |
| IRG | 11.29 ± 0.50 | 8.72 ± 0.48 (2 seeds) | 28.08 ± 0.70 | 31.28 ± 0.69 (2 seeds) |
| MIDIR | 11.39 ± 0.42 | 9.28 ± 0.26 | 28.03 ± 0.76 | 31.26 ± 1.62 |
| MIDRR | 10.61 ± 0.38 | 9.01 ± 0.24 | 26.41 ± 0.29 | 29.27 ± 0.50 |
| late-wbf I+R | 10.65 ± 0.43 | 8.57 ± 0.04 | 28.20 ± 0.66 | 31.02 ± 1.23 |
| late-nms I+R | 10.77 ± 0.49 | 8.96 ± 0.26 | 26.81 ± 0.67 | 30.08 ± 0.89 |

Fusion gains, paired within each model (seed-mean Δ, 95% bootstrap CI over test frames):

| A − B | Mask, YOLO11 | Mask, YOLO26 | Box, YOLO11 | Box, YOLO26 |
|---|---|---|---|---|
| MIDIR − RRR | +1.36 [+0.42, +2.26] | +0.25 [−0.66, +1.00] | +1.48 [+0.27, +2.78] | +2.00 [+0.88, +3.05] |
| MIDIR − MIDRR | +0.78 [+0.10, +1.73] | +0.27 [−0.49, +0.91] | +1.62 [+0.69, +2.81] | +1.98 [+0.94, +3.24] |
| IRI − RRR | +0.60 [−0.25, +1.77] | −0.37 [−1.42, +1.11] | +0.98 [−0.40, +2.31] | +0.12 [−1.41, +1.80] |
| late-wbf I+R − RRR | +0.62 [−0.35, +1.76] | −0.46 [−1.22, +0.41] | +1.65 [+0.54, +2.87] | +1.76 [+0.63, +2.70] |
| RRR − III | +0.21 [−1.36, +1.63] | +1.73 [+0.39, +3.07] | +3.23 [+1.04, +5.52] | +4.30 [+2.02, +6.81] |

### Findings

1. **YOLO26 boxes are better and its masks are worse.** On every arm YOLO26 scores 1.6–3.3 points higher on box mAP50-95 and 1.0–2.6 points lower on mask mAP50-95. The mask gap matches the earlier stock-loading baselines (`yolo26m-seg` 9.30 vs `yolo11m-seg` 10.70 on range, [results/result.md](../results/result.md)). It is consistent with a weaker mask branch for thin objects, but the cause was not isolated.
2. **Mid fusion still adds intensity information to boxes.** `MIDIR − MIDRR` is +1.98 box (CI excludes 0), as on YOLO11 (+1.62). The architecture, parameter count and budget are matched, so the gain is attributable to the intensity stream.
3. **The mask gain from fusion does not transfer.** No YOLO26 fusion arm beats `RRR` on mask with a CI excluding 0. Early fusion (`IRI`) and late WBF are slightly below range-only. The YOLO11 headline (`MIDIR` +1.36 mask) is therefore model-dependent.
4. **The intensity-only model is much weaker on YOLO26.** `III` drops 2.5 mask points against YOLO11. `fence_pole`, the one class where intensity led on YOLO11, falls from 12.06 to 4.39 (range: 6.98 → 5.09). With less for intensity to contribute on masks, fusion has less to gain.

### Caveats specific to this comparison

- **IRG seed 2 diverged on YOLO26.** Loss went NaN at epoch 25 under AMP and stayed NaN. The divergence was deterministic: two identical runs failed at the same epoch, while the other 17 YOLO26 runs were clean. An fp32 (`amp=False`) rerun of the same seed trained cleanly (mask 8.78, box 30.92), which confirms an fp16 overflow. That run changes the recipe, so it is not in the table. IRG is reported over seeds 0–1, and `analyze.py` was run with `--layouts III RRR IRI` so that every other arm keeps three seeds. The failed run trees are in `fusion/logs/failed/` (git-ignored).
- **The cross-model columns are not paired per frame.** `compare_models.py` reads each family's summary, not per-frame scores. Read cross-model differences against the seed std. The within-model fusion gains are paired.
- One scale (`m`) per family, and 640 px only.

## Mask scoring at native resolution, oracles, and resolution × mask grid

Ultralytics scores masks on an imgsz/4 grid (160×20 for a 1024×128 frame at 640 px), with the ground-truth polygons rasterised onto that grid. A 2-px pole is sub-pixel on it, and runs at different imgsz are scored on different grids. `fuse_eval.py --native` scores instead at the original 1024×128. Predicted masks are upsampled from the prototypes to the network input, binarised, cropped to the box and rescaled to the frame (Ultralytics' native path). Ground truth is the label polygons rasterised at 1024×128. Three checks pass:
- coarse scoring reproduces `eval.json` exactly;
- WBF/NMS fusion of a model with itself returns the single-model score at native resolution;
- ground-truth boxes and polygon bounds coincide to the pixel.

All numbers below are range-only (`RRR`), 3 seeds, test split, mask mAP50-95 in points. They come from [oracle_eval.py](oracle_eval.py) → [results/resolution_dice/oracle_yolo26m-seg.md](results/resolution_dice/oracle_yolo26m-seg.md), [results/resolution_dice/resolution_yolo11m-seg.md](results/resolution_dice/resolution_yolo11m-seg.md) and [results/resolution_dice/resolution_yolo26m-seg.md](results/resolution_dice/resolution_yolo26m-seg.md).

### The mask head is the bottleneck (yolo26m-seg, 640 px)

| Arm | Coarse (eval.json) | Native | GT-mask oracle | Box-as-mask |
|---|---:|---:|---:|---:|
| RRR | 9.03 ± 0.38 | 4.53 ± 0.32 | 53.40 ± 0.17 | 1.01 ± 0.10 |
| MIDIR | 9.28 ± 0.26 | 4.80 ± 0.44 | 57.32 ± 1.43 | 1.43 ± 0.09 |

- **GT-mask oracle:** each detection whose box matches a ground truth (IoU ≥ 0.5, same class) gets that ground truth's mask. This is the ceiling for a perfect mask head on the current detections, and it is about 12× the native score.
- **Box-as-mask:** a filled box scores about 1, because a pole covers only a small part of its box (arms, slant). The detections are adequate. The masks inside them are what fail.
- **Coarse scoring overstates mask quality about 2×.** It is worst for `light_pole`: 13.0 coarse vs 1.6 native.

### Resolution and mask grid (native mask mAP50-95, paired Δ vs 640 px / mask_ratio 4)

| Cell | yolo11m-seg | Δ [95% CI] | yolo26m-seg | Δ [95% CI] |
|---|---:|---|---:|---|
| 640, mask_ratio 4 (as before) | 3.88 ± 0.18 | — | 4.53 ± 0.32 | — |
| 640, mask_ratio 2 | 6.19 ± 0.71 | +2.31 [+1.39, +3.20] | 7.23 ± 0.42 | +2.70 [+1.92, +3.56] |
| 1024 (native), mask_ratio 4 | 12.38 ± 0.21 | +8.49 [+6.94, +10.34] | 12.47 ± 0.67 | +7.94 [+6.64, +9.58] |
| 1024 (native), mask_ratio 2 | **14.73 ± 0.71** | **+10.85 [+9.28, +12.66]** | **14.61 ± 2.35** | **+10.08 [+8.67, +11.75]** |

Native mask AP50 rises from 16.8 to 48.6 (yolo11) and from 19.4 to 46.2 (yolo26). Box mAP50-95 also improves at 1024 px: +4.7 for yolo11 and +1.8 for yolo26. All four classes gain, the most `light_pole`: 1.5 → 18.9 (yolo11).

### What this changes

1. **Train at native width with mask_ratio 2.** The gain (+10 to +11 native mask points, about 3.8×) is an order of magnitude above any fusion gain measured so far. The two families tie at this setting. The YOLO26 mask deficit seen at 640 px is mostly gone, but YOLO26 has the larger seed spread.
2. **Report native scores.** Coarse scoring ranks the cells wrongly. On coarse scores `mask_ratio 2` looks worse (e.g. 14.20 → 12.12 for yolo11 at 1024), while native scoring shows it is better (12.38 → 14.73).
3. **There is still headroom in the mask head.** The GT-mask oracle is 55–57 at 1024 px against 14.6–14.7 native. The next steps in the [research report](docs/mask_head/advanced_methods_report.md) are a Dice/Lovász term in the mask loss, a stride-2 prototype head and a fine-tuned SAM refiner.
4. **Re-measure fusion on this baseline.** The fusion results above were measured at 640 px on the coarse grid.

### Run notes

- 1024 px with `mask_ratio 2` takes about 27 GB (yolo11) and over 34 GB (yolo26) at batch 16.
- Ultralytics halves the batch on a first-epoch OOM, which would silently change the recipe. `train_fused.py` now disables that, so the run fails instead.
- The first yolo26 1024/mr2 attempts OOMed next to a 640 job and were rerun alone. The failed trees are in `fusion/logs/failed/`.
- `mask_ratio 1` at 1024 px was about 2.5 s/iteration (about 4 h per run) and was dropped.

## Round 2 at 1024 px / mask_ratio 2: Dice mask loss, and fusion re-measured

All runs are at native width (`imgsz=1024`) with `mask_ratio=2`, 3 seeds. Masks are scored at native resolution. Δ values are paired, with 95% bootstrap intervals over the test frames.

### Dice term in the mask loss (`train_fused.py --dice 1`, [mask_loss.py](mask_loss.py))

The Dice term is computed inside the same box crop as the BCE term and added to it at weight 1. Results are in [results/resolution_dice/dice_yolo11m-seg.md](results/resolution_dice/dice_yolo11m-seg.md) and [results/resolution_dice/dice_yolo26m-seg.md](results/resolution_dice/dice_yolo26m-seg.md).

| Range only | Native mask, BCE | Native mask, BCE + Dice | Δ [95% CI] | Box Δ [95% CI] |
|---|---:|---:|---|---|
| yolo11m-seg | 14.73 ± 0.71 | 15.38 ± 0.40 | +0.65 [+0.07, +1.31] | +0.56 [−0.19, +1.58] |
| yolo26m-seg | 14.61 ± 2.35 | 15.78 ± 0.24 | +1.17 [+0.48, +1.85] | +1.20 [+0.25, +2.06] |

Dice is a small but consistent gain, and it makes YOLO26 much more stable across seeds (std 2.35 → 0.24). Coarse scoring again ranks it the wrong way (yolo26 11.97 → 11.39).

### Fusion ladder at 1024 / mr2, yolo11m-seg ([results/resolution_dice/results_yolo11m-seg-mr2_1024_native.md](results/resolution_dice/results_yolo11m-seg-mr2_1024_native.md))

Run as `analyze.py --imgsz 1024 --variant=-mr2 --native --layouts III RRR IRI`.

| Arm | Native mask | Δ vs RRR [95% CI] | Box |
|---|---:|---|---:|
| III | 13.32 ± 0.63 | −1.41 | 27.61 ± 1.88 |
| RRR | 14.73 ± 0.71 | — | 31.29 ± 0.47 |
| **IRI (early fusion)** | **16.62 ± 0.26** | **+1.89 [+0.47, +3.45]** | 32.71 ± 0.16 |
| late-wbf I+R | 16.53 ± 0.44 | +1.80 [+0.80, +2.95] | 33.00 ± 1.31 |
| late-wbf R+R (control) | 15.78 ± 0.32 | +1.05 [+0.73, +1.39] | 33.03 ± 0.95 |
| MIDIR (unstable, see below) | 15.32 ± 2.01 | +0.59 [−0.22, +1.50] | 31.65 ± 1.79 |
| MIDRR | 15.16 ± 0.58 | +0.43 [−0.21, +1.11] | 30.75 ± 0.60 |

1. **The fusion ranking flips at native resolution.** Plain early fusion `IRI` is now the best arm and the cleanest result. It is one model with the same budget as `RRR`, and it gains +1.89 mask points. At 640 px on the coarse grid it gained only +0.20.
2. **The intensity channel carries `fence_pole`.** Native per-class mask scores for `fence_pole` are III 7.12, RRR 3.26 and IRI 8.13. `light_pole` (+2.2) and the other classes also gain or hold.
3. **Late WBF is mostly an ensembling effect.** Its I+R gain (+1.80) is largely matched by the R+R control (+1.05). The part attributable to the modality is +0.74 [−0.18, +1.79].
4. **Mid fusion is not reliable at this setting yet.** `MIDIR` seeds 1 and 2 and `MIDRR` seed 1 hit NaN epochs under AMP during the 50-epoch fine-tune. MIDIR seed 1's best checkpoint is from epoch 1, giving 13.01. Read `MIDIR`/`MIDRR` as unresolved, not as negative. The fine-tune needs fp32 or bf16, or a lower LR, before it can be judged.

### Next

- Combine the two wins: `IRI` + Dice at 1024 / mr2, for both families.
- Rerun mid fusion with AMP off.
- Continue down the research plan: stride-2 prototypes, a box-prompted SAM refiner, and pole copy-paste.

The GT-mask oracle is still about 57, so most of the headroom remains in the mask head.

## Round 3 at 1024 px / mask_ratio 2: early fusion + Dice, and bf16 mid fusion

Native mask mAP50-95, 3 seeds, paired 95% bootstrap intervals over test frames. Results are in [results/resolution_dice/best_vs_RRR-mr2_yolo11m-seg.md](results/resolution_dice/best_vs_RRR-mr2_yolo11m-seg.md), [results/resolution_dice/best_vs_IRI-mr2_yolo11m-seg.md](results/resolution_dice/best_vs_IRI-mr2_yolo11m-seg.md), [results/resolution_dice/best_vs_RRR-mr2_yolo26m-seg.md](results/resolution_dice/best_vs_RRR-mr2_yolo26m-seg.md) and [results/resolution_dice/results_yolo11m-seg-mr2_1024_native_mid-bf16.md](results/resolution_dice/results_yolo11m-seg-mr2_1024_native_mid-bf16.md).

| Arm (1024 / mr2) | yolo11m-seg | yolo26m-seg |
|---|---:|---:|
| RRR | 14.73 ± 0.71 | 14.61 ± 2.35 |
| RRR + Dice | 15.38 ± 0.40 | 15.78 ± 0.24 |
| IRI (early fusion) | **16.62 ± 0.26** | not run |
| IRI + Dice | 15.89 ± 0.59 | **16.83 ± 1.05** |
| MIDIR, bf16 | 15.84 ± 0.67 | not run |
| MIDRR (control), bf16 | 14.34 ± 0.71 | not run |
| late-wbf I+R | 16.53 ± 0.44 | not run |

### Findings

1. **The Dice and early-fusion gains do not add up on yolo11.** IRI + Dice is 0.73 *below* IRI alone [−1.46, −0.09]. On yolo26, IRI + Dice is the best cell measured (+2.23 [+0.81, +3.68] over its RRR). There is no yolo26 IRI-without-Dice run, so the Dice part of that gain can't be separated. The two families' best cells tie: 16.62 ± 0.26 vs 16.83 ± 1.05.
2. **bf16 fixes mid fusion, and its modality effect is now clean.** There were no NaN epochs.
   - Against its architecture- and budget-matched control, `MIDIR − MIDRR` = +1.50 [+0.67, +2.46] (box +1.34). That is the cleanest evidence so far that the intensity stream adds information.
   - Against plain range, the gain is smaller: +1.11 [+0.17, +2.14] mask, box −0.32. The 50-epoch R+R fine-tune itself loses 0.39 vs RRR.
3. **Early fusion is still the best fusion arm and the simplest.** `MIDIR` is 0.78 below `IRI` (unpaired seed means) and 0.69 below late WBF [−1.31, −0.10], at 1.5× the parameters and an extra 50-epoch stage.
4. **Per class, intensity's contribution is still mostly `fence_pole`.** RRR 3.26 → IRI 8.13 → MIDIR 5.89. `light_pole` gains about 1–2 points.

### Recommended default

yolo11m-seg, `IRI` layout, `imgsz=1024`, `mask_ratio=2`, stock BCE mask loss: native mask 16.62 ± 0.26, box 32.71 ± 0.16. It is the lowest-variance cell. yolo26m-seg with `IRI` + Dice is equivalent within noise.

The GT-mask oracle for that cell is 59.9, so the mask head is still the main bottleneck. The next items from the research plan are a stride-2 prototype head, a box-prompted SAM refiner and pole copy-paste.

## Round 4: the yolo26m-seg column at 1024 / mr2

These runs fill the yolo26 cells marked "not run" in Round 3: III, IRI, and bf16 mid fusion. The aux stream is gradient-checkpointed (`train_mid.py --ckpt-aux`), which is numerically identical (0.0 difference in outputs and gradients) and drops peak memory from 47.8 to 38.2 GB. Results are in [results/resolution_dice/results_yolo26m-seg-mr2_1024_native_mid-bf16.md](results/resolution_dice/results_yolo26m-seg-mr2_1024_native_mid-bf16.md) and [results/resolution_dice/best_vs_IRI-mr2_yolo26m-seg.md](results/resolution_dice/best_vs_IRI-mr2_yolo26m-seg.md).

Native mask mAP50-95, 1024 px, `mask_ratio=2`, 3 seeds:

| Arm | yolo11m-seg | yolo26m-seg |
|---|---:|---:|
| III (intensity only) | 13.32 ± 0.63 | 13.92 ± 0.47 |
| RRR (range only) | 14.73 ± 0.71 | 14.61 ± 2.35 † |
| RRR + Dice | 15.38 ± 0.40 | 15.78 ± 0.24 |
| **IRI (early fusion)** | **16.62 ± 0.26** | **16.60 ± 0.43** |
| IRI + Dice | 15.89 ± 0.59 | 16.83 ± 1.05 |
| MIDIR (mid fusion, bf16) | 15.84 ± 0.67 | 15.99 ± 0.87 |
| MIDRR (control, bf16) | 14.34 ± 0.71 | 15.20 ± 0.67 |
| late-wbf I+R | 16.53 ± 0.44 | 16.84 ± 0.77 |
| late-wbf R+R (control) | 15.78 ± 0.32 | 16.09 ± 0.62 |
| late-wbf I+R, class-aware | 16.33 ± 0.40 | 16.93 ± 0.59 |

† **yolo26 RRR seed 1 hit a NaN epoch** (fp16 AMP, recovered by Ultralytics) and scores 11.90, against 15.84 and 16.08 for seeds 0 and 2. Deltas against yolo26 RRR are inflated by that seed, e.g. IRI − RRR = +1.99 [+0.73, +3.61]. Over seeds 0 and 2 only, IRI − RRR is +0.88 (unpaired seed means). The matched controls below are not affected. **Superseded by [experiment 25](#rerun-of-the-collapsed-ladder-seed-experiment-25):** with seed 1 rerun in bf16, RRR is 15.60 ± 0.64 and IRI − RRR +1.00 [−0.13, +2.50], n.s.

Paired comparisons that isolate the intensity modality (seed-mean Δ, 95% CI):

| Comparison | yolo11m-seg | yolo26m-seg |
|---|---|---|
| MIDIR − MIDRR (same architecture and budget) | +1.50 [+0.67, +2.46] | +0.79 [+0.07, +1.53] |
| late-wbf I+R − late-wbf R+R (same ensemble size) | +0.74 [−0.18, +1.79] | +0.75 [−0.05, +1.63] |
| IRI + Dice − IRI | −0.73 [−1.46, −0.09] | +0.23 [−0.39, +0.72] |

### Findings

1. **The two families agree.** Early fusion gives 16.62 (yolo11) vs 16.60 (yolo26). Late WBF and early fusion are tied within noise. Mid fusion is about 0.6–0.8 below both, and on yolo26 it is 0.85 [−1.62, −0.12] below late WBF.
2. **Intensity adds a real but modest amount: +0.75 to +1.5 native mask points** against the controls that remove the ensemble/architecture confound. Per class, the gain is concentrated in `fence_pole` (yolo26: RRR 3.59 → IRI 7.62) and `light_pole` (+2.7).
3. **Dice does not stack with early fusion.** On yolo26 it adds nothing measurable (+0.23); on yolo11 it costs 0.73. Dice helps the range-only model, mainly by stabilising yolo26.
4. **Recommended default (unchanged): IRI at 1024 / mr2, stock loss.** Either family works. yolo11 is slightly tighter across seeds, and yolo26 has better boxes at 640 but ties at 1024. Late WBF matches it only by running two models.

## Step 1 diagnostics: where the mask points go (existing checkpoints, no training)

This implements D1–D3, D5 and D6 from the [mask-head report](docs/mask_head/bottleneck_solutions_report.md). New native modes in `fuse_eval.py`, run through [oracle_eval.py](oracle_eval.py) `--tag diag`. Results are in [results/diagnostics/diag_yolo11m-seg.md](results/diagnostics/diag_yolo11m-seg.md), [results/diagnostics/diag_yolo26m-seg.md](results/diagnostics/diag_yolo26m-seg.md) and [results/diagnostics/diag_sam_yolo11m-seg.md](results/diagnostics/diag_sam_yolo11m-seg.md).

Setup: early fusion `IRI`, 1024 px, `mask_ratio=2`, 3 seeds, native mask mAP50-95. Each oracle row keeps the model's detections and scores and replaces only the masks of predictions matched to a ground truth (box IoU ≥ 0.5, same class).

| Mode | What it is | yolo11m-seg | yolo26m-seg |
|---|---|---:|---:|
| native | the model's own masks | 16.62 ± 0.26 | 16.60 ± 0.43 |
| pad1 / pad2 | model masks, crop box padded 1 / 2 px | 14.37 / 10.51 | 14.62 / 10.54 |
| gt | perfect masks (ceiling) | 59.92 ± 0.29 | 58.07 ± 1.14 |
| gt_crop | perfect masks cut to the predicted box | 50.89 ± 0.67 | 49.51 ± 1.02 |
| gt_crop_pad2 | … cut to the box padded 2 px | 57.58 ± 0.40 | 55.98 ± 0.72 |
| grid4 | perfect masks averaged onto a stride-4 grid, bilinear back | 15.29 ± 0.74 | 13.99 ± 0.98 |
| grid2 | … stride-2 grid | **47.04 ± 0.55** | **45.12 ± 0.94** |
| proto | best coefficients on the model's own 32 prototypes | 34.87 ± 0.46 | 30.61 ± 0.79 |
| rowline | perfect masks redrawn as centreline + constant width | 15.62 ± 0.11 | 15.62 ± 0.38 |
| sam | zero-shot SAM 2.1-B on 8×-upscaled box crops (conf ≥ 0.1) | 8.92 | — |
| tol1 / gt_tol1 | 1-px-tolerant IoU: model / perfect | 29.04 / 60.84 | 28.51 / 58.87 |
| low / gt_low | AP over IoU 0.25:0.50: model / perfect | 63.80 / 66.94 | 61.92 / 64.70 |

The range-only (`RRR`) cells in the same files show the same pattern, about 1–2 points lower throughout.

### What it says

1. **The model already reaches what a stride-4 mask grid can draw.**
   - The perfect masks rendered through a stride-4 grid score 15.3. The model scores 16.6.
   - The same perfect masks through a **stride-2 grid score 47.0**. Grid resolution is the bottleneck, and a stride-2 prototype head (report step 4) is the change with the most headroom: up to about 3× on this metric.
2. **The trained prototypes are better than the coefficients the model predicts for them.**
   - Fitting the best 32 coefficients on the model's own stride-4 prototypes reaches 34.9, against 16.6 predicted. A better mask loss could therefore help even at stride 4: full-resolution GT inside the box (step 3) and `rect` training on the real strips (step 2).
   - The stride-2 change attacks both problems at once.
3. **Crop padding: needed for sharp masks, harmful for today's masks.**
   - Cutting *perfect* masks to the predicted box costs 9 points (59.9 → 50.9). A 2-px pad recovers most of that (57.6).
   - The model's current masks get *worse* with padding (16.6 → 14.4 → 10.5), because they spill past the shaft and the tight box was hiding it. Re-test padding once the head is sharper. Report D1's expected +0.5 to +3 is not supported.
4. **A centreline-plus-constant-width representation is a no-go.** It scores 15.6 against 59.9 for perfect masks; widths taper and light poles have arms. Report step 8 (polyline head) is dropped.
5. **Zero-shot SAM halves the score** (16.6 → 8.9), even with 8× crops and box prompts, as the report expected. A SAM refiner would have to be fine-tuned with a high-resolution decoder (report step 7), or not used.
6. **Detection is not the limit at loose IoU.** At IoU 0.25–0.5 the model is within about 3 points of perfect masks (63.8 vs 66.9). The loss is all in precise boundaries, and the 1-px-tolerant score doubles (16.6 → 29.0).

### Revised next steps

1. A stride-2 prototype head from P2 features (largest headroom), together with a box-cropped mask loss against full-resolution GT, which keeps stride 2 affordable.
2. `rect` training at 1024×128.
3. Re-check crop padding on the new head.

D4 (the YOLO26 semantic head) and the trained refiners (steps 5–7) come after.

## Stride-2 prototype head (report step 4)

[p2_seg.py](p2_seg.py) replaces the YOLO11 `Proto` with `ProtoP2`. The stock COCO-pretrained P3 path (stride 8 → 4) is kept. A 1×1 lateral from backbone layer 2 (P2, stride 4) is added, then a 2× transposed conv and 3×3 + 1×1 convs produce 32 prototypes at **stride 2**. That is +0.36 M parameters and 153.6 vs 112.9 GFLOPs at 1024×160. `s2` is the control: the same stride-2 head without the P2 lateral.

Ultralytics' validator hard-codes a prototype stride of 4. `StrideAwareSegValidator` takes the stride from the batch, so training-time validation (and `best.pt` selection) and the post-training `val()` score stride-2 masks correctly (correction: the post-training `val()` ran with the default `mask_ratio`, so its stride-2 scores are wrong; see [experiment 27](#audit-of-the-grid-scorer-experiment-27)). `fuse_eval.FusedValidator` now builds on it; every earlier coarse, native and late-fusion score reproduces exactly.

Setup: yolo11m-seg, `IRI`, 1024 px, `mask_ratio=2`, stock BCE, 3 seeds, native scoring. Results are in [results/mask_head/p2head_yolo11m-seg.md](results/mask_head/p2head_yolo11m-seg.md) and [results/mask_head/p2head_vs_s2_yolo11m-seg.md](results/mask_head/p2head_vs_s2_yolo11m-seg.md).

| Head | Native mask | Δ vs stock [95% CI] | Box | Prototype oracle | Per seed |
|---|---:|---|---:|---:|---|
| stock (stride 4) | 16.62 ± 0.26 | — | 32.71 | 34.87 | 16.51, 16.92, 16.43 |
| s2 (stride 2, no P2) | 17.06 ± 0.15 | +0.44 [−0.24, +1.23] | 31.84 | 39.49 | 16.91, 17.21, 17.07 |
| **p2 (stride 2 + P2)** | **18.11 ± 0.48** | **+1.49 [+0.73, +2.27]** | 33.09 | 43.38 | 18.33, 18.45, 17.56 |

`p2 − s2` = +1.05 [+0.41, +1.86] mask and +1.25 [+0.16, +2.36] box. The finer output grid alone is not enough; the stride-4 backbone features carry the gain. Per class, `light_pole` gains most (21.07 → 24.66) and `gantry_sign_pole` +2.5. `fence_pole` is flat (8.13 → 7.31, within noise).

Two notes on the result:
- **The gain is real but well below the grid2 ceiling (47).** The prototype oracle shows why. The p2 prototypes can draw much better masks (43.4, up from 34.9), but the predicted coefficients realise only 18.1 of them. The gap has moved from the grid to the coefficients and the loss, which is what the box-cropped full-resolution loss targets.
- **Crop padding still hurts** (18.1 → 16.6 at 1 px).

`s2` seed 1 had five fp16 NaN steps, recovered by Ultralytics; no NaN epochs remain.

## Box-cropped loss and full-resolution mask targets (report step 3, on the p2 head)

`train_fused.py --box-crop` uses [mask_loss.enable_box_crop](mask_loss.py). It replaces Ultralytics' `loss` (a copy without the prototype upsampling) and `calculate_segmentation_loss`. Prototypes are sampled at their own resolution with `roi_align` (box in prototype coordinates). Ground truth is sampled at its own resolution with the same box, once per object instead of once per positive anchor. Both use the same 48×48 points, and the loss is in-box BCE averaged over them.
- **Checked against the stock loss on synthetic smooth prototypes:** the loss value is within 2.55%, with gradient cosine 0.997.
- **Cost:** at `mask_ratio=1`, the stock-style first version took about 300 s/epoch at 45 GB. This version takes **83 s/epoch at 32.8 GB**, about 2.4 h per run.

Setup: yolo11m-seg, `IRI`, 1024 px, p2 head, 3 seeds, native scoring. Results are in [results/mask_head/boxcrop_yolo11m-seg.md](results/mask_head/boxcrop_yolo11m-seg.md).

| Arm | Native mask | Δ vs p2 [95% CI] | Box | Per seed |
|---|---:|---|---:|---|
| stock head, mr2 | 16.62 ± 0.26 | −1.49 [−2.27, −0.73] | 32.71 | 16.51, 16.92, 16.43 |
| p2, mr2, stock BCE | 18.11 ± 0.48 | — | 33.09 | 18.33, 18.45, 17.56 |
| p2, mr2, box-crop loss (control) | 18.00 ± 0.26 | −0.11 [−0.98, +0.60] | 32.95 | 17.81, 17.89, 18.30 |
| **p2, mr1 (full-res targets), box-crop loss** | **19.13 ± 0.14** | **+1.02 [+0.06, +2.00]** | 32.22 | 19.02, 19.09, 19.29 |

1. **The box-cropped loss is a neutral replacement.** At `mask_ratio=2` it matches stock BCE (−0.11, n.s.), so the mr1 gain comes from the full-resolution targets, not from the sampling.
2. **Full-resolution targets add +1.0 native mask on top of the p2 head**, with the tightest seed spread of any arm (± 0.14). Light poles reach 26.9 (stock head 21.1). Box is −0.87 (n.s.).
3. **New best: 19.13, +2.51 over the stock head at the same resolution and fusion layout.** It is about 4.9× the original 640-px setup (3.9).
4. **The coefficient gap remains.** The prototype oracle is unchanged (≈ 42.7), and the GT-mask oracle is ≈ 59. This is the regime the report's trained refiners (crop U-Net, fine-tuned SAM decoder) and `rect` training target next. Crop padding still costs 1 point at 1 px.

**Recommended default (updated):** yolo11m-seg, `IRI`, `imgsz=1024`, `--proto p2 --box-crop --mask-ratio 1`.

## YOLO26 with the stride-2 head (experiment 08)

[p2_seg26.py](p2_seg26.py) `Proto26P2` gives YOLO26's `Segment26` head the same change as YOLO11's.
- **Kept, COCO-pretrained:** the multi-scale P3–P5 fusion, the shared prototype layers and the training-only semantic branch (stride 8, unchanged).
- **Added:** a P2 lateral and a 2× stage to stride-2 prototypes.

That is 27.32 M parameters. It is built by the same `p2_seg.P2SegModel` and scored by the same `StrideAwareSegValidator`. Setup: `IRI`, 1024 px, 3 seeds, native scoring. Peak memory is 37.8 GB at batch 16. Epochs take 33 s (mr2, stock BCE) and 89 s (mr1, box-crop loss). Results are in [results/mask_head/p2head26_yolo26m-seg.md](results/mask_head/p2head26_yolo26m-seg.md) and [results/mask_head/p2head26_vs_p2_yolo26m-seg.md](results/mask_head/p2head26_vs_p2_yolo26m-seg.md).

| yolo26m-seg arm | Native mask | Δ [95% CI] | Box | Prototype oracle | Per seed |
|---|---:|---|---:|---:|---|
| stock head, mr2 | 16.60 ± 0.43 | — | 32.31 | 30.61 | 16.98, 16.13, 16.69 |
| p2, mr2, stock BCE | 18.24 ± 0.19 | +1.64 [+0.77, +2.28] vs stock | 32.52 | 38.76 | 18.05, 18.42, 18.25 |
| **p2, mr1, box-crop loss** | **19.46 ± 0.23** | +2.86 [+1.79, +3.71] vs stock; +1.22 [+0.30, +2.18] vs p2 | 32.50 | 40.27 | 19.71, 19.26, 19.41 |

Per class (native mask), from the stock head to the full recipe:

| Class | Stock head | p2 + mr1 + box-crop |
|---|---:|---:|
| fence_pole | 7.62 | 8.59 |
| gantry_sign_pole | 17.82 | 19.29 |
| light_pole | 21.25 | 26.69 |
| traffic_pole | 19.71 | 23.26 |

Box mAP is unchanged (+0.2, n.s.).

### Both families on the best recipe

| `IRI` at 1024 px | Stock head | p2, mr2 | p2, mr1, box-crop |
|---|---:|---:|---:|
| yolo11m-seg | 16.62 ± 0.26 | 18.11 ± 0.48 | 19.13 ± 0.14 |
| yolo26m-seg | 16.60 ± 0.43 | 18.24 ± 0.19 | **19.46 ± 0.23** |

1. **The two improvements transfer to YOLO26 and add up as on YOLO11.** The stride-2 P2 head gives +1.64 (yolo11: +1.49), and full-resolution targets with the box-cropped loss give +1.22 more (yolo11: +1.02).
2. **yolo26m-seg with the full recipe is the best model measured: 19.46 native mask mAP50-95**, about 5× the 640-px range-only baseline (3.9 for yolo11, 4.5 for yolo26). The difference from yolo11 (+0.33) is unpaired and within about 1.5 seed std, so the two families are effectively tied. yolo26 keeps its slightly better boxes at 640 px and its NMS-free head.
3. **Same remaining headroom.** The prototype oracle is ≈ 40 and the GT-mask oracle ≈ 59, so the coefficient/mask-prediction gap is what the trained refiners (report steps 5–7) and `rect` training would target next.

**Recommended default (updated):** yolo26m-seg or yolo11m-seg, `IRI`, `imgsz=1024`, `--mask-ratio 1 --proto p2 --box-crop`:

```bash
python fusion/train_fused.py --model yolo26m-seg --layouts IRI --seeds 0 --imgsz 1024 --mask-ratio 1 --proto p2 --box-crop
```

## Five seeds, fusion at the best recipe, metric check (experiment 09)

Native mask mAP50-95, 1024 px, **5 seeds (0–4)**. Paired 95% bootstrap CIs over the test frames. "Best recipe" = stride-2 P2 head, full-resolution targets (`mask_ratio=1`) and box-cropped loss. Results are in [results/mask_head/seeds5_yolo11m-seg.md](results/mask_head/seeds5_yolo11m-seg.md), [results/mask_head/seeds5_yolo26m-seg.md](results/mask_head/seeds5_yolo26m-seg.md), [results/mask_head/fusion_best_recipe_yolo11m-seg.md](results/mask_head/fusion_best_recipe_yolo11m-seg.md), [results/mask_head/fusion_best_recipe_yolo26m-seg.md](results/mask_head/fusion_best_recipe_yolo26m-seg.md) and [results/mask_head/native_coco_check.md](results/mask_head/native_coco_check.md).

| Arm (5 seeds) | yolo11m-seg | yolo26m-seg |
|---|---:|---:|
| IRI, stock head (mr2) | 16.72 ± 0.28 | 16.69 ± 0.42 |
| RRR, best recipe | 18.32 ± 0.34 | 18.63 ± 0.26 |
| **IRI, best recipe** | **18.88 ± 0.44** | **19.43 ± 0.31** |

| Paired comparison (5 seeds) | yolo11m-seg | yolo26m-seg |
|---|---|---|
| Best recipe − stock head (both IRI) | **+2.16 [+1.08, +3.34]** | **+2.74 [+1.71, +3.43]** |
| RRR best recipe − IRI stock head | +1.60 [−0.04, +3.39] | +1.93 [+0.20, +3.48] |
| **IRI − RRR, both at the best recipe** (intensity contribution) | +0.56 [−0.43, +1.54] | +0.80 [−0.46, +2.02] |

Per-class native mask at the best recipe, RRR → IRI:

| Class | yolo11m-seg | yolo26m-seg |
|---|---|---|
| fence_pole | 4.28 → 6.88 | 4.64 → 8.31 |
| gantry_sign_pole | 20.17 → 20.71 | 20.46 → 19.97 |
| light_pole | 26.15 → 26.84 | 26.69 → 26.21 |
| traffic_pole | 22.68 → 21.09 | 22.72 → 23.23 |

### Findings

1. **The mask-head result survives 5 seeds on both families: +2.2 and +2.7 native mask points** over the stock head, with CIs well clear of 0. With seeds 3 and 4 added, yolo11's best cell is 18.88 (seed 4 is the lowest at 18.14) and yolo26's is 19.43. The 3-seed estimates (19.13, 19.46) are within 0.25 of the 5-seed ones.
2. **Once the mask head is fixed, intensity's overall contribution is no longer significant.**
   - Measured with the same head, loss and budget, IRI − RRR is +0.56 (yolo11) and +0.80 (yolo26). Both CIs include 0.
   - At the stock head the same comparison was +1.89 / +1.99, significant on 3 seeds. The yolo26 value was inflated by a collapsed seed; rerun in bf16 it is +1.00 [−0.13, +2.50], n.s. ([experiment 25](#rerun-of-the-collapsed-ladder-seed-experiment-25)).
   - **Range only with the fixed head already beats stock-head early fusion** (+1.6 / +1.9).
   - The intensity channel still clearly helps **`fence_pole`** (+2.6 / +3.7 points), the class where range is weakest. On the other classes it is within noise.
3. **The native metric agrees with pycocotools on identical masks.** pycocotools is 0.39–0.69 lower on every run (COCO matches greedily in score order; Ultralytics by IoU). The ranking is identical, and best − stock is +2.51 vs +2.59 (yolo11) and +2.73 vs +2.67 (yolo26).

**Implication for a paper:** the main contribution is the mask-head analysis and fix, which holds on 5 seeds and both families. Fusion becomes a per-class result (intensity for fence poles), not a headline gain. Route-level cross-validation (ROADMAP step 2) should test both claims.

## Route-grouped cross-validation (experiment 10)

The released split mixes every survey route into train, valid and test. [build_cv_splits.py](build_cv_splits.py) instead holds out **whole routes**: 5 folds, and every one of the 1,088 frames is tested exactly once, by a model that never saw its route.

| Fold | Held-out routes | Test frames | fence_pole in test |
|---|---|---:|---:|
| 0 | Hava_E18 | 300 | 221 |
| 1 | vt7 | 207 | 695 |
| 2 | University–tuira–isko | 217 | 0 |
| 3 | x200go + isko–university | 173 | 0 |
| 4 | vt22 + Knuutilanranta | 191 | 45 |

For fold k, the other routes' released train and test frames train the model, and their released valid frames select `best.pt`. Setup: yolo26m-seg, 1024 px, seed 0 per fold, a 2×2 design (stock head `mr2` vs best recipe `mr1-p2-bc`, × `RRR` vs `IRI`): 20 runs ([experiments/10_route_cv.py](experiments/10_route_cv.py)). [cv_eval.py](cv_eval.py) pools the out-of-fold predictions, scores all 1,088 frames at native resolution, and bootstraps paired comparisons over them. Results: [results/route_cv/route_cv_yolo26m-seg.md](results/route_cv/route_cv_yolo26m-seg.md), and the sensitivity run without the replaced folds, [results/route_cv/route_cv_yolo26m-seg_folds014.md](results/route_cv/route_cv_yolo26m-seg_folds014.md).

**Two fp16 runs collapsed silently.** One NaN epoch was followed by a validation mask mAP of exactly 0 for the rest of training, while the training loss recovered: `RRR-mr1-p2-bc` fold 3 from epoch 33, and `RRR-mr2` fold 2 from epoch 12. Ultralytics did not trigger its NaN recovery. Both were rerun in bf16 (precision only, same recipe) and used via `cv_eval.py --replace-bf16`. `train_fused.py` now records `zero_val_epochs` in every `eval.json`, and `cv_eval.py` warns on any non-zero count. In the fold models used here it is 0.

Two smaller fixes made along the way: `fuse_eval._gt_native` now drops label rows with a duplicate (class, box), as Ultralytics does (2 released-train frames). That did not change any earlier score.

### Pooled over all 1,088 frames (native mask / box mAP50-95)

| Arm | Mask | Box | fence | gantry | light | traffic |
|---|---:|---:|---:|---:|---:|---:|
| IRI, stock head | 10.75 | 22.33 | 2.32 | 11.77 | 14.85 | 14.04 |
| RRR, stock head | 10.19 | 22.70 | 1.11 | 12.48 | 13.60 | 13.56 |
| IRI, best recipe | **11.10** | 23.35 | 2.92 | 11.07 | 16.18 | 14.23 |
| RRR, best recipe | 10.80 | 22.88 | 1.06 | 13.23 | 14.58 | 14.33 |

| Paired comparison (1,088 frames) | Mask Δ [95% CI] | Box Δ | fence_pole Δ | light_pole Δ |
|---|---|---|---|---|
| Best recipe − stock head, IRI | +0.35 [−0.08, +0.72] | +1.02 [+0.45, +1.50] | +0.60 [+0.18, +1.01] | +1.33 [+0.63, +1.91] |
| Best recipe − stock head, RRR | +0.61 [+0.28, +1.04] | +0.18 | −0.05 | +0.98 [+0.32, +1.71] |
| IRI − RRR, best recipe | +0.30 [−0.16, +0.84] | +0.47 | **+1.87 [+1.31, +2.49]** | +1.60 [+0.93, +2.34] |
| IRI − RRR, stock head | +0.56 [+0.15, +1.06] | −0.37 | **+1.21 [+0.67, +1.93]** | +1.24 [+0.67, +1.89] |

Per fold, native mask mAP50-95 (held-out routes):

| Arm | 0 Hava_E18 | 1 vt7 | 2 Univ–tuira | 3 x200go + isko | 4 vt22 + Knuut. |
|---|---:|---:|---:|---:|---:|
| IRI, stock head | 19.78 | 3.11 | 14.16 | 15.52 | 15.79 |
| RRR, stock head | 15.65 | 3.10 | 12.95 | 15.30 | 12.17 |
| IRI, best recipe | 16.35 | 3.79 | 14.17 | 17.81 | 15.71 |
| RRR, best recipe | 13.47 | 3.79 | 15.17 | 17.13 | 13.00 |

### Findings

1. **Route shift is the dominant problem.** Out of fold, every arm scores about 10–11 native mask, against 16–19 on the released split, where every test route is also in training. The vt7 fold (fence-heavy, 207 frames) scores about 3–4 for every arm.
2. **The mask-head gain shrinks to +0.35 (IRI, n.s.) / +0.61 (RRR) across routes**, from +2.7 on the released split. It is not uniform: +2.3 on fold 3, about 0 on folds 1, 2 and 4, and −3.4 on Hava_E18 (IRI). Box mAP and light poles still gain. The fix improves masks where the route is familiar, but most of that does not transfer.
3. **Intensity's contribution to `fence_pole` is real and route-independent: +1.2 to +1.9 points, CIs clear of 0, under both heads and on every fold that has fence poles** (Hava_E18, vt7, vt22 + Knuutilanranta). The released-split confound with vt7 (docs/analysis_640.md §3.5) is resolved in favour of a class effect. Intensity also helps `light_pole` (+1.2 / +1.6) and costs `gantry_sign_pole` at the best recipe (−2.2).
4. Overall intensity gain: +0.56 [+0.15, +1.06] at the stock head; +0.30 (n.s.) at the best recipe.

**Caveats.** One seed per fold. On the released split the seed std was ≈ 0.3–0.5, but out-of-fold seed variance is unmeasured, and the fold-level swings (e.g. −3.4 on Hava_E18) could be partly seed noise. The sensitivity run without the two replaced folds (folds 0, 1, 4; 698 frames) gives the same intensity result (+0.96 / +1.14, fence +1.84 / +1.17) and a *negative* mask-head effect (−0.92 / −0.74, driven by Hava_E18).

**What it means for a paper:** the released-split numbers overstate both gains for unseen routes. The robust, route-independent claims are (i) intensity helps fence poles (and light poles) and (ii) mask quality inside detections, not detection, limits thin-object instance AP. The stride-2 head and full-resolution loss help where training covers the route, but their cross-route benefit is small. Next: a second seed for this CV, and route-shift remedies (more varied training routes, augmentation) ahead of further mask-head work.

### Second seed (experiment 11): the route CV with 2 seeds

The same 20 runs with seed 1, under the same protocol. One fp16 run diverged loudly (`IRI-mr2` fold 0: NaN from epoch 29, and Ultralytics' NaN recovery failed on a corrupted `last.pt`). It was rerun in bf16; the failed tree is in `fusion/logs/failed/`. Across both seeds, 3 of 40 fold models needed a bf16 rerun, and all fold models used have 0 zero-validation epochs. Results are in [results/route_cv/route_cv_yolo26m-seg.md](results/route_cv/route_cv_yolo26m-seg.md) (both seeds), [results/route_cv/route_cv_yolo26m-seg_seed0.md](results/route_cv/route_cv_yolo26m-seg_seed0.md) and [results/route_cv/route_cv_yolo26m-seg_seed1.md](results/route_cv/route_cv_yolo26m-seg_seed1.md). The single-seed tables above are seed 0.

| Arm (pooled over 1,088 frames) | Mask, seed mean | Seed 0, seed 1 | Box |
|---|---:|---|---:|
| IRI, stock head | 10.67 | 10.75, 10.59 | 22.39 |
| RRR, stock head | 10.17 | 10.19, 10.14 | 22.99 |
| **IRI, best recipe** | **11.28** | 11.10, 11.46 | 23.09 |
| RRR, best recipe | 10.90 | 10.80, 11.01 | 23.02 |

| Paired comparison (2 seeds) | Mask Δ [95% CI] | Δ per seed | fence | gantry | light | traffic |
|---|---|---|---|---|---|---|
| Best recipe − stock, IRI | **+0.61 [+0.35, +0.95]** | +0.35, +0.87 | +0.14 | +0.25 | +1.27 | +0.79 |
| Best recipe − stock, RRR | **+0.74 [+0.47, +1.06]** | +0.61, +0.86 | −0.06 | +1.03 | +1.09 | +0.89 |
| IRI − RRR, best recipe | +0.38 [−0.07, +0.85] | +0.30, +0.45 | **+1.80 [+1.13, +2.54]** | −1.71 | +1.43 | −0.01 |
| IRI − RRR, stock head | **+0.50 [+0.19, +0.87]** | +0.56, +0.45 | **+1.59 [+1.01, +2.22]** | −0.93 | +1.25 | +0.09 |

(Per-class Δ are in points; for their CIs see the results file.)

Per fold, native mask, seed 0 / seed 1:

| Arm | 0 Hava_E18 | 1 vt7 | 2 Univ–tuira | 3 x200go + isko | 4 vt22 + Knuut. |
|---|---|---|---|---|---|
| IRI, stock head | 19.78 / 20.34 | 3.11 / 3.79 | 14.16 / 12.44 | 15.52 / 15.42 | 15.79 / 17.47 |
| RRR, stock head | 15.65 / 16.66 | 3.10 / 2.87 | 12.95 / 13.03 | 15.30 / 15.65 | 12.17 / 12.16 |
| IRI, best recipe | 16.35 / 16.67 | 3.79 / 3.75 | 14.17 / 14.88 | 17.81 / 17.23 | 15.71 / 19.10 |
| RRR, best recipe | 13.47 / 14.42 | 3.79 / 4.18 | 15.17 / 15.55 | 17.13 / 16.56 | 13.00 / 13.36 |

### Findings with 2 seeds (supersede the single-seed findings above)

1. **Seed noise.** Pooled over 1,088 frames, the seeds agree within 0.36 for every arm, so the pooled numbers are stable. Per fold they differ by up to 3.4 points (fold 4, IRI best recipe: 15.71 vs 19.10). Single-seed per-fold swings are therefore mostly noise, except where both seeds agree.
2. **The mask-head gain is real across routes, but small: +0.61 (IRI) and +0.74 (RRR), CIs clear of 0, both seeds positive.** That is about a quarter of the +2.7 measured on the released split. Light and traffic poles gain; fence poles do not. The Hava_E18 fold is worse with the best recipe on both seeds (−3.4, −3.7 for IRI): a route-specific loss, not noise.
3. **Intensity's fence-pole gain is confirmed: +1.6 to +1.8, CIs clear of 0, both heads, both seeds.** It also helps light poles (+1.3 / +1.4) and costs gantry-sign poles (−0.9 / −1.7). Overall, intensity gives +0.50 [+0.19, +0.87] at the stock head and +0.38 [−0.07, +0.85] at the best recipe.
4. **Best cross-route model: early fusion with the best recipe, 11.28 native mask**, against 10.17 for the stock range-only model (+1.1). Route shift (≈ 11 vs 16–19 in-route) remains the dominant gap.

## Baselines and ablations (experiment 12)

Two MMDetection instance segmenters are trained on the same packed `IRI` images and splits. Four ablations of the best yolo26m-seg recipe use 3 seeds each. **Every row is scored by pycocotools (segm, maxDets 300) against the same native-resolution ground truth** ([coco_native.py](coco_native.py)). pycocotools runs ≈ 0.5 below `fuse_eval.py --native`: YOLO26 best recipe 18.94 here vs 19.43 native. Table: [results/baselines/baselines_ablations.md](results/baselines/baselines_ablations.md) ([.json](results/baselines/baselines_ablations.json)), built by [compare_baselines.py](compare_baselines.py). Jobs: [experiments/12_baselines_and_ablations.py](experiments/12_baselines_and_ablations.py); scoring: `score.sh` section 12.

### Setup

- **Environment.** `.venv-mmdet`: Python 3.10, PyTorch 2.1.2 + CUDA 12.1, mmcv 2.1.0, mmdet 3.3.0 (see [Reproduce](README.md#reproduce)). `mmdet/export_coco.py` writes the COCO files, with native RLE masks for scoring and pixel polygons (`train_poly.json`, same rows) for RTMDet's training augmentation.
- **Mask R-CNN R50-FPN + PointRend** ([configs/pointrend_r50_iri.py](mmdet/configs/pointrend_r50_iri.py)):
  - MMDetection's 3x COCO recipe, fine-tuned from its COCO checkpoint.
  - 36 epochs, batch 16, images kept at 1024×128, horizontal flip.
- **RTMDet-Ins-m** ([configs/rtmdet_ins_m_iri.py](mmdet/configs/rtmdet_ins_m_iri.py)):
  - MMDetection's recipe (cached mosaic and mix-up, random resize and crop, last 10 epochs without them, EMA), fine-tuned from its COCO checkpoint.
  - 100 epochs on a 1024×1024 canvas, batch 8 × 2 gradient accumulation; no HSV jitter, because the channels are not colour.
- **Test settings.** score threshold 0.001, up to 300 detections. The checkpoint with the best validation segm mAP is scored on the test split by [mmdet/eval_native.py](mmdet/eval_native.py).
- **Latency.** Batch 1, end to end (pre-processing, network, mask pasting at 1024×128), fp32, after 5 warm-up frames, on the 109 test frames. MMDetection is timed with `inference_detector`, YOLO with `YOLO.predict(retina_masks=True)`, on an otherwise idle RTX 6000 Ada.

### Results (mask mAP50-95, pycocotools, native GT; Δ vs YOLO26 best, unpaired seed means, Welch p)

| Model | Seeds | Mask | Δ | p | fence | gantry | light | traffic | Params (M) | ms / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mask R-CNN + PointRend | 3 | 13.30 ± 0.54 | −5.64 | < 0.001 | 1.51 | 16.90 | 21.79 | 13.01 | 55.9 | 14.7 |
| RTMDet-Ins-m | 3 | 4.49 ± 0.26 | −14.45 | < 0.001 | 0.69 | 6.19 | 1.59 | 9.50 | 27.5 | 15.6 |
| YOLO11m-seg, stock head | 5 | 16.00 ± 0.27 | −2.95 | < 0.001 | 7.46 | 17.49 | 20.16 | 18.88 | 22.3 | 6.0 |
| YOLO26m-seg, stock head | 5 | 16.24 ± 0.46 | −2.71 | < 0.001 | 7.62 | 17.78 | 20.59 | 18.96 | 23.5 | 6.2 |
| YOLO11m-seg, best recipe | 5 | 18.12 ± 0.51 | −0.83 | 0.02 | 6.70 | 19.86 | 25.56 | 20.35 | 22.7 | 6.4 |
| **YOLO26m-seg, best recipe** | 5 | **18.94 ± 0.31** | — | | 8.27 | 19.39 | 25.43 | 22.69 | 23.9 | 6.5 |
| ablation: stride-2 width 64 (default 128) | 3 | 18.42 ± 0.42 | −0.52 | 0.15 | 8.07 | 19.21 | 25.71 | 20.69 | 23.7 | 6.4 |
| ablation: stride-2 width 256 | 3 | 18.75 ± 0.37 | −0.19 | 0.50 | 8.34 | 19.34 | 25.24 | 22.10 | 24.4 | 6.8 |
| ablation: box-crop grid 24 (default 48) | 3 | 18.15 ± 0.29 | −0.79 | 0.02 | 7.84 | 19.85 | 24.57 | 20.34 | 23.9 | 6.7 |
| ablation: box-crop grid 96 | — | did not fit | | | | | | | | |

Box mAP50-95 of the baselines on the same scorer: PointRend 25.9 ± 0.4, RTMDet 30.2 ± 0.9 (3 seeds). The YOLO best-recipe models score ≈ 32–33 native box (Ultralytics' box scorer, so only roughly comparable).

### Findings

1. **The YOLO models with the stride-2 head beat both MMDetection baselines by a wide margin, at under half their latency.**
   - PointRend scores 13.3: −5.6 against the YOLO26 best recipe, and −2.9 even against the stock YOLO heads. Its weakest class is fence poles (1.5).
   - The YOLO models run at 6–7 ms per frame against 15–16 ms.
2. **RTMDet-Ins detects well but its masks fail on thin poles (4.5 mask vs 30.2 box).** The cause is structural, not a training failure: losses are healthy, there are no NaNs, and validation agrees (4.7).
   - Its masks come from 8 prototypes at stride 8: 128×16 cells for a 1024×128 frame.
   - Its loss compares them with the ground truth subsampled at every 4th pixel (`pos_gt_masks[:, 2::4, 2::4]`), so a 1–2 px shaft is often missed by the subsampled ground truth.
   - It is the same coarse-grid failure as Ultralytics' stock head at 640 px / mask_ratio 4 (3.9 native), and it supports the main thesis: on this data, mask resolution, not detection, sets the score. RTMDet was run with its published head here; experiment 22 gives it the stride-2 head (12.5, [below](#the-head-on-a-second-segmenter-rtmdet-ins-with-stride-2-prototypes)).
3. **The default head settings are justified by the ablations.**
   - Halving the stride-2 stage width to 64 costs 0.5 (n.s.); doubling it to 256 gives nothing (−0.2, n.s.) and adds 0.5 M parameters.
   - A 24-cell box-crop grid costs 0.8 (p = 0.02), mostly on traffic and light poles.
   - A 96-cell grid does not fit 48 GB at batch 16 with this recipe (out of memory at ≈ 42 GB in epoch 1, all 3 seeds), so 48 is the largest grid that fits.
4. **The cost of the stride-2 head is small.** It adds +0.4 M parameters and +0.3 ms per frame over the stock YOLO26 head, for +2.7 mask.

### Run notes

- **RTMDet trained without masks at first.** The RLE training annotations combined with `poly2mask=False` (needed for RTMDet's polygon augmentation) left every image without ground truth: `loss_bbox` and `loss_mask` were exactly 0. Those runs are kept in `fusion/logs/failed/no_gt_poly2mask_*`.
  - The fix is RTMDet's own recipe: polygon training annotations (`train_poly.json`, the same deduplicated rows as the RLE file). Validation and test still use the RLE ground truth.
  - With real ground truth, batch 16 ran out of memory, so the rerun uses batch 8 with 2-step gradient accumulation (same effective batch and learning rate).
  - An intermediate bitmap-mask attempt was stopped after being misread as a data-loading stall: the wait loop matched `loss_mask` in the config dump, not in a training line. With polygons it trains at 0.36–0.47 s/iter with data time ≈ 0.02 s.
- **Box-crop grid 24, seed 1** collapsed silently in fp16 (72 epochs with zero validation). It was rerun in bf16 (`-bf16`, zero_val 0). The table uses the rerun, labelled in `results/baselines/baselines_ablations.md`.
- **Latency.** `eval_native.py` was first run without warm-up, which put one RTMDet seed at 480 ms/frame. All MMDetection checkpoints were re-scored after adding a 5-frame warm-up and box mAP; the mask scores were unchanged. An earlier YOLO latency of ≈ 15 ms was measured while training jobs were running; the table uses the idle-GPU numbers.
- **Not run here.** Mask2Former and RF-DETR-Seg are in the next section, Mask DINO in experiment 18. Head ablations not run: stride 2 vs 1, the P2 lateral source, the number of prototypes, and mask_ratio 1 vs 2 without the box-cropped loss. These remain in [ROADMAP.md](ROADMAP.md).

## Model screen (experiments 13–14)

Goal: the best model on the **unchanged** dataset, splits and labels. Only the model and its training recipe change. Every row is scored by pycocotools against the shared native ground truth, as in [Baselines and ablations](#baselines-and-ablations-experiment-12), and lands in [results/baselines/baselines_ablations.md](results/baselines/baselines_ablations.md). Jobs: [experiments/13_model_screen.py](experiments/13_model_screen.py) (GPU 0) and [experiments/14_nonyolo_screen.py](experiments/14_nonyolo_screen.py) (GPU 1); scoring: `score.sh` section 13.

### Setup

- **Larger YOLO26** (`yolo26l-seg`, `yolo26x-seg`) at the best recipe (IRI, 1024 px, mask_ratio 1, stride-2 P2 head, box-cropped loss), seed 0 as a screen.
  - The stride-2 head reads its input widths from a dummy forward pass, so it fits both models unchanged.
  - `yolo26l-seg` uses 40 GB at batch 16. `yolo26x-seg` cannot fit, so it trains at batch 8. Ultralytics still accumulates gradients to its nominal batch of 64, so the optimiser steps match; only BatchNorm sees 8 images per step. The batch is recorded in `eval.json`, not in the run name.
- **Mask2Former R50** ([mmdet/configs/mask2former_r50_iri.py](mmdet/configs/mask2former_r50_iri.py)), COCO instance-pretrained, 3 seeds.
  - Kept as published: AdamW lr 1e-4 at batch 16, backbone lr ×0.1, 100 queries (so the pretrained query embeddings load).
  - Changed for the data:
    - Native 1024×128 frames with flips, as PointRend; COCO's large-scale jitter (×0.1–2.0 on a 1024² canvas) would erase 1–3 px shafts.
    - Batches padded to 128×1024.
    - 100 epochs (5,300 iterations), with lr ×0.1 at epochs 80 and 95.
- **RF-DETR-Seg Medium and Large** ([rfdetr/train.py](rfdetr/train.py); rfdetr 1.11.2, DINOv2-based, COCO-pretrained), seed 0 as a screen; the winning 1008² setting then on seeds 1–2.
  - Kept as published: AdamW, EMA, 100 epochs, an effective batch of 16 (run as 16 × 1 instead of the default 4 × 4).
  - Changed, both forced by the 8:1 frames:
    - `square_resize_div_64=False`. The default squashes each frame to a square, which shrinks pole widths 1.4–2.4×. The aspect-preserving resize scales every frame to 1333×167 (×1.30).
    - `scale_jitter=False`. Its crop branch makes 552×552 crops of a ×4.3 upscaled frame, and a batch that mixes those with full frames fails in the mask matcher: rfdetr 1.11.2 does not pad target masks to the batch shape.
  - Prediction runs at 168×1344, the same scale, with threshold 0.001 and the model's 200 detections.
  - Its masks come out at stride 4 (`mask_downsample_ratio`), as Mask2Former's, so its result also tests whether a strong pretrained backbone can make up for a coarse mask grid.

- **Test-time combination of existing checkpoints** (no training). Members' predictions are merged by `fuse_eval.py`'s weighted box fusion with mask averaging, the late-fusion path.
  - A member `<run>@flip` sees horizontally flipped frames. Its boxes are mapped back as x → W − x in the network-input frame, and its prototypes are flipped back: a mask is a pixelwise weighted sum of prototypes, so this un-flips every mask exactly.
  - Check: a flipped-only member scores 18.89 against 19.18 unflipped (seed 0), so the mapping is right; a wrong mapping would score ≈ 0.
  - Scored by `check_native_coco.py` with ensemble specs `<name>=<run>+<run>@flip+...` (`score.sh` section 13).

### Results (mask mAP50-95, pycocotools, native GT)

**Single models** (reference: YOLO26m-seg best recipe, 18.94 ± 0.31 over 5 seeds; seed 0: 19.18):

| Model | Seeds | Mask | Box | Notes |
|---|---:|---:|---:|---|
| YOLO26l-seg, best recipe | 1 | 18.70 | 33.2 | native 19.16; 2.6 h |
| YOLO26x-seg, best recipe (batch 8) | 1 | 18.44 | 32.9 | native 18.93; 3.2 h |
| Mask2Former R50 | 3 | 14.68 ± 0.33 | 26.0 | 14.52 / 15.05 / 14.45; fence 6.7 (PointRend 1.5) |
| RF-DETR-Seg Medium, aspect-preserving 1333×167 | 1 | 1.88 | 11.5 | own validation box 6.5: the change breaks the model |
| RF-DETR-Seg Medium, stock square 432² | 1 | 8.34 | 28.5 | one stride-4 mask cell spans 9.5 px of frame width |
| **RF-DETR-Seg Medium, stock square 1008² (4 × 4 accumulation)** | 3 | **22.23 ± 0.43** | **38.5 ± 0.9** | 22.61 / 22.32 / 21.75; valid 24.13 / 24.40 / 24.48; keeps the frame width; batch 16 ran out of memory; 2.8–3.3 h per seed |

**Test-time combinations** (YOLO26 best recipe checkpoints):

| Combination | Forward passes | Mask | Δ vs single (18.94) |
|---|---:|---:|---:|
| Flip TTA, per seed (5 seeds) | 2 | 19.66 ± 0.31 | +0.72 (paired: +0.46 to +0.92, every seed) |
| 3 YOLO26m seeds (0–2 / 2–4) | 3 | 20.62 / 20.34 | +1.5 |
| YOLO26 m + l + x (m seed 0 / 1) | 3 | 21.22 / 20.76 | +2.0 |
| 5 YOLO26m seeds | 5 | 21.00 | +2.06 |
| 5 YOLO26m seeds + flip | 10 | 21.68 | +2.74 |
| 5 YOLO26m seeds + l + x | 7 | 21.36 | +2.42 |
| **5 YOLO26m seeds + l + x, + flip** | 14 | **21.91** | **+2.97** (native 21.96) |

### Findings

1. **A larger single model does not help the masks.** YOLO26-l and -x improve box mAP slightly (32.9–33.2 vs ≈ 32.7) but score 18.70 and 18.44 against 19.18 for YOLO26-m on the same seed. Model capacity is not the bottleneck, consistent with the mask-resolution findings.
2. **RF-DETR-Seg at 1008² is the strongest single model: 22.23 ± 0.43 mask and 38.5 ± 0.9 box over 3 seeds, against 18.94 ± 0.31 / ≈ 32.7 for YOLO26-m with the stride-2 head (5 seeds).** Every RF-DETR seed (21.75–22.61) is above every YOLO26-m seed (18.53–19.30), and above the 7-model, 14-pass YOLO ensemble (21.91) in two of three seeds.
   - The input resolution decides it:
     - At its stock 432², one stride-4 mask cell spans 9.5 px of frame width, and it scores 8.3.
     - At 1008² the frame width is kept (cells ≈ 4 px).
     - The 8× vertical stretch of the 1024×128 frame does not hurt, while keeping the aspect ratio breaks its pretrained windowed backbone (1.9 mask, 11.5 box).
   - Its box mAP (38.3, pycocotools) is ≈ 5–6 above YOLO26-m's (≈ 32.7, Ultralytics' scorer, so only roughly comparable): a larger detector gain than any change measured here. A plausible reason is its DINOv2-based backbone, pretrained on far more data, on a 870-frame training set; this was not isolated.
   - **RF-DETR's own validation mask metric is not comparable:** it read ≈ 9 during training, while our scorer gives 24.13 on the same valid split. Box metrics agree (39.4 ours, 40.1 theirs), so RF-DETR's mask evaluation does not score at the native frame. RF-DETR picked its checkpoint (`checkpoint_best_total.pth`, the better of its regular and EMA weights) by its own validation mAP; only our scorer's numbers are reported.
   - It emits a few detections with class id 4, which no category has (65 of 21,800 on test). pycocotools ignores them, and `refine_eval.py` drops them.
   - Cost: 37.6 M parameters, ≈ 39 ms per frame at 1008² (12 ms at 432²; fp32, batch 1, idle GPU, not optimised), against 6.6 ms for YOLO26-m.
   - Mask2Former (14.7) and PointRend (13.3) stay below even the stock YOLO26 head (16.2).
3. **Test-time combination is the largest gain on the unchanged dataset: up to +3.0 mask, with no retraining.**
   - Flip TTA alone gives +0.72 on every seed at 2× inference cost.
   - Ensembles give +1.5 (3 members) to +2.4 (7 members). Mixing model sizes helps a little more than adding seeds of one size.
   - Flips add +0.5 to +0.7 on top of an ensemble. Gains flatten beyond about 5 members.
   - Cost grows linearly: the 14-pass best combination is ≈ 14× the single-model latency (see `results/baselines/baselines_ablations.md`).

## Mask refiner (experiment 15)

The detector's boxes are good, but its masks lose most of the points: perfect masks on the same detections would score ≈ 59 ([Step 1 diagnostics](#step-1-diagnostics-where-the-mask-points-go-existing-checkpoints-no-training)). A second stage re-predicts each instance's mask from its box at a higher resolution than the frame. The dataset is unchanged. Code: [refiner.py](refiner.py) (shared crops, model, paste-back), [train_refiner.py](train_refiner.py), [refine_eval.py](refine_eval.py). Jobs: [experiments/15_mask_refiner.py](experiments/15_mask_refiner.py); scoring: `score.sh` section 15.

### Method

- **Input.** Each box (native frame, xyxy) is padded by 20% of its size plus 3 px per side for context. The crop is resampled bilinearly to 96×96, so a median 11×24-px box is upsampled ≈ 8× horizontally and a 3-px shaft becomes ≈ 25 px wide. Channels:
  - I and R from the packed frame;
  - a plane marking the unpadded box;
  - one constant plane per class (the detector's class).
- **Model.** A 4-level U-Net (widths 32–256, 1.93 M parameters) → 96×96 logits, resampled back onto the crop region at the native frame and thresholded at 0. A round trip of the ground truth through crop and paste reproduces it exactly (IoU 1.0).
- **Training without detector outputs.**
  - Ground-truth boxes of the training split (the shared native ground truth), with detector-like jitter: centre shift ~ N(0, 10% of size + 0.5 px), size × exp(N(0, 0.15)) ± 1 px, and random left-right flips.
  - Loss: BCE + Dice on the soft native mask resampled to the crop. AdamW, lr 2e-3, cosine schedule, 256 instances per step, bf16, ≈ 4 min on one GPU.
  - This needs no out-of-fold detector runs. The refiner never sees a detector mask, so it can be put behind any detector.
- **Selection on the valid split only.**
  - The best step is chosen by mean instance IoU on jittered valid boxes.
  - The recipe is chosen by valid mask mAP on YOLO26-m seed 0 boxes, using `refine_eval.py --split val`, and was fixed before the test split was scored. The selection numbers are in `results/refiner_val_*.md`.

| Refiner (valid split, YOLO26m seed 0 boxes; detector masks 19.19) | Refined mask | Δ |
|---|---:|---:|
| width 32, 3000 steps, seeds 0 / 1 / 2 (**chosen**) | 23.86 / 23.86 / 23.99 | +4.7 to +4.8 |
| width 64, 3000 steps | 24.14 | +4.95 |
| width 32, 8000 steps (valid IoU peaks at step 1500, then overfits) | 24.11 | +4.92 |

The wider and longer variants are within ≈ 0.2 of the chosen recipe, so the simpler one was kept.

### Results (test split, pycocotools, native GT; same detections, only the masks differ)

| Detector boxes | Detector masks | Refined masks | Δ | Refiner ms / frame |
|---|---:|---:|---:|---:|
| YOLO26m-seg best recipe, 5 seeds | 18.94 ± 0.31 | **23.62 ± 0.39** | **+4.68** (+4.43 to +4.98, every seed) | ≈ 11.5 |
| Same, refiner seeds 1 / 2 (YOLO26m seed 0) | 19.18 | 23.33 / 23.98 | +4.15 / +4.80 | |
| Ensemble: 5 YOLO26m seeds + l + x, + flip TTA (14 passes) | 21.91 | **25.58** | +3.67 | ≈ 35 |
| RF-DETR-Seg Medium 1008², 3 seeds (valid: 24.34 → 26.55) | 22.23 ± 0.43 | **25.12 ± 0.26** | +2.89 (+2.74 to +3.09, every seed) | ≈ 35 (200 detections a frame) |

Per class (YOLO26m, 5-seed means): fence 8.27 → 10.04, gantry-sign 19.39 → 21.90, light 25.43 → 34.76, traffic 22.69 → 27.80. Mask mAP50 goes from 53.4 to 57.0.

### Findings

1. **The refiner is the largest single gain since the stride-2 head: +4.7 mask on every detector seed, from a 1.9 M-parameter model trained in 4 minutes.**
   - One detector plus the refiner (23.6, ≈ 18 ms per frame) beats the best 14-pass ensemble without it (21.9, ≈ 109 ms).
   - Refiner training seeds change the result by ±0.3.
2. **Gains stack with stronger detectors, but less:**
   - +3.7 on the ensemble's boxes (25.58, the best number measured).
   - +2.9 on RF-DETR-Seg's boxes (25.12 ± 0.26 over 3 seeds, from one model; seed 0: 25.35).
   - Better first-stage masks leave less for the refiner to fix. The refiner was trained once, without any detector, and transfers to RF-DETR's boxes unchanged.
3. **Every class gains; light and traffic poles gain most (+9.3, +5.1).** Fence poles gain least (+1.8). Their remaining error is mostly in detection (box AP 12.3, 5-seed mean, Ultralytics scorer), not in the mask.
4. **What it does not change:** the detections, so box mAP is untouched. The perfect-mask ceiling on the same boxes (≈ 59) is still far above 23.6: the refiner recovers ≈ 12% of that gap.

## Cross-framework box fusion (experiment 16)

The refiner re-predicts every mask from its box, so a better set of boxes is worth more than better first-stage masks. This experiment merges the boxes of RF-DETR-Seg and YOLO26 before the refiner. Nothing is retrained: same detector checkpoints, same refiner (`refiner_w32_st3000_s0`), same dataset. Code: `refine_eval.py --fuse` (box-level `fuse_eval.wbf_fuse`: same class, IoU > 0.55, at most one detection per source per cluster, score = mean × share of sources; masks are not fused). Scoring: `score.sh` section 16. A single source passes through unchanged (RF-DETR seed 0 reproduces 25.35).

**Selection on the valid split, then test.** The combinations below were scored on valid first, and the best one was fixed before test was scored. Each YOLO ensemble enters as one source (already fused within YOLO), each RF-DETR seed as its own source.

| Boxes → refiner (pycocotools, native GT) | Forward passes | Valid mask | Test box | **Test mask** | ≈ ms / frame (detectors + refiner) |
|---|---:|---:|---:|---:|---:|
| YOLO26m seed 0 | 1 | 23.86 | 32.40 | 23.61 | 7 + 11 |
| YOLO ensemble (5 m seeds + l + x, + flip) | 14 | 25.55 | 36.12 | 25.58 | 99 + 35 |
| RF-DETR-Seg 1008² seed 0 | 1 | 26.26 | 38.27 | 25.35 | 39 + 35 |
| RF-DETR seed 0 + YOLO26m seed 0 | 2 | 26.20 | 40.24 | 26.06 | 46 + 41 |
| 3 RF-DETR seeds | 3 | 27.54 | 40.93 | 26.35 | 117 + 56 |
| RF-DETR seed 0 + YOLO ensemble | 15 | 27.07 | 41.66 | 26.66 | 138 + ≈ 50 |
| **3 RF-DETR seeds + YOLO ensemble (chosen on valid)** | 17 | **27.64** | **42.59** | **26.83** | 216 + 55 |

Per class, chosen combination (test): fence 12.36, gantry-sign 26.95, light 35.69, traffic 32.32. Timings: batch 1, fp32; detector times from `results/baselines/baselines_ablations.md`; refiner times on an idle GPU, except the YOLO-ensemble and RF-DETR + YOLO-ensemble rows (≈: measured with both GPUs busy, scaled by detection count). The refiner's cost grows with the number of boxes (≈ 300 a frame after fusion, against ≈ 57 for YOLO26m alone).

### Findings

1. **Fusing boxes across frameworks gives the best result measured: 26.83 test mask (27.64 valid), +1.25 over the best YOLO-only pipeline (25.58) and +1.48 over one RF-DETR plus the refiner (25.35).** Box mAP rises to 42.6, against 38.3 for one RF-DETR and 36.1 for the 14-pass YOLO ensemble.
2. **The two frameworks are complementary.** One RF-DETR plus one YOLO26m (2 passes, 26.06) beats the 14-pass YOLO ensemble with the refiner (25.58), and adding RF-DETR to that ensemble (+1.1) helps more than any YOLO member did.
3. **Returns flatten.** Three RF-DETR seeds alone reach 26.35; adding the 14-pass YOLO ensemble on top adds +0.5 at more than twice the detector cost. The valid-split margin between the two (0.1) is within seed noise, so the cheaper one is the practical choice when latency matters.
4. **Cost/accuracy points:** 23.6 at ≈ 18 ms (YOLO26m + refiner), 25.4 at ≈ 74 ms (RF-DETR + refiner), 26.1 at ≈ 87 ms (both + refiner), 26.8 at ≈ 270 ms (17 passes + refiner). None of the code is optimised (fp32, no TensorRT). Capping the refiner at 100 boxes a frame cuts these to ≈ 58, 63 and 234 ms at ≤ 0.1 mask (below).
5. **Caveat:** single-seed refiner, one test split of 109 frames, and seed spread of ≈ 0.3–0.4; differences under ≈ 0.5 between rows are not resolved.

### Capping the refiner's boxes (`refine_eval.py --max-det`)

The refiner's time is linear in the boxes it refines, and after fusion that is the 300-a-frame maximum, mostly low-score boxes that barely move mAP. `--max-det k` keeps each frame's `k` highest-scoring detections before refining (the dropped ones are dropped from scoring too). `k` was chosen on the valid split: from all (≤ 300) down to 150 / 100 / 50 / 25, the mask mAP lost is 0.01 / 0.03 / 0.13 / 0.22 for RF-DETR seed 0 and 0.04 / 0.06 / 0.15 / 0.30 for 3 RF-DETR seeds. **k = 100 was fixed** (loss ≤ 0.1).

| Boxes → refiner (test) | All boxes: mask / refiner ms | Top 100: mask / refiner ms | Top 50: mask / refiner ms | Pipeline ms, top 100 |
|---|---:|---:|---:|---:|
| YOLO26m seed 0 | 23.61 / 13 | 23.60 / 12 | — | ≈ 18 |
| YOLO ensemble (14 passes) | 25.58 / ≈ 35 | 25.51 / 16 | — | ≈ 115 |
| RF-DETR seed 0 | 25.35 / 37 | 25.32 / 19 | 25.26 / 10 | ≈ 58 |
| RF-DETR seed 0 + YOLO26m seed 0 | 26.06 / 41 | 26.00 / 17 | 25.87 / 9 | ≈ 63 |
| 3 RF-DETR seeds | 26.35 / 56 | 26.28 / 19 | 26.19 / 10 | ≈ 136 |
| 3 RF-DETR seeds + YOLO ensemble | 26.83 / 55 | 26.74 / 18 | — | ≈ 234 |

Refiner times are on an idle GPU (one job at a time, batch 1, fp32), except the uncapped YOLO-ensemble row. Box mAP moves by ≤ 0.15 with the cap.

**Finding: the cap cuts the refiner's cost by half to two thirds at ≤ 0.1 mask.** The refiner's share of the RF-DETR pipelines falls from ≈ 35–55 ms to ≈ 18 ms, leaving the detectors as the cost. The best two-model pipeline (RF-DETR + YOLO26m + refiner) is now 26.0 at ≈ 63 ms, and one RF-DETR + refiner is 25.3 at ≈ 58 ms.

## RF-DETR scale: model size vs input resolution (experiment 17)

Two levers on the best single model (RF-DETR-Seg Medium at 1008², 22.23 ± 0.43), each screened on seed 0 with the same recipe and dataset. Jobs: [experiments/17_rfdetr_scale.py](experiments/17_rfdetr_scale.py); scoring: `score.sh` section 17.

- **Model size:** XLarge at 1008² (6 decoder layers instead of 5, 300 queries instead of 200, COCO-pretrained at 624). Large was skipped: it has Medium's architecture and differs only in its pretraining resolution, which the 1008 fine-tune overrides.
- **Input resolution:** Medium at 1248² (1248 = 52 × 24, the patch-and-window multiple). The frame width is upsampled 1.22×, so one stride-4 mask cell spans ≈ 3.3 px instead of ≈ 4. Batch 2 × accumulation 8 (effective batch 16), ≈ 4.2 h per seed.

The winner on the valid split got seeds 1–2.

| RF-DETR-Seg | Seeds | Valid mask | Test mask | Test box | Params (M) | ms / frame |
|---|---:|---:|---:|---:|---:|---:|
| Medium 1008² (experiment 14) | 3 | 24.34 | 22.23 ± 0.43 | 38.5 ± 0.9 | 37.6 | 39 |
| XLarge 1008² | 1 | 24.41 | 22.10 | 38.7 | 39.5 | 45 |
| **Medium 1248²** | 3 | **25.41** (25.39 / 25.53 / 25.31) | **24.17 ± 0.25** (23.91 / 24.41 / 24.18) | **40.2 ± 0.4** | 39.0 | 80 |

Per class, Medium 1248² (test, 3-seed means): fence 10.92, gantry-sign 28.24, light 31.67, traffic 25.85. Latency: batch 1, fp32, idle GPU (`results/baselines/baselines_ablations.md`).

**With the refiner and box fusion** (the experiment 16 pipeline; refiner `refiner_w32_st3000_s0`, all boxes). Combinations were scored on valid first:

| Boxes → refiner | Forward passes | Valid mask | Test box | Test mask |
|---|---:|---:|---:|---:|
| Medium 1008², per seed (experiment 15) | 1 | 26.55 | 38.5 | 25.12 ± 0.26 |
| Medium 1248², per seed | 1 | 26.84 | 40.2 | 25.81 ± 0.64 (25.11 / 26.33 / 26.00) |
| Medium 1248² seed 0 + YOLO26m seed 0 | 2 | 26.23 | 41.16 | 26.07 |
| 3 × Medium 1248² | 3 | 27.63 | 42.08 | 26.41 |
| 3 × Medium 1248² + YOLO ensemble | 17 | 27.56 | 43.85 | 27.20 |
| **3 × 1248² + 3 × 1008² (chosen on valid: tied, cheaper)** | 6 | **28.01** | 42.56 | **26.85** |
| 3 × 1248² + 3 × 1008² + YOLO ensemble | 20 | **28.01** | 43.62 | 27.53 |
| *Experiment 16 best: 3 × 1008² + YOLO ensemble* | 17 | 27.64 | 42.59 | 26.83 |

### Findings

1. **Resolution, not model size, is the lever.** XLarge at 1008² is level with Medium (22.10 vs 22.23 test, 24.41 vs 24.34 valid). Medium at 1248² gains +1.9 test (+1.1 valid) mask and +1.7 box, every seed above every 1008² seed, at 2× latency (80 vs 39 ms). As with YOLO-l/x (experiment 13), capacity is not the bottleneck; the mask grid on poles a few pixels wide is.
2. **The refiner absorbs most of the first-stage mask gain.** Per seed, 1248² + refiner is +0.7 test (+0.3 valid) over 1008² + refiner, against +1.9 without the refiner. The refiner discards the detector's masks, so only the better boxes (+1.7 box) carry over.
3. **Fusion: the valid split does not separate the two best combinations.** 6 RF-DETR models and 6 RF-DETR + the 14-pass YOLO ensemble both score 28.01 on valid; the rule fixed in experiment 16 (valid first, cheaper on a tie) selects the 6-model set, which scores 26.85 test, level with experiment 16's best (26.83). The 20-pass set scores 27.53 test, the highest test number measured, but it was not selected on valid and is reported as such. Adding the YOLO ensemble lifts test box mAP by ≈ 1 in every combination, so the valid tie may be noise in 109 valid frames.
4. **Practical points:** one Medium 1248² + refiner, 25.8 at ≈ 115 ms; 3 × 1248² + refiner, 26.4 at ≈ 300 ms (≈ 260 ms with the 100-box cap, not scored). Gains past three to six RF-DETR passes are within ≈ 0.5, the resolution of this test split.


## Mask DINO (experiment 18)

The last query-based segmenter from the non-YOLO list, run before moving on. Mask DINO (Li et al., CVPR 2023) adds DINO's denoising and box-initialised queries to Mask2Former and is the strongest published model of that family. Code: [maskdino/train.py](maskdino/train.py) (official IDEA-Research code at a pinned commit, its own `.venv-maskdino`, see [README.md](README.md#reproduce)). Jobs: [experiments/18_maskdino.py](experiments/18_maskdino.py); scoring: `score.sh` section 18.

### Setup

- **Model.** MaskDINO R50, 300 queries (`maskdino_R50_bs16_50ep_3s.yaml`), fine-tuned from its COCO instance checkpoint (46.1 mask AP). Same backbone class as the Mask2Former R50 baseline, so the two compare directly. Its masks come from a stride-4 pixel decoder, as Mask2Former's and RF-DETR's.
- **Kept as published:** losses, matcher, denoising queries, AdamW lr 1e-4 at batch 16, backbone lr ×0.1, full-model gradient clipping, fp16 AMP.
- **Changed for the data, exactly as Mask2Former:** native 1024×128 frames with horizontal flip only (COCO's large-scale jitter would erase the shafts); training masks are the shared native RLE ground truth; 100 epochs, lr ×0.1 at epochs 80 and 95.
- **Selection and scoring.** The best checkpoint by valid mask mAP (`coco_native.coco_map`, every 5 epochs); test scored by the same function with up to 300 detections a frame. Re-scoring the selected checkpoints on valid reproduces the selection values exactly.
- **Patch.** One line of the deformable-attention CUDA op uses an API removed in PyTorch 2.10 (`tensor.type()` in the dispatch macro), changed to `scalar_type()`; the op's own test matches the PyTorch reference (forward relative error ≈ 1e-7, numerical gradients pass).

### Results (test split, pycocotools, native GT)

| Model | Seeds | Mask | Box | fence | gantry | light | traffic | Params (M) | ms / frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mask2Former R50 (experiment 14) | 3 | 14.68 ± 0.33 | 26.0 | 6.7 | | | | | |
| **Mask DINO R50** | 3 | **16.11 ± 0.78** (16.97 / 15.45 / 15.93) | 30.9 ± 1.4 | 5.91 | 18.41 | 22.06 | 18.08 | 43.8 | 116 |
| YOLO26m-seg, best recipe | 5 | 18.94 ± 0.31 | ≈ 32.7 | 8.27 | 19.39 | 25.43 | 22.69 | 23.9 | 6.5 |
| RF-DETR-Seg Medium 1008² / 1248² | 3 | 22.23 / 24.17 | 38.5 / 40.2 | | | | | 37.6 / 39.0 | 39 / 80 |

| With the refiner on its boxes | Seeds | Detector masks | Refined | Δ |
|---|---:|---:|---:|---:|
| **Mask DINO R50** | 3 | 16.11 | **22.96 ± 1.31** (24.48 / 22.23 / 22.18) | +6.8 |
| YOLO26m-seg best recipe | 5 | 18.94 | 23.62 ± 0.39 | +4.7 |
| RF-DETR-Seg 1008² / 1248² | 3 | 22.23 / 24.17 | 25.12 / 25.81 | +2.9 / +1.6 |

**Box fusion (valid split first, the experiment 16 rule).** Adding the 3 Mask DINO seeds' boxes to the chosen set (3 × RF-DETR 1248² + 3 × 1008²) gives 28.09 valid mask against 28.01 without them: a tie, so the cheaper 6-model set stays chosen and the 9-model set was not scored on test. Three Mask DINO seeds alone, fused and refined: 25.57 valid (3 RF-DETR 1008² seeds: 27.54).

### Findings

1. **Mask DINO is the best query-based model with an R50 backbone, but not a contender: 16.11 ± 0.78**, +1.4 over Mask2Former R50 with the same recipe and data, and below the YOLO26 best recipe (18.94) and RF-DETR-Seg (22.2–24.2). Its boxes (30.9) are also well below RF-DETR's (38.5–40.2).
2. **It overfits early.** Valid mask peaks at epochs 15–20 (17.4–17.5 on every seed) and then sits at ≈ 15–16.5 for the rest of the schedule; checkpoint selection on valid takes the early peak. The seed spread on test (± 0.78) is the largest of the non-YOLO models.
3. **The refiner helps it most (+6.8)**, because its own masks are the weakest, but the result (22.96) stays below YOLO26 + refiner (23.62) and RF-DETR + refiner (25.1–25.8): after refinement only the boxes matter, and Mask DINO's are the weakest of the three.
4. **It adds nothing to box fusion** (+0.08 valid, a tie) and costs ≈ 116 ms a frame, 3× RF-DETR 1008².
5. **The non-YOLO screen is complete** for the families on the list (two-stage: PointRend; one-stage: RTMDet-Ins; query-based: Mask2Former, Mask DINO; DETR with a strong pretrained backbone: RF-DETR-Seg). The ranking agrees with the mask-resolution thesis: every model with stride-4 masks at the native frame lands at 13–16, and only input upscaling (RF-DETR at 1008–1248²) or a refiner moves beyond 19.

**Run notes.** Seed 2's training stopped at iteration 5,139 of 5,300 when the session ended. Its selected checkpoint comes from the 19 completed evaluations (best at iteration 1,060, valid 17.51); only the final evaluation at iteration 5,300 is missing, and on every seed the late evaluations score 15–16.5, so the selection would change only if that one evaluation exceeded 17.51. This is recorded in its `eval_native.json`. No NaN or non-finite steps on any seed.

---

## Route-grouped cross-validation of RF-DETR + refiner (experiment 19)

Do the RF-DETR-Seg and refiner gains of experiments 14–17 hold on routes the models never saw, and does intensity still matter in that pipeline? Same 5 route folds as experiment 10 (`build_cv_splits.py`), seed 0.

### Setup

- **Per fold:** RF-DETR-Seg Medium at 1248² (square resize, batch 2 × accumulation 8, as experiment 17) and a refiner (width 32, 3,000 steps), both trained on the fold's training routes only (`rfdetr/train.py --cv-fold k`, `train_refiner.py --cv-fold k`). Both are scored on the held-out routes. Job list: `experiments/19_route_cv_rfdetr.py`.
- **Range-only control (RRR):** the same pipeline on `RRR` frames. The refiner then sees range twice instead of intensity and range.
- **YOLO26 reference:** experiment 10's yolo26m-seg best-recipe fold runs (seed 0), rescored on pycocotools, with and without the fold refiners.
- **Scoring:** `cv_coco_eval.py`. pycocotools (segm, maxDets 300, native GT) on all 1,088 frames pooled out of fold. The 95% CIs come from a paired bootstrap over frames (1,000 draws): the COCO matching runs once and the AP accumulation is reweighted per draw, which reproduces `COCOeval.accumulate` exactly at unit weights.
- **Full tables:** [results/route_cv/route_cv_rfdetr.md](results/route_cv/route_cv_rfdetr.md).

### Results (out of fold, all 1,088 frames, pycocotools)

| Arm | Mask | Box | fence | gantry | light | traffic |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26 IRI | 10.55 | 22.83 | 2.61 | 10.49 | 15.41 | 13.68 |
| YOLO26 IRI + refiner | 14.85 | 22.83 | 3.01 | 16.01 | 23.32 | 17.06 |
| YOLO26 RRR + refiner | 11.66 | 22.23 | 1.16 | 17.80 | 11.82 | 15.87 |
| RF-DETR IRI | 15.44 | 28.00 | 4.60 | 20.22 | 21.26 | 15.69 |
| RF-DETR IRI + refiner | 16.35 | 28.00 | 4.28 | 18.08 | 24.55 | 18.49 |
| **RF-DETR IRI + class-gated refiner** (follow-up below) | **16.87** | 28.00 | 4.52 | 19.93 | 24.55 | 18.49 |
| RF-DETR RRR | 15.14 | 28.36 | 0.75 | 23.54 | 18.74 | 17.53 |
| RF-DETR RRR + refiner | 12.55 | 28.36 | 0.94 | 20.22 | 11.99 | 17.05 |

| A − B | Out of fold, mask Δ [95% CI] | Same Δ on the released test split |
|---|---|---|
| RF-DETR + refiner − YOLO26 + refiner | **+1.50 [+0.94, +1.99]** | +2.19 (25.81 vs 23.62) |
| RF-DETR − YOLO26, own masks | +4.90 [+4.26, +5.44] (box +5.2) | +5.23 (24.17 vs 18.94) |
| Refiner on RF-DETR | +0.91 [+0.57, +1.27] | +1.64 |
| Refiner on YOLO26 | +4.30 [+3.93, +4.70] | +4.68 |
| Intensity, RF-DETR (IRI − RRR) | +0.30 [−0.25, +0.85]; fence_pole +3.85 [+2.82, +4.99] | not run |
| Intensity, RF-DETR + refiner | +3.80 [+3.17, +4.37]; light_pole +12.57 | not run |
| Intensity, YOLO26 + refiner | +3.19 [+2.61, +3.79]; light_pole +11.50 | not run |

Per fold, mask (held-out routes):

| Arm | 0: Hava_E18 | 1: vt7 | 2: University-tuira-isko | 3: x200go + isko-university | 4: vt22 + Knuutilanranta |
|---|---:|---:|---:|---:|---:|
| YOLO26 IRI + refiner | 22.03 | 3.52 | 21.50 | 20.45 | 20.99 |
| RF-DETR IRI | 28.37 | 5.95 | 19.31 | 19.10 | 28.11 |
| RF-DETR IRI + refiner | 25.36 | 5.35 | 23.34 | 20.63 | 27.09 |
| RF-DETR RRR | 24.91 | 5.46 | 20.70 | 21.91 | 17.19 |

### Findings

1. **The model ranking survives route shift.** Out of fold, RF-DETR-Seg beats the YOLO26 best recipe by +4.9 on its own masks and by +1.5 with the refiner on both. Both CIs exclude 0, and RF-DETR is ahead on every class. RF-DETR + refiner (16.35) is the best cross-route pipeline, against 10.55 for the YOLO26 recipe (11.10 native, experiment 10).
2. **The refiner's gain on RF-DETR shrinks and becomes route-dependent.** Pooled it is +0.91 (vs +1.64 on the released split). It helps on folds 2 and 3 (+4.0, +1.5) and hurts on folds 0, 1 and 4 (−3.0, −0.6, −1.0) and on gantry signs (−2.1). On YOLO26 the refiner's gain stays large (+4.3) and positive on every fold. The refiner fixes coarse masks robustly; with RF-DETR's better masks, how much it adds depends on the route.
3. **Intensity matters for fence poles in RF-DETR too.** Detector only, IRI − RRR is +0.30 overall (n.s.), but +3.85 on fence_pole. Fold 4's fence-pole AP is 35.0 with intensity and 0.0 without. Range does better on gantry signs (−3.3) and traffic poles (−1.8). This is the same class trade-off as YOLO26 (experiments 09–11).
4. **The refiner needs intensity.** A refiner that sees only range lowers light_pole from 18.7 to 12.0 and the overall score from 15.14 to 12.55, below the detector's own masks. The YOLO26 range-only refiner behaves the same way (light_pole 13.6 → 11.8). With intensity the refiner adds +3.3 (RF-DETR) and +7.9 (YOLO26) on light poles. Intensity is therefore not just a fence-pole cue: the crop refiner relies on it to delineate light-pole shafts.
5. **Route shift remains the dominant gap.** The best pipeline drops from 25.81 (released split) to 16.35 out of fold, and route vt7 scores about 3.5–6 for every arm. The released-split values in the table are other test frames and seeds, so the drop is indicative, not paired.

**Caveats.** One seed. On the released split RF-DETR 1248² varies by ± 0.25 between seeds, and experiment 11 found per-fold scores moving by up to 3.4 between YOLO seeds. The CIs cover frame sampling, not training variance. The bootstrap resamples frames, not routes, so with 5 folds the per-fold rows are the only route-level evidence. Seeds 1–2 would take ≈ 3.5 h per fold run.

### Follow-up: where the route shift comes from

From [results/diagnostics/route_shift.md](results/diagnostics/route_shift.md) (`route_diagnostics.py`, no training):

| Held-out route (fold) | Box AP (RF-DETR) | Recall, fence | Recall, light | Recall, traffic | Missed fence poles: h × w, range |
|---|---:|---:|---:|---:|---|
| Hava_E18 (0) | 37.9 | 0.16 | 0.93 | 0.52 | 11 × 5 px, far (181) |
| vt7 (1) | 11.4 | 0.19 | 0.51 | 0.11 | 24 × 6 px, near (89) |
| alakylantie (2) / x200go + isko (3) | 38.3 / 36.5 | – | 0.79 / 0.82 | 0.63 / 0.57 | – |
| vt22 + Knuutilanranta (4) | 40.0 | 0.64 | 0.89 | 0.42 | 11 × 5 px |

Recall here is the share of instances with a detection of score ≥ 0.3 at box IoU ≥ 0.5. Class-agnostic recall is no higher, so the misses are not class confusion.

1. **vt7 is a detection failure, not a mask failure.** Box AP is 11.4 against 36–40 on every other route, and every class is missed: light poles 0.51, traffic poles 0.11, gantry signs 0.29.
2. **Fence poles are missed on the two routes that hold 95% of them.** Recall is 0.16 on Hava_E18 and 0.19 on vt7. The two routes' fence poles look different: far and tiny on Hava_E18, near and carrying wires in front of vegetation on vt7. Each fold therefore trains on fence poles unlike the ones it is tested on. Renders of vt7 also show near poles labelled only along their upper part.
3. **Intensity calibration does not explain it.** Valid-pixel intensity differs strongly between routes (median 45–50 on x200go and alakylantie, 112 on vt22, ≈ 150 elsewhere). However, the two low-intensity routes score normally, and vt7 matches Hava_E18 and Knuutilanranta on every input statistic, both in the frame and inside the fence-pole masks. Per-route intensity normalisation is therefore not supported as the main remedy. More varied fence-pole and vt7-like training routes, and a check of the vt7 labels, are.

### Follow-up: a class-gated refiner

The refiner lowers gantry-sign masks on held-out routes (−2.1). The gate keeps, per class, the refined masks or the detector's own, whichever scores higher on the **valid** split. On the route folds this is each fold's valid split, from its training routes (`rfdetr/train.py --cv-fold k --score-split valid`). On the released split it is the released valid split (`gate_eval.py`). Detections are identical in every variant.

| | Own masks | Refine all classes | Class-gated |
|---|---:|---:|---:|
| Out of fold, RF-DETR IRI (seed 0) | 15.44 | 16.35 | **16.87** |
| Released test, RF-DETR 1248² (3 seeds) | 24.17 ± 0.25 | 25.81 ± 0.63 | **26.23 ± 0.51** |

- **Out of fold:** gated − refine all = +0.52 [+0.28, +0.74]; gated − own masks = +1.43 [+1.18, +1.69]. The gate beats the detector's own masks on 4 of 5 folds (vt7 is the exception: 5.42 vs 5.95). Valid chose "refine all but gantry signs" on 4 folds; on vt7's fold it chose "all but fence poles".
- **Released split:** valid chose "all but gantry signs" on every seed. The gate is ahead of refining every class on every seed (+0.71, +0.48, +0.06), and gantry signs keep the detector's 28.24 instead of 26.58 ([results/refiner/refiner_gate_r1248.md](results/refiner/refiner_gate_r1248.md)).
- **What it costs:** nothing at test time; it saves the refiner's work on gantry boxes. It applies only to detectors with their own masks, so it does not carry over directly to the box-fusion pipeline (26.85), whose fused boxes have no detector masks.

**Run notes.** The first launch ran out of memory at batch 16; all ten runs were relaunched at batch 2 × accumulation 8 (experiment 17's setting). The failed logs are in `fusion/logs/failed/`. All ten runs then finished normally. The YOLO RRR fold 3 uses its bf16 rerun, as in experiment 10.

## Metrics, cost, label audit and the IVCNZ baselines at the native frame (experiment 20)

The P1 items of [ROADMAP.md](ROADMAP.md): what the main pipelines score beyond COCO mAP50-95, what 1-px label noise costs, the cost table, where the best detector still fails on the released split, an aid for auditing the vt7 labels, and the IVCNZ 2026 baselines re-scored at the native frame. Figures for all of it are in [figures/](figures/) (`figures.py`).

### Metrics beyond mAP50-95, and the label-noise ceiling

From [results/metrics/metrics.md](results/metrics/metrics.md) (`metrics_eval.py`; test split, pycocotools on the shared native ground truth; the mAP50-95 column reproduces every earlier number exactly). *Loose* is AP over IoU 0.25:0.50; *1-px tolerant* dilates predicted and ground-truth masks by 1 px (3×3) before the IoU.

| Pipeline | Seeds | mAP50-95 | mAP50 | Loose | 1-px tolerant |
|---|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px (close to the IVCNZ recipe) | 3 | 4.29 ± 0.31 | 18.57 ± 0.35 | 36.91 ± 1.54 | 10.84 ± 0.77 |
| YOLO26m-seg best recipe | 5 | 18.94 ± 0.31 | 53.43 ± 0.49 | 62.63 ± 0.71 | 30.17 ± 0.31 |
| + refiner | 5 | 23.62 ± 0.39 | 57.00 ± 0.88 | 64.24 ± 0.85 | 33.95 ± 0.46 |
| RF-DETR-Seg Medium 1248² | 3 | 24.17 ± 0.25 | 59.42 ± 1.59 | 67.39 ± 1.26 | 35.87 ± 0.52 |
| + class-gated refiner | 3 | 26.23 ± 0.51 | 61.48 ± 1.21 | 68.44 ± 1.08 | 37.37 ± 0.63 |
| Box fusion RF-DETR 1248² + 1008², refiner | 1 | 26.85 | 64.16 | 71.40 | 38.55 |

The ground truth itself, used as predictions with score 1:

| Ground truth … | mAP50-95 | mAP50 | Loose | 1-px tolerant | fence | gantry | light | traffic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| moved 1 px right | 27.32 | 71.41 | 85.88 | 54.47 | 8.82 | 54.38 | 14.20 | 31.87 |
| grown by 1 px | 13.17 | 59.36 | 85.36 | 36.11 | 5.23 | 23.48 | 7.59 | 16.39 |

1. **A one-pixel annotation offset scores 27.3 mAP50-95, the level of the best pipeline (26.85).** Perfect masks drawn one pixel wider score 13.2. On these objects COCO mAP50-95 mostly measures single-pixel boundary agreement, and fence and light poles (8.8 and 14.2 after a 1-px shift) are where it saturates first. The absolute numbers in this file should be read against that ceiling, not against 100.
2. **The ranking is the same under every metric.** Each step of the ladder gains under all four metrics. From the YOLO best recipe to box fusion, the relative gain is +14% at loose IoU (62.6 → 71.4) against +42% on mAP50-95 (18.9 → 26.9): the later steps mostly sharpen masks of poles that were already found.
3. **At loose IoU the best pipeline is at 71.4**, against 85.9 for the shifted ground truth: what remains there is detection (missed poles), the subject of the next subsection.

### Where the best detector still fails on the released split

From [results/diagnostics/route_shift.md](results/diagnostics/route_shift.md), new section (RF-DETR-Seg 1248² seed 0, trained on the released split; recall = share of instances with a detection of score ≥ 0.3 at box IoU ≥ 0.5):

| Class | Test instances | Recall | Of the test instances on vt7 | Recall on vt7 | Recall elsewhere |
|---|---:|---:|---:|---:|---:|
| fence_pole | 95 | 0.46 | 70 | 0.40 | 0.64 |
| gantry_sign_pole | 78 | 0.73 | 12 | 0.17 | 0.83 |
| light_pole | 314 | 0.87 | 51 | 0.73 | 0.90 |
| traffic_pole | 124 | 0.69 | 18 | 0.39 | 0.74 |

**vt7 is the weak route even when the model has trained on it.** Three quarters of the test fence poles are vt7's, and it misses 10 of 12 gantry poles there against 0.83 recall elsewhere. Missed fence poles are 17 × 6 px at a near range. Together with the out-of-fold result (vt7 box AP 11.4), this makes vt7 the first place to check the labels.

### Label audit aid

`label_audit.py` lists, for every frame of every held-out route, the confident (score ≥ 0.5) out-of-fold detections that disagree with the labels: *unlabeled* (no label overlaps, box IoU < 0.1) and *partial* (matched, but more than 1.5× the label's height). Per 100 frames ([results/diagnostics/label_audit.md](results/diagnostics/label_audit.md)):

| Route | Frames | Unlabeled | Partial |
|---|---:|---:|---:|
| Hava_E18 | 300 | 16.0 | 5.0 |
| Knuutilanranta | 59 | 18.6 | 3.4 |
| vt22 | 132 | 39.4 | 12.1 |
| vt7 | 207 | 39.6 | 8.2 |
| alakylantie/University-tuira-isko | 217 | 61.8 | 28.6 |
| alakylantie/isko-university | 41 | 102.4 | 22.0 |
| x200go | 132 | 109.1 | 28.0 |

vt7 does **not** stand out by these counts: its problem is missed labelled poles, not confident detections of unlabelled ones. Either kind of disagreement can be a model error or a label error, so the counts do not decide; the review sheets (`results/diagnostics/label_audit_vt7/sheet_NN.png`, 26 sheets, 70 of 207 frames flagged, most disagreements first) are for a person to check, together with the vt7 misses. No label has been changed.

### Cost

From [results/baselines/cost.md](results/baselines/cost.md) (`cost_eval.py`; GFLOPs per forward pass at the prediction input size, `grid_sample` not counted; latency batch 1, fp32; training on one RTX 6000 Ada):

| Component | Input | Params (M) | GFLOPs | ms / frame | Training (h) | Training memory (GB) |
|---|---|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px (IVCNZ recipe) | 640×96 | 23.5 | 18.2 | — | 0.31 | 10.8 |
| YOLO26m-seg stock head, IRI, 1024 px, mask_ratio 2 | 1024×128 | 23.5 | 38.8 | 6.2 | 1.02 | 34.3 |
| YOLO26m-seg best recipe (P2 head, box-cropped loss) | 1024×128 | 23.9 | 51.8 | 6.5 | 2.46 | 35.9 |
| Crop refiner (per 100 boxes) | 100 × 96×96 | 1.9 | 261.4 | 19.0 (100 boxes per frame) | 0.07 | — |
| RF-DETR-Seg Medium 1008² | 1008×1008 | 37.6 | 866.9 | 39.8 | 2.69 | — |
| RF-DETR-Seg Medium 1248² | 1248×1248 | 39.0 | 1654.1 | 80.1 | 4.13 | — |

- **The refiner is cheap in parameters but not in compute.** At 100 boxes a frame it costs 261 GFLOPs, five times the YOLO26m best recipe (52), though only 19 ms, since the 96×96 crops batch well. RF-DETR at 1248² costs 1,654 GFLOPs and 80 ms.
- **The YOLO mask-head changes cost +13 GFLOPs (39 → 52) and +0.3 ms**, and 2.4× the training time of the stock head (2.5 h vs 1.0 h), at about the same memory (36 vs 34 GB reserved, batch 16).
- Latency is from earlier sessions (`compare_baselines.py`, `refine_eval.py`); training times are wall-clock as logged, not controlled for a shared GPU.

### IVCNZ baselines at the native frame

The IVCNZ checkpoints were not kept, so all 15 models (n/s/m/l/x of YOLOv8, YOLO11 and YOLO26) were retrained with the IVCNZ wrapper and recipe (`scripts/train.py`, `fusion/configs/ivcnz_{intensity,range}.yaml`: stock Ultralytics defaults, 640 px, batch 16, seed 0, the released 16-bit renderings; `experiments/20_ivcnz_rescore.py`) and scored three ways on the same detections ([results/ivcnz/ivcnz_native.md](results/ivcnz/ivcnz_native.md), `ivcnz_rescore.py`):

| Rendering | Model | Paper (grid) | Retrained (grid) | Native | pycocotools | Grid / native | Box mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| intensity | yolov8n-seg | 8.09 | 9.23 | 2.05 | 2.04 | 4.51× | 19.39 |
| intensity | yolov8s-seg | 9.16 | 9.92 | 2.25 | 2.17 | 4.40× | 20.68 |
| intensity | yolov8m-seg | 10.08 | 9.67 | 3.00 | 2.85 | 3.22× | 22.91 |
| intensity | yolov8l-seg | 10.43 | 9.41 | 2.77 | 2.55 | 3.40× | 23.32 |
| intensity | yolov8x-seg | 10.30 | 9.79 | 2.87 | 2.68 | 3.41× | 23.03 |
| intensity | yolo11n-seg | 8.54 | 8.09 | 2.18 | 2.12 | 3.71× | 20.65 |
| intensity | yolo11s-seg | 8.79 | 10.17 | 2.68 | 2.61 | 3.80× | 22.22 |
| intensity | yolo11m-seg | 9.31 | 9.07 | 2.74 | 2.57 | 3.31× | 23.02 |
| intensity | yolo11l-seg | 9.75 | 9.95 | 3.10 | 2.97 | 3.21× | 23.73 |
| intensity | yolo11x-seg | 8.63 | 10.09 | 3.12 | 2.98 | 3.23× | 22.41 |
| intensity | yolo26n-seg | 7.82 | 6.21 | 1.76 | 1.72 | 3.52× | 17.76 |
| intensity | yolo26s-seg | 8.37 | 7.39 | 2.98 | 2.88 | 2.48× | 23.89 |
| intensity | yolo26m-seg | 8.16 | 8.49 | 3.61 | 3.44 | 2.35× | 26.06 |
| intensity | yolo26l-seg | 7.93 | 8.52 | 3.37 | 3.17 | 2.53× | 25.11 |
| intensity | yolo26x-seg | 8.08 | 7.57 | 1.96 | 1.95 | 3.85× | 20.65 |
| range | yolov8n-seg | 10.26 | 11.34 | 3.66 | 3.58 | 3.10× | 24.83 |
| range | yolov8s-seg | 10.10 | 11.34 | 3.34 | 3.18 | 3.39× | 25.11 |
| range | yolov8m-seg | 10.55 | 11.23 | 4.04 | 3.85 | 2.78× | 26.88 |
| range | yolov8l-seg | 10.79 | 10.50 | 3.80 | 3.61 | 2.76× | 26.51 |
| range | yolov8x-seg | 10.65 | 10.87 | 3.89 | 3.64 | 2.79× | 26.67 |
| range | yolo11n-seg | 11.16 | 11.08 | 3.34 | 3.30 | 3.32× | 23.27 |
| range | yolo11s-seg | 11.11 | 11.42 | 3.88 | 3.78 | 2.94× | 26.26 |
| range | yolo11m-seg | 10.70 | 11.48 | 3.89 | 3.65 | 2.95× | 27.51 |
| range | yolo11l-seg | 11.93 | 11.41 | 3.64 | 3.43 | 3.13× | 27.45 |
| range | yolo11x-seg | 10.97 | 10.62 | 3.52 | 3.38 | 3.02× | 25.80 |
| range | yolo26n-seg | 8.62 | 8.44 | 3.44 | 3.40 | 2.45× | 24.56 |
| range | yolo26s-seg | 9.49 | 9.90 | 4.01 | 3.87 | 2.47× | 27.60 |
| range | yolo26m-seg | 9.30 | 8.66 | 4.05 | 3.80 | 2.14× | 29.06 |
| range | yolo26l-seg | 9.10 | 8.64 | 3.89 | 3.72 | 2.22× | 29.34 |
| range | yolo26x-seg | 7.96 | 8.70 | 2.83 | 2.70 | 3.07× | 22.61 |

1. **The retraining reproduces the IVCNZ numbers on their own grid** within −1.6 to +1.5 (m variants −0.6 to +0.8), as expected for one seed of each: the IVCNZ runs used an RTX 2080 Ti and, for 7 of the 15 models, a smaller batch (8 for YOLOv8-l/x, YOLO11-l/x and YOLO26-m/l; 4 for YOLO26-x; IVCNZ Table II), while every retrain ran at batch 16. They are retrained models of the same recipe, not the paper's checkpoints; YOLO26m-seg, range, scores 8.66 on the grid against the paper's 9.30. The retrained models score no higher on average (mean +0.10 against the paper).
2. **On the native frame the IVCNZ recipe scores 1.7 to 3.9 mask mAP50-95 (pycocotools; 1.8 to 4.1 on the native scorer), not 6 to 11.** The Ultralytics grid overstates these models 2.1× to 4.5×, most for the n and s variants on intensity. The paper's best mask value (11.93, YOLO11-l, range) is on the same grid; the retrained YOLO11-l scores 3.43 at the native frame (pycocotools).
3. **The grid also changes conclusions inside the IVCNZ table.** On the grid, YOLO26 trails YOLOv8 and YOLO11 by about 2 points on both renderings (family means 7.6 vs 9.5–9.6 on intensity, 8.9 vs 11.0–11.2 on range). At the native frame the three families are level (2.6–2.8 on intensity, 3.6–3.8 on range), and YOLO26m is the best intensity model. The IVCNZ statement that YOLO26 "detects better but segments worse" does not hold at the native frame.
4. **Range beats intensity for all 15 models** (native +0.4 to +1.7; also on the grid), against 14 of 15 in the IVCNZ records.
5. Against these, the best pipeline of this work (27.66, box fusion + mask-input refiner; 26.23 single RF-DETR + gated refiner) is about 7× the best IVCNZ-recipe score on the same scorer (3.87, YOLO26-s, range).

## P2/P3 of the model paper: refiner gates, 3D evaluation, head ablations, transfer (experiments 21–22)

The P2 and P3 items of [ROADMAP.md](ROADMAP.md). GPU jobs: [experiments/21_route_cv_seed1_and_heads.py](experiments/21_route_cv_seed1_and_heads.py), [experiments/22_heads_transfer_and_fence.py](experiments/22_heads_transfer_and_fence.py), and the reruns in [experiments/22b_ttpla_batch8.py](experiments/22b_ttpla_batch8.py) (two TTPLA runs out of memory, one fp16 collapse; failed runs kept in `logs/failed/`); scoring: `score.sh` sections 21–22. All scores are computed on GPU. CPU scoring of the same checkpoints (`check_native_coco.py --device cpu`) differs by up to ±0.5 per run (fp32 CPU kernels against CUDA), so CPU numbers are for quick checks only.

### Gating the refiner per detection

[results/refiner/refiner_detgate_r1248.md](results/refiner/refiner_detgate_r1248.md) (`detgate_eval.py`). For every RF-DETR-Seg 1248² detection both masks exist, so a gate can choose per detection. Two classifiers are fitted on valid (10,243 matched detections, three seeds pooled; target: the refined mask has the higher IoU with its ground truth): a logistic regression, and gradient-boosted trees (scikit-learn defaults). Features: class, box size, score, the IoU between the two masks and their areas. Test, mask mAP50-95:

| | Own masks | Refine all | Class gate | Per-detection, logistic | Per-detection, trees | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| RF-DETR 1248², 3 seeds | 24.17 ± 0.25 | 25.81 ± 0.63 | **26.23 ± 0.51** | 25.95 ± 0.53 | 26.24 ± 0.51 | 28.70 ± 0.48 |

1. **A per-detection gate does not beat the class gate.**
   - The logistic gate loses 0.28: it refines 98–99% of detections, so it gives back gantry-sign poles (26.9 vs 28.2).
   - The trees tie (+0.01): they refine about 90% of detections and end up close to the class rule, gaining on gantry and traffic poles and losing on light poles.
   - Both choose the better mask for only 62–69% of the matched test detections.
2. **The headroom is real but not predictable from these features.** Choosing the better mask by ground truth gives 28.70, +2.5 over the class gate. The strongest cue is that the refined mask tends to win when the two masks disagree (logistic weight −0.48 on their IoU), but that is not enough. The class gate stays: it is as good and has four parameters.

### Class gate inside box fusion

[results/box_fusion/fusion_gate_q3_rf3.md](results/box_fusion/fusion_gate_q3_rf3.md) (`fusion_gate_eval.py`). The best pipeline (experiment 17) fuses six RF-DETR models' boxes and lets the refiner draw every mask. Fusing the members' own masks with the boxes (score-weighted mean, as YOLO ensembles do) gives each fused box a detector mask, so the class gate applies. The 1008² models were re-scored to save their masks (`rfdetr/train.py --score-split`; same scores as before).

| Split | Fused detector masks | Refine all (experiment 17) | Class-gated (fence, light, traffic refined) |
|---|---:|---:|---:|
| valid | 27.36 | 28.01 | 29.09 |
| test | 25.45 | 26.85 | **27.29** |

1. **The class gate inside the fusion gives 27.29, +0.44 over refining every fused box**; the classes were chosen on valid (+1.08 there). "Refine all" reproduces experiment 17 exactly.
2. **Mask averaging over six RF-DETR models alone gives 25.45**, +1.3 over a single 1248² model, without a refiner.
3. **It reaches the label-noise reference** (ground truth moved 1 px: 27.32, experiment 20). The mask-input refiner goes past it (27.66, [below](#a-refiner-that-sees-the-detector-mask)), so 27.32 is a scale for the noise, not a ceiling.

### 3D evaluation: points and pole positions

[results/metrics/eval_3d.md](results/metrics/eval_3d.md) (`eval_3d.py`). Each pixel with a return is one LiDAR point: slant range from the released `range_filtered` frames (millimetres), azimuth from the column. The per-route vertical angles are not released, so positions use the slant range in the horizontal plane. For points on the same pole this makes distances at most 1/cos(elevation) too large, so the errors are conservative.
- **Point mask AP:** pycocotools with every mask restricted to pixels with a return (IoU over points).
- **Pole position:** the median of its points.
- **Localisation AP:** same-class greedy matching within 0.5 m or 1 m, COCO-style 101-point AP.
- **F1:** detections with score ≥ 0.5.

| Pipeline | Point mask mAP50-95 | Point mAP50 | Loc. AP @0.5 m | Loc. AP @1 m | F1 @0.5 m | F1 @1 m | Median error |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px (3 seeds) | 9.53 | 30.55 | 44.91 | 53.27 | 0.452 | 0.515 | 0.17 m |
| YOLO26m-seg best recipe (5) | 25.67 | 58.28 | 57.24 | 63.95 | 0.574 | 0.603 | 0.07 m |
| + refiner (5) | 30.05 | 60.06 | 58.84 | 65.79 | 0.579 | 0.611 | 0.06 m |
| RF-DETR-Seg Medium 1248² (3) | 31.89 | 63.44 | 62.16 | 67.12 | 0.679 | 0.710 | 0.06 m |
| + class-gated refiner (3) | 33.81 | 65.05 | 61.96 | 66.94 | 0.681 | 0.709 | 0.06 m |
| Box fusion 1248² + 1008², refiner (1) | 34.33 | 67.95 | 65.62 | 71.89 | 0.703 | 0.735 | 0.06 m |
| Box fusion, class gate inside the fusion (1) | **35.08** | 67.92 | **66.46** | 70.78 | 0.705 | 0.731 | 0.06 m |

1. **Masks score higher over points than over pixels** (best pipeline 35.1 vs 27.3). No-return pixels have no 3D point, and boundary pixels are often no-return, so part of the 1-px label noise does not count in 3D. The ranking is unchanged.
2. **Pole positions are accurate once a pole is found.** Every 1024-px pipeline places its matched poles within a median 6–7 cm, against 17 cm for the 640-px stock model. Localisation AP is set by detection: the refiners move it by less than 2 points, while the detectors lift it from 45 (640-px stock) to 57–66.
3. **What remains is detection.** F1 at 1 m is 0.73 for the best pipeline: missed poles and false detections, the fence-pole and vt7 problem of experiments 19–20, not mask quality.

### Route cross-validation, second seed

[results/route_cv/route_cv_rfdetr_s1.md](results/route_cv/route_cv_rfdetr_s1.md) (`cv_coco_eval.py --seed 1`). This repeats experiment 19 with seed 1 for the RF-DETR-Seg 1248² detectors and the refiners of all five folds (IRI). The YOLO26 rows use experiment 11's seed-1 runs. The RRR arms were not repeated. Out-of-fold over all 1,088 frames, pycocotools.

| Out of fold, mask mAP50-95 | Seed 0 | Seed 1 |
|---|---:|---:|
| YOLO26 IRI | 10.55 | 11.02 |
| YOLO26 IRI + refiner | 14.85 | 14.78 |
| RF-DETR IRI | 15.44 | 15.60 |
| RF-DETR IRI + refiner | 16.35 | 16.21 |
| RF-DETR IRI + class-gated refiner | **16.87** | **16.73** |

| Paired Δ, mask [95% CI] | Seed 0 | Seed 1 |
|---|---|---|
| RF-DETR vs YOLO26, both refined | +1.50 [+0.94, +1.99] | +1.43 [+0.88, +2.03] |
| RF-DETR vs YOLO26, own masks | +4.90 [+4.26, +5.44] | +4.58 [+3.97, +5.24] |
| Class-gated refiner on RF-DETR | +1.43 [+1.18, +1.69] | +1.13 [+0.89, +1.36] |
| Gate vs refining every class | +0.52 [+0.28, +0.74] | +0.52 [+0.31, +0.74] |
| Refiner on YOLO26 | +4.30 [+3.93, +4.70] | +3.76 [+3.44, +4.12] |

1. **Every experiment-19 conclusion holds at seed 1.** All the intervals above exclude zero for both seeds, and the arm scores agree within 0.5.
2. **The class gate is stable across seeds.** At seed 1 the folds chose fence, light and traffic poles in all five folds; at seed 0 they did so in four folds, and fold 1 chose gantry instead of fence. Gantry is the class the refiner hurts (−2.1 at both seeds).
3. **The fence-pole gap between the detectors is seed-dependent.** RF-DETR's out-of-fold fence-pole score drops from 4.60 to 3.22, and its fence advantage over YOLO26 is no longer significant (+0.59 [−0.31, +1.59]). The fence class stays the weakest at either seed.

### The head on a second segmenter: RTMDet-Ins with stride-2 prototypes

`mmdet/s2_head.py`, [configs/rtmdet_ins_m_s2_iri.py](mmdet/configs/rtmdet_ins_m_s2_iri.py). Stock RTMDet-Ins-m (experiment 12) has the same failure as YOLO's stock head: 8 prototypes at stride 8 and a mask loss on ground truth subsampled every 4th pixel. It scores 4.5 mask from 30.2 box. This applies the YOLO fix to it, with the rest of RTMDet unchanged (assigner, dynamic kernels, Dice loss, schedule, the experiment-12 config):
- **Prototypes at stride 2.** The stock mask branch at stride 8 is upsampled to stride 4, adds a 1×1 lateral from the backbone's stride-4 stage (P2), and goes through a 2× transposed conv and a 3×3 conv.
- **Box-cropped full-resolution loss.** Per positive sample, the prototypes and the full-resolution ground truth are both sampled on 48×48 points inside its ground-truth box. The dynamic convs run on those points.
- **Inference.** Masks are cropped to the predicted box.

The COCO checkpoint loads into every layer except the new ones. Test split, native GT, `eval_native.py`, 3 seeds:

| RTMDet-Ins-m | Mask mAP50-95 | Mask mAP50 | Box mAP50-95 | fence | gantry | light | traffic | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock head (experiment 12) | 4.49 ± 0.26 | 17.64 | 30.22 ± 0.90 | 0.69 | 6.19 | 1.59 | 9.50 | 27.5 M |
| Stride-2 head, box-cropped loss | **12.52 ± 0.73** | 39.81 | 30.63 ± 1.35 | 2.40 | 19.30 | 9.83 | 18.53 | 28.0 M |

1. **The fix transfers: mask almost triples (+8.0; paired by seed +8.5, +8.1, +7.5) at the same box score.** The mask-resolution diagnosis is not YOLO-specific: a second prototype segmenter has the same failure and the same cure.
2. **It does not close the gap to YOLO26 (19.0 with the same fix).** RTMDet keeps 8 prototypes (YOLO has 32), and its best valid checkpoints are early and spread out (epochs 30, 50, 80 of 100), so the schedule was not tuned for the new head. Those are the obvious next knobs; they were not tried.
3. **Latency** was 24–25 ms/frame against 16 ms for the stock head, but it was measured while the other GPU was training, so it is an upper bound; `compare_baselines.py` keeps it for the table.

### Head ablations, part 2

[results/baselines/baselines_ablations.md](results/baselines/baselines_ablations.md), [results/baselines/coco_yolo_heads2.md](results/baselines/coco_yolo_heads2.md) (`check_native_coco.py`, `compare_baselines.py`). Each arm changes one thing in the best yolo26m-seg recipe (IRI, 1024 px, mask_ratio 1, stride-2 P2 head with 32 prototypes, box-cropped loss). Test, pycocotools mask mAP50-95, 3 seeds; Δ is paired by seed against the recipe's seeds 0–2 (18.96).

| Arm | Mask | Paired Δ (per seed) | fence_pole Δ | Train h (seed 0) | ms / frame |
|---|---:|---|---:|---:|---:|
| Best recipe (seeds 0–2) | 18.96 | — | — | 2.5 | 6.5 |
| No P2 lateral (stride 2 from the stride-4 path only) | 18.47 ± 0.60 | −0.49 (−0.64, −0.93, +0.09) | −0.82 | 2.4 | 6.6 |
| + a stride-1 stage (32 channels) | 18.98 ± 0.21 | +0.02 (+0.03, +0.14, −0.12) | −0.05 | 2.9 | 6.9 |
| 16 prototypes | 18.66 ± 0.07 | −0.30 (−0.58, −0.14, −0.19) | −0.91 | 1.6 | 6.7 |
| 64 prototypes (seed 2: bf16 rerun) | 18.98 ± 0.90 | +0.01 (−0.14, +1.07, −0.89) | −0.61 | 4.0 | 6.6 |
| Stock loss on full-resolution targets (no box crop; batch 8), seed 0 | 19.32 | +0.13 (seed 0) | −0.05 | 2.1 | 6.6 |

1. **Stride 2 is the right resolution.** A stride-1 stage on top adds nothing (+0.02) and costs 17% more training time.
2. **The P2 lateral is worth about half a point** (−0.49, two seeds of three). Most of the gain over the stock head comes from the stride-2 prototypes themselves.
3. **32 prototypes is enough.** 16 loses 0.3, consistently over seeds. 64 is level on average but noisy, and trains 1.6× longer.
4. **The box-cropped loss buys memory and batch size, not accuracy.** Ultralytics' stock loss on full-resolution targets, with the stride-2 head, scores level with it (+0.13, one seed). It needs about twice the memory per frame: 31 GB at batch 8 against 32.8 GB at batch 16, at a similar 80 s/epoch. The first, stock-style version of the box-crop loss took about 300 s/epoch at 45 GB ([Box-cropped loss](#box-cropped-loss-and-full-resolution-mask-targets-report-step-3-on-the-p2-head)). So the box crop is a memory device: it keeps batch 16, and it is what makes stride-2 masks fit in heads with more positives per frame (RTMDet-Ins above).
5. **Two runs failed and were handled as before.** 64-prototype seed 2 collapsed silently under fp16 (validation NaN from epoch 6; 10.45) and was rerun in bf16. The table uses the rerun (`experiments/22b_ttpla_batch8.py`).

### Fence-pole oversampling

Same table, `train_fused.py --fence-oversample 3`. The 158 training frames that contain a fence pole appear three times per epoch (1,186 frames instead of 870). Epochs are scaled by 870/1,186, so the number of optimiser steps is unchanged. It is the route-shift remedy that needs no new data.

| Arm | Mask | Paired Δ (per seed) | fence_pole | fence_pole Δ (per seed) |
|---|---:|---|---:|---|
| Best recipe (seeds 0–2) | 18.96 | — | 8.55 | — |
| Fence-pole frames ×3 | 18.15 ± 0.53 | −0.81 (−1.65, −0.31, −0.47) | 7.17 | −1.38 (−1.65, −0.64, −1.84) |

1. **Oversampling lowers the fence-pole score it was meant to raise, on every seed.** The other classes move by less than ±0.8.
2. **This fits the route-shift diagnosis** (experiment 19). 70 of the 95 test fence poles are on vt7, whose fence poles look unlike the training routes'. Weighting the training routes' fence poles more makes the model fit them more closely, not generalise to vt7. The fence gap needs data from more routes, not resampling.

### RF-DETR-Seg at 1488²

Same table. RF-DETR-Seg Medium, stock square resize, 1488² (divisible by its 24-px window), seed 0, batch 1 × gradient accumulation 16 (1248² used 2 × 8).

| RF-DETR-Seg Medium, seed 0 | Mask | Box | ms / frame | Train h |
|---|---:|---:|---:|---:|
| 1248² | 23.91 | 39.79 | 80 | 3.5 |
| 1488² | 24.62 | 39.93 | 157 | 6.1 |

**Upscaling has nearly saturated.** Going from 1008² to 1248² gave +1.9 (3 seeds). 1488² adds +0.7 at seed 0 (one seed; the 1248² seeds spread ±0.25), with the same box score, for twice the latency and 1.7× the training time. 1248² stays the operating point. A second 1488² seed was not run.

### A refiner that sees the detector mask

[results/refiner/refiner_gate_r1248_mi.md](results/refiner/refiner_gate_r1248_mi.md), [results/box_fusion/fusion_gate_q3_rf3_mi.md](results/box_fusion/fusion_gate_q3_rf3_mi.md) (`train_refiner.py --mask-input`, `gate_eval.py`, `fusion_gate_eval.py`). The refiner so far sees only the frame and the box; at test time it redraws the mask from scratch, which is why it hurts gantry-sign poles and needs the class gate. Here the detector's own mask is a fifth input channel (cropped like the ground truth).

The training masks must be as imperfect as test-time masks, so they cannot come from a detector that trained on the same frames. They come from five out-of-fold RF-DETR-Seg 1248² models (`build_oof_splits.py`: the 870 training frames in 5 random folds; each model trains on 696 frames and predicts the other 174; mask 21.7–24.5 on their held-out frames, against 24.2 on test). Each refiner training box gets the same-class out-of-fold detection with the highest box IoU (≥ 0.5), or an empty mask. Valid uses fold 0's predictions on the released valid split. No test frame is involved. Otherwise the recipe is the experiment-16 refiner (width 32, 3,000 steps, seed 0), and it trains in 4 minutes.

Test, pycocotools mask mAP50-95, the same detections in every column:

| RF-DETR-Seg 1248², 3 seeds | Own masks | Refiner, refine all | Refiner, class gate | Mask-input refiner, refine all |
|---|---:|---:|---:|---:|
| Mean ± sd | 24.17 ± 0.25 | 25.81 ± 0.63 | 26.23 ± 0.51 | **26.46 ± 0.50** |
| fence_pole | 10.92 | 11.88 | 11.88 | 11.80 |
| gantry_sign_pole | 28.24 | 26.58 | 28.24 | **29.30** |
| light_pole | 31.67 | 35.47 | 35.47 | 35.55 |
| traffic_pole | 25.85 | 29.33 | 29.33 | 29.20 |

| Box fusion (1248² + 1008², 3 seeds each), test | Fused detector masks | Refiner, refine all (exp. 17) | Refiner, class gate | Mask-input refiner |
|---|---:|---:|---:|---:|
| Mask mAP50-95 | 25.45 | 26.85 | 27.29 | **27.66** |

1. **With the detector mask as input, the refiner improves every class, so the gate is no longer needed.** Valid chooses to refine all four classes on every seed. Gantry-sign poles go from −1.7 (refine all) to +1.1 over the detector's own masks.
2. **It beats the class-gated refiner on every seed** (+0.21, +0.20, +0.29) and refining all with the plain refiner by +0.65.
3. **In box fusion it gives 27.66, the new best**, +0.37 over the class-gated fusion. The fused detector masks are the extra input; no member was retrained. This is above the label-noise reference of 27.32 (experiment 20).
4. **Caveats.** One refiner seed, and the out-of-fold detectors are seed 0 only. The 3D table above still uses the class-gated fusion.

#### Three refiner seeds (experiment 24)

Seeds 1 and 2 of the same refiner ([experiments/24_mask_input_refiner_seeds.py](experiments/24_mask_input_refiner_seeds.py); score.sh 24: [refiner_gate_r1248_mi_s1](results/refiner/refiner_gate_r1248_mi_s1.md), [_s2](results/refiner/refiner_gate_r1248_mi_s2.md), [fusion_gate_q3_rf3_mi_s1](results/box_fusion/fusion_gate_q3_rf3_mi_s1.md), [_s2](results/box_fusion/fusion_gate_q3_rf3_mi_s2.md)). Test, pycocotools mask mAP50-95, refine all:

| Refiner seed | RF-DETR 1248², mean of 3 detector seeds | Box fusion |
|---|---:|---:|
| 0 (experiment 22) | 26.46 ± 0.50 | 27.66 |
| 1 | 26.68 ± 0.54 | 28.09 |
| 2 | 26.82 ± 0.53 | 28.02 |
| **Mean ± sd over refiner seeds** | **26.65 ± 0.48** (9 detector × refiner pairs) | **27.92 ± 0.23** |

1. **The best pipeline is 27.92 ± 0.23 over three refiner seeds.** Seed 0, reported first, was the lowest of the three. All three are above the label-noise reference of 27.32.
2. **Refiner seed matters less than detector seed.** The refiner-seed means spread by 0.18 (sd), the detector seeds by about 0.5.
3. Valid again chooses to refine all four classes, except on one detector seed with refiner seed 1 (gantry-sign poles left unrefined); the "refine all" column is the pipeline as designed.
4. **Still open.** The out-of-fold detectors are seed 0 only, the pipeline is not route-cross-validated, and the 3D table uses the class-gated fusion.

### A second dataset: TTPLA

[results/ttpla/ttpla.md](results/ttpla/ttpla.md) (`build_ttpla.py`, `ttpla_eval.py`). TTPLA (Abdelfattah et al., ACCV 2020; Apache-2.0) is aerial RGB of power lines and towers: 1,234 images in the authors' split (905 / 109 / 220), resized to 1024×576. Classes: cable, tower_lattice, tower_tucohy, tower_wooden (void regions dropped, as the authors' preparation does). Cables are about 3 px thick at this size and fill about 5% of their box, the thin-instance case of PoleSight. yolo26m-seg at 1024 px, same training settings as PoleSight. Two arms, 3 seeds each: the stock head at mask_ratio 2 (the stronger stock setting on PoleSight) and the PoleSight recipe. Test (220 images), pycocotools on native 1024×576 masks.

| Arm | Grid mask (Ultralytics) | Mask mAP50-95 | Mask mAP50 | 1-px tolerant | Box (grid) | cable | tower_wooden |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock head, mask_ratio 2 | 38.98 ± 1.28 | **36.15 ± 1.11** | 63.55 | 42.05 | 54.34 | 14.91 | 20.03 |
| Stride-2 P2 head, mask_ratio 1, box-cropped loss | 31.19 ± 0.72 | 35.42 ± 0.97 | 61.18 | 40.92 | 54.62 | 13.14 | 17.49 |
| Paired Δ, range over 3 seed pairs | −7.79 [−9.13, −6.76] | −0.74 [−1.94, −0.02] | −2.37 | −1.13 | +0.28 | −1.77 | −2.54 |

1. **The recipe does not transfer to TTPLA: it is 0.7 lower, and lower on cables (−1.8) on every seed.** Box scores are level, so the difference is in the masks.
2. **The grid score misleads here too, in the same direction as on PoleSight**: −7.8 on Ultralytics' grid against −0.7 at the native frame.
3. **Why it fails on TTPLA but works on PoleSight (hypothesis, not tested).**
   - **The frames are taller.** At 576 rows, the stock head's stride-4 prototypes already have 144 rows; a PoleSight frame gets 32. The coarse-grid failure the recipe fixes is smaller to begin with.
   - **The box-cropped loss samples 48×48 points inside each ground-truth box.** A pole's box is small, so on PoleSight that grid is finer than a pixel. A cable's box can span most of the frame, so each grid cell covers about 20 px, and the 3-px cable is averaged away in the loss target.
   - Part 2 above found that on PoleSight the stock loss on full-resolution targets does as well as the box crop. So the natural next arm on TTPLA is the stride-2 head with the stock loss. It was not run.
4. **Training cost.** The recipe took 4.6–4.7 h per seed against 1.2 h for the stock head, and at batch 16 it ran out of memory at epoch 67 on two of three seeds. Seeds 0 and 2 were rerun at batch 8 (`experiments/22b_ttpla_batch8.py`; same optimiser steps), and seed 1 is the batch-16 run.

## Channel order: IRI or RIR (experiment 23)

The early-fusion input `[I, R, I]` fills the third slot of the COCO-pretrained 3-channel stem with intensity, so range, the stronger single modality, gets one slot of three. `[R, I, R]` is the control: same encoding, same information, range in two slots. Both layouts read the same in BGR and RGB. Best YOLO26m-seg recipe (1024 px, `mask_ratio` 1, stride-2 P2 head, box-cropped loss), 3 seeds, paired with the `IRI` and `RRR` runs of experiment 09 ([experiments/23_rir_channel_order.py](experiments/23_rir_channel_order.py); score.sh 23: [results/mask_head/channel_order_yolo26m-seg.md](results/mask_head/channel_order_yolo26m-seg.md), [results/mask_head/coco_channel_order.md](results/mask_head/coco_channel_order.md)).

`RIR` seed 1 collapsed under fp16 AMP (NaN from epoch 19 on; kept in `logs/failed/fp16_collapsed_*`) and was rerun in bf16, as the collapsed runs of experiments 10–12 and 22b. `oracle_eval.py` cannot substitute a renamed seed, so the paired comparison uses seeds 0 and 2 and all three seeds are scored per run.

| Layout | Native mask, 3 seeds | pycocotools, 3 seeds | Per seed (native) |
|---|---:|---:|---|
| `IRI` [I, R, I] | **19.46 ± 0.23** | 18.96 | 19.71, 19.26, 19.41 |
| `RIR` [R, I, R] | 18.84 ± 0.73 | 18.38 | 19.63, 18.69 (bf16), 18.19 |
| `RRR` range only | 18.78 ± 0.17 | 18.23 | 18.75, 18.63, 18.96 |

Paired over the test frames, seeds 0 and 2: `RIR − IRI` = −0.65 [−1.60, +0.29]; `RRR − IRI` = −0.70 [−2.26, +0.82].

1. **The channel order makes no measurable difference.** `RIR` is 0.62 below `IRI` on the seed means and the paired interval includes 0. Giving range two slots does not help; `IRI` stays the default.
2. **`RIR` sits at the level of range only** (18.84 against 18.78) and has the largest seed spread. Per class it keeps part of intensity's fence-pole gain (7.69 against 5.28 for `RRR` and 8.73 for `IRI`, seeds 0 and 2) but loses on traffic poles (21.20 against 23.78).
3. For the paper: "the third channel repeats intensity to reuse the pretrained three-channel stem; swapping the order (`RIR`) makes no measurable difference."

## Rerun of the collapsed ladder seed (experiment 25)

Seed 1 of yolo26m-seg `RRR-mr2@1024` (experiment 02) had an fp16 NaN epoch and scored 11.90 native, against 15.84 and 16.08 for seeds 0 and 2. It enters ladder steps 2 and 3 of [docs/improvement_ladder.md](docs/improvement_ladder.md) and the `RRR` cell of figure page 3. Rerun in bf16 ([experiments/25_rrr_mr2_seed1_bf16.py](experiments/25_rrr_mr2_seed1_bf16.py)), no NaN steps. Scored with the new `oracle_eval.py --swap`, which takes one seed of a cell from a renamed run, so the paired comparison keeps all three seeds (score.sh 25: [results/ladder_steps/](results/ladder_steps/) `step2_s1bf16`, `step3_s1bf16`, `steps12_s1bf16`).

| Native mask, yolo26m-seg, 3 seeds | fp16 seed 1 | bf16 seed 1 |
|---|---:|---:|
| `RRR-mr2@1024` | 14.61 ± 2.35 (seed 1: 11.90) | **15.60 ± 0.64** (seed 1: 14.87) |
| Step 2: `RRR-mr2` − `RRR`, both 1024 | +2.13 [+1.36, +3.00] | **+3.12 [+2.18, +4.06]** |
| Step 3: `IRI-mr2` − `RRR-mr2` | +1.99 [+0.73, +3.61] | **+1.00 [−0.13, +2.50]** |
| Steps 1 + 2: `RRR-mr2@1024` − `RRR@640` | +10.08 [+8.67, +11.75] | **+11.07 [+9.34, +12.96]** |

1. **The finer mask target is worth more than measured before** (+3.1, not +2.1), and steps 1–2 together, resolution and mask grid, give +11.1 of the 14.9-point ladder.
2. **Early fusion at the stock head is not significant overall** (+1.00, CI includes 0), as at the final recipe (+0.80, 5 seeds, experiment 09). Fence poles gain +3.4 (4.18 → 7.62), the same per-class pattern. The earlier +1.99 was the collapsed seed.

## The ladder under the IVCNZ mask scorer (experiment 26)

Could the ladder be reported on the IVCNZ paper's own scorer, so that it compares with the paper directly? No training: the same checkpoints, the test split, 3 seeds, scored three ways by [grid_ladder_eval.py](grid_ladder_eval.py) (score.sh 26: [results/ladder_steps/grid_ladder_yolo26m-seg.md](results/ladder_steps/grid_ladder_yolo26m-seg.md)). `Validator` is Ultralytics' validator on each run's own grid, which follows its input size and prototype stride, with the ground truth drawn on that grid. As first run, this column read `eval.json`; [experiment 27](#audit-of-the-grid-scorer-experiment-27) found that wrong for stride-2 runs (8.41 and 6.61), and the table and findings below are corrected. `Paper grid` is one grid for every run: the paper's 160×20 cells, with the ground truth rasterised by the 640-px loader.

| YOLO26m-seg, mask mAP50-95 | Native | Validator | Paper grid |
|---|---:|---:|---:|
| Starting point: `RRR`, 640 px | 4.53 ± 0.32 | 9.03 ± 0.38 | 9.03 ± 0.38 |
| 1: 1024 px | 12.47 ± 0.67 | 13.03 ± 0.31 | 5.20 ± 0.22 |
| 2: `mask_ratio` 2 | 15.60 ± 0.64 | 11.67 ± 0.56 | 7.01 ± 0.44 |
| 3: `IRI` | 16.60 ± 0.43 | 10.93 ± 0.33 | 6.64 ± 0.24 |
| 4: stride-2 head | 18.24 ± 0.19 | 17.82 ± 0.30 | 6.70 ± 0.65 |
| 5: `mask_ratio` 1, box-cropped loss | **19.46 ± 0.23** | **14.80 ± 0.87** | **4.66 ± 0.43** |

1. **The paper's scorer cannot rank these models.** From the starting point to the final recipe the native score rises 4.3× while the paper-grid score halves. On that one fixed grid, mask quality that is better at the native frame does not score higher. The validator column is no single ruler: its cell is 6.4, 4 or 2 px by run. This is not a comparison the method loses: a grid cell is 6.4 px wide on poles 2–4 px wide, the ground truth is the polygon drawn onto those cells, and a model trained on that grid learns the same blocks.
2. **The claim is "unreliable", not only "overstates".** The grid overstates the 640-px models 2.1–4.5× (experiment 20) and understates the final recipe about 4× (4.66 against 19.46) on the fixed grid; on the final recipe's own 2-px grid the gap is 1.3×.
3. **The direct link to the paper is the retrained recipe:** 9.30 (paper, grid) → 8.66 (retrained, grid) → 4.05 (same checkpoint, native), experiment 20. The ladder starts from that recipe on the native scorer; no comparison across scorers is made.
4. **Caveat on the paper-grid column.** A prediction finer than the grid has no defined path to it, so it has to be resampled. Resampling the prototype logits gives the column above; filling every touched cell gives 2.5 to 3.0 at the steps after the first. The 640-px row needs no resampling and reproduces `eval.json` seed by seed; forced through the resampling it gives 8.41, so the path is aligned and costs about 0.6. The 27.92 pipeline has no Ultralytics validator path and is not scored here.


## Audit of the grid scorer (experiment 27)

Does the evidence of experiment 26 hold, and is the 1-px example representative? No training: [scorer_audit.py](scorer_audit.py) (score.sh 27: [results/ladder_steps/scorer_audit.md](results/ladder_steps/scorer_audit.md)), test split.

**`eval.json` of stride-2 runs is wrong.** `YOLO(best).val()` keeps only `imgsz`, `data`, `task` and `single_cls` from the checkpoint, so the post-training validation of `train_fused.py` ran with the default `mask_ratio` 4 whatever the run trained with. A stride-2 model then predicts on a 2-px grid against 4-px ground truth resampled up onto it. Setting `mask_ratio` to 4 reproduces `eval.json` seed by seed.

| YOLO26m-seg, mask mAP50-95, same checkpoint | Cell | `eval.json` | Training `mask_ratio` | Drawn on own grid |
|---|---:|---:|---:|---:|
| Starting point: `RRR`, 640 px | 6.4 px | 9.03 ± 0.38 | 9.03 ± 0.38 | 9.03 ± 0.38 |
| 1: 1024 px | 4 px | 13.03 ± 0.31 | 13.03 ± 0.31 | 13.03 ± 0.31 |
| 2: `mask_ratio` 2 | 4 px | 11.67 ± 0.56 | 6.99 ± 0.42 | 11.67 ± 0.56 |
| 3: `IRI` | 4 px | 10.93 ± 0.33 | 6.85 ± 0.27 | 10.93 ± 0.33 |
| 4: stride-2 head | 2 px | **8.41 ± 0.18** | 17.82 ± 0.30 | **17.82 ± 0.30** |
| 5: `mask_ratio` 1, box-cropped loss | 2 px | **6.61 ± 0.26** | 12.31 ± 0.32 | **14.80 ± 0.87** |

**A perfect mask cannot be ranked on the paper's grid.** The native ground truth as the prediction, carried onto each grid and scored with pycocotools against that grid's ground truth:

| Grid | Bilinear | Area | Touch |
|---|---:|---:|---:|
| 6.4 px, the paper's | 27.17 | 10.34 | 5.59 |
| 4 px | 27.92 | 61.64 | 13.93 |
| 2 px | 26.66 | 98.99 | 70.18 |

**Every test pole moved 1 px (611 instances).** 57.0% pass IoU 0.75 on the paper's grid against 17.2% at the native frame (light poles: 51.3% against 5.7%). The mean IoU is 0.711 against 0.607.

1. **The conclusion of experiment 26 stands, on different evidence.** The fixed-grid column is not affected: it takes its ground truth from a 640-px loader. A model with no error scores 5.6 to 27.2 on that grid, depending only on resampling, around the 9.03 of the starting point.
2. **The claim is "unreliable", not "better masks score lower".** On each run's own grid the final recipe scores 14.80, above the starting point's 9.03. The validator's cell changes along the ladder, so that column is not a ranking either. One checkpoint moves between 6.61 and 14.80 by how the ground truth reaches the grid.
3. **The grid hides error, and the native frame is strict.** Both follow from the same 1-px result. On poles this thin most of mAP50-95 is decided by a pixel, which is why the label-noise reference (27.3) is reported next to the native scores.
4. **Not affected:** native and pycocotools scores, and `best.pt` selection, which uses the trainer's own `mask_ratio`. **Affected and not rerun:** `coarse` columns of stride-2 arms in the `oracle_eval.py` tables, and the stride-2 `Grid mask` of [results/ttpla/ttpla.md](results/ttpla/ttpla.md) (31.19).
