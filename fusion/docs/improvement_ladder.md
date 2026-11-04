# How the improvement over the IVCNZ baseline decomposes

What this work changed relative to the IVCNZ 2026 paper ([PoleSight_IVCNZ2026.pdf](PoleSight_IVCNZ2026.pdf)), step by step, with the controlled comparison behind each number. Written 3 Nov 2026 for the model paper and for Figure 1 (`../figures/methods.drawio`: page 1 YOLO26m-seg, page 2 RF-DETR-Seg pipeline, page 3 early fusion, page 4 scorers). Numbers: test split (109 frames), mask mAP50-95 in points. Where this file and [../RESULTS.md](../RESULTS.md) differ, RESULTS.md wins.

## 1. The reference: what the IVCNZ paper reports

From the paper (Sec. IV-B, Table II):

- Fifteen YOLO-seg models (YOLOv8, YOLO11, YOLO26; n to x), one per rendering (intensity, range), Ultralytics 8.4.19 defaults, COCO-pretrained, 100 epochs, seed 0, on one RTX 2080 Ti.
- Input: each 1024 × 128 frame letterboxed to 640 × 640 (scale 0.625), stock `mask_ratio` 4, the 16-bit renderings read by Ultralytics' loader.
- Batch 16, halved where memory required: 8 for YOLOv8-l/x, YOLO11-l/x and YOLO26-m/l; 4 for YOLO26-x.
- Masks scored by the Ultralytics validator. Best mask mAP50-95 11.93 (YOLO11-l, range), best box 29.21 (YOLO26-x, range). Range beats intensity in 14 of 15 models on mask (+1.28 mean) and 15 of 15 on box (+3.60).
- The model this work builds on, **YOLO26m-seg, range, NMS-free head: mask 9.30, box 28.40**, at batch 8.

## 2. The protocol finding: grid against native-frame scoring

The Ultralytics validator compares masks on an imgsz/4 grid (160 × 20 for this frame at 640 px), with the ground truth rasterised onto that grid. Poles are 2–4 px wide at the native frame, so the grid flatters them.

The IVCNZ checkpoints were not kept. Experiment 20 retrained all 15 with the IVCNZ wrapper and defaults, **at batch 16 for every model** (the paper halved it for 7 of the 15, including YOLO26m), and scored each checkpoint three ways on the same detections ([../results/ivcnz/ivcnz_native.md](../results/ivcnz/ivcnz_native.md)):

| YOLO26m-seg, range, NMS-free | Mask mAP50-95 |
|---|---:|
| IVCNZ paper (batch 8, RTX 2080 Ti), Ultralytics grid | 9.30 |
| Retrained (batch 16, RTX 6000 Ada), Ultralytics grid | 8.66 |
| Same retrained checkpoint, native 1024 × 128 frame | 4.05 |
| Same, pycocotools at the native frame | 3.80 |

What can be claimed:
- On the same checkpoints, the grid gives 2.1–4.5× the native score across all 15 models (1.7–3.9 native, pycocotools), and it changes the ranking of the families (on the grid YOLO26 trails by about 2 points; at the native frame the three are level).
- The ladder cannot be reported on the paper's scorer (experiment 26): native 4.53 → 19.46, but the paper's fixed 160 × 20 grid 9.03 → 4.66 (resampled logits). The grid overstates the 640-px models and understates the final one, and a perfect mask scores 5.6 to 27.2 on it depending on resampling (experiment 27), so it cannot rank them. The link to the paper is the retrained recipe, not a score of the final model on the grid.
- The retrained models are not the paper's checkpoints: grid scores differ by −1.6 to +1.5 (mean +0.1), as expected from one seed each, a different GPU and a different batch for 7 models. Say "the IVCNZ recipe, retrained", never "the IVCNZ model, re-scored".

## 3. The YOLO26m-seg line: one change at a time

Same model family as IVCNZ, native-frame scorer, 3 seeds per cell, seed-mean Δ against the previous row with a 95% paired bootstrap interval over the test frames ([../results/ladder_steps/](../results/ladder_steps/), `oracle_eval.py`; earlier rows in RESULTS.md "Resolution and mask grid", "Round 4", "YOLO26 with the stride-2 head").

| # | Change against the previous row | Cell | Native mask | Δ [95% CI] |
|---|---|---|---:|---|
| — | IVCNZ recipe retrained (1 seed; 16-bit stock loading, HSV jitter on) | — | 4.05 | — |
| 0 | Starting point of this work: range only, 640 px, stock head, `mask_ratio` 4; packed 8-bit range, no HSV jitter, 3 seeds | `RRR@640` | 4.53 ± 0.32 | +0.48 (unpaired, not a claim) |
| 1 | **Native input resolution**: 1024 px instead of 640 (scale 1.0 instead of 0.625) | `RRR@1024` | 12.47 ± 0.67 | **+7.94 [+6.64, +9.58]** |
| 2 | **Finer mask target**: `mask_ratio` 2 instead of 4 | `RRR-mr2@1024` | 15.60 ± 0.64 † | **+3.12 [+2.18, +4.06]** |
| 3 | Early fusion: `[I, R, I]` instead of `[R, R, R]` | `IRI-mr2@1024` | 16.60 ± 0.43 | +1.00 [−0.13, +2.50], n.s.; fence poles 4.18 → 7.62 |
| 4 | **Stride-2 prototype head** with a P2 lateral | `IRI-mr2-p2@1024` | 18.24 ± 0.19 | **+1.64 [+0.77, +2.28]** |
| 5 | **Full-resolution mask targets** (`mask_ratio` 1), fitted in memory by the box-cropped loss | `IRI-mr1-p2-bc@1024` | 19.46 ± 0.23 | **+1.22 [+0.30, +2.18]** |

† Seed 1 is the bf16 rerun (experiment 25, 14.87). The fp16 run had a NaN epoch and scored 11.90, which put row 2 at 14.61 ± 2.35, +2.13 [+1.36, +3.00], and row 3 at +1.99 [+0.73, +3.61]. Scored with `oracle_eval.py --swap` ([../results/ladder_steps/](../results/ladder_steps/) `*_s1bf16`).

Checks on the rows:
- **Rows 4 + 5 on 5 seeds:** best recipe − stock head (both `IRI`) = **+2.74 [+1.71, +3.43]** (YOLO11: +2.16 [+1.08, +3.34]); 19.43 ± 0.31 native, 18.94 ± 0.31 pycocotools.
- **Row 3 at the final recipe, 5 seeds:** `IRI − RRR` = +0.80 [−0.46, +2.02], not significant overall; fence poles +3.7 (4.64 → 8.31). Intensity is a per-class result, not a step of the cumulative gain.
- **Row 5 is the targets, not the loss:** the stock loss on the same full-resolution targets scores level (+0.13, one seed, batch 8; experiment 22). The box-cropped loss halves the memory, which is what lets batch 16 fit.
- **The head transfers:** the same stride-2 head lifts RTMDet-Ins-m from 4.49 to 12.52 (experiment 22).
- Rows 1 + 2 together: +11.07 [+9.34, +12.96]; rows 1–5 together: 4.53 → 19.46, 4.3× on the same scorer.

## 4. The best system: a second stage, a stronger detector, box fusion

pycocotools at the native frame (about 0.5 below the native scorer on the same masks). `IRI` input everywhere.

| Pipeline | Mask | Seeds | Δ, and what it is measured against |
|---|---:|---|---|
| YOLO26m-seg, best recipe (row 5) | 18.94 ± 0.31 | 5 | — |
| + crop refiner (U-Net, 1.9 M) | 23.62 ± 0.39 | 5 | +4.68, same detections (paired by construction) |
| RF-DETR-Seg Medium 1248², own masks | 24.17 ± 0.25 | 3 | +5.23 against the YOLO best recipe (different detector, unpaired seeds) |
| + crop refiner | 25.81 ± 0.63 | 3 | +1.64, same detections |
| + mask-input refiner (sees the detector's mask) | 26.65 ± 0.48 | 3 detector × 3 refiner | +2.48, same detections |
| Box fusion of six RF-DETR models (3 × 1248², 3 × 1008²), fused detector masks | 25.45 | 1 fusion | +1.28 against one RF-DETR model |
| **Box fusion + mask-input refiner** | **27.92 ± 0.23** | 3 refiner seeds | **+1.27** against one RF-DETR + mask-input refiner |
| Reference: ground truth moved by 1 px | 27.32 | — | label-noise scale, not a ceiling |

Points for the text:
- **The 27.92 pipeline contains neither the stride-2 head nor the box-cropped loss.** Those are contributions to prototype-based segmenters (YOLO, RTMDet-Ins) and are reported on that line. A single cumulative bar from 4.05 to 27.92 that stacks rows 1–5 with the second stage mixes two pipelines and is not a valid decomposition.
- What the best system shares with the YOLO line: an input that is not downscaled (1248², scale 1.22), `[I, R, I]` early fusion, and the refiner.
- Against the IVCNZ recipe on one scorer: 3.80 → 27.92 (pycocotools), about 7.3×. Against the paper's published 9.30, no ratio is valid: different scorer and a checkpoint that no longer exists.
- Still open: the out-of-fold detectors that train the mask-input refiner are seed 0 only; the box-fusion pipeline is not route-cross-validated (unseen routes: RF-DETR + class-gated refiner 16.87 / 16.73); the 3D table uses the class-gated fusion (27.29).

## 5. Figure 1 and its caption

The figure follows the pipeline order in panel (b), so the best system is decomposed as detector → box fusion → refiner (the experiments measured the refiner first; both orders use measured cells):

| # | Best system, pycocotools | Mask | Δ |
|---|---|---:|---|
| 1 | RF-DETR-Seg Medium 1248², `[I, R, I]`, own masks | 24.17 ± 0.25 | — (3 detector seeds) |
| 2 | Box fusion of six RF-DETR models, fused detector masks | 25.45 | +1.28 against the single-model seed mean (not paired: six models against one) |
| 3 | Mask-input refiner on the fused detections | 27.92 ± 0.23 | +2.47, same detections (3 refiner seeds) |

Draft caption:

> **Fig. 1.** (a) The YOLO26m-seg instance segmenter with the changes of this work (numbered). (b) The second stage. (c) Mask mAP50-95 on the 109 test frames; each segment is the difference to the bar before it. Top: one change at a time on YOLO26m-seg, native-frame scorer, 3 seeds, paired bootstrap 95% CIs: (1) +7.94 [6.64, 9.58], (2) +3.12 [2.18, 4.06], (3) +1.00 [−0.13, 2.50], not significant (fence poles +3.4; +0.80 [−0.46, 2.02] at the final recipe, 5 seeds), (4) +1.64 [0.77, 2.28], (5) +1.22 [0.30, 2.18]. Pipeline 2 (page 2), pycocotools (about 0.5 below the native scorer on the same masks): (2) is six models against one, (3) is paired on the same detections, 3 refiner seeds. Each pipeline numbers its own steps. The IVCNZ recipe retrained scores 4.05 on the native scorer and 3.80 with pycocotools; the IVCNZ paper's 9.30 for the same model uses Ultralytics' imgsz/4 mask grid and is not comparable.
