# Roadmap: the model paper

What the paper on the model side of PoleSight needs, what is done and what is left. The current status and how to reproduce it are in [README.md](README.md); every result is in [RESULTS.md](RESULTS.md); the literature is indexed in [docs/README.md](docs/README.md).

**Scope.** This paper follows the IVCNZ 2026 paper (PoleSight dataset, RangeGen, 15 YOLO baselines at 640 px under Ultralytics scoring; best mask 11.93) and is about the models only: how to score thin-object masks, why masks are the bottleneck, how to fix them, and how the result holds on unseen routes. The RangeGen extension (label-propagation accuracy, annotation cost, generated viewpoints) is a separate paper by a co-author and is out of scope here. Cite the IVCNZ paper; reuse its dataset description only in short form.

**Format.** Undecided: a conference paper (short or long) or a journal paper. The claims below are ordered so that a short paper can stop after claim 3; the priority list says which open items each format needs.

## Current best (test split, 109 frames, mask mAP50-95)

| Pipeline | Mask | Scorer |
|---|---:|---|
| IVCNZ recipe retrained (exp 20), m variants: YOLOv8m / YOLO11m / YOLO26m, range, 640 px | 3.85 / 3.65 / 3.80 | pycocotools (the IVCNZ grid reports 10.55 / 10.70 / 9.30); all 15 models 1.7–3.9 |
| YOLO26m-seg, `IRI`, 1024 px, stride-2 P2 head, box-cropped loss (best single YOLO, 5 seeds) | 19.43 ± 0.31 | native (18.94 pycocotools) |
| + crop refiner | 23.62 ± 0.39 | pycocotools |
| RF-DETR-Seg Medium 1248² | 24.17 ± 0.25 | pycocotools |
| + class-gated refiner | 26.23 ± 0.51 | pycocotools |
| + mask-input refiner (sees the detector mask; best single detector, exp 22) | 26.46 ± 0.50 | pycocotools |
| Box fusion of six RF-DETR models (1248², 1008²) + class-gated refiner (exp 21) | 27.29 | pycocotools |
| Box fusion + mask-input refiner (exp 22) | **27.66** | pycocotools |
| Unseen routes, RF-DETR + class-gated refiner (route CV, 1,088 frames; seeds 0 / 1) | 16.87 / 16.73 | pycocotools |

## Claims and their status

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | **Score thin-object masks at the native frame.** Ultralytics' grid overstates 640-px models 2–4.5×, understates the final recipe about 4× on the paper's fixed grid (native 4.53 → 19.46, grid 9.03 → 4.66) and scores a perfect mask 5.6 to 27.2 depending on resampling; the native scorer agrees with pycocotools | exp 02, 20, 26, 27, `check_native_coco.py` | Done, including the IVCNZ table at the native frame (exp 20) |
| 2 | **Mask resolution, not detection, sets the score.** Oracles: perfect masks on the same detections score ≈ 59; stride 2 vs 4 grid 47 vs 15 | exp 02, step 1 diagnostics | Done; figure `figures/oracles` |
| 3 | **Method: a stride-2 P2 prototype head with a box-cropped full-resolution loss (+2.2 to +2.9, two families), and a crop refiner (+4.7 YOLO, +1.6 to +2.9 RF-DETR), gated per class on valid** | exp 06–09, 15, 17, 19, 21–22 | Done, with head ablations part 2 and the mask-input refiner (exp 22), which makes the class gate unnecessary |
| 4 | **Intensity helps fence poles and the refiner, not detection overall** | exp 09–11, 19 | Done |
| 5 | **Baselines: the method against other segmenters at the same scorer**, with cost | exp 12–14, 17, 18 | Done, with `results/baselines/cost.md` (exp 20) |
| 6 | **Generalisation: route-grouped CV** keeps the ranking, but unseen routes lose ≈ 9 points; vt7 and fence poles are detection misses | exp 10–11, 19, 21 | Done for seeds 0–1 (RF-DETR and YOLO). Missing: vt7 label audit (P1). Fence oversampling does not help (exp 22) |
| 7 | **Metrics beyond COCO mAP50-95** for few-pixel-wide objects (tolerant IoU, loose IoU, label-noise ceiling) | exp 20–21, `metrics_eval.py`, `eval_3d.py` | Done: 1-px shifted ground truth scores 27.3; 3D point-mask AP and pole localisation (median 6–7 cm) |
| 8 | **Scope of the fix**: the head transfers to RTMDet-Ins (4.5 → 12.5) but the recipe does not help on TTPLA (576-row frames, −0.7) | exp 22 | Done; state as a limit: the fix is for very short frames |

## Done

- [x] **Native scoring** and its cross-check against pycocotools (exp 02, `check_native_coco.py`).
- [x] **Resolution and mask grid** (exp 02): 640 → 1024 px with `mask_ratio` 2: 3.9 → 14.7 native.
- [x] **Oracle decomposition** of the mask error: crop, grid, prototype basis, coefficients (step 1 diagnostics).
- [x] **Fusion of intensity and range** with matched controls (exp 01, 03–05, 09): early fusion `IRI` is the best level; at the best recipe IRI − RRR is +0.6 / +0.8 (n.s.), fence_pole +2.6 / +3.7. Mid fusion, Dice and `IRG` tried and dropped.
- [x] **Mask head** (exp 06–09): stride-2 P2 head and box-cropped loss, YOLO11 and YOLO26, 5 seeds; best − stock +2.16 [+1.08, +3.34] / +2.74 [+1.71, +3.43].
- [x] **Head ablations, part 1** (exp 12): stride-2 width 64 / 256 n.s.; box-crop grid 24 −0.79. Defaults kept.
- [x] **Baselines** (exp 12–14, 18): Mask R-CNN + PointRend 13.30, RTMDet-Ins-m 4.49, Mask2Former 14.68, Mask DINO 16.11, RF-DETR-Seg 1008² 22.23, 1248² 24.17; larger YOLO26 and RF-DETR XLarge do not help.
- [x] **Cost, part 1**: parameters and batch-1 latency (`results/baselines/baselines_ablations.md`).
- [x] **Refiner** (exp 15, 17): +4.7 on every YOLO seed, +1.6 on RF-DETR 1248²; box cap of 100 cuts its time by 2/3.
- [x] **Box fusion** across frameworks (exp 16–17): 26.85 chosen on valid; RF-DETR + YOLO26m + refiner 26.0 at ≈ 63 ms.
- [x] **Class-gated refiner** (exp 19): 26.23 ± 0.51 released split, 16.87 out of fold (+0.52 [+0.28, +0.74] over refining all classes).
- [x] **Route-grouped CV** (exp 10–11, 19): YOLO26 ≈ 10–11 (2 seeds), RF-DETR + refiner 16.35, +1.50 [+0.94, +1.99] over YOLO26 + refiner; range-only refiner −3.8 (light poles −6.7).
- [x] **Route-shift diagnosis** (exp 19, `route_diagnostics.py`): vt7 box AP 11 vs 36–40 elsewhere; fence-pole recall 0.16 / 0.19 on Hava_E18 / vt7; input statistics do not explain it.
- [x] **Route CV, second seed** (exp 21): repeats seed 0; RF-DETR + refiner +1.43 [+0.88, +2.03] over YOLO26 + refiner.
- [x] **Head ablations, part 2** (exp 22): stride 1 +0.02, no P2 lateral −0.49, 16 / 64 prototypes −0.30 / +0.01, stock full-resolution loss level with the box crop (it saves memory, not accuracy). Defaults kept.
- [x] **The head on RTMDet-Ins** (exp 22, `mmdet/s2_head.py`): 4.49 → 12.52 ± 0.73 at the same box score.
- [x] **Refiner follow-ups** (exp 21–22): a per-detection gate ties the class gate; the class gate inside box fusion gives 27.29; a refiner with the detector mask as input (trained on out-of-fold RF-DETR masks) gives 26.46 single model and **27.66** in box fusion.
- [x] **Fence-pole oversampling** (exp 22): lowers fence poles −1.38 (every seed). Negative.
- [x] **3D evaluation** (exp 21, `eval_3d.py`): point-mask AP 35.1 for the class-gated box fusion (27.29; the 27.66 pipeline not yet scored in 3D); matched poles within a median 6–7 cm; F1 at 1 m 0.73.
- [x] **TTPLA** (exp 22, `build_ttpla.py`, `ttpla_eval.py`): stock head 36.15, recipe 35.42 (−0.74; cables −1.8).
- [x] **RF-DETR 1488²** (exp 22): +0.7 at seed 0 for 2× latency; 1248² stays.
- [x] **Reproducibility**: pinned environments, one job list per experiment, `experiments/score.sh`, 3–5 seeds, paired bootstrap.

## Left

### P1: needed for any version (short conference paper upward)

- [ ] **Agree the framing with co-authors**: the model paper reports that the IVCNZ mask numbers (Ultralytics grid) are 2–4.5× too high on this data. State it as a finding about the standard protocol, with both numbers side by side.
- [x] **IVCNZ table on the native scorer** (exp 20, `ivcnz_rescore.py`): all 15 models retrained with the IVCNZ wrapper reproduce its grid numbers within −1.6 to +1.5 (one seed each, mean +0.1); at the native frame they score **1.7–3.9 (pycocotools)**, the grid overstating them 2.1–4.5×. At the native frame the three families are level, where the grid puts YOLO26 about 2 points behind; range beats intensity in all 15.
- [x] **Metric section** (exp 20, `metrics_eval.py`): mAP50, loose IoU and 1-px-tolerant AP for the main rows, and the label-noise ceiling: **ground truth moved 1 px scores 27.3 mAP50-95**, the level of the best pipeline (27.66, one refiner seed). Skeleton-F1 and width-binned AP not added (YAGNI).
- [ ] **vt7 label audit.** Aid done (exp 20, `label_audit.py`): 26 review sheets of vt7 with labels and confident disagreeing detections; vt7 does not stand out by confident unlabeled detections, its problem is missed labelled poles (fence recall 0.40, gantry 0.17 even on the released split). **Open: a person reviews the sheets.** Labels are shared with the dataset, so agree any fix with the co-author, release it as a dataset version, and re-score the affected rows.
- [x] **Cost table, part 2** (exp 20, `cost_eval.py`): params, GFLOPs, latency, training time (and memory for YOLO) of the main pipeline components.
- [x] **Figures** (`figures.py` → `figures/`): scoring (grid vs native), oracles, metrics with the label-noise line, route CV per fold, qualitative masks. Layout is draft quality; restyle for the venue's template.
- [x] **Per-class failure analysis** on the released split (`route_diagnostics.py`): fence recall 0.46, and 70 of 95 test fence poles are vt7's (recall 0.40 there vs 0.64 elsewhere); vt7 gantry recall 0.17.
- [ ] **Pick the venue.** Outline drafted: [docs/paper_outline.md](docs/paper_outline.md) (sections mapped to evidence, short vs long cuts).

### P2: for a long conference or journal paper

- [x] **Second seed of the RF-DETR route CV** (exp 21).
- [x] **Head ablations, part 2** (exp 22).
- [x] **The head beyond YOLO**: RTMDet-Ins with stride-2 prototypes (exp 22).
- [x] **Refiner follow-ups**: per-detection gate, gating inside box fusion, the detector mask as refiner input (exp 21–22).
- [x] **Route-shift remedy without new data**: fence-pole oversampling (exp 22), negative. Data-side remedies (more routes) depend on the co-author's RangeGen work.
- [ ] **Release.** Model card and packing script ready ([release/MODEL_CARD.md](release/MODEL_CARD.md), `release/pack.py` → `release/out/`). The card covers the mask-input refiner (27.66 pipeline); `pack.py` has built the 991 MB package in `release/out/` (git-ignored, with SHA256SUMS). Open: the upload (e.g. Zenodo), which is the authors' step. Separately, `release/sync.sh` keeps every run folder behind the tables (about 22 GB, one zip per folder, checksums in `artifacts/`) on the GitHub release `artifacts`; see [README.md](README.md#checkpoints).

### P3: only for a top journal (ISPRS, TGRS, RA-L) or a main CV venue

- [x] **A second dataset**: TTPLA (exp 22). The recipe does not transfer (−0.7). Open, if the venue needs a positive transfer: the stride-2 head with the stock full-resolution loss on TTPLA (the box crop's fixed 48×48 grid is coarse on long cable boxes; hypothesis), and the refiner on TTPLA. A LiDAR set would need range-image generation, which is the co-author's RangeGen work.
- [x] **3D evaluation** (exp 21): point-mask AP, localisation AP, F1, median error. Planar positions use slant range (row angles per route are not released).
- [x] RF-DETR Medium at 1488² (exp 22): not worth 2× latency.

### Venue fit

| Format | Needs | Rough remaining effort |
|---|---|---|
| Short conference (4–6 pages) | P1 | ≈ 1–2 weeks, little GPU time |
| Long conference (8 pages) | P1 (P2 evidence is in) | ≈ 2 weeks of writing |
| Applied journal (Remote Sensing, Sensors, IEEE Access, JSTARS) | P1 + release upload | ≈ 3–4 weeks |
| ISPRS / TGRS / RA-L | P1 + release; TTPLA is a negative transfer, so a positive second-dataset result may be asked for | ≈ 1–2 months |

## Research backlog (not needed for the paper)

The remaining gap: prototype oracle ≈ 40 and GT-mask oracle ≈ 59, against ≈ 27.7 achieved. Ordered by the [mask-head report](docs/mask_head/bottleneck_solutions_report.md).

- [ ] `rect` training at 1024×128 (the mosaic canvas is mostly padding).
- [ ] Fine-tuned SAM decoder with a high-resolution branch (ELE-SAM style); zero-shot SAM 2.1 halves the score.
- [ ] YOLO26 semantic branch: max-pool its stride-8 targets, or turn it off.
- [ ] Crop padding on the sharper heads (≈ 1 point at 1 px).
- [ ] Isotropic 2048×256 input, if memory allows.
- [ ] ~~Mid fusion on the best recipe~~: deprioritised; intensity's overall gain is not significant at the best recipe.

## Known issues to state in the paper

- fp16 AMP produces occasional NaN steps; one 640-px yolo26 `IRG` seed diverges deterministically; bf16 fixes the two-stream fine-tunes.
- Every model of this work was trained on RTX 6000 Ada GPUs; the IVCNZ paper's own numbers come from an RTX 2080 Ti at batch 8 for 7 of the 15 models. The exp 20 retrains run at batch 16 and land within −1.6 to +1.5 of the paper's grid numbers; they are the IVCNZ recipe retrained, not the paper's checkpoints ([docs/improvement_ladder.md](docs/improvement_ladder.md)).
- Absolute mask mAP50-95 is low because 1-px label noise costs ≈ 60–70 points on few-pixel-wide objects; report the tolerant and loose-IoU metrics alongside.
- Two scorers: native (`fuse_eval.py`, exp 01–11) and pycocotools (exp 12 on), ≈ 0.5 apart on the same masks. All reported scores are computed on GPU; CPU inference of the same checkpoints differs by up to ±0.5 per run.
- On TTPLA the box-cropped loss runs out of memory at batch 16 on 48 GB (many long cables per frame); batch 8 keeps the optimiser steps.
