# Intensity–range fusion experiments

Code and results for fusing the two registered PoleSight renderings, `intensity_filtered` (I) and `range_filtered` (R). It implements the plan in [docs/fusion.md](docs/fusion.md) and the ranked methods in [docs/fusion_sota.md](docs/fusion_sota.md). The literature review behind both is [docs/literature_review.md](docs/literature_review.md), with notes in [docs/research_notes/](docs/research_notes/).

**Question.** Does a model that sees both renderings beat the better single-modality model (range), under identical training, resolution and augmentation?

**Status.** Best model so far: **yolo26m-seg, early fusion `IRI`, 1024 px, stride-2 P2 prototype head, full-resolution mask targets with the box-cropped loss: 19.43 ± 0.31 native mask mAP50-95 over 5 seeds** (yolo11m-seg: 18.88 ± 0.44). **Across held-out routes (5-fold route CV, 2 seeds) every arm drops to ≈ 10–11; the mask-head gain shrinks to +0.61 / +0.74 (significant), and intensity's fence-pole gain (+1.6 to +1.8) holds**; see [Route-grouped cross-validation](#route-grouped-cross-validation-experiment-10). **A second-stage mask refiner on its boxes raises this to 23.62 ± 0.39 (pycocotools; +4.7 on every seed), and 25.58 on a 7-model ensemble's boxes; see [Mask refiner](#mask-refiner-experiment-15). The strongest single model is RF-DETR-Seg at 1008² (22.23 ± 0.43 over 3 seeds; 25.12 ± 0.26 with the refiner); see [Model screen](#model-screen-experiments-1314). Fusing RF-DETR and YOLO boxes before the refiner gives the best result, 26.83 (26.06 from just two models); see [Cross-framework box fusion](#cross-framework-box-fusion-experiment-16). RF-DETR-Seg at 1248² raises the single model to 24.17 ± 0.25 (25.81 with the refiner); a larger RF-DETR does not help; see [RF-DETR scale](#rf-detr-scale-model-size-vs-input-resolution-experiment-17).** **On the same pycocotools scorer it beats Mask R-CNN + PointRend (13.3) and RTMDet-Ins-m (4.5) at under half their latency, and the head's default width and box-crop grid hold up under ablation**; see [Baselines and ablations](#baselines-and-ablations-experiment-12). At the best recipe on the released split, the intensity channel's overall gain over range only is not significant (+0.6 / +0.8); it still helps fence poles (see [Five seeds, fusion at the best recipe](#five-seeds-fusion-at-the-best-recipe-metric-check-experiment-09)). The 640-px range-only baseline (mask_ratio 4) scores 3.9 on the same native metric; see [YOLO26 with the stride-2 head](#yolo26-with-the-stride-2-head-experiment-08). Every experiment is reproducible from [experiments/](experiments/) and [Reproduce](#reproduce). What a paper still needs, and the research backlog: [ROADMAP.md](ROADMAP.md). The sections below are in chronological order. The first ones (640 px, Ultralytics' coarse mask grid) are kept as run, and later sections say where they are superseded. Earlier status: Complete for `yolo11m-seg` at 640 px, 3 seeds: Stage 1 (single-modality controls, early fusion, late fusion) and Stage 2 (two-stream mid fusion and its control). Full tables with bootstrap intervals: [results/results_yolo11m-seg_640.md](results/results_yolo11m-seg_640.md) (numbers in [.json](results/results_yolo11m-seg_640.json)). Not yet run: native 1024 px, other model scales. **The same ladder was re-run with `yolo26m-seg`** (see [YOLO26m-seg vs YOLO11m-seg](#yolo26m-seg-vs-yolo11m-seg); tables in [results/compare_640.md](results/compare_640.md)). **A second-pass analysis, [ANALYSIS.md](ANALYSIS.md), qualifies findings 1–2 below** (the mid-vs-early ranking depends on the mask scoring grid; `fence_pole` is confounded with one route) and ranks the next steps.

## Model

All arms use **YOLO11m-seg** (Ultralytics 8.4.19), initialised from the COCO checkpoint `yolo11m-seg.pt`: 22.4 M parameters, 112.9 GFLOPs at 640 px. The two-stream model has 34.3 M parameters. One model scale was chosen for the whole ladder, for speed, as `fusion.md` §4 recommends; it is not claimed to be the best scale.

Training recipe = the published baseline (`configs/train_default.yaml`): 100 epochs, batch 16, `optimizer=auto` (AdamW), stock augmentation, `deterministic=True`, 640 px, `cache=True`. Changes, applied to every arm including the controls:

| Change | Why |
|---|---|
| Data read from packed 8-bit PNGs (`build_fusion_data.py`) | Stock loading reads the 16-bit PNGs with `IMREAD_COLOR`, collapsing them to ~167 levels in three identical channels |
| `hsv_h = hsv_s = hsv_v = 0` | On packed input HSV jitter remixes the modalities per sample ([fusion_sota.md §1.3](docs/fusion_sota.md)) |
| Seeds 0, 1, 2 | One seed per cell cannot resolve gains below ~1 point |

Pretrained weights are used as they are; no 4-channel input is used, so the stem initialisation problem in fusion_sota.md §1.2 does not arise.

## Methods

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

## Evaluation

- **One scorer.** `fuse_eval.py` scores every row, single, early, late and mid, through Ultralytics' own validator pieces (dataloader, NMS, mask IoU, matching) and keeps per-image TP matrices. Checked against `model.val`: identical to four decimals for single models (5.3372 / 15.986) and for the two-stream checkpoint (10.247); fusing a model with itself returns it for both WBF and NMS.
- **Split and metric.** The 109 test frames, mask mAP50-95 (box mAP and per-class alongside), the same split and metric as `results/`.
- **Statistics.** Mean ± std over seeds. Headline comparisons use a paired bootstrap over the test frames: one resample of the 109 frames is scored for every seed of both arms, and the statistic is the seed-mean difference. The interval covers test-set sampling; training variance is the seed spread.
- **Controls.** `III`/`RRR` at the same encoding; same-modality late ensembles (`R+R`, `I+I`, different seeds); `MIDRR`.

## Files

The code is split into shared modules (data, models, losses, scoring) and thin command-line entry points; every experiment is a job list that calls the entry points.

| Layer | File | Purpose |
|---|---|---|
| Data | `build_fusion_data.py` | Build the packed 8-bit datasets `III, RRR, IRI, IRG` under `fusion/data/` (constants in `data/encoding.json`) |
| | `build_cv_splits.py` | Route-grouped cross-validation folds (5 folds, whole routes held out) as symlinked datasets under `fusion/data/cv/` |
| Models | `dual_stream.py` | Two-stream mid-fusion model (`DualStreamSegModel`) and trainer; optional gradient checkpointing of the aux stream |
| | `p2_seg.py` | Shared stride-2 prototype machinery: `P2SegModel` (builds the head's stride-2 prototype module, captures P2), `ProtoP2` (YOLO11), `StrideAwareSegValidator`, `P2SegTrainer` |
| | `p2_seg26.py` | `Proto26P2`: the same stride-2 prototypes for the YOLO26 `Segment26` head |
| | `refiner.py` | Second-stage mask refiner: box crops (padding, bilinear upsampling to 96×96), U-Net, paste-back at the native frame |
| Losses | `mask_loss.py` | Optional mask-loss replacements: per-instance Dice term (`enable`), box-cropped sampled loss for full-resolution targets (`enable_box_crop`) |
| Training | `train_fused.py` | One single-model run per (layout, seed, imgsz, mask_ratio, loss, head) → `runs/<run>/eval.json`. Shared helpers: `no_batch_shrink`, `use_bf16` |
| | `train_refiner.py` | Trains the refiner on jittered ground-truth boxes, selects on the valid split → `runs_refiner/<run>/best.pt` |
| | `train_mid.py` | Two-stream runs (`MIDIR`, `MIDRR`) warm-started from the single-model checkpoints; fp16 or `--bf16`, `--ckpt-aux` |
| Scoring | `fuse_eval.py` | One evaluator for every row: Ultralytics' validator pieces, late fusion (WBF with mask averaging, NMS), native-resolution scoring, oracles and diagnostics |
| | `analyze.py` | Fusion ladder of one model: every arm and control, late fusion, paired bootstrap → `results/results_<model>[<variant>]_<imgsz>[_native][_mid<sfx>].*` |
| | `oracle_eval.py` | Any set of `<arm>@<imgsz>` cells × scoring modes, paired bootstrap against a reference → `results/<tag>_<model>.*` |
| | `compare_models.py` | Side-by-side of two models' `analyze.py` results → `results/compare_<imgsz>.*` |
| | `analyze_extra.py` | Second pass for [ANALYSIS.md](ANALYSIS.md) (640-px yolo11 ladder) |
| | `coco_native.py` | Shared COCO tools: native-resolution ground truth as RLE (identical to `fuse_eval`'s), pycocotools segm mAP at maxDets 300. Used by `check_native_coco.py` and `mmdet/` |
| | `compare_baselines.py` | MMDetection and RF-DETR baselines vs YOLO cells and ablations on pycocotools, plus params and batch-1 latency → `results/baselines_ablations.*` |
| | `refine_eval.py` | Same detections scored with the detector's masks and with refined masks (YOLO runs, ensembles, or another framework's boxes); `--fuse` merges several detectors' boxes (WBF) before refining → `results/refiner_*.*`, `results/fusion_*.*` |
| | `cv_eval.py` | Out-of-fold scoring of CV runs: pools the 5 folds (all 1,088 frames), per-fold and per-class tables, paired bootstrap → `results/route_cv_<model>.*` |
| | `check_native_coco.py` | Cross-check of the native metric against pycocotools on the same masks → `results/native_coco_check.*` |
| Baselines | `mmdet/` | MMDetection baselines in their own environment (`.venv-mmdet`): `export_coco.py` (COCO JSON with native RLE ground truth), `configs/` (PointRend, RTMDet-Ins-m, Mask2Former, shared `_base_iri.py`), `train.py`, `eval_native.py` |
| | `rfdetr/train.py` | RF-DETR-Seg in its own environment (`.venv-rfdetr`): COCO dataset view over the packed images, training (stock square resize, optionally at a higher `--resolution`, or aspect-preserving), native scoring → `runs_rfdetr/<run>/eval_native.json` |
| Orchestration | `run_queue.py` | Runs an experiment's jobs, one per GPU, waiting for warm-start dependencies |
| | `experiments/jobs.py` | `Job` and the helpers that build the exact training command lines |
| | `experiments/NN_*.py` | One job list per experiment (01–15), each docstring pointing to its README section |
| | `experiments/score.sh` | Every scoring command behind every file in `results/` |
| Legacy | `run_stage1.sh`, `run_stage2.sh` | The original 640-px sweeps (same commands as `experiments/01`) |
| Env | `env.sh` | Interpreter selection (see below) |
| Docs | `ROADMAP.md` | Checklist for a paper, research backlog, known issues |

### Arm and run names

A run directory is `runs/<model>_<arm>_<imgsz>_s<seed>`. The arm is the layout plus suffixes in this order:

| Suffix | Meaning | Flag |
|---|---|---|
| `-mr<k>` | `mask_ratio=k` (absent = 4) | `--mask-ratio k` |
| `-dice<w>` | Dice term at weight w | `--dice w` |
| `-p2` / `-s2` | stride-2 prototype head with / without the P2 lateral | `--proto p2` / `s2` |
| `-bc` | box-cropped mask loss | `--box-crop` |
| `-bf16` | bf16 autocast (two-stream runs) | `--bf16` |
| `-cv<k>` | route-grouped CV fold k (`build_cv_splits.py`) | `--cv-fold k` |

For example, `yolo11m-seg_IRI-mr1-p2-bc_1024_s0` is early fusion at 1024 px with full-resolution targets, the p2 head and the box-cropped loss, seed 0. Two-stream arms are `MIDIR` / `MIDRR`, e.g. `MIDIR-mr2-bf16`.

## Reproduce

**Environment.** Python 3.12 venv in the repository root, the published pins and CUDA 12.8 PyTorch. Ultralytics is pinned (8.4.19) because `p2_seg.py` and `mask_loss.enable_box_crop` replace its internals.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
source fusion/env.sh                       # sets PY; WANDB_MODE=disabled
$PY fusion/build_fusion_data.py            # packed datasets (deterministic; encoding.json reproduced byte-for-byte)
```

The COCO checkpoints (`yolo11m-seg.pt`, `yolo26m-seg.pt`) and `sam2.1_b.pt` (diagnostics only) are downloaded into the repository root on first use.

**MMDetection baselines** need their own environment, because mmcv has no prebuilt CUDA ops for PyTorch 2.10. Use Python 3.10, PyTorch 2.1.2 + CUDA 12.1 (supports the Ada GPUs), mmcv 2.1.0 (prebuilt), mmdet 3.3.0. `setuptools<70` is needed for mmengine's `pkg_resources`:

```bash
uv venv .venv-mmdet --python 3.10
uv pip install --python .venv-mmdet/bin/python torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv-mmdet/bin/python "numpy<2" mmengine==0.10.4 setuptools==69.5.1
uv pip install --python .venv-mmdet/bin/python mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html
uv pip install --python .venv-mmdet/bin/python mmdet==3.3.0 pycocotools opencv-python-headless==4.10.0.84
.venv-mmdet/bin/python fusion/mmdet/export_coco.py --layout IRI       # COCO JSON (native RLE ground truth)
```

**RF-DETR-Seg** (rfdetr 1.11.2, Apache-2.0) runs in a third environment on the main environment's PyTorch. `fusion/rfdetr/train.py` builds its dataset view from the COCO files above:

```bash
uv venv .venv-rfdetr --python 3.12
uv pip install --python .venv-rfdetr/bin/python torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-rfdetr/bin/python "rfdetr[train]==1.11.2" pycocotools==2.0.10 opencv-python-headless
```

**Training and scoring, experiment by experiment.** The runs behind the README sections from "YOLO26m-seg vs YOLO11m-seg" onward were made on 2× RTX 6000 Ada (48 GB), one job per GPU (two for the 640-px sweeps).

```bash
python fusion/run_queue.py fusion/experiments/01_fusion_ladder_640.py       # 640-px ladder, both families
python fusion/run_queue.py fusion/experiments/02_resolution_grid.py         # RRR: 640/1024 x mask_ratio 4/2
python fusion/run_queue.py fusion/experiments/03_dice_and_fusion_1024.py    # Dice; ladder at 1024 / mr2
python fusion/run_queue.py fusion/experiments/04_iri_dice_and_bf16_mid.py   # IRI + Dice; bf16 mid fusion
python fusion/run_queue.py fusion/experiments/05_yolo26_column_1024.py      # yolo26 III, IRI, bf16 mid
python fusion/run_queue.py fusion/experiments/06_p2_head_yolo11.py          # stride-2 head (p2, s2)
python fusion/run_queue.py fusion/experiments/07_box_crop_yolo11.py         # + box-cropped loss, mr1 / mr2
python fusion/run_queue.py fusion/experiments/08_yolo26_p2_head.py          # stride-2 head on yolo26
python fusion/run_queue.py fusion/experiments/09_seeds_and_fusion_check.py  # 5 seeds; RRR at the best recipe
$PY fusion/build_cv_splits.py                                               # route-grouped folds (symlinks)
python fusion/run_queue.py fusion/experiments/10_route_cv.py                # 2x2 (head x modality) x 5 folds
python fusion/run_queue.py fusion/experiments/11_route_cv_seed1.py          # route CV, seed 1
python fusion/run_queue.py fusion/experiments/12_baselines_and_ablations.py # MMDetection baselines + head ablations
python fusion/run_queue.py fusion/experiments/13_model_screen.py --gpus 0  # yolo26l / x at the best recipe
python fusion/run_queue.py fusion/experiments/14_nonyolo_screen.py --gpus 1 # Mask2Former, RF-DETR-Seg
python fusion/run_queue.py fusion/experiments/15_mask_refiner.py --gpus 0   # second-stage mask refiner
bash fusion/experiments/score.sh                                            # all tables (or: score.sh 07)
python fusion/run_queue.py fusion/experiments/07_box_crop_yolo11.py --list  # print a job list
```

**Determinism and known deviations.**
- Every run uses `deterministic=True` and the seed, so a rerun on the same GPU type reproduces it. The yolo11 640-px ladder was run on an RTX 4500 Ada: the range-only baseline retrained here scores 10.03 coarse against 10.21.
- Training uses fp16 AMP except where an arm says `-bf16`. A few runs hit fp16 NaN steps that Ultralytics recovered from; the runs that were affected are named in their README sections. Because training is deterministic, a NaN reproduces exactly: yolo26 `IRG` seed 2 at 640 px diverges at epoch 25 every time.
- `train_fused.py` and `train_mid.py` refuse to let Ultralytics halve the batch on OOM (`no_batch_shrink`), so a run that does not fit fails instead of silently changing the recipe.
- `fusion/data`, `fusion/runs`, `fusion/runs_mmdet`, `fusion/runs_rfdetr`, `fusion/runs_refiner`, `fusion/cache` and `fusion/logs` are git-ignored. `results/` holds every reported number.

`env.sh` picks `.venv/bin/python` when it works. On the original machine, where the venv symlink was dangling, it fell back to a system Python 3.10 with the venv's site-packages on `PYTHONPATH` and a shim directory for `_bz2`.

## Limitations

- One model scale (`m`), two families (`yolo11m-seg`, `yolo26m-seg`) and, so far, one resolution (640). The native-resolution factor (1024) in fusion_sota.md §1.1 is not run yet, so fusion gains are measured at the published 640 setting and may differ at native width.
- Three seeds, 109 test frames, 78–95 instances per class: per-class results carry wide intervals.
- Both renderings come from the same LiDAR returns, so redundancy is possible; the `IRI` vs `III` and `MIDIR` vs `MIDRR` comparisons are the tests for it.
- The class-aware weights are tuned on 109 validation frames and can overfit.
- No 4-channel (CoordConv) variant and no Tier 4 geometry-prior attention were run.
- Absolute numbers are low (mask mAP50-95 about 10) and not comparable to `results/`, which used a different GPU and the stock 16-bit→8-bit loading.

## Results

`yolo11m-seg`, 640 px, test split (109 frames), seeds 0–2, mean ± std, points of mAP50-95. Δ is the seed-mean difference with a 95% paired-bootstrap interval over test frames.

| Arm | Mask mAP50-95 | Box mAP50-95 | Params | Inference |
|---|---:|---:|---:|---:|
| `III` intensity only | 9.56 ± 0.12 | 23.55 ± 1.28 | 22.4 M | 1.1 ms |
| `RRR` range only (best single modality) | 10.21 ± 0.48 | 26.31 ± 0.42 | 22.4 M | 1.1 ms |
| `IRI` early fusion | 10.41 ± 0.24 | 28.64 ± 0.40 | 22.4 M | 1.0 ms |
| `IRG` early fusion + range gradient | 10.94 ± 0.55 | 28.52 ± 0.81 | 22.4 M | 1.0 ms |
| late WBF `I+R` | 10.96 ± 0.17 | 28.51 ± 0.78 | 2 × 22.4 M | 2 models |
| late WBF `R+R` (control) | 10.41 ± 0.24 | 27.65 ± 0.25 | 2 × 22.4 M | 2 models |
| **`MIDIR` two-stream mid fusion** | **11.40 ± 0.45** | 28.32 ± 0.54 | 34.3 M | 1.6 ms |
| `MIDRR` mid fusion control (range twice) | 10.34 ± 0.09 | 27.19 ± 0.73 | 34.3 M | 1.5 ms |

Inference time is the Ultralytics validator's per-image model time on an RTX 4500 Ada at batch 16.

### Findings

1. **Mid fusion is the only arm with a mask gain that holds up.** `MIDIR − RRR` = **+1.19 [+0.47, +1.87]** and `MIDIR − MIDRR` = **+1.05 [+0.44, +1.82]**, higher at all three seeds (11.04, 11.25, 11.90 against 10.45, 10.30, 10.28 for the control). The control matters: the fused model has 1.5× the parameters and 150 epochs of training, and `MIDRR − RRR` is +0.13 [−0.54, +0.75], so extra capacity and epochs alone do not produce it. It costs about 1.5× the inference time of the single model.
2. **Early and late fusion do not show a mask gain over range alone.** `IRI − RRR` +0.20 [−0.72, +1.34], `IRG − RRR` +0.73 [−0.23, +1.92], late WBF `I+R − RRR` +0.75 [−0.18, +1.61]. All intervals include zero. `MIDIR` is not significantly better than late WBF (+0.44 [−0.29, +1.11]) or `IRG` (+0.46 [−0.59, +1.36]), so the evidence ranks mid fusion first but does not separate it from these.
3. **Box mAP improves with any fusion, about +2 points over range** (`IRI` +2.33 [+0.90, +3.87], `MIDIR` +2.01 [+0.81, +3.21]), also for the single-model early fusion that costs nothing at inference. Part of the late-fusion box gain is ensembling: two range models already give +1.34.
4. **The modalities complement each other on `fence_pole`, where range alone is weakest.** `fence_pole` mask AP: intensity 11.4, range 8.4. `MIDIR` reaches 12.5 (Δ vs range +4.09 [+2.12, +6.12]) and late WBF 11.7 (+3.28 [+0.96, +6.09]). `MIDIR` also gains on `light_pole` (+1.15 [+0.20, +2.16]) and is flat on `gantry_sign_pole` and `traffic_pole`. This agrees with the per-class reversal in `results/result.md`.
5. **Per-class modality weights tuned on validation did not help** (mask Δ vs range 0.00, box +0.58): 109 validation frames are too few, as `fusion.md` warned.
6. **Two modalities that share their returns still carry something extra.** The same-modality ensembles (`I+I`, `R+R`) gain 0.0–0.2 mask points, while the mid-fusion `MIDIR − MIDRR` gap is +1.05, so the gain is not an ensembling or capacity effect.

### How far to trust this

- Intervals cover sampling of the 109 test frames. Training variance is only the 3-seed spread, so a different set of seeds could move a mean by a few tenths.
- About 20 comparisons are reported without a multiplicity correction. The `MIDIR` comparisons were the pre-specified Tier 3 test; the others are supporting.
- The mid-fusion recipe (50 epochs, lr0 0.0005, zero-initialised fusion at P3–P5, one fusion operator) was fixed before the runs and not tuned. Neither the warm start nor the fusion operator was ablated, and the other Tier 3 fusion modules (CMX-style, cross-attention) were not tried.
- Absolute mask mAP is about 11, so a 1-point gain is about 10% relative but small in absolute terms.
- Only one model scale and the published 640 px setting were run. If native-resolution training changes how much each modality contributes, the ranking may move.

## YOLO26m-seg vs YOLO11m-seg

The whole ladder was re-run with `yolo26m-seg` (Ultralytics 8.4.19, COCO checkpoint `yolo26m-seg.pt`, NMS-free end-to-end head). The data, encoding, recipe, seeds and evaluator are all unchanged. `optimizer=auto` resolves to AdamW for both families, because 5.5k iterations is below the 10k MuSGD threshold. The two-stream model needs no change, because YOLO26's backbone exposes P3/P4/P5 at the same layer indices (4, 6, 10). It has 38.9 M parameters, and with zero-initialised fusers it again matches the range model exactly at step 0. Full tables: [results/compare_640.md](results/compare_640.md), and per model [results/results_yolo26m-seg_640.md](results/results_yolo26m-seg_640.md).

| Arm | Mask, YOLO11 | Mask, YOLO26 | Box, YOLO11 | Box, YOLO26 |
|---|---:|---:|---:|---:|
| III | 9.56 ± 0.12 | 7.29 ± 0.62 | 23.55 ± 1.28 | 24.96 ± 1.92 |
| RRR | 10.21 ± 0.48 | 9.03 ± 0.38 | 26.31 ± 0.42 | 29.26 ± 0.65 |
| IRI | 10.41 ± 0.24 | 8.66 ± 0.09 | 28.64 ± 0.40 | 29.38 ± 0.33 |
| IRG | 10.94 ± 0.55 | 8.72 ± 0.48 (2 seeds) | 28.52 ± 0.81 | 31.28 ± 0.69 (2 seeds) |
| MIDIR | 11.40 ± 0.45 | 9.28 ± 0.26 | 28.32 ± 0.54 | 31.26 ± 1.62 |
| MIDRR | 10.34 ± 0.09 | 9.01 ± 0.24 | 27.19 ± 0.73 | 29.27 ± 0.50 |
| late-wbf I+R | 10.96 ± 0.17 | 8.57 ± 0.04 | 28.51 ± 0.78 | 31.02 ± 1.23 |
| late-nms I+R | 10.69 ± 0.44 | 8.96 ± 0.26 | 27.29 ± 0.75 | 30.08 ± 0.89 |

Fusion gains, paired within each model (seed-mean Δ, 95% bootstrap CI over test frames):

| A − B | Mask, YOLO11 | Mask, YOLO26 | Box, YOLO11 | Box, YOLO26 |
|---|---|---|---|---|
| MIDIR − RRR | +1.19 [+0.47, +1.87] | +0.25 [−0.66, +1.00] | +2.01 [+0.81, +3.21] | +2.00 [+0.88, +3.05] |
| MIDIR − MIDRR | +1.05 [+0.44, +1.82] | +0.27 [−0.49, +0.91] | +1.13 [+0.18, +2.25] | +1.98 [+0.94, +3.24] |
| IRI − RRR | +0.20 [−0.72, +1.34] | −0.37 [−1.42, +1.11] | +2.33 [+0.90, +3.87] | +0.12 [−1.41, +1.80] |
| late-wbf I+R − RRR | +0.75 [−0.18, +1.61] | −0.46 [−1.22, +0.41] | +2.20 [+1.01, +3.26] | +1.76 [+0.63, +2.70] |
| RRR − III | +0.65 [−0.83, +2.03] | +1.73 [+0.39, +3.07] | +2.76 [+0.57, +5.07] | +4.30 [+2.02, +6.81] |

### Findings

1. **YOLO26 boxes are better and its masks are worse.** On every arm YOLO26 scores 0.7–3.0 points higher on box mAP50-95 and 1.2–2.4 points lower on mask mAP50-95. The mask gap matches the earlier stock-loading baselines (`yolo26m-seg` 9.30 vs `yolo11m-seg` 10.70 on range, `results/result.md`). It is consistent with a weaker mask branch for thin objects, but the cause was not isolated.
2. **Mid fusion still adds intensity information to boxes.** `MIDIR − MIDRR` is +1.98 box (CI excludes 0), larger than on YOLO11. The architecture, parameter count and budget are matched, so the gain is attributable to the intensity stream.
3. **The mask gain from fusion does not transfer.** No YOLO26 fusion arm beats `RRR` on mask with a CI excluding 0. Early fusion (`IRI`) and late WBF are slightly below range-only. The YOLO11 headline (`MIDIR` +1.19 mask) is therefore model-dependent.
4. **The intensity-only model is much weaker on YOLO26.** `III` drops 2.3 mask points against YOLO11. `fence_pole`, the one class where intensity led on YOLO11, falls from 11.43 to 4.39 (range: 8.42 → 5.09). With less for intensity to contribute on masks, fusion has less to gain.

### Caveats specific to this comparison

- **IRG seed 2 diverged on YOLO26.** Loss went NaN at epoch 25 under AMP and stayed NaN. The divergence was deterministic: two identical runs failed at the same epoch, while the other 17 YOLO26 runs were clean. An fp32 (`amp=False`) rerun of the same seed trained cleanly (mask 8.78, box 30.92), which confirms an fp16 overflow. That run changes the recipe, so it is not in the table. IRG is reported over seeds 0–1, and `analyze.py` was run with `--layouts III RRR IRI` so that every other arm keeps three seeds. The failed run trees are in `fusion/logs/failed/` (git-ignored).
- **The cross-model columns are not paired per frame.** The YOLO11 checkpoints were not available on the machine that ran YOLO26, and the YOLO11 numbers were produced on a different GPU (RTX 4500 Ada vs RTX 6000 Ada). Read cross-model differences against the seed std. The within-model fusion gains are paired.
- One scale (`m`) per family, and 640 px only.

## Mask scoring at native resolution, oracles, and resolution × mask grid

Ultralytics scores masks on an imgsz/4 grid (160×20 for a 1024×128 frame at 640 px), with the ground-truth polygons rasterised onto that grid. A 2-px pole is sub-pixel on it, and runs at different imgsz are scored on different grids. `fuse_eval.py --native` scores instead at the original 1024×128. Predicted masks are upsampled from the prototypes to the network input, binarised, cropped to the box and rescaled to the frame (Ultralytics' native path). Ground truth is the label polygons rasterised at 1024×128. Three checks pass:
- coarse scoring reproduces `eval.json` exactly;
- WBF/NMS fusion of a model with itself returns the single-model score at native resolution;
- ground-truth boxes and polygon bounds coincide to the pixel.

All numbers below are range-only (`RRR`), 3 seeds, test split, mask mAP50-95 in points. They come from [oracle_eval.py](oracle_eval.py) → [results/oracle_yolo26m-seg.md](results/oracle_yolo26m-seg.md), [results/resolution_yolo11m-seg.md](results/resolution_yolo11m-seg.md) and [results/resolution_yolo26m-seg.md](results/resolution_yolo26m-seg.md).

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
3. **There is still headroom in the mask head.** The GT-mask oracle is 55–57 at 1024 px against 14.6–14.7 native. The next steps in the [research report](../reports/Advanced%20pole%20segmentation%20methods.md) are a Dice/Lovász term in the mask loss, a stride-2 prototype head and a fine-tuned SAM refiner.
4. **Re-measure fusion on this baseline.** The fusion results above were measured at 640 px on the coarse grid.

### Run notes

- 1024 px with `mask_ratio 2` takes about 27 GB (yolo11) and over 34 GB (yolo26) at batch 16.
- Ultralytics halves the batch on a first-epoch OOM, which would silently change the recipe. `train_fused.py` now disables that, so the run fails instead.
- The first yolo26 1024/mr2 attempts OOMed next to a 640 job and were rerun alone. The failed trees are in `fusion/logs/failed/`.
- `mask_ratio 1` at 1024 px was about 2.5 s/iteration (about 4 h per run) and was dropped.
- The yolo11 640-px baseline was retrained on this machine: 10.03 coarse, vs 10.21 on the RTX 4500 Ada.

## Round 2 at 1024 px / mask_ratio 2: Dice mask loss, and fusion re-measured

All runs are at native width (`imgsz=1024`) with `mask_ratio=2`, 3 seeds. Masks are scored at native resolution. Δ values are paired, with 95% bootstrap intervals over the test frames.

### Dice term in the mask loss (`train_fused.py --dice 1`, [mask_loss.py](mask_loss.py))

The Dice term is computed inside the same box crop as the BCE term and added to it at weight 1. Results are in [results/dice_yolo11m-seg.md](results/dice_yolo11m-seg.md) and [results/dice_yolo26m-seg.md](results/dice_yolo26m-seg.md).

| Range only | Native mask, BCE | Native mask, BCE + Dice | Δ [95% CI] | Box Δ [95% CI] |
|---|---:|---:|---|---|
| yolo11m-seg | 14.73 ± 0.71 | 15.38 ± 0.40 | +0.65 [+0.07, +1.31] | +0.56 [−0.19, +1.58] |
| yolo26m-seg | 14.61 ± 2.35 | 15.78 ± 0.24 | +1.17 [+0.48, +1.85] | +1.20 [+0.25, +2.06] |

Dice is a small but consistent gain, and it makes YOLO26 much more stable across seeds (std 2.35 → 0.24). Coarse scoring again ranks it the wrong way (yolo26 11.97 → 11.39).

### Fusion ladder at 1024 / mr2, yolo11m-seg ([results/results_yolo11m-seg-mr2_1024_native.md](results/results_yolo11m-seg-mr2_1024_native.md))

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

Native mask mAP50-95, 3 seeds, paired 95% bootstrap intervals over test frames. Results are in [results/best_vs_RRR-mr2_yolo11m-seg.md](results/best_vs_RRR-mr2_yolo11m-seg.md), [results/best_vs_IRI-mr2_yolo11m-seg.md](results/best_vs_IRI-mr2_yolo11m-seg.md), [results/best_vs_RRR-mr2_yolo26m-seg.md](results/best_vs_RRR-mr2_yolo26m-seg.md) and [results/results_yolo11m-seg-mr2_1024_native_mid-bf16.md](results/results_yolo11m-seg-mr2_1024_native_mid-bf16.md).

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

These runs fill the yolo26 cells marked "not run" in Round 3: III, IRI, and bf16 mid fusion. The aux stream is gradient-checkpointed (`train_mid.py --ckpt-aux`), which is numerically identical (0.0 difference in outputs and gradients) and drops peak memory from 47.8 to 38.2 GB. Results are in [results/results_yolo26m-seg-mr2_1024_native_mid-bf16.md](results/results_yolo26m-seg-mr2_1024_native_mid-bf16.md) and [results/best_vs_IRI-mr2_yolo26m-seg.md](results/best_vs_IRI-mr2_yolo26m-seg.md).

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

† **yolo26 RRR seed 1 hit a NaN epoch** (fp16 AMP, recovered by Ultralytics) and scores 11.90, against 15.84 and 16.08 for seeds 0 and 2. Deltas against yolo26 RRR are inflated by that seed, e.g. IRI − RRR = +1.99 [+0.73, +3.61]. Over seeds 0 and 2 only, IRI − RRR is +0.88 (unpaired seed means). The matched controls below are not affected.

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

This implements D1–D3, D5 and D6 from the [mask-head report](../reports/Pole%20mask%20head%20bottleneck%20solutions.md). New native modes in `fuse_eval.py`, run through [oracle_eval.py](oracle_eval.py) `--tag diag`. Results are in [results/diag_yolo11m-seg.md](results/diag_yolo11m-seg.md), [results/diag_yolo26m-seg.md](results/diag_yolo26m-seg.md) and [results/diag_sam_yolo11m-seg.md](results/diag_sam_yolo11m-seg.md).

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

Ultralytics' validator hard-codes a prototype stride of 4. `StrideAwareSegValidator` takes the stride from the batch, so training-time validation (and `best.pt` selection) and the post-training `val()` score stride-2 masks correctly. `fuse_eval.FusedValidator` now builds on it; every earlier coarse, native and late-fusion score reproduces exactly.

Setup: yolo11m-seg, `IRI`, 1024 px, `mask_ratio=2`, stock BCE, 3 seeds, native scoring. Results are in [results/p2head_yolo11m-seg.md](results/p2head_yolo11m-seg.md) and [results/p2head_vs_s2_yolo11m-seg.md](results/p2head_vs_s2_yolo11m-seg.md).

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

Setup: yolo11m-seg, `IRI`, 1024 px, p2 head, 3 seeds, native scoring. Results are in [results/boxcrop_yolo11m-seg.md](results/boxcrop_yolo11m-seg.md).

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

That is 27.32 M parameters. It is built by the same `p2_seg.P2SegModel` and scored by the same `StrideAwareSegValidator`. Setup: `IRI`, 1024 px, 3 seeds, native scoring. Peak memory is 37.8 GB at batch 16. Epochs take 33 s (mr2, stock BCE) and 89 s (mr1, box-crop loss). Results are in [results/p2head26_yolo26m-seg.md](results/p2head26_yolo26m-seg.md) and [results/p2head26_vs_p2_yolo26m-seg.md](results/p2head26_vs_p2_yolo26m-seg.md).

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

Native mask mAP50-95, 1024 px, **5 seeds (0–4)**. Paired 95% bootstrap CIs over the test frames. "Best recipe" = stride-2 P2 head, full-resolution targets (`mask_ratio=1`) and box-cropped loss. Results are in [results/seeds5_yolo11m-seg.md](results/seeds5_yolo11m-seg.md), [results/seeds5_yolo26m-seg.md](results/seeds5_yolo26m-seg.md), [results/fusion_best_recipe_yolo11m-seg.md](results/fusion_best_recipe_yolo11m-seg.md), [results/fusion_best_recipe_yolo26m-seg.md](results/fusion_best_recipe_yolo26m-seg.md) and [results/native_coco_check.md](results/native_coco_check.md).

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
   - At the stock head the same comparison was +1.89 / +1.99, significant on 3 seeds.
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

For fold k, the other routes' released train and test frames train the model, and their released valid frames select `best.pt`. Setup: yolo26m-seg, 1024 px, seed 0 per fold, a 2×2 design (stock head `mr2` vs best recipe `mr1-p2-bc`, × `RRR` vs `IRI`): 20 runs ([experiments/10_route_cv.py](experiments/10_route_cv.py)). [cv_eval.py](cv_eval.py) pools the out-of-fold predictions, scores all 1,088 frames at native resolution, and bootstraps paired comparisons over them. Results: [results/route_cv_yolo26m-seg.md](results/route_cv_yolo26m-seg.md), and the sensitivity run without the replaced folds, [results/route_cv_yolo26m-seg_folds014.md](results/route_cv_yolo26m-seg_folds014.md).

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
3. **Intensity's contribution to `fence_pole` is real and route-independent: +1.2 to +1.9 points, CIs clear of 0, under both heads and on every fold that has fence poles** (Hava_E18, vt7, vt22 + Knuutilanranta). The released-split confound with vt7 (ANALYSIS.md §3.5) is resolved in favour of a class effect. Intensity also helps `light_pole` (+1.2 / +1.6) and costs `gantry_sign_pole` at the best recipe (−2.2).
4. Overall intensity gain: +0.56 [+0.15, +1.06] at the stock head; +0.30 (n.s.) at the best recipe.

**Caveats.** One seed per fold. On the released split the seed std was ≈ 0.3–0.5, but out-of-fold seed variance is unmeasured, and the fold-level swings (e.g. −3.4 on Hava_E18) could be partly seed noise. The sensitivity run without the two replaced folds (folds 0, 1, 4; 698 frames) gives the same intensity result (+0.96 / +1.14, fence +1.84 / +1.17) and a *negative* mask-head effect (−0.92 / −0.74, driven by Hava_E18).

**What it means for a paper:** the released-split numbers overstate both gains for unseen routes. The robust, route-independent claims are (i) intensity helps fence poles (and light poles) and (ii) mask quality inside detections, not detection, limits thin-object instance AP. The stride-2 head and full-resolution loss help where training covers the route, but their cross-route benefit is small. Next: a second seed for this CV, and route-shift remedies (more varied training routes, augmentation) ahead of further mask-head work.

### Second seed (experiment 11): the route CV with 2 seeds

The same 20 runs with seed 1, under the same protocol. One fp16 run diverged loudly (`IRI-mr2` fold 0: NaN from epoch 29, and Ultralytics' NaN recovery failed on a corrupted `last.pt`). It was rerun in bf16; the failed tree is in `fusion/logs/failed/`. Across both seeds, 3 of 40 fold models needed a bf16 rerun, and all fold models used have 0 zero-validation epochs. Results are in [results/route_cv_yolo26m-seg.md](results/route_cv_yolo26m-seg.md) (both seeds), [results/route_cv_yolo26m-seg_seed0.md](results/route_cv_yolo26m-seg_seed0.md) and [results/route_cv_yolo26m-seg_seed1.md](results/route_cv_yolo26m-seg_seed1.md). The single-seed tables above are seed 0.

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

Two MMDetection instance segmenters are trained on the same packed `IRI` images and splits. Four ablations of the best yolo26m-seg recipe use 3 seeds each. **Every row is scored by pycocotools (segm, maxDets 300) against the same native-resolution ground truth** ([coco_native.py](coco_native.py)). pycocotools runs ≈ 0.5 below `fuse_eval.py --native`: YOLO26 best recipe 18.94 here vs 19.43 native. Table: [results/baselines_ablations.md](results/baselines_ablations.md) ([.json](results/baselines_ablations.json)), built by [compare_baselines.py](compare_baselines.py). Jobs: [experiments/12_baselines_and_ablations.py](experiments/12_baselines_and_ablations.py); scoring: `score.sh` section 12.

### Setup

- **Environment.** `.venv-mmdet`: Python 3.10, PyTorch 2.1.2 + CUDA 12.1, mmcv 2.1.0, mmdet 3.3.0 (see [Reproduce](#reproduce)). `mmdet/export_coco.py` writes the COCO files, with native RLE masks for scoring and pixel polygons (`train_poly.json`, same rows) for RTMDet's training augmentation.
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
   - It is the same coarse-grid failure as Ultralytics' stock head at 640 px / mask_ratio 4 (3.9 native), and it supports the main thesis: on this data, mask resolution, not detection, sets the score. RTMDet was run with its published head; a stride-2 head for it was not attempted.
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
- **Box-crop grid 24, seed 1** collapsed silently in fp16 (72 epochs with zero validation). It was rerun in bf16 (`-bf16`, zero_val 0). The table uses the rerun, labelled in `results/baselines_ablations.md`.
- **Latency.** `eval_native.py` was first run without warm-up, which put one RTMDet seed at 480 ms/frame. All MMDetection checkpoints were re-scored after adding a 5-frame warm-up and box mAP; the mask scores were unchanged. An earlier YOLO latency of ≈ 15 ms was measured while training jobs were running; the table uses the idle-GPU numbers.
- **Not run.** Mask2Former / Mask DINO / RF-DETR-Seg, and the head ablations stride 2 vs 1, the P2 lateral source, the number of prototypes, and mask_ratio 1 vs 2 without the box-cropped loss. These remain in [ROADMAP.md](ROADMAP.md).

## Model screen (experiments 13–14)

Goal: the best model on the **unchanged** dataset, splits and labels. Only the model and its training recipe change. Every row is scored by pycocotools against the shared native ground truth, as in [Baselines and ablations](#baselines-and-ablations-experiment-12), and lands in [results/baselines_ablations.md](results/baselines_ablations.md). Jobs: [experiments/13_model_screen.py](experiments/13_model_screen.py) (GPU 0) and [experiments/14_nonyolo_screen.py](experiments/14_nonyolo_screen.py) (GPU 1); scoring: `score.sh` section 13.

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
   - Cost grows linearly: the 14-pass best combination is ≈ 14× the single-model latency (see `results/baselines_ablations.md`).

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

Per class, chosen combination (test): fence 12.36, gantry-sign 26.95, light 35.69, traffic 32.32. Timings: batch 1, fp32; detector times from `results/baselines_ablations.md`; refiner times on an idle GPU, except the YOLO-ensemble and RF-DETR + YOLO-ensemble rows (≈: measured with both GPUs busy, scaled by detection count). The refiner's cost grows with the number of boxes (≈ 300 a frame after fusion, against ≈ 57 for YOLO26m alone).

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

Per class, Medium 1248² (test, 3-seed means): fence 10.92, gantry-sign 28.24, light 31.67, traffic 25.85. Latency: batch 1, fp32, idle GPU (`results/baselines_ablations.md`).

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
