# Intensity–range fusion and the mask head

Code and results for instance segmentation of utility poles in the PoleSight range images: fusing the two registered renderings, `intensity_filtered` (I) and `range_filtered` (R), and fixing the mask head that limits thin-object accuracy.

**Start here.** This page: what we achieved, how to run it, where the code is. Every number and its evidence: [RESULTS.md](RESULTS.md). What is open: [ROADMAP.md](ROADMAP.md). Literature and background: [docs/README.md](docs/README.md).

## Where we are

Test split (109 frames), mask mAP50-95 in points, scored at the native frame. Rows 1–6 are the YOLO26m-seg line, each adding one change (Δ is against the row above; 3 seeds, row 5 five seeds). Rows 7–10 start from RF-DETR-Seg. Rows 1–5 use `fuse_eval.py --native`; rows 6–10 use pycocotools, which scores about 0.5 lower on the same masks (row 5 is 18.94 on that scorer, so the row 6 gain is against 18.94).

| # | Setup | Mask | Δ | Evidence |
|---|---|---:|---:|---|
| 1 | YOLO26m-seg, range only, 640 px, stock mask grid | 4.5 | – | [exp 02](RESULTS.md#mask-scoring-at-native-resolution-oracles-and-resolution--mask-grid) |
| 2 | Native 1024 px, `mask_ratio` 2 | 14.6 | +10.1 | exp 02 |
| 3 | Early fusion `IRI` (intensity, range, intensity) | 16.6 | +2.0 | [exp 03–05](RESULTS.md#round-4-the-yolo26m-seg-column-at-1024--mr2) |
| 4 | Stride-2 P2 prototype head | 18.2 | +1.6 | [exp 06–08](RESULTS.md#yolo26-with-the-stride-2-head-experiment-08) |
| 5 | Full-resolution targets + box-cropped loss (**best single YOLO**) | **19.43 ± 0.31** | +1.2 | [exp 09](RESULTS.md#five-seeds-fusion-at-the-best-recipe-metric-check-experiment-09) |
| 6 | + second-stage mask refiner on the same boxes | 23.62 ± 0.39 | +4.7 | [exp 15](RESULTS.md#mask-refiner-experiment-15) |
| 7 | RF-DETR-Seg Medium at 1248², no refiner (best single detector) | 24.17 ± 0.25 | – | [exp 14, 17](RESULTS.md#rf-detr-scale-model-size-vs-input-resolution-experiment-17) |
| 8 | + refiner | 25.81 ± 0.64 | +1.6 | exp 17 |
| 8b | + refiner gated per class on valid (gantry signs keep RF-DETR's masks) | 26.23 ± 0.51 | +0.4 | [exp 19](RESULTS.md#follow-up-a-class-gated-refiner) |
| 8c | + refiner that also sees RF-DETR's mask (no gate needed) | 26.46 ± 0.50 | +0.2 | [exp 22](RESULTS.md#a-refiner-that-sees-the-detector-mask) |
| 9 | Box fusion of six RF-DETR models (1248², 1008²) + refiner (**chosen on valid**) | 26.85 | – | exp 17 |
| 9b | + fused detector masks, refiner on the classes chosen on valid | 27.29 | +0.4 | [exp 21](RESULTS.md#class-gate-inside-box-fusion) |
| 10 | + refiner that sees the fused mask (**best**) | **27.66** | +0.4 | [exp 22](RESULTS.md#a-refiner-that-sees-the-detector-mask) |

Row 9's 26.85 was chosen on valid among box-fusion combinations (one with the YOLO ensemble gave 27.53 on test but was not selected); rows 9b–10 keep those boxes. The cheapest strong pipeline is RF-DETR + YOLO26m + refiner: 26.0 at about 63 ms per frame ([exp 16](RESULTS.md#cross-framework-box-fusion-experiment-16)).

### What the evidence supports

1. **Mask resolution sets the score.** Native width, a finer mask grid, a stride-2 head and full-resolution targets add about 15 points; perfect masks on the same detections would score about 59. Box mAP is not the limit.
2. **A 1.9 M-parameter refiner on box crops is the largest single gain since the head:** +4.7 on every YOLO seed, +2.9 on RF-DETR.
3. **Intensity matters for fence poles and for the refiner.** Once the mask head is fixed, intensity's overall gain on detector masks is not significant (+0.6 / +0.8 YOLO26, +0.3 RF-DETR). On `fence_pole` it adds +1.6 to +3.9 on unseen routes. A refiner that sees only range loses 3.2 to 3.8 points out of fold, mostly on light poles ([exp 10–11](RESULTS.md#route-grouped-cross-validation-experiment-10), [exp 19](RESULTS.md#route-grouped-cross-validation-of-rf-detr--refiner-experiment-19)).
4. **Unseen routes are the largest open gap.** On held-out routes, YOLO26 arms score about 10–11 (16–19 on the released split), and RF-DETR + refiner scores 16.35 (25.81). The ranking holds: RF-DETR + refiner leads YOLO26 + refiner by +1.5 [+0.9, +2.0] out of fold, but the refiner's gain on RF-DETR shrinks to +0.9 ([exp 19](RESULTS.md#route-grouped-cross-validation-of-rf-detr--refiner-experiment-19)).
5. **Larger models do not help; higher input resolution does, up to a point.** YOLO26-l/x and RF-DETR XLarge match their smaller siblings; RF-DETR Medium at 1248² gains +1.9, at 1488² another +0.7 for twice the latency.
6. **The head fix is general across heads but not across image geometries.** It lifts RTMDet-Ins from 4.5 to 12.5, but on TTPLA power lines (576-row frames) the recipe is 0.7 lower than the stock head ([exp 22](RESULTS.md#a-second-dataset-ttpla)).
7. **Poles are located well once found.** Matched poles are within a median 6–7 cm in the horizontal plane; what remains is detection (F1 0.73 at 1 m) ([3D evaluation](RESULTS.md#3d-evaluation-points-and-pole-positions)).

## Documentation map

| File | Read it for |
|---|---|
| [README.md](README.md) | This page: status, files, how to reproduce |
| [RESULTS.md](RESULTS.md) | Experiment table with headlines, then one section per experiment, in order |
| [ROADMAP.md](ROADMAP.md) | The model paper: claims, done and open work by priority, venue fit, known issues |
| [docs/README.md](docs/README.md) | Index of the plans, literature reviews, research notes and the 640-px analysis |
| [experiments/](experiments/) | The job list of each experiment; `experiments/score.sh` holds every scoring command |
| [results/](results/) | Every reported table (`.md`) with its numbers (`.json`), in subfolders: `ladder_640/` (exp 01), `resolution_dice/` (02–05), `diagnostics/`, `mask_head/` (06–09), `route_cv/` (10–11), `baselines/` (12–14), `refiner/` (15, 21–22), `box_fusion/` (16–17, 21–22), `metrics/` and `ivcnz/` (20–21), `ttpla/` (22); figures in [figures/](figures/) |
| [release/](release/) | Model card; `pack.py` packs the public archive (nothing is uploaded); `sync.py` syncs every run folder behind the tables through zips on the GitHub release `artifacts` (see [Checkpoints](#checkpoints)) |

The recipe of the best single model:

```bash
python fusion/train_fused.py --model yolo26m-seg --layouts IRI --seeds 0 --imgsz 1024 --mask-ratio 1 --proto p2 --box-crop
```

## Files

The code is split into shared modules (data, models, losses, scoring) and thin command-line entry points; every experiment is a job list that calls the entry points.

| Layer | File | Purpose |
|---|---|---|
| Data | `build_fusion_data.py` | Build the packed 8-bit datasets `III, RRR, IRI, IRG` under `fusion/data/` (constants in `data/encoding.json`) |
| | `build_cv_splits.py` | Route-grouped cross-validation folds (5 folds, whole routes held out) as symlinked datasets under `fusion/data/cv/` |
| | `build_oof_splits.py` | Five random folds of the released training frames (`fusion/data/oof/`), for out-of-fold RF-DETR masks to train the mask-input refiner |
| | `build_ttpla.py` | TTPLA (power lines and towers, Apache-2.0) converted to 1024×576 YOLO-seg under `fusion/data/TTPLA/` |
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
| | `analyze_extra.py` | Second pass for [docs/analysis_640.md](docs/analysis_640.md) (640-px yolo11 ladder) |
| | `coco_native.py` | Shared COCO tools: native-resolution ground truth as RLE (identical to `fuse_eval`'s), pycocotools segm mAP at maxDets 300. Used by `check_native_coco.py` and `mmdet/` |
| | `compare_baselines.py` | MMDetection and RF-DETR baselines vs YOLO cells and ablations on pycocotools, plus params and batch-1 latency → `results/baselines_ablations.*` |
| | `refine_eval.py` | Same detections scored with the detector's masks and with refined masks (YOLO runs, ensembles, or another framework's boxes); `--fuse` merges several detectors' boxes (WBF) before refining → `results/refiner_*.*`, `results/fusion_*.*` |
| | `cv_eval.py` | Out-of-fold scoring of CV runs: pools the 5 folds (all 1,088 frames), per-fold and per-class tables, paired bootstrap → `results/route_cv/route_cv_<model>.*` |
| | `cv_coco_eval.py` | The same on pycocotools for RF-DETR-Seg and YOLO26, with and without the fold refiners (experiment 19) → `results/route_cv/route_cv_rfdetr.*` |
| | `gate_eval.py` | Class-gated refiner on RF-DETR detections: per class, refined or own masks as chosen on valid → `results/refiner/refiner_gate_r1248.*` |
| | `detgate_eval.py` | Per-detection refiner gates (logistic, gradient-boosted trees) against the class gate → `results/refiner/refiner_detgate_r1248.*` |
| | `fusion_gate_eval.py` | Box fusion of six RF-DETR models with their masks, then the class-gated or mask-input refiner → `results/box_fusion/fusion_gate_q3_rf3*.*` |
| | `eval_3d.py` | Point-level mask AP and per-pole localisation from the range frames → `results/metrics/eval_3d.*` |
| | `ttpla_eval.py` | TTPLA: stock head vs the recipe under several scorers → `results/ttpla/ttpla.*` |
| | `route_diagnostics.py` | Route-shift diagnosis: input statistics per route, recall per fold and class → `results/diagnostics/route_shift.*` |
| | `metrics_eval.py` | The main pipelines under mAP50-95, mAP50, loose IoU (0.25:0.50) and 1-px-tolerant AP, and the 1-px label-noise ceiling → `results/metrics/metrics.*` |
| | `ivcnz_rescore.py` | The IVCNZ 2026 baselines (all 15 models retrained, experiment 20) on the Ultralytics grid, native and pycocotools → `results/ivcnz/ivcnz_native.*` |
| | `cost_eval.py` | Parameters, GFLOPs, latency, training time and memory of the main pipelines → `results/baselines/cost.*` |
| | `label_audit.py` | Label audit aid: confident out-of-fold detections that disagree with the labels, per route, and review sheets → `results/diagnostics/label_audit*` |
| | `figures.py` | Figures for the paper from the result files → `fusion/figures/` |
| | `check_native_coco.py` | Cross-check of the native metric against pycocotools on the same masks → `results/native_coco_check.*` |
| Baselines | `mmdet/` | MMDetection baselines in their own environment (`.venv-mmdet`): `export_coco.py` (COCO JSON with native RLE ground truth), `configs/` (PointRend, RTMDet-Ins-m, Mask2Former, shared `_base_iri.py`), `train.py`, `eval_native.py` |
| | `rfdetr/train.py` | RF-DETR-Seg in its own environment (`.venv-rfdetr`): COCO dataset view over the packed images, training (stock square resize, optionally at a higher `--resolution`, or aspect-preserving), native scoring → `runs_rfdetr/<run>/eval_native.json` |
| | `maskdino/train.py` | Mask DINO R50 in its own environment (`.venv-maskdino`, official code in the git-ignored `third_party/`): native frames with flip, model selection on valid with the shared scorer, native scoring → `runs_maskdino/<run>/eval_native.json` |
| Orchestration | `run_queue.py` | Runs an experiment's jobs, one per GPU, waiting for warm-start dependencies |
| | `experiments/jobs.py` | `Job` and the helpers that build the exact training command lines |
| | `experiments/NN_*.py` | One job list per experiment (01–15 and 17–22, with reruns in `22b`; experiment 16 is scoring only), each docstring pointing to its README section |
| | `experiments/score.sh` | Every scoring command behind every file in `results/` |
| Env | `env.sh` | Interpreter selection (see below) |
| Docs | `README.md`, `RESULTS.md`, `ROADMAP.md`, `docs/` | This page; every result; open work; literature and early analyses (see below) |

### Arm and run names

A run directory is `runs/<model>_<arm>_<imgsz>_s<seed>`. The arm is the layout plus suffixes in this order:

| Suffix | Meaning | Flag |
|---|---|---|
| `-mr<k>` | `mask_ratio=k` (absent = 4) | `--mask-ratio k` |
| `-dice<w>` | Dice term at weight w | `--dice w` |
| `-p2` / `-s2` / `-p1` | stride-2 prototype head with / without the P2 lateral; `p1` adds a stride-1 stage | `--proto p2` / `s2` / `p1` |
| `-w<n>` | stride-2 stage width (absent = 128) | `--proto-width n` |
| `-nm<n>` | number of prototypes (absent = 32) | `--nm n` |
| `-bc` | box-cropped mask loss | `--box-crop` |
| `-g<n>` | box-crop grid (absent = 48) | `--box-crop-grid n` |
| `-fo<k>` | training frames with a fence pole repeated k times | `--fence-oversample k` |
| `-cv<k>` | route-grouped CV fold k (`build_cv_splits.py`) | `--cv-fold k` |
| `-bf16` | bf16 autocast | `--bf16` |

For example, `yolo11m-seg_IRI-mr1-p2-bc_1024_s0` is early fusion at 1024 px with full-resolution targets, the p2 head and the box-cropped loss, seed 0. Two-stream arms are `MIDIR` / `MIDRR`, e.g. `MIDIR-mr2-bf16`.

## Reproduce

**Environment.** Python 3.12 venv in the repository root, the published pins and CUDA 12.8 PyTorch. Ultralytics is pinned (8.4.19) because `p2_seg.py` and `mask_loss.enable_box_crop` replace its internals.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install scikit-learn==1.9.1     # detgate_eval.py only
source fusion/env.sh                       # sets PY; WANDB_MODE=disabled
$PY fusion/build_fusion_data.py            # packed datasets (deterministic; encoding.json reproduced byte-for-byte)
```

The COCO checkpoints (`yolo11m-seg.pt`, `yolo26m-seg.pt`) and `sam2.1_b.pt` (diagnostics only) are downloaded into the repository root on first use.

### Checkpoints

Trained weights are not in git. Every run folder behind the tables is a zip asset on the GitHub release `artifacts`: one set per folder, listed in [`../artifacts/sets.txt`](../artifacts/sets.txt), with the checksums of its files committed next to it (`artifacts/<set>.sha256`). A set holds the folder's git-ignored files at their repository paths: checkpoints, `eval*.json`, detection files (`*_dets.json`, `*_boxes.json`), training logs and plots. A pull therefore restores what `experiments/score.sh` reads, and training scripts skip finished runs because their `eval.json` comes back too. `unzip` keeps the file times, which `cost_eval.py` reads. The tool is [`../scripts/gh-release-sync.sh`](../scripts/gh-release-sync.sh) ([gist](https://gist.github.com/akashshingha850/ce5ec2659de8594d2a229c2cc2103896)), driven by `release/sync.py`, which finds the run folders itself and uploads only those the release lacks or that changed since their last upload (it never uploads resume states, `last.pt`, or RF-DETR's EMA duplicate). It needs the GitHub CLI (`gh auth login` once).

```bash
fusion/release/sync.py status                                   # per set: here? on the release? checksums ok?
fusion/release/sync.py pull fusion/runs_rfdetr/rfdetr_seg_medium-sq-r1248_IRI_s0   # one run folder
fusion/release/sync.py pull --all                               # all ~22 GB
fusion/release/sync.py verify                                   # local files against the checksums, no network
# after training (-n lists first); folders written in the last 30 min are skipped as still running
fusion/release/sync.py && git add artifacts && git commit -m "Sync run folders"
```

The best pipeline needs about 1 GB: the nine sets named at the top of `artifacts/sets.txt`. The repository is public, so the release is public too.

Only best checkpoints are kept: resume states (`last.pt`, `last.ckpt`, `checkpoint_N.ckpt`, `epoch_N.pth`) were deleted after the runs finished.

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

**Mask DINO** (official IDEA-Research/MaskDINO, Apache-2.0) runs in a fourth environment on detectron2 and the main environment's PyTorch. Its deformable-attention CUDA op is compiled locally with CUDA 12.8; one line of it uses an API that PyTorch 2.10 removed (`tensor.type()` in the dispatch macro), patched to `scalar_type()` with no change in behaviour (the op's own test matches the PyTorch reference):

```bash
export CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=8.9
git clone https://github.com/IDEA-Research/MaskDINO fusion/third_party/MaskDINO
git -C fusion/third_party/MaskDINO checkout 3831d8514a3728535ace8d4ecc7d28044c42dd14
uv venv .venv-maskdino --python 3.12
uv pip install --python .venv-maskdino/bin/python torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-maskdino/bin/python setuptools wheel ninja "numpy<2.3" cython scipy shapely timm h5py submitit scikit-image opencv-python-headless pycocotools fvcore iopath
uv pip install --python .venv-maskdino/bin/python --no-build-isolation "git+https://github.com/facebookresearch/detectron2@247691a1c292654867deb35cabb27f18d75a1363"
cd fusion/third_party/MaskDINO/maskdino/modeling/pixel_decoder/ops
sed -i 's/AT_DISPATCH_FLOATING_TYPES(value.type(),/AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),/' src/cuda/ms_deform_attn_cuda.cu
../../../../../../../.venv-maskdino/bin/python setup.py build install && cd -
mkdir -p fusion/third_party/weights && curl -L -o fusion/third_party/weights/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth \
  https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth
# sha256 a1c612ed81e32ebee3a7156b7b4e2125c0415c9469abbcf44906bd6d58d072f0
```

**Training and scoring, experiment by experiment.** The runs behind the [RESULTS.md](RESULTS.md) sections from "YOLO26m-seg vs YOLO11m-seg" onward were made on 2× RTX 6000 Ada (48 GB), one job per GPU (two for the 640-px sweeps).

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
# experiment 16 (box fusion before the refiner) has no training: score.sh section 16
python fusion/run_queue.py fusion/experiments/17_rfdetr_scale.py            # RF-DETR-Seg XLarge 1008 and Medium 1248
python fusion/run_queue.py fusion/experiments/18_maskdino.py                # Mask DINO R50, 3 seeds
python fusion/run_queue.py fusion/experiments/19_route_cv_rfdetr.py         # route CV: RF-DETR 1248 + refiner, IRI and RRR
python fusion/run_queue.py fusion/experiments/20_ivcnz_rescore.py           # IVCNZ baselines (15 models), retrained for native scoring
python fusion/run_queue.py fusion/experiments/21_route_cv_seed1_and_heads.py # RF-DETR route CV seed 1; head without P2 lateral
$PY fusion/build_oof_splits.py && $PY fusion/build_ttpla.py                 # out-of-fold folds; TTPLA
python fusion/run_queue.py fusion/experiments/22_heads_transfer_and_fence.py # head ablations, RTMDet-Ins head, fence oversampling, 1488², TTPLA, mask-input refiner
python fusion/run_queue.py fusion/experiments/22b_ttpla_batch8.py           # reruns: TTPLA at batch 8, nm64 seed 2 in bf16
python fusion/run_queue.py fusion/experiments/23_rir_channel_order.py      # RIR against IRI (needs build_fusion_data.py)
python fusion/run_queue.py fusion/experiments/24_mask_input_refiner_seeds.py  # mask-input refiner, seeds 1-2
bash fusion/experiments/score.sh                                            # all tables (or: score.sh 07)
python fusion/run_queue.py fusion/experiments/07_box_crop_yolo11.py --list  # print a job list
```

**Determinism and known deviations.**
- Every run uses `deterministic=True` and the seed, so a rerun on the same GPU type reproduces it. All runs were trained on RTX 6000 Ada GPUs.
- Training uses fp16 AMP except where an arm says `-bf16`. A few runs hit fp16 NaN steps that Ultralytics recovered from; the runs that were affected are named in their [RESULTS.md](RESULTS.md) sections. Because training is deterministic, a NaN reproduces exactly: yolo26 `IRG` seed 2 at 640 px diverges at epoch 25 every time.
- `train_fused.py` and `train_mid.py` refuse to let Ultralytics halve the batch on OOM (`no_batch_shrink`), so a run that does not fit fails instead of silently changing the recipe.
- `fusion/data`, `fusion/runs`, `fusion/runs_mmdet`, `fusion/runs_rfdetr`, `fusion/runs_refiner`, `fusion/runs_maskdino`, `fusion/third_party`, `fusion/cache` and `fusion/logs` are git-ignored. `results/` holds every reported number.

`env.sh` picks `.venv/bin/python` when it works. On the original machine, where the venv symlink was dangling, it fell back to a system Python 3.10 with the venv's site-packages on `PYTHONPATH` and a shim directory for `_bz2`.

## Limitations

- **109 test frames.** Per-class results rest on 78–95 instances and carry wide intervals; seed spread is 0.3–0.5 mask points, so differences under about 0.5 are not resolved.
- **One LiDAR dataset.** The method is developed on PoleSight only. The one other dataset, TTPLA (camera, 576-row frames), does not gain from the recipe (−0.7, [exp 22](RESULTS.md#a-second-dataset-ttpla)).
- **Unseen routes.** Out of fold, YOLO26 scores about 10–11 and RF-DETR + class-gated refiner 16.87 / 16.73 (seeds 0 / 1); the released-split numbers overstate generalisation to new routes. Box fusion and the mask-input refiner were not route-cross-validated.
- **Selection.** Combinations in experiments 16–17 were chosen on the validation split before test was scored; the best raw test number (27.53) was not selected that way and is labelled.
- **Absolute level.** 1-px label noise alone costs about 60–70 mask points on few-pixel-wide objects, so ≈ 19–27 is low in absolute terms; tolerant-IoU metrics are in [RESULTS.md](RESULTS.md#step-1-diagnostics-where-the-mask-points-go-existing-checkpoints-no-training).
- **Fusion architectures.** Only channel packing, late fusion and one two-stream design were run; no 4-channel stem and no geometry-prior attention.
