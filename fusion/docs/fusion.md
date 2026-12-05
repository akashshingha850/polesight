# Intensity–range fusion on PoleSight: concepts, implementation and findings

A guide to the fusion part of the PoleSight model work. It is for a reader who wants to learn the ideas (what fusion is, where the literature stands) and to find them in the code (which file does what, which flags reproduce which number). Each section has three parts. **Concept** gives the idea and its primary references. **In this repository** points to the code. **What we measured** gives the result and links to its section in [../RESULTS.md](../RESULTS.md).

Status: 5 Dec 2026, experiments 01–27. Where this page and [../RESULTS.md](../RESULTS.md) differ, RESULTS.md wins. The original planning brief of 4 Oct 2026, which this page replaces, is in the git history (`git log --follow fusion/docs/fusion.md`). The evidence-graded literature review is [literature_review.md](literature_review.md).

**Labels from the original brief.** Code comments, [../RESULTS.md](../RESULTS.md), [fusion_sota.md](fusion_sota.md) and [literature_review.md](literature_review.md) cite the brief's labels. They map as follows: Approach A (3-channel packing) → §2.1; B (4+ channel input with a re-initialised stem) → not run, see §4; C (two-stream mid fusion) → §2.3; D (late fusion) and E (class-aware late fusion) → §2.2; F (modality dropout) → §5; the brief's taxonomy (§2), plan (§4) and evaluation protocol (§5) → §2 and §3 here.

**The result in one paragraph.** Two renderings of the same scan, intensity (I) and range (R), are fused best by the simplest method: stacking them as image channels, `[I, R, I]`, into an unmodified COCO-pretrained segmenter (*early fusion*). Late fusion (merging two models' outputs) and two-stream mid fusion add cost without beating it. Once the mask head is fixed, intensity's overall gain on detector masks is +0.6 to +0.8 mask mAP50-95 and not significant. It is consistently positive on one class, `fence_pole` (+2.6 to +3.9). It is also needed by the second-stage mask refiner: without it the refined pipeline loses 3.2 to 3.8 points on unseen routes. Resolution and the mask head moved the score about ten times more than fusion did.

---

## 1. The setting, and why it is unusual for fusion

PoleSight has 1,088 frames (870 train / 109 valid / 109 test) of a mobile LiDAR scan projected onto a 1024 × 128 spherical grid. Each frame is rendered twice as a 16-bit single-channel PNG:

- **Intensity (`intensity_filtered`)**: the strength of the returned laser pulse. It depends on the surface material and angle, and on range.
- **Range (`range_filtered`)**: the distance to the surface. It describes geometry.

Both come from the same returns through the same projection, so they are **pixel-registered by construction**. The task is instance segmentation of four pole classes (`fence_pole`, `gantry_sign_pole`, `light_pole`, `traffic_pole`). The objects are tiny: median mask 71 px², shafts 2–4 px wide.

Most fusion research assumes the opposite on each axis, and that decides which published results transfer:

| Property | PoleSight | Typical fusion benchmark (RGB-thermal, RGB-depth, camera-LiDAR) | Consequence |
|---|---|---|---|
| Sensors | One sensor, two renderings | Two physical sensors | The modalities share much of their information; expect small gains ([DeLiVER](https://arxiv.org/abs/2303.01480) found RGB-derived depth added nothing) |
| Registration | Exact, same pixel grid | Approximate or none | Alignment and calibration modules have nothing to do |
| Training data | 870 frames | 4k–50k image pairs | Large fusion modules overfit; early fusion is favoured at ~1k images ([SuperYOLO](https://arxiv.org/abs/2209.13351)) |
| Modality strength | Range is stronger (14 of 15 IVCNZ models) | Often balanced | A fused model can learn to ignore the weak input ([Huang et al. 2022](https://proceedings.mlr.press/v162/huang22e.html)) |
| Object size | 2–4 px wide | Tens of pixels | Fusion at a coarse feature stride happens after the object is already sub-cell |

**Read first:** Baltrušaitis et al., *Multimodal machine learning: a survey and taxonomy* (TPAMI 2019) for the vocabulary. Feng et al., *Deep multi-modal object detection and semantic segmentation for autonomous driving* (T-ITS 2021) for fusion in driving perception. [literature_review.md](literature_review.md), §1–2, for what is known about same-sensor LiDAR channels.

---

## 2. Fusion levels: concept, code, result

The standard taxonomy groups methods by where the modalities meet: at the input (**early**), inside the network (**mid** or **intermediate**), or at the outputs (**late** or **decision-level**) ([Baltrušaitis et al. 2019](https://arxiv.org/abs/1705.09406); [Feng et al. 2021](https://arxiv.org/abs/1902.07830)). The multispectral pedestrian-detection literature introduced the early / halfway / late comparison for detectors (Wagner et al. 2016; [Liu et al. 2016](https://arxiv.org/abs/1611.02644)).

```
early   [I, R, I] ──► one network ──► masks
mid     I ──► backbone A ─┐
                          ├─(merge at P3/P4/P5)─► neck + head ──► masks
        R ──► backbone B ─┘
late    I ──► network A ──► masks ─┐
                                   ├─(merge detections)──► masks
        R ──► network B ──► masks ─┘
```

### 2.1 Early fusion: channel stacking

**Concept.** Stack the registered inputs as image channels and train one network. This is the default in range-view LiDAR segmentation: SqueezeSeg, RangeNet++, SalsaNext and RangeFormer all feed range, intensity and x, y, z as channels of one image ([Wu et al. 2018](https://arxiv.org/abs/1710.07368); [Milioto et al. 2019](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf); [Cortinhal et al. 2020](https://arxiv.org/abs/2003.03653); [Kong et al. 2023](https://arxiv.org/abs/2303.05367)). The same is done with 2D detectors when LiDAR renderings are treated as camera images ([Casado-Coscolla et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11728245/); [Páez-Ubieta et al. 2025](https://arxiv.org/abs/2501.13960)). Three design questions decide whether it works:

1. **Keep the pretrained stem.** COCO and ImageNet weights expect three input channels. A 2- or 4-channel input changes the first convolution's shape. Its weights then have to be re-initialised, and the input and the initialisation change at the same time. Three channels avoid this. Replacing one RGB slot with the second modality is a common trick ([De Zan et al. 2026](https://arxiv.org/abs/2610.29828) put thermal in place of blue). Depth replicated into an RGB-pretrained network still transfers ([Gupta et al. 2014](https://arxiv.org/abs/1407.5736)).
2. **Encode 16 bits into 8.** Pretrained detectors read 8-bit images normalised by `/255`. How a 16-bit signal is squeezed into 8 bits changed thermal-detection mAP by up to 12.8 points, with no encoding best for every detector ([Thermal Chameleon](https://arxiv.org/abs/2410.18340)). Depth encodings such as HHA beat raw depth for RGB-pretrained CNNs ([Gupta et al. 2014](https://arxiv.org/abs/1407.5736)).
3. **Turn off augmentations that assume colour.** Hue and saturation jitter mixes the channels. On RGB that is harmless; on stacked modalities it scrambles them differently for each sample.

**In this repository.**
- [`../build_fusion_data.py`](../build_fusion_data.py) builds the packed 8-bit datasets under `fusion/data/<layout>/`. `fit_encoding()` measures the constants on the train split only and writes `fusion/data/encoding.json`. `encode()` produces every layout from one (I, R) pair:
  - intensity: linear between the 0.5 and 99.5 percentiles of valid pixels, mapped to 0–254;
  - range: **log** between the same percentiles, mapped to 0–254, which gives more levels to close range, where the poles are;
  - no-return pixels (about half of each frame): 255 in every channel, so validity is encoded implicitly;
  - layouts: `III`, `RRR` (single-modality controls with the same encoding), `IRI`, `RIR`, `IRG` (third channel = horizontal gradient of log-range).
- [`../train_fused.py`](../train_fused.py) trains one model per (layout, seed, resolution, head, loss) and sets `hsv_h = hsv_s = hsv_v = 0`. The best single model:
  ```bash
  python fusion/train_fused.py --model yolo26m-seg --layouts IRI --seeds 0 --imgsz 1024 --mask-ratio 1 --proto p2 --box-crop
  ```
- The other frameworks read the same packed images: [`../rfdetr/train.py`](../rfdetr/train.py), [`../mmdet/`](../mmdet/), [`../maskdino/train.py`](../maskdino/train.py).

**What we measured.** Native mask mAP50-95, test split, 3–5 seeds, paired 95% bootstrap interval.

| Comparison | Setting | Δ mask | Section |
|---|---|---|---|
| `IRI − RRR` | YOLO11m, 640 px, stock head | +0.60 [−0.25, +1.77] (coarse scorer) | [exp 01](../RESULTS.md#640-px-ladder-yolo11m-seg) |
| `IRI − RRR` | YOLO11m, 1024 px, `mask_ratio` 2 | **+1.89 [+0.47, +3.45]** | [exp 03](../RESULTS.md#round-2-at-1024-px--mask_ratio-2-dice-mask-loss-and-fusion-re-measured) |
| `IRI − RRR` | YOLO26m, 1024 px, `mask_ratio` 2 | +1.00 [−0.13, +2.50] | [exp 25](../RESULTS.md#rerun-of-the-collapsed-ladder-seed-experiment-25) |
| `IRI − RRR` | best recipe (stride-2 head, full-resolution targets), 5 seeds | +0.56 [−0.43, +1.54] (YOLO11), +0.80 [−0.46, +2.02] (YOLO26) | [exp 09](../RESULTS.md#five-seeds-fusion-at-the-best-recipe-metric-check-experiment-09) |
| `fence_pole` only, same | best recipe | 4.28 → 6.88 (YOLO11), 4.64 → 8.31 (YOLO26) | exp 09 |
| `RIR − IRI` (channel order) | best recipe, YOLO26m | −0.65 [−1.60, +0.29] | [exp 23](../RESULTS.md#channel-order-iri-or-rir-experiment-23) |
| `IRG − RRR` (range-gradient channel) | 640 px | +1.26 [+0.15, +2.78]; dropped at 1024 (one seed diverges in fp16) | exp 01 |

Lessons:
- The fusion gain is **conditional on the rest of the model**. It is largest when the mask head is the weak link (stock head at 1024 px) and shrinks to non-significance once the head is fixed. A better mask head and a second modality partly recover the same errors.
- The **per-class** picture is stable where the overall picture is not: intensity carries `fence_pole` at every setting, family and fold.
- The channel order does not matter. `[I, R, I]` reuses the three-slot stem and gives range one slot of three. That was enough.

### 2.2 Late fusion: merging detections

**Concept.** Train one model per modality and merge their predictions at test time. It costs no new architecture, and it lets each model be tuned alone. Common box mergers:
- **NMS over the pooled detections**: keep the highest-scoring box in each overlapping group.
- **Weighted Boxes Fusion (WBF)**: average the coordinates of overlapping boxes, weighted by score ([Solovyev et al. 2021](https://arxiv.org/abs/1910.13302)).
- **ProbEn**: treats the detectors as conditionally independent and multiplies their class posteriors after calibration. On KAIST and FLIR it beat learned mid fusion ([Chen et al. 2022](https://arxiv.org/abs/2104.02904)). The same paper found that averaging scores fails because it "double counts" the class prior, and that per-detector temperature calibration ([Guo et al. 2017](https://arxiv.org/abs/1706.04599)) was crucial.

No published method merges **instance masks** from different models. Here the merged mask is the score-weighted mean of the members' mask probabilities, thresholded at 0.5.

**The essential control.** Two models of any kind form an ensemble, and ensembles gain by themselves. A late-fusion gain is credited to the second modality only if it beats an ensemble of two models of the *same* modality (`R+R`, two seeds).

**In this repository.**
- [`../fuse_eval.py`](../fuse_eval.py): `wbf_fuse()` (WBF with at most one detection per model per cluster, mask-probability averaging, optional per-class modality weights), `nms_fuse()` (class-wise NMS), and `FusedValidator`. The validator scores single, fused and two-stream models with the same matching code.
- [`../analyze.py`](../analyze.py): builds every late-fusion arm and its `R+R` / `I+I` controls, tunes the class-aware weights on the validation split, and reports paired bootstrap deltas.

**What we measured** (YOLO11m, 1024 px, `mask_ratio` 2; [exp 03–05](../RESULTS.md#round-4-the-yolo26m-seg-column-at-1024--mr2)):

| Arm | Native mask | Δ vs `RRR` |
|---|---:|---|
| late WBF `I+R` | 16.53 ± 0.44 | +1.80 [+0.80, +2.95] |
| late WBF `R+R` (control) | 15.78 ± 0.32 | +1.05 [+0.73, +1.39] |
| `I+R − R+R` (modality part) | | +0.74 [−0.18, +1.79] |
| early `IRI` (one model) | 16.62 ± 0.26 | +1.89 [+0.47, +3.45] |

Lessons:
- **Most of late fusion's gain is ensembling.** The modality part is the same size as early fusion's and costs a second model.
- **Per-class modality weights tuned on 109 validation frames did not help** (exp 01, 04): too few frames to tune four per-class weights.
- ProbEn and calibration were not run. If late fusion is revisited, those are the untested parts.

**Not the same thing: box fusion across detectors.** The best pipeline (27.92, three refiner seeds) also uses WBF, over six RF-DETR-Seg models that all read `IRI`. That is detector ensembling, not modality fusion. It is implemented in [`../refine_eval.py`](../refine_eval.py) (`fuse()`) and [`../fusion_gate_eval.py`](../fusion_gate_eval.py) ([exp 16–17, 21–22, 24](../RESULTS.md#cross-framework-box-fusion-experiment-16)).

### 2.3 Mid fusion: two streams

**Concept.** Give each modality its own backbone and merge their feature maps at one or more scales, then share the neck and head. On large RGB-thermal benchmarks this is usually the strongest learned fusion stage ([Liu et al. 2016](https://arxiv.org/abs/1611.02644); [Zhou et al. 2024](https://arxiv.org/abs/2411.18288)). Attention-based merge modules (CFT, CMX, ICAFusion, GeminiFusion) add 1 to 4 points over simple concatenation on datasets of 1.4k image pairs and more ([literature_review.md](literature_review.md) §2). Three facts limit its use here:
- On small data it lost to early fusion: multi-stage feature fusion scored 10 mAP50 below pixel fusion at 1.1k images with YOLOv5s ([SuperYOLO, Table III](https://arxiv.org/abs/2209.13351)).
- A second stream adds capacity whatever it is fed: CMX gained +1.0 mIoU from a second stream fed noise ([Zhang et al. 2023, Table XI](https://arxiv.org/abs/2203.04838)). The control is the same two-stream model fed the same modality twice.
- Joint training can starve the weak modality (*modality competition*; [Huang et al. 2022](https://proceedings.mlr.press/v162/huang22e.html); [Peng et al. 2022](https://arxiv.org/abs/2203.15332)).

A **zero-initialised merge** addresses the last point. The merge layer starts at zero, so at step 0 the fused model is exactly the stronger single-modality model, and training can only add the second stream's contribution. ControlNet popularised this way of attaching a new input to a frozen model ([Zhang et al. 2023](https://arxiv.org/abs/2302.05543)). It is also the design of the MCF variant in [YOLOv11-RGBT](https://arxiv.org/abs/2506.14696).

**In this repository.**
- [`../dual_stream.py`](../dual_stream.py): `DualStreamSegModel` subclasses Ultralytics' `SegmentationModel`. The main stream (backbone, neck, head) reads range. An aux copy of backbone layers 0–10 reads intensity. At P3, P4 and P5 (layers 4, 6, 10) the merge is `x ← x + Conv1×1([x, aux])`, zero-initialised. Each stream replicates its channel to three, so both pretrained stems apply unchanged.
- [`../train_mid.py`](../train_mid.py): warm-starts the main stream from the `RRR` checkpoint and the aux stream from the `III` checkpoint of the same seed, then fine-tunes 50 epochs. `--bf16` is required at 1024 px, because fp16 produced NaN epochs. `--ckpt-aux` gradient-checkpoints the aux stream (identical outputs, about 10 GB less memory).
- Arms: `MIDIR` (range + intensity) and the control `MIDRR` (range + range, aux from another seed's `RRR`).

**What we measured** (1024 px, `mask_ratio` 2, bf16; [exp 04–05](../RESULTS.md#round-4-the-yolo26m-seg-column-at-1024--mr2)):

| | YOLO11m | YOLO26m |
|---|---:|---:|
| `MIDIR` | 15.84 ± 0.67 | 15.99 ± 0.87 |
| `MIDRR` (control) | 14.34 ± 0.71 | 15.20 ± 0.67 |
| `MIDIR − MIDRR` | **+1.50 [+0.67, +2.46]** | **+0.79 [+0.07, +1.53]** |
| early `IRI` | 16.62 ± 0.26 | 16.60 ± 0.43 |

Lessons:
- Against its matched control, mid fusion gives the **cleanest evidence that intensity adds information**: same architecture, same budget, significant on both families.
- It still **scores below early fusion** (by about 0.6–0.8), at 1.5× the parameters and an extra training stage. At 870 frames the simpler method wins, as the small-data literature predicted.
- Its merge points (stride 8 and coarser) sit where a 2–4 px pole is already smaller than one cell. A merge at stride ≤ 4 was not tried. It was deprioritised when intensity's overall gain became non-significant at the best recipe ([../ROADMAP.md](../ROADMAP.md), backlog).

### 2.4 Intensity inside the second-stage refiner

**Concept.** A refiner re-segments each detected object on an upsampled crop, with the detector's coarse mask as an extra input ([BPR, Tang et al. 2021](https://arxiv.org/abs/2104.05239)). It is early fusion again, at the crop level: the crop's channels are intensity, range and the coarse mask.

**In this repository.** [`../refiner.py`](../refiner.py) (U-Net on 96 × 96 crops, 1.9 M parameters); [`../train_refiner.py`](../train_refiner.py); [`../refine_eval.py`](../refine_eval.py).

**What we measured.** A refiner that sees only range loses **3.2 to 3.8 points out of fold**, mostly on light poles (−6.7) ([exp 19](../RESULTS.md#route-grouped-cross-validation-of-rf-detr--refiner-experiment-19)). This is the largest intensity effect in the project. It shows up when the network has to draw a 2–4 px boundary rather than find the object. It was not predicted by any source in the review.

---

## 3. Measuring a small fusion gain honestly

The literature put the expected gain from a same-sensor second channel at about +0.4 to +2.6 points ([literature_review.md](literature_review.md) §1). On PoleSight the seed standard deviation is 0.3–0.7 mask points, and one fp16 seed collapsed by 4 points. Fusion conclusions therefore depend on the protocol more than on the model.

| Practice | Why | In this repository |
|---|---|---|
| **Same encoding and augmentation for controls** | `III` and `RRR` go through the same packing, so a fused arm differs only in its input | `build_fusion_data.py` layouts |
| **Matched controls** | `R+R` for late fusion (ensembling), `MIDRR` for mid fusion (capacity and epochs) | `analyze.py`, `train_mid.py` |
| **Several seeds** | Run-to-run spread of 1.2–2.9 points has flipped fusion rankings in published benchmarks ([Zhou et al. 2024](https://arxiv.org/abs/2411.18288); see also [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)) | `--seeds 0 1 2` (3–5 seeds) |
| **Paired bootstrap over test frames** | Resample the 109 frames, rescore every seed of both arms on each resample, report the interval of the seed-mean difference ([Efron & Tibshirani 1993](https://doi.org/10.1201/9780429246593)) | `analyze.py` (`boot_idx`, `delta_ci`), `oracle_eval.py` |
| **Per-class results with intervals** | The test split has 95 fence poles and 78 gantry-sign poles, so a per-class delta needs its own interval | every results table |
| **Unseen-route cross-validation** | Frames from one route are correlated; a random split overstates generalisation | `build_cv_splits.py`, `cv_eval.py` ([exp 10–11, 19](../RESULTS.md#route-grouped-cross-validation-experiment-10)) |
| **Native-frame scoring** | Ultralytics scores masks on an imgsz/4 grid that misranks thin-object settings ([exp 26–27](../RESULTS.md#audit-of-the-grid-scorer-experiment-27)) | `fuse_eval.py --native`, `coco_native.py` |
| **Check numerics** | An fp16 NaN epoch made one `RRR` seed 4 points low and doubled an early-fusion delta (+1.99 vs +1.00 after the bf16 rerun) | `--bf16`; reruns in exp 25 |

---

## 4. Framework pitfalls (Ultralytics 8.4.19, checked in source)

| Pitfall | Effect | What this work does |
|---|---|---|
| The stock loader reads 16-bit PNGs with `cv2.IMREAD_COLOR` | 18,754 distinct values collapse to about 167 levels, copied to three identical channels | Pack to 8-bit deliberately (`build_fusion_data.py`) |
| `channels != 3` loses the pretrained first conv | `intersect_dicts` keeps tensors only on exact shape match, so the stem is silently random ([issue #21278](https://github.com/ultralytics/ultralytics/issues/21278)) | Stay at 3 channels (`IRI`) |
| `RandomHSV` runs on any 3-channel image | Hue and saturation jitter remix packed modalities per sample | `hsv_h = hsv_s = hsv_v = 0` |
| Fixed `/255` normalisation | 16-bit input would be scaled wrongly | 8-bit encoding |
| Long side resized to `imgsz` | At 640, a 1024 × 128 frame becomes 640 × 80 and poles go sub-pixel | `--imgsz 1024` |
| Masks scored on the imgsz/4 grid | Overstates 640-px models 2.1–4.5×; a perfect mask scores 5.6–27.2 depending on resampling | Native scorer, pycocotools cross-check |
| Batch silently halved on OOM | The recipe changes without notice | `no_batch_shrink` in `train_fused.py` |
| The model class is pickled by module path | Renaming `dual_stream.py` breaks every mid-fusion checkpoint | Keep the module name |

---

## 5. What is not known yet

Open questions, ordered by how likely they are to matter:

1. **Encoding as a factor.** One encoding was used (linear intensity, log range, percentile clip). Thermal results suggest the choice can matter by several points. No LiDAR study has measured it.
2. **Explicit validity channel.** No-return pixels are 255 in every channel, so validity is implicit. A separate mask channel helped small classes in range-view networks ([SqueezeSegV2](https://arxiv.org/abs/1809.08495); [SalsaNet](https://arxiv.org/abs/1909.08291)). It was not tested here.
3. **Range-view augmentation** (horizontal roll, row-band mixing, same-row instance paste). Gains of +6 to +10 mIoU in range-view semantic segmentation ([RangeFormer](https://arxiv.org/abs/2303.05367); [LaserMix](https://arxiv.org/abs/2207.00026); [PolarMix](https://arxiv.org/abs/2208.00223)). Untested on 2D instance segmentation.
4. **Calibrated late fusion** (ProbEn with temperature scaling), and mid fusion at stride ≤ 4.
5. **Modality balancing.** The evidence is mixed. In classification, balancing a dominant modality hurt ([PDMP](https://arxiv.org/abs/2604.05773)). In RGB-infrared detection, favouring the dominant modality hurt ([Liu et al. 2026](https://arxiv.org/abs/2601.00598)). Neither tested a same-sensor pair.
6. **Why intensity matters for fence poles.** A surface-material (reflectance) cue is the obvious hypothesis; no study, including this one, has tested it.

---

## 6. How to learn this material

**Academic path** (about a day of reading):
1. Vocabulary: [Baltrušaitis et al. 2019](https://arxiv.org/abs/1705.09406), sections on fusion.
2. Range images as network input: [SqueezeSeg](https://arxiv.org/abs/1710.07368) → [RangeNet++](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf) → [RangeFormer](https://arxiv.org/abs/2303.05367) (resolution and augmentation ablations).
3. LiDAR renderings in 2D detectors: [Casado-Coscolla et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11728245/), [LiCAR](https://arxiv.org/abs/2501.13960).
4. Fusion stage, large data: [Liu et al. 2016](https://arxiv.org/abs/1611.02644), [CMX](https://arxiv.org/abs/2203.04838) (read Table XI, the noise control).
5. Fusion stage, small data: [SuperYOLO](https://arxiv.org/abs/2209.13351) (Table III), [De Zan et al. 2026](https://arxiv.org/abs/2610.29828).
6. Late fusion: [WBF](https://arxiv.org/abs/1910.13302), then [ProbEn](https://arxiv.org/abs/2104.02904) (why score averaging fails).
7. Failure modes: [Huang et al. 2022](https://proceedings.mlr.press/v162/huang22e.html) (modality competition).
8. This project's synthesis: [literature_review.md](literature_review.md), then [../RESULTS.md](../RESULTS.md) "Findings that survived".

**Implementation path** (read the code in this order):
1. [`../build_fusion_data.py`](../build_fusion_data.py): `encode()`. Every layout is three lines.
2. [`../train_fused.py`](../train_fused.py): how a layout becomes a training run and a run name ([../README.md](../README.md), "Arm and run names").
3. [`../fuse_eval.py`](../fuse_eval.py): `wbf_fuse()`, `nms_fuse()`, then `FusedValidator` and `--native`.
4. [`../analyze.py`](../analyze.py): seeds, controls and the paired bootstrap (`boot_idx`, `delta_ci`).
5. [`../dual_stream.py`](../dual_stream.py) and [`../train_mid.py`](../train_mid.py): zero-initialised mid fusion with warm starts.
6. [`../experiments/01_fusion_ladder_640.py`](../experiments/01_fusion_ladder_640.py) and [`../experiments/09_seeds_and_fusion_check.py`](../experiments/09_seeds_and_fusion_check.py): how an experiment is specified as a job list.

---

## 7. References

**Surveys and taxonomy**
- Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE TPAMI*, 41(2), 423–443. https://arxiv.org/abs/1705.09406
- Feng, D., Haase-Schütz, C., Rosenbaum, L., et al. (2021). Deep multi-modal object detection and semantic segmentation for autonomous driving: Datasets, methods, and challenges. *IEEE T-ITS*, 22(3), 1341–1360. https://arxiv.org/abs/1902.07830

**Range images and LiDAR-as-camera**
- Casado-Coscolla, A., Sanchez-Belenguer, C., Wolfart, E., & Sequeira, V. (2024). Point-cloud instance segmentation for spinning laser sensors. *Journal of Imaging*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11728245/
- Cortinhal, T., Tzelepis, G., & Aksoy, E. E. (2020). SalsaNext. *ISVC*. https://arxiv.org/abs/2003.03653
- Kong, L., et al. (2023). Rethinking range view representation for LiDAR segmentation (RangeFormer). *ICCV*. https://arxiv.org/abs/2303.05367
- Milioto, A., Vizzo, I., Behley, J., & Stachniss, C. (2019). RangeNet++. *IROS*. https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf
- Páez-Ubieta, I. de L., et al. (2025). LiCAR: Pseudo-RGB LiDAR image for car segmentation. *ROBOVIS*. https://arxiv.org/abs/2501.13960
- Wu, B., Wan, A., Yue, X., & Keutzer, K. (2018). SqueezeSeg. *ICRA*. https://arxiv.org/abs/1710.07368
- Wu, B., Zhou, X., Zhao, S., Yue, X., & Keutzer, K. (2019). SqueezeSegV2. *ICRA*. https://arxiv.org/abs/1809.08495
- Aksoy, E. E., Baci, S., & Cavdar, S. (2020). SalsaNet. *IEEE IV*. https://arxiv.org/abs/1909.08291

**Fusion stage**
- Chen, Y.-T., Shi, J., Ye, Z., Mertz, C., Ramanan, D., & Kong, S. (2022). Multimodal object detection via probabilistic ensembling (ProbEn). *ECCV*. https://arxiv.org/abs/2104.02904
- De Zan, A., et al. (2026). Early versus late RGB-infrared fusion for counter-UAV detection: A comparative study. *IEEE Access*, 14. https://arxiv.org/abs/2610.29828
- Liu, J., Zhang, S., Wang, S., & Metaxas, D. N. (2016). Multispectral deep neural networks for pedestrian detection. *BMVC*. https://arxiv.org/abs/1611.02644
- Solovyev, R., Wang, W., & Gabruseva, T. (2021). Weighted boxes fusion. *Image and Vision Computing*, 107. https://arxiv.org/abs/1910.13302
- Wagner, J., Fischer, V., Herman, M., & Behnke, S. (2016). Multispectral pedestrian detection using deep fusion convolutional neural networks. *ESANN*.
- Wan et al. (2025). YOLOv11-RGBT: Towards a comprehensive single-stage multispectral object detection framework. *arXiv:2506.14696*. https://arxiv.org/abs/2506.14696
- Zhang, J., Lei, J., Xie, W., Fang, Z., Li, Y., & Du, Q. (2023). SuperYOLO. *IEEE TGRS*. https://arxiv.org/abs/2209.13351
- Zhang, J., Liu, H., Yang, K., Hu, X., Liu, R., & Stiefelhagen, R. (2023). CMX: Cross-modal fusion for RGB-X semantic segmentation with transformers. *IEEE T-ITS*. https://arxiv.org/abs/2203.04838
- Zhang, J., et al. (2023). Delivering arbitrary-modal semantic segmentation (DeLiVER). *CVPR*. https://arxiv.org/abs/2303.01480
- Zhang, L., Rao, A., & Agrawala, M. (2023). Adding conditional control to text-to-image diffusion models (ControlNet; zero-initialised convolutions). *ICCV*. https://arxiv.org/abs/2302.05543
- Zhou et al. (2024). Optimizing multispectral object detection: A bag of tricks and comprehensive benchmarks. *arXiv:2411.18288*. https://arxiv.org/abs/2411.18288

**Encoding and pretraining**
- Gupta, S., Girshick, R., Arbeláez, P., & Malik, J. (2014). Learning rich features from RGB-D images for object detection and segmentation (HHA). *ECCV*. https://arxiv.org/abs/1407.5736
- Thermal Chameleon: task-adaptive tone-mapping for thermal object detection. (2024). *arXiv:2410.18340*. https://arxiv.org/abs/2410.18340

**Training dynamics**
- Huang, Y., Lin, J., Zhou, C., Yang, H., & Huang, L. (2022). Modality competition: What makes joint training of multi-modal network fail in deep learning? (Provably). *ICML*. https://proceedings.mlr.press/v162/huang22e.html
- Liu, X., et al. (2026). Modality dominance-aware optimization for embodied RGB–infrared perception. *arXiv:2601.00598*. https://arxiv.org/abs/2601.00598
- Peng, X., Wei, Y., Deng, A., Wang, D., & Hu, D. (2022). Balanced multimodal learning via on-the-fly gradient modulation (OGM-GE). *CVPR*. https://arxiv.org/abs/2203.15332
- PDMP (2026). *arXiv:2604.05773*. https://arxiv.org/abs/2604.05773 (cited for the dominant-modality result; see literature_review.md)

**Augmentation**
- Kong, L., et al. (2023). LaserMix for semi-supervised LiDAR semantic segmentation. *CVPR*. https://arxiv.org/abs/2207.00026
- Xiao, A., Huang, J., Guan, D., Cui, K., Lu, S., & Shao, L. (2022). PolarMix. *NeurIPS*. https://arxiv.org/abs/2208.00223

**Refinement and evaluation**
- Bouthillier, X., et al. (2021). Accounting for variance in machine learning benchmarks. *MLSys*. https://arxiv.org/abs/2103.03098
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall. https://doi.org/10.1201/9780429246593
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*. https://arxiv.org/abs/1706.04599
- Tang, C., Chen, H., Li, X., Li, J., Zhang, Z., & Hu, X. (2021). Look closer to segment better: Boundary patch refinement for instance segmentation (BPR). *CVPR*. https://arxiv.org/abs/2104.05239

**Tooling**
- Ultralytics 8.4.19 source, checked for the pitfalls in §4; multi-channel input added in [PR #20223](https://github.com/ultralytics/ultralytics/pull/20223).

*AI-assisted search and drafting were used to prepare this guide. The numbers come from the repository's result files. Papers marked arXiv-only are not peer-reviewed.*
