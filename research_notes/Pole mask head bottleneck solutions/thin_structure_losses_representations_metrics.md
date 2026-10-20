# Thin-structure mask losses, representations and evaluation metrics for PoleSight

Scope note. This file adds to `research_notes/Advanced pole segmentation methods/thin_object_instance_segmentation.md` (the "earlier notes"), which already cover the Ultralytics BCE-only mask loss, issue #26436, Boundary IoU Table 4, BMask/PointRend/Transfiner, the TTPLA YOLACT result (22.96 box AP vs 15.72 mask AP), the Kervadec Boundary loss abstract, and the Skeleton Recall Roads row. New here: full Skeleton Recall and clDice tables, cbDice, TopoMortar caveats, Betti matching, Hausdorff/DT loss, crack-loss evidence for focal-Tversky vs Lovász, line/skeleton representations (LS-Net/LSNetv2, HAWP/L-CNN sAP, RT-DLO/mBEST), label-noise and tolerance conventions, and the CULane fixed-width-band metric. The research budget was about 15 tool calls. Several items are abstract-level or search-snippet-level and are flagged as such.

PoleSight facts used below (from the brief): 1024×128 range-view images; poles 1–5 px wide and tens of px tall; native-resolution mask mAP50-95 ≈ 16.6, against ≈ 58–60 for a GT-mask oracle on the same detections; a per-instance Dice term gave +0.65 / +1.17 on range-only and nothing with fusion.

## (a) Which losses train thin masks better, and what are their known failure cases?

### Takeaway
On thin structures (roads, vessels, cracks, nerves), every topology or skeleton loss with published tables improves overlap by well under one Dice point on top of a strong nnU-Net CE+Dice baseline: about +0.1 to +0.3 Dice on Roads, DRIVE and Cracks. Larger gains appear only against weak baselines (FCN on Roads: +2.6 Dice, +6.1 clDice with soft-clDice) or on small, hard datasets (ToothFairy with Skeleton Recall: +2.6 Dice, +2.9 clDice). An independent benchmark, TopoMortar, finds that augmentation and self-distillation let plain CE+Dice beat most topology losses. All published evidence is for semantic segmentation. None is for instance-mask AP. PoleSight's Dice result (helps range-only, nothing with fusion) fits this pattern: these losses give small gains that a stronger model or input absorbs. The cheapest loss with a credible upside is Skeleton Recall (about +8% train time, written into `single_mask_loss`). Expect at most about +1 mask AP. The 16.6 vs 58–60 gap is not a loss problem.

### Cited Findings
**Skeleton Recall loss (Kirchhoff et al., ECCV 2024): full tables**
- Method: skeletonise the GT with Zhang-Suen in 2D, dilate it with a diamond kernel into a "tubed skeleton", and precompute this on the CPU. The loss is soft recall, −Σ(tubed_skel · pred)/Σ tubed_skel. Total loss = CE + soft Dice + w·L_SkelRecall, with w ∈ {0.1, 1.0}. — [arXiv 2404.03010](https://arxiv.org/html/2404.03010v1); code in MIC-DKFZ/Skeleton-Recall (nnU-Net based; repo not opened in this pass).
- nnU-Net results, Dice / clDice / β0 error (baseline → clDice loss → Skeleton Recall):
  - Roads: 78.99/88.79/5.769 → 79.15/89.00/6.539 → 79.25/89.06/4.846.
  - DRIVE: 80.87/80.26/57.00 → 81.05/80.68/44.50 → 80.99/80.83/38.75.
  - Cracks: 94.59/95.76/0.147 → 94.80/95.96/0.142 → 94.88/96.04/0.148.
  - ToothFairy: 71.80/89.16 → 72.36/89.67 → **74.42/92.05**.
  - TopCoW 13-class: 85.36/93.68 → clDice **out of memory** (A100 40 GB) → 86.59/94.35. — [arXiv 2404.03010](https://arxiv.org/html/2404.03010v1)
- HRNet results:
  - Cracks: 94.09 → 94.67 (clDice) → **95.03** (Skeleton Recall) Dice.
  - **DRIVE failure case:** Skeleton Recall *lowered* Dice from 80.34 to **76.08**, while raising clDice from 77.83 to 84.20 and cutting β0 error from 149.3 to 27.25. The loss trades area overlap for connectivity. — [arXiv 2404.03010](https://arxiv.org/html/2404.03010v1)
- Cost: averaged over 5 binary datasets, clDice adds about **88% training time and 52% VRAM**. Skeleton Recall adds about **8% time and 2% VRAM**. — [arXiv 2404.03010](https://arxiv.org/html/2404.03010v1)
- Only two loss weights were tested. No instance-level results are reported. — same source.

**soft-clDice (Shit et al., CVPR 2021)**
- Definitions:
  - Tprec = |S_pred ∩ V_gt| / |S_pred|.
  - Tsens = |S_gt ∩ V_pred| / |S_gt|.
  - clDice = 2·Tprec·Tsens / (Tprec + Tsens).
  - The soft skeleton is built by iterated min/max-pool (erosion/dilation). The iteration count k must be at least the maximum structure radius; k = 5–25 was used.
  - Loss = (1−α)(1−softDice) + α(1−softclDice), with α ∈ [0, 0.5] tuned per dataset. — [arXiv 2003.07311v7](https://arxiv.org/html/2003.07311v7)
- 2D gains over soft Dice, at the best α per metric:
  - Roads FCN: Dice 64.84→67.42, clDice 70.79→76.92.
  - Roads U-Net: Dice 76.23→76.66, clDice 86.83→88.17.
  - DRIVE FCN: Dice 78.23→78.75, clDice 78.02→80.95.
  - DRIVE U-Net (α=0.5): Dice 74.25→75.21.
  - CREMI: Dice 91.54→91.78.
  - The best α differs across metrics. The authors report about **10%** training overhead in their setup, which conflicts with the Skeleton Recall paper's 88% measured inside nnU-Net. — [arXiv 2003.07311v7](https://arxiv.org/html/2003.07311v7); [arXiv 2404.03010](https://arxiv.org/html/2404.03010v1)
- Stated limitations: gains are smallest on simpler data (CREMI, synthetic). The method assumes tubular, sparse foreground with no cavities. It was tested on binary tasks only. — [arXiv 2003.07311v7](https://arxiv.org/html/2003.07311v7)

**cbDice (Shi et al., MICCAI 2024)**
- cbDice adds boundary terms and skeleton radius information to clDice. The motivation is that clDice combined with Dice causes a "diameter imbalance" that favours larger vessels. It was evaluated on TopCoW 2023, DRIVE and Parse 2022, and code is public. I did not retrieve its numbers. — [MICCAI 2024 paper page](https://papers.miccai.org/miccai-2024/129-Paper0458.html); [arXiv 2407.01517](https://arxiv.org/abs/2407.01517v1); summary via [Liner review](https://liner.com/review/centerline-boundary-dice-loss-for-vascular-segmentation) (secondary).

**TopoMortar (2025): an independent check of topology losses**
- Eight losses were compared. clDice gave "the most topologically accurate segmentations". Other topology losses' advantages "depend on the experimental setting". Data augmentation plus self-distillation let CE+Dice "surpass most topology loss functions". The search snippet adds that Betti-error variance is large enough that "almost any loss function" can look best by choosing a seed, and that most prior work reports a single seed. — [arXiv 2503.03365](https://arxiv.org/abs/2503.03365) (abstract plus search snippet; tables not read).

**Betti matching / TopoLoss (persistent homology)**
- Betti matching (Stucki et al., ICML 2023) is a differentiable loss built on induced matchings of persistence barcodes. It reports "significantly" better topology on six datasets while preserving the usual scores, and a later C++ implementation is faster. — [PMLR v202 stucki23a](https://proceedings.mlr.press/v202/stucki23a/stucki23a.pdf) (search snippet; numbers not retrieved).
- TopoNet (Hu et al., NeurIPS 2019) reports CREMI Betti error 3.016 (U-Net) → 1.113. A DMT loss reports 0.982. — [arXiv 1906.05404](https://arxiv.org/pdf/1906.05404) (search snippet).

**Distance-transform / Hausdorff loss**
- Karimi & Salcudean (2019) report about **18–45% lower Hausdorff distance** with no loss of Dice. This covers prostate, liver and pancreas in US/MRI/CT and is not thin structures. A review notes the DT variant has high computational cost. — [arXiv 1904.10030](https://web3.arxiv.org/abs/1904.10030); [pancreas review arXiv 2407.16313](https://arxiv.org/pdf/2407.16313)

**Region-overlap losses on cracks and power lines**
- SCNet (cracks) tested Lovász, Soft-IoU and NeuroIoU as auxiliary losses. Soft-IoU gave the larger gain, so Lovász was not best. The authors note that thin cracks are sensitive to a few pixels of offset. — [arXiv 2112.01426](https://arxiv.org/pdf/2112.01426) (snippet).
- A US patent on concrete cracks claims focal-Tversky beats IoU loss by +6.7% mIoU. This is not peer-reviewed. — [USPTO 12315238](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12315238)
- A SegNet crack study says Dice, Tversky and focal-Tversky beat BCE and Lovász. The abstract wording is ambiguous. — [KNU](https://research.knu.ac.kr/en/publications/image-segmentation-of-concrete-cracks-using-segnet/) (snippet).
- Power lines: class-balanced BCE gives "low dice scores and precision". The authors propose a focal "phi" (Matthews correlation) loss. — [Focal Phi loss, PMC8073893](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8073893/)
- PL-UNeXt adds edge-detail and line-feature auxiliary heads and losses: **70.6 F1 on TTPLA (+1.9)**. — [arXiv 2303.04413](https://www.arxiv.org/abs/2303.04413)

### Inferences
- **Why these losses do little for PoleSight specifically.** For a 1–3 px-wide object, the Zhang-Suen skeleton *is* almost the whole mask, and a radius-1 or radius-2 tubed skeleton is about the GT mask itself. Skeleton Recall then becomes roughly soft recall of the GT mask, and clDice becomes roughly Dice. The topology terms add little beyond the Dice term already tried. Their real lever is connectivity of long shafts and arms: no gaps along the pole, arms attached. That matters for light poles, but mAP50-95 rewards it weakly. (My reasoning; unmeasured.)
- **The likely failure mode is fattening, not thinning.** At stride-4 prototypes, a 2-px shaft is under one prototype cell. Recall-oriented losses (Tversky β>α, Skeleton Recall, positive-weighted BCE) push predictions *wider*, which raises recall but cuts IoU. That is the 3-px-on-2-px case (IoU 0.67). DRIVE-HRNet (Dice −4.3 with Skeleton Recall) is the published example of this trade-off. If anything, use **precision-leaning** settings (Tversky α ≥ β) or a Lovász/soft-IoU term that directly targets IoU. Ablate both directions.
- **Ranked loss options for Ultralytics `single_mask_loss`:**

  | Option | Expected effect on mask AP | Code cost | Evidence |
  |---|---|---|---|
  | Lovász-hinge per instance (IoU surrogate) | 0 to +1 | ~30 lines (port `lovasz_hinge_flat` from bermanmaxim/LovaszSoftmax) | Weak or mixed on cracks |
  | Soft-IoU / Dice (already tried) | +0.6 to +1.2 range-only, ~0 fused | done | PoleSight measured |
  | Skeleton Recall, w=0.1 | ~0; may help arm/shaft continuity | ~25 lines plus GT skeleton precompute (`skimage.morphology.skeletonize` on GT polygons, dilate r=1) | +0.1–2.6 Dice semantic; one −4.3 Dice failure |
  | soft-clDice with k=2–3 | ~0 | ~40 lines (jocpae/clDice `soft_skel`) | <1 Dice on strong baselines; costly |
  | Focal-Tversky | ±; risk of fattening | ~10 lines | Crack-only, weak sources |
  | Boundary / Hausdorff-DT loss | Unknown; DT of a 2-px object is ≤1 px everywhere, so it carries little signal | ~40 lines plus DT precompute | Blob lesions only |
  | Betti matching / TopoLoss | Not worth it at this data size | C++ dependency, slow | Seed-sensitive (TopoMortar) |

- A minimal Skeleton Recall term inside the YOLO per-instance loss: `pred = sigmoid(coeff @ proto)` cropped to the box. With `tskel` = GT skeleton dilated by 1 px, add `w * (1 - (pred*tskel).sum() / tskel.sum().clamp(min=1))`. Note that Ultralytics has GT masks only as rasterised polygons at `mask_ratio` resolution, so the skeleton must be computed at that grid (native with mask_ratio=1).

### Gaps
- No paper found applies clDice, Skeleton Recall, cbDice, Lovász or Tversky to **instance mask AP** of thin objects (poles, power lines, cracks).
- I did not retrieve cbDice or Betti matching numeric tables, or TopoMortar's per-loss tables.
- No OHEM-in-mask-loss study for thin objects was found in this pass.
- No study of positive-weighted BCE (pos_weight) for 1–3 px instance masks was found.

## (b) Alternative representations: centreline+width, polylines/line segments, keypoints, distance fields

### Takeaway
For line-like objects, communities that care about instances (power lines, deformable wires and cables, lanes, wireframes) mostly abandon dense per-instance masks. They predict a semantic thin mask plus centreline/graph post-processing (RT-DLO, mBEST), or they regress line segments and polylines directly (LS-Net, LSNetv2 with bipartite matching, HAWP/L-CNN). They evaluate with distance-tolerant or fixed-width metrics, not raw mask IoU. For PoleSight, the low-cost version is: keep the YOLO box (already good), and predict per instance a vertical centreline (x(y) along the box, or base/top keypoints plus arm keypoints) and a width. Then rasterise a polyline with that width back into a mask for COCO evaluation. That turns mask quality into a 1-D regression problem with sub-pixel precision. No published head-to-head proves this beats dense masks on mask AP, so it needs an in-house test.

### Cited Findings
- **LS-Net** is a single-shot line-segment detector for power lines (classifier plus segment regressor) running at 20.4 FPS. — [arXiv 1912.09532](https://ar5iv.arxiv.org/html/1912.09532)
- **LSNetv2** adds multi-segment detection with a **bipartite matching loss**, trained weakly from **polyline annotations**. It targets LS-Net's failures at line crossings and closely spaced lines. — [UiT Munin 10037/35198](https://munin.uit.no/handle/10037/35198) (abstract-level)
- Weakly supervised power-line detection connects broken segments by approximating lines as piecewise straight. — [DGIST](https://dgist.elsevierpure.com/en/publications/weakly-supervised-power-line-detection-algorithm-using-a-recursiv/) (abstract-level)
- **Wireframe parsing (L-CNN, HAWP).** Evaluation uses structural AP (sAP): a match counts when the summed squared endpoint distances fall below threshold 5/10/15. On Wireframe, L-CNN scores 58.9/62.9/64.9 and HAWP 62.5/66.5/68.2 sAP5/10/15. HAWP runs at 29.5 FPS on V100 with 5.5× fewer proposals than L-CNN. — [HAWP arXiv 2003.01663](https://arxiv.org/pdf/2003.01663); [HAWP repo](https://github.com/Wenchao-M/hawp). (Unverified detail: I recall sAP is computed on a rescaled 128×128 grid. Search did not confirm it.)
- **Deformable linear objects (wires and cables).** RT-DLO does semantic segmentation, then builds a centreline graph and separates instances by topological reasoning. It outputs each instance as a sequence of 2-D points and reports better accuracy and speed than general instance segmenters. — [RT-DLO, TUM portal](https://portal.fis.tum.de/en/publications/rt-dlo-real-time-deformable-linear-objects-instance-segmentation/). mBEST thins a binary mask to skeleton pixels and resolves crossings by minimal bending energy, producing an ordered centreline per instance. — [arXiv 2302.09444](https://arxiv.org/pdf/2302.09444). A 2026 paper reports RT-DLO >30 FPS and +2–3 pp IoU over FASTDLO. — [MotionDLO arXiv 2608.22398](https://arxiv.org/pdf/2608.22398) (snippet).
- Psarras & Pitas frame power-line, pole-like and road-like detection as a separate "elongated object detection" problem. — [AUTH report](https://icarus.csd.auth.gr/wp-content/uploads/2024/12/Elongated-Object-Detection-and-Segmentation-v2.1-1.pdf) (snippet).
- **Lanes (the closest instance-level analogue with a mature metric):** see (d). Lanes are predicted as point sequences, rendered as **30-px-wide bands**, and matched at IoU > 0.5. — [RESA arXiv 2008.13719](https://arxiv.org/pdf/2008.13719); [MMDet culane_metric](https://onedl-mmdetection.readthedocs.io/en/stable/_modules/mmdet/evaluation/metrics/culane_metric.html)

### Inferences
- **Proposed "pole-as-polyline" head for PoleSight.** This is my design; it is not from a paper.
  1. Keep the YOLO detector.
  2. For each detection, regress from the RoI-aligned native-resolution feature (or a 1-D head along box rows) a centre offset x_c(y) for each row y in the box (for example 16–32 bins, interpolated), plus a width w(y) or one width per instance.
  3. For light poles, add 2–3 arm keypoints (shaft-arm junction, arm tip) and rasterise the arm as a second segment.
  4. Loss: smooth-L1 on x_c (sub-pixel) and on w. Optionally add a rasterisation-differentiable soft-mask Dice (render a Gaussian/sigmoid tube of half-width w/2 around the polyline).
  5. To convert back for COCO: rasterise each polyline as a filled polygon of width w at native 1024×128 (OpenCV `cv2.polylines(thickness=round(w))`, or a shapely `LineString.buffer(w/2)` then rasterise), then RLE-encode.

  Cost: medium (a new head plus loss, roughly 200–400 lines), and the GT must be converted from polygons to centrelines. Do this by skeletonising each GT mask and fitting a polyline (e.g. `skimage.morphology.skeletonize` plus the Douglas-Peucker algorithm), with width = area / skeleton length.
- **Why it could win on mask IoU:** the width and centre become continuous regressions, so a 2-px shaft is no longer quantised to a stride-4 prototype grid. Error per row drops to sub-pixel. However, the GT polygons themselves are noisy at the 1-px level (see (c)), so the ceiling is the label noise.
- **Cheap upper-bound test before building anything.** On test-set detections, replace each GT mask by its rasterised skeleton-fit polyline with mean width, and score mask AP against the original GT. If even this "ideal polyline" scores far below the GT-mask oracle (58–60), the representation loses too much (for example arm shapes or width taper) and is not worth building. This is about 50 lines in `analyze.py`.
- **Distance-transform / SDF regression** per instance is a weak fit: inside a 1–5 px object the DT ranges only from 0 to 2.5 px, so it carries almost no information beyond the centreline and width. The polyline parameterisation captures the same thing more directly. (Reasoning.)
- **Bottom-up alternative** (RT-DLO style): a semantic thin-pole mask at stride 1–2 from a UNet-like head, plus instance assignment from YOLO boxes or skeleton connectivity. This avoids the per-instance prototype bottleneck. Its cost is a second head, and the evidence comes from the DLO and wire literature.

### Gaps
- No paper found compares a polyline/centreline representation against dense instance masks on **mask AP** for the same thin-object dataset.
- No LiDAR range-view pole work using polyline or keypoint heads was found in this pass.
- LETR and DeepLSD numbers were not retrieved (budget).

## (c) Label quality: annotation noise relative to 1–2 px width

### Takeaway
For thin structures, annotation noise is on the same scale as the object. The crack-segmentation community therefore routinely accepts a **2-px (sometimes 3–5 px) tolerance band** "to allow for subjective manual labels". Medical work treats a second annotator as an inter-observer reference rather than ground truth (DRIVE). No paper found quantifies how much boundary noise caps instance mask AP for 1–2 px objects. PoleSight can measure it directly: perturb its own GT by ±1 px and score it against itself.

### Cited Findings
- Crack papers accept "transitional areas of about 2 pixels" between crack and non-crack to allow for subjective labels. — [arXiv 2007.00477](https://arxiv.org/pdf/2007.00477)
- Other papers use 2 px, note that 5 px has been used, and observe that CrackForest **overestimates crack width**, which gives high recall and low precision. — [arXiv 1802.02208](https://arxiv.org/pdf/1802.02208)
- A 3-px tolerance has also been used "because cracks have some width". — [arXiv 2507.16851](https://arxiv.org/pdf/2507.16851)
- On CrackForest with zero tolerance, 71.77% F-score is reported as hard to exceed "because of inaccurate annotations". — [HAL 03552780](https://hal-mines-paristech.archives-ouvertes.fr/hal-03552780)
- For thin vessels, "one-pixel differences can change both Dice and topology scores". DRIVE's second manual annotation serves as an inter-observer reference. — [arXiv 2606.06103](https://arxiv.org/pdf/2606.06103) (snippet)
- Under label perturbation, small, intricate structures lose more Dice than large organs. — [arXiv 2504.14795](https://arxiv.org/pdf/2504.14795) (snippet)
- **Spatially Varying Label Smoothing** concentrates soft targets near boundaries, using inter-rater variation where available, and reports better boundary prediction and calibration. — [arXiv 2104.05788](https://arxiv.org/abs/2104.05788v1)
- **STEAL** learns thin boundaries from misaligned GT by refining the GT edges during training (thinning layer plus NMS-style loss). — [arXiv 1904.07934](https://ar5iv.arxiv.org/html/1904.07934)

### Inferences
- **Label-noise ceiling experiment (cheap, about 30 lines).** For each test GT pole mask, create a copy with ±1 px horizontal jitter, or with 1-px dilation/erosion, and compute mask AP of the "perturbed GT" against the GT, using GT boxes with score 1. Example: a 2×40 shaft shifted 1 px has IoU 40/120 = 0.33, which fails every COCO threshold above 0.3. So if annotator placement is uncertain by ±1 px, mAP50-95 on shafts is capped far below 100 even for a perfect model. This puts a number on how much of the 16.6 → 58–60 gap is reachable at all. Note that the 58–60 oracle is itself GT vs GT and contains no annotation noise.
- **Boundary-soft targets for the mask loss:** replace the binary target inside the box with a target that is 1 on the skeleton and 0.5 on the outermost ring of GT pixels (or a Gaussian of distance to the centreline). Cheap (about 15 lines). Evidence comes from SVLS in medical imaging, not from thin objects.
- The polygon-to-mask rasterisation rule (pycocotools fills pixels whose centre is inside the polygon) can change a 1.5-px-wide polygon to 1 or 2 px depending on sub-pixel offset. Check that the training GT (Ultralytics `polygon2mask` at mask_ratio) and the evaluation GT (pycocotools at native resolution) are rasterised identically. A mismatch adds a systematic ±1 px error that no loss can fix.

### Gaps
- No published measurement of inter-annotator agreement for pole or power-line polygons.
- No paper links boundary label noise to an AP ceiling for thin instances.

## (d) Evaluation metrics: fair reporting for few-pixel-wide objects

### Takeaway
Thin-structure benchmarks do not rely on raw mask IoU at high thresholds:
- Cracks use F1/ODS/OIS with a stated 2–3 px tolerance.
- Lanes use IoU of fixed-width (30 px) rendered bands at 0.5.
- Wireframes use endpoint-distance sAP.
- Vessels and roads use clDice and Betti errors next to Dice.
- TTPLA kept COCO AP and got 15.7 mask AP.

For PoleSight, keep COCO mask mAP50-95 for comparability, and always add (1) mask AP50 and AP@[0.25:0.5], (2) a tolerance-based instance metric (dilated-IoU or skeleton F1 at 1–2 px), and (3) clDice per matched instance. Also report the label-noise ceiling and the GT-mask oracle, so readers see the attainable range.

### Cited Findings
- Crack F1/ODS/OIS:
  - ODS uses one threshold for the whole dataset; OIS picks the best threshold per image.
  - Some evaluations thin both prediction and GT to 1 px before matching.
  - Tolerances of 0, 2, 3 and 5 px all appear, and results across them are not comparable. — [arXiv 2408.12815](https://arxiv.org/pdf/2408.12815); [arXiv 1901.06340](https://arxiv.org/pdf/1901.06340); [arXiv 2303.05957](https://arxiv.org/pdf/2303.05957)
- CULane:
  - Each lane is a **30-px-wide** line, and a prediction is TP if band IoU > 0.5; F1 is reported.
  - The MMDet implementation buffers the polyline by half-width (shapely) and takes the area ratio.
  - Some papers sweep IoU 0.3–0.5. — [RESA](https://arxiv.org/pdf/2008.13719); [MMDet culane_metric](https://onedl-mmdetection.readthedocs.io/en/stable/_modules/mmdet/evaluation/metrics/culane_metric.html); [arXiv 2210.05097](https://arxiv.org/pdf/2210.05097)
- Wireframe sAP uses endpoint-distance matching at thresholds 5/10/15. — [HAWP](https://arxiv.org/pdf/2003.01663)
- clDice as a metric is the harmonic mean of topology precision and sensitivity. Topology-loss benchmarks report Dice, clDice, β0 and β1 errors. — [clDice](https://arxiv.org/html/2003.07311v7); [Skeleton Recall](https://arxiv.org/html/2404.03010v1)
- TopCoW reports Dice, clDice and β0 error. — [TopCoW assessment](https://topcow23.grand-challenge.org/assessment/)
- Betti-error variance across seeds is large, and most papers report one seed. — [TopoMortar arXiv 2503.03365](https://arxiv.org/pdf/2503.03365) (snippet)
- From the earlier notes: Boundary IoU collapses to Mask IoU for small objects, so it is not a fix here. — [Boundary IoU, arXiv 2103.16562](https://arxiv.org/abs/2103.16562)

### Inferences
**Recommended PoleSight reporting table** (all at native 1024×128, same detections):
1. Box mAP50-95 and mask mAP50-95: COCO, for comparability.
2. Mask AP50 and **mask AP@[0.25:0.05:0.5]**: pycocotools with custom `params.iouThrs`, a 1-line change.
3. **Tolerant mask AP** (my proposal, by analogy with crack tolerance and CULane bands). Before computing IoU, dilate both prediction and GT by r = 1 px (3×3) and report AP50-95 on the dilated masks. Alternatively, compute IoU between GT and prediction where pixels within r of the other mask count as matched. For a 2-px shaft predicted at 3 px, plain IoU 0.67 becomes 4/5 = 0.80 with 1-px horizontal dilation. For a 1-px offset, IoU goes from 0.33 to 3/5 = 0.60. Implement it by wrapping pycocotools: dilate the RLEs before `maskUtils.iou`. About 40 lines.
4. **Skeleton-F1 at 1–2 px tolerance per matched instance**: skeletonise prediction and GT, then compute precision and recall of skeleton pixels within distance r using `scipy.ndimage.distance_transform_edt`. Also report **clDice per instance**. These measure "is the pole there and continuous" and do not depend on width.
5. **Width error** (mean |w_pred − w_gt| in px) and centreline offset (px). These diagnose fattening versus misplacement directly.
6. **Ceilings**: the GT-mask oracle (58–60) and the ±1-px label-noise ceiling from (c). Per class: fence, gantry, light, traffic.

Use AP_S from COCO with caution. COCO area bins (<32²) put almost every pole in "small", so the bins carry no information. Consider bins by **width** (1–2, 3–5 px) instead.

### Gaps
- No standard instance-level, tolerance-based mask AP exists in the literature. Item 3 is my construction and needs to be stated as such in any write-up.
- I found no paper reporting TTPLA with tolerant or skeleton metrics.
