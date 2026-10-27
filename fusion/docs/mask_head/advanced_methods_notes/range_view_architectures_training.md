# Range-view LiDAR segmentation architectures and range-view-specific training strategies, with emphasis on thin classes (pole, traffic-sign, trunk, fence)

Scope note: this file adds to the existing reviews in `fusion/docs/` (`literature_review.md`, `fusion_sota.md`, `research_notes/range_view_channel_ablations.md`, `research_notes/thin_small_objects.md`). Those files already cover several things, which are not repeated here: channel ablations (SqueezeSeg/V2 mask, SalsaNet leave-one-out, reflectivity, normals), the RangeFormer Table 2 resolution sweep (W = 512/1024/2048 for RangeNet++/CENet/RangeFormer, pole/sign/trunk), STR crop results, the vertical-stride conventions of RangeNet++/CENet/RangeFormer/RangeViT/FRNet, and RangeSAM. This file adds: a wider per-class test-set table that includes fence, panoptic per-class PQ for pole/sign/trunk/fence, the mechanics and measured effects of RangeAug, WPD, LaserMix and FrustumMix, the pretraining/low-label evidence, the post-processing evidence, the FMVNet stem/no-return results, and a transferability assessment for PoleSight.

Evidence labels: **[PDF-T]** = read from the paper's extracted PDF text in this session. **[HTML]** = read from the arXiv HTML through a summarising fetch tool, so the numbers are likely but should be spot-checked before they go in a paper. **[Unverified]** = from search snippets or secondary sources only.

---

## Q1. Range-view architectures: mechanics, inputs, per-class pole / traffic-sign / trunk / fence IoU, code

### Takeaway
On the SemanticKITTI test set, range-view methods span pole IoU 47.9 (RangeNet++) to 66.4 (RangeFormer) and traffic-sign IoU 55.9 to 67.7. The four classes rank as trunk > fence ≈ sign > pole for nearly every method, so pole is the hardest of the four. The largest jumps come from two things: keeping full resolution at the stem (CENet, FMVNet's 1×1 stem worth +8.5 mIoU) and RangeFormer's full recipe (transformer, RangeAug, RangePost, Cityscapes pretraining). The decoder or backbone family matters less. Every top method uses 5–6 stacked channels (x, y, z, range, intensity, with or without a validity mask) and a stride-1 full-resolution stem.

### Cited Findings

**Per-class IoU, SemanticKITTI test set (single scan, %)**

| Method (venue) | Type | mIoU | fence | trunk | pole | traffic-sign | Source |
|---|---|---|---|---|---|---|---|
| RangeNet++ (IROS'19) | RV, DarkNet53, 64×2048 | 52.2 | 58.6 | 55.1 | 47.9 | 55.9 | MaskRange Table 1 [PDF-T] |
| SqueezeSegV3 (ECCV'20) | RV, spatially-adaptive conv | 55.9 | 59.4 | 58.7 | 49.6 | 58.9 | MaskRange Table 1 [PDF-T] |
| SalsaNext (ISVC'20) | RV, ResNet-ish U-Net, 64×2048 | 59.5 | 64.2 | 63.6 | 54.3 | 62.1 | MaskRange Table 1 [PDF-T]; FRNet Table X [HTML] agrees |
| FIDNet (IROS'21) | RV, ResNet34 + interpolation decoder | 59.5 | 60.5 | 64.4 | 53.3 | 62.8 | MaskRange Table 1 [PDF-T] |
| Lite-HDSeg (ICRA'21) | RV | 63.8 | 65.0 | 65.8 | 59.5 | 67.7 | MaskRange Table 1 [PDF-T] |
| KPRNet (ECCVW'20) | RV + KPConv refinement | 63.1 | 68.4 | 69.8 | 58.7 | 64.1 | MaskRange Table 1 [PDF-T] |
| CENet (ICME'22) | RV, ResNet34, stride-1 stem, multi-scale concat, aux heads | 64.7 | 66.2 | 69.7 | 61.5 | 67.6 | MaskRange Table 1 [PDF-T] |
| MaskRange (arXiv'22) | RV, CENet pixel decoder + Mask2Former-style transformer decoder | 66.1 | 65.2 | 68.5 | 60.2 | 66.6 | MaskRange Table 1 [PDF-T] |
| FMVNet (arXiv'24) | RV, ConvNeXt-T with 1×1 stride-1 stem, UPer head | 68.0 | 69.3 | 71.4 | 63.0 | 66.8 | FMVNet test table [HTML] |
| RangeViT (CVPR'23) | RV, conv stem + ViT (2×8 patches) + conv decoder, CS-pretrained | — | 69.0 | 70.6 | 60.8 | 64.7 | RangeViT Table 8 [HTML] |
| RangeFormer (ICCV'23) | RV, 4-stage transformer, RangeAug, RangePost | 73.3 | 70.1 | 73.3 | 66.4 | 66.6 | FRNet Table X [HTML]; RangeFormer Table 2 [HTML] |
| FRNet (arXiv'23 / TIP'25) | Frustum-range: CENet 2D backbone + per-point frustum features | — | 71.0 | 73.2 | 64.7 | 67.3 | FRNet Table X [HTML] |
| *Cylinder3D (CVPR'21), voxel, reference* | voxel | 67.8 | 66.5 | 71.8 | 62.6 | 65.6 | MaskRange Table 1 [PDF-T] |
| *SPVNAS (ECCV'20), voxel, reference* | point-voxel | 67.0 | 66.9 | 73.4 | 64.3 | 67.3 | MaskRange Table 1 [PDF-T] |

Sources: [MaskRange, arXiv 2206.12073](https://arxiv.org/abs/2206.12073); [FRNet, arXiv 2312.04484](https://arxiv.org/html/2312.04484); [RangeViT, arXiv 2301.10222](https://arxiv.org/html/2301.10222v2); [FMVNet, arXiv 2405.10175](https://arxiv.org/html/2405.10175); [RangeFormer, arXiv 2303.05367](https://arxiv.org/html/2303.05367v3)

- **Conflict on FRNet pole:** the summary fetched in this session gives FRNet pole 64.7 and sign 67.3, but the earlier note in `thin_small_objects.md` reported pole 67.3 and sign 67.3. One of the two is probably a column shift. Check the PDF before citing. — [FRNet](https://arxiv.org/html/2312.04484) [HTML]
- **Mechanics, by method:**
  - **CENet:** a stride-1 stem of three 3×3 convolutions, ResNet34 stages with stride 2 in H and W (maximum stride 8), all scales upsampled to full resolution and concatenated, plus auxiliary heads used only in training. Input is 5 channels (xyz, range, remission) at 64×2048. Code: github.com/huixiancheng/CENet. — already in `thin_small_objects.md`; MaskRange uses CENet as its pixel decoder and reports that MaskRange "introduces 1.113 M extra parameters and only 2.2 more GFlops" over CENet — [MaskRange Sec. 4.4](https://arxiv.org/abs/2206.12073) [PDF-T]
  - **FMVNet:** ConvNeXt-Tiny with the 4×4 stride-4 patchify stem replaced by a 1×1 stride-1 conv. SemanticKITTI val mIoU goes **59.5 → 68.0** (+8.5), and auxiliary FCN heads on stages 3–4 take it to 68.6. The FMVNet stem (68.6) beats a CENet-style stem (68.2) and a PointNet stem (67.6). Fast-FMVNet (4.31 M params, 48 FPS) reaches 67.4 val. Val per-class for FMVNet / Fast-FMVNet: pole 63.7 / 63.8, sign 50.6 / 50.2, trunk 69.7 / 70.4, fence 64.1 / 63.0. Input: range, x, y, z, remission, mask. — [FMVNet](https://arxiv.org/html/2405.10175) [HTML]
  - **RangeViT:** a conv stem replacing ViT's linear patch embedding is worth **+4.3 mIoU** on nuScenes val (65.52 → 69.82). Input C = 5 (range, x, y, z, intensity), with no channel ablation. — [RangeViT Table 1](https://arxiv.org/html/2301.10222v2) [HTML]
  - **RangeFormer:** 6 input channels (x, y, z, depth, intensity, existence flag). Losses are cross-entropy, Lovász-Softmax and a boundary loss. One main head plus four auxiliary heads. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
  - **FRNet:** CENet as the 2D backbone. The frustum grid is 64×512 (SemanticKITTI) and 32×480 (nuScenes, SemanticPOSS). Per-point features are fused back at each stage, so no KNN post-processing is needed. AdamW, OneCycle, 50 epochs. Code: github.com/Xiangxu-0103/FRNet. — [FRNet](https://arxiv.org/html/2312.04484) [HTML]
- Recent range-view work: a RetNet-based range-view model (WACV 2026) claims state of the art among range-view methods on 2 of 3 datasets (SemanticKITTI, PandaSet, SemanticPOSS) in real time. Per-class numbers were not retrieved. — [WACV 2026 poster page](https://wacv.thecvf.com/virtual/2026/poster/201) [Unverified]

### Inferences
- From CENet to RangeFormer/FRNet (about +5 pole, about +4 fence), the gains on thin classes are about the same size as the mIoU gains. No architecture shows a pole-specific advantage, so poles behave like the hardest member of a generic difficulty ranking.
- The FMVNet stem ablation (+8.5 mIoU from removing the stride-4 stem) is the strongest single-number argument that YOLO's early 4× downsampling (P1/P2 at stride 2/4) is a bad fit for 128-row range images. PoleSight could test this directly by replacing the YOLO stem's first strided conv with stride (1,1) or (1,2).

### Gaps
- No per-class numbers for these four classes were found on Paris-Lille-3D or Toronto-3D for any **range-view** network. Range-view methods are not benchmarked on those MLS datasets in what was found ([Toronto-3D](https://arxiv.org/pdf/2003.08284), [Paris-Lille-3D](https://arxiv.org/pdf/1712.00032) only describe the data).
- SemanticPOSS per-class tables (pole, traffic sign, trunk, fence) for CENet/FRNet/FMVNet could not be extracted: the PDF layout was unreadable, and FRNet reports only POSS mIoU (FRNet 53.5).
- nuScenes-lidarseg has no pole/sign/trunk/fence classes (it merges them into "manmade"/"barrier"/"traffic_cone"), so nuScenes cannot answer this question.
- RangeSeg, WaffleIron and RangeUDF were not investigated in this budget. WaffleIron is a point/2D-plane hybrid, not a range-image network, so it is less relevant.

---

## Q2. Range-view instance and panoptic methods and their thin-object performance

### Takeaway
Range-view panoptic methods treat pole, sign, trunk and fence as **stuff**. SemanticKITTI has no pole instances, so no published LiDAR panoptic method reports instance-level (PQ-thing) results for poles. On SemanticKITTI test, pole PQ is ~33 for RangeNet++ + PointPillars and ~49 for Panoster and EfficientLPS. The best range-view panoptic models (EfficientLPS 57.4 PQ, RangeFormer 64.2 PQ) derive instances bottom-up, from centre heatmaps + offsets or clustering, not from mask heads. MaskRange (53.1 PQ) is the only range-view method using Mask2Former-style mask classification, which is the paradigm closest to 2D instance segmentation.

### Cited Findings
**Per-class PQ on the SemanticKITTI test set (%)**

| Method | Representation | PQ (all) | fence | trunk | pole | sign |
|---|---|---|---|---|---|---|
| RangeNet++ + PointPillars | RV semantic + BEV detector | 37.1 | 38.2 | 34.6 | 32.8 | 47.4 |
| LPSAD | RV, bottom-up | 38.0 | 37.3 | 30.3 | 31.3 | 45.8 |
| PanopticTrackNet | RV-based | 43.1 | 42.9 | 42.0 | 33.4 | 51.1 |
| KPConv + PointPillars | point + BEV | 44.5 | 49.0 | 53.9 | 46.2 | 46.8 |
| Panoster (KPConv) | point, learned clustering | 52.7 | 48.0 | 55.7 | 48.9 | 59.8 |
| EfficientLPS | RV, EfficientPS-style 2D panoptic net | 57.4 | 53.0 | 52.4 | 48.8 | 61.6 |

Source: [EfficientLPS Table II](https://arxiv.org/abs/2102.08009) [PDF-T]. The Panoster/RangeNet++/KPConv rows match [Panoster Table II](https://arxiv.org/abs/2010.15157) [PDF-T]. Column order was mapped from the standard things-then-stuff order and cross-checked against EfficientLPS's statement that it beats Panoster on every stuff class "with the exception of trunk and pole" (52.4 < 55.7, 48.8 < 48.9 ✓).

- **Overall PQ of range-view panoptic methods, SemanticKITTI test:** MaskRange 53.1 (PQTh 44.9, PQSt 59.1, 25 FPS); Panoptic-PolarNet (BEV) 54.1; DS-Net (cylinder voxel) 55.9; EfficientLPS 57.4 — [MaskRange Table 2](https://arxiv.org/abs/2206.12073) [PDF-T]. CPSeg (RV, cluster-free): 56.9 PQ, the best of the real-time (>10 Hz) models — [CPSeg](https://arxiv.org/abs/2111.01723) [PDF-T]. Panoptic-RangeFormer: **64.2 PQ** (PQ† 69.5, RQ 75.9, SQ 83.8), or 61.8 PQ with STR — [RangeFormer Table 4](https://arxiv.org/html/2303.05367v3) [HTML]
- **Instance mechanisms:**
  - Panoptic-RangeFormer predicts a centre heatmap and per-pixel XY offsets for thing pixels, then fuses with semantics by majority voting, following Panoptic-PolarNet. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
  - EfficientLPS runs a 2D proposal-based panoptic network (Mask R-CNN-style instance head) on the projected range image. Its nuScenes baselines trained **Mask R-CNN on projected range images** and back-projected the masks. — [EfficientLPS Sec. IV](https://arxiv.org/abs/2102.08009) [PDF-T]
  - CPSeg uses a range-image encoder with dual decoders, then a cluster-free instance step that groups foreground points through connected "pillars" in a dynamic grid. Its text notes that surface normals indicate "a pole-like or wall-like object". — [CPSeg](https://arxiv.org/abs/2111.01723) [PDF-T]
  - MaskRange uses a mask-classification transformer decoder (queries → class + mask) on top of the CENet pixel decoder. It extends to panoptic "without any bounding-box supervision or extra hyperparameters tuning". — [MaskRange](https://arxiv.org/abs/2206.12073) [PDF-T]
- Panoster's authors say PQ† (which ignores RQ for stuff) is used because stuff classes include "instances, such as traffic sign, pole, and trunk". This confirms that in SemanticKITTI these are evaluated without instance separation. — [Panoster](https://arxiv.org/abs/2010.15157) [PDF-T]
- Thin-object failure mode in projection-based panoptic models: EfficientLPS says small objects (bicyclist, motorcyclist) "are adversely affected during the projection of point cloud, rendering them very close to other objects", and that point-based clustering helps there. — [EfficientLPS](https://arxiv.org/abs/2102.08009) [PDF-T]

### Inferences
- For PoleSight, which needs **instance** masks of poles, the closest prior art is (a) EfficientLPS-style or Mask R-CNN-on-range-image, (b) MaskRange-style mask classification, or (c) the RangeFormer/Panoptic-PolarNet centre+offset approach. Of these, (b) maps most directly onto a modern 2D instance-segmentation head (Mask2Former, YOLO-seg-like prototype masks). (c) suits poles well: one centre per pole, and offsets along a mostly vertical, compact object.
- The pole PQ ceiling of ~49 on SemanticKITTI (stuff-style, 64-beam car LiDAR) is a rough reference for "segmenting pole pixels in range images". PoleSight's mask mAP50-95 ≈ 10–11 uses a much stricter metric (instance-level, IoU sweep up to 0.95) on far fewer images, so the two are not comparable.

### Gaps
- No LiDAR panoptic benchmark treats poles as things, so there are no published PQ-thing or AP numbers for pole instances in range images. The closest evidence is the pseudo-label pole segmenter (Dong et al., F1 ~0.59–0.67), already in `thin_small_objects.md`.
- MaskRange's per-class PQ table and the CPSeg per-class table were not extracted (rotated PDF columns).
- CenterLPS and other 2024–2026 range-view panoptic methods were not checked.

---

## Q3. Input design: channels, no-return pixels, aspect ratio and stride

### Takeaway
(Channel ablations are covered in `range_view_channel_ablations.md`.) The additional findings here are the FMVNet evidence for **filling** no-return pixels and for a **stride-1 stem**, and the FRNet evidence that **horizontal-only interpolation** of empty pixels helps (+0.6 mIoU, 1×3 window) while larger windows hurt. Validity/existence flags are standard in recent methods (RangeFormer, FMVNet).

### Cited Findings
- FMVNet fills missing range pixels in two steps. First, Scan Unfolding++ (ring indices, skewing deskewed scans, a look-up table) avoids creating holes. Second, range-dependent KNN interpolation (KKNNI) fills each remaining invalid pixel by copying the **same-row** valid neighbour with the **smallest range**. Neighbours from other scan lines are explicitly not used. — [FMVNet](https://arxiv.org/html/2405.10175) [HTML]
- FRNet RangeInterpolation: baseline 67.0 → **67.6** SemanticKITTI val with a **horizontal 1×3** window; a 5×5 window drops to **66.6**. — [FRNet Tables IV, VI](https://arxiv.org/html/2312.04484) [HTML]
- RangeFormer input: x, y, z, depth, intensity, **existence flag** (6 channels). — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
- Stem design: FMVNet's 1×1 stride-1 stem gives +8.5 mIoU over ConvNeXt's 4×4/4 patchify stem. RangeViT's conv stem gives +4.3 mIoU over a linear patch embedding. — [FMVNet](https://arxiv.org/html/2405.10175), [RangeViT](https://arxiv.org/html/2301.10222v2) [HTML]

### Inferences
- About half of PoleSight's pixels are no-return, so two cheap tests follow: (i) add an explicit validity channel, and (ii) fill holes in the range channel horizontally with a min-range rule before rendering. Both are pure preprocessing. The min-range rule keeps foreground (pole) depth instead of letting background bleed into the pole silhouette.

### Gaps
- No study measured the effect of hole filling specifically on pole IoU.

---

## Q4. Training strategies: mixing/copy-paste, TTA, post-processing, losses, class balancing

### Takeaway
Range-view-specific mixing and pasting is the best-documented lever for thin and rare classes. MaskRange's Weighted Paste Drop raised val mIoU **59.1 → 66.8** for a mask-classification model, but only **+1.55** for the per-pixel CENet. Its effect on pole was +1.4 IoU. RangeAug (RangeMix/Union/Paste/Shift) is part of RangeFormer's recipe. LaserMix gives +3.5 to +7.2 mIoU in low-label range-view training, and its pole gain is large only at 1% labels. KNN back-projection hurts range-view results according to FRNet. TTA gives ~+1 mIoU.

### Cited Findings
- **RangeAug (RangeFormer):** applied in sequence with probabilities [0.9, 0.2, 0.9, 1.0]:
  - **RangeMix:** split both scans into k_mix ∈ [2, 6] inclination bands and swap matching rows.
  - **RangeUnion:** fill 50% of one scan's empty cells with the other scan's points.
  - **RangePaste:** copy tail-class points from a second scan into the **same range-image positions**.
  - **RangeShift:** roll along the azimuth by W/4–3W/4.

  Per-augmentation numbers are shown only in a figure (Fig. 5b), not in text. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
- **Weighted Paste Drop (MaskRange):** paste long-tail objects from frame 2 into frame 1, drop frequent-class points (e.g. road, car) from frame 1, and weight both by class frequency. The paste can place "a 'trunk' in the middle of a road" to weaken context priors. Pole, traffic-sign and trunk are designated long-tail classes. — [MaskRange Sec. 3.2, App.](https://arxiv.org/abs/2206.12073) [PDF-T]
  - Ablation (SemanticKITTI val, 64×2048): MaskRange common aug 59.10 → **WPD 66.80** (+7.70). CENet + WPD: 62.70 → 64.25 (+1.55). WPD beats Mix3D and Instance Paste by ≥1.2 mIoU. — [MaskRange Table 3](https://arxiv.org/abs/2206.12073) [PDF-T]
  - Per-class (MaskRange val, common aug → WPD): pole 64.65 → **66.03**, sign 48.85 → 49.81, trunk 69.12 → 70.40, fence 60.79 → 61.78. The big wins are on bicycle (14.5 → 59.1) and motorcycle (39.0 → 67.5). — [MaskRange Table 6](https://arxiv.org/abs/2206.12073) [PDF-T]
  - The authors argue that mask-classification/transformer decoders "usually require more training data" and are prone to context reliance, which is why augmentation matters much more for them than for CENet. — [MaskRange](https://arxiv.org/abs/2206.12073) [PDF-T]
- **Loss:** MaskRange's weighted focal loss beats weighted CE (Table 3 rows 6–7). Data-dependent upsampling adds +0.24 mIoU. — [MaskRange](https://arxiv.org/abs/2206.12073) [PDF-T]. RangeFormer combines CE, Lovász-Softmax and a boundary loss, with no weights given. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
- **LaserMix (CVPR'23), range view (FIDNet), sup-only → LaserMix mIoU:**
  - SemanticKITTI: 1% 36.2 → 43.4; 10% 52.2 → 58.8; 20% 55.9 → 59.4; 50% 57.2 → 61.4.
  - nuScenes: 1% 38.3 → 49.5; 10% 57.5 → 68.2.
  - Per-class pole: 1% **52.5 → 59.0**, 10% 59.0 → 58.8. Sign: 1% 35.7 → 41.7, 10% 44.2 → 45.3.
  - Mixing alternates inclination bands between two scans.

  — [LaserMix Tables 1, 9](https://arxiv.org/html/2207.00026) [HTML]
- **FrustumMix (FRNet), semi-supervised SemanticKITTI with an FRNet backbone, 1% labels:** FrustumMix 55.8 vs LaserMix 52.9 vs supervised-only 51.9. — [FRNet Table II](https://arxiv.org/html/2312.04484) [HTML]. **Conflict:** a second fetch of the same page gave FRNet sup-only at 1% / 10% / 20% / 50% = 44.9 / 60.4 / 61.8 / 63.1 and FrustumMix = 55.8 / 64.8 / 65.2 / 65.4. The 1% sup-only value (44.9 vs 51.9) needs checking against the PDF.
- **Post-processing:**
  - FRNet's pilot study shows KNN back-projection makes range-view 3D results drop "severely" across K. Figures are given only as a plot. — [FRNet](https://arxiv.org/html/2312.04484) [HTML]
  - RangeViT: replacing KNN with a KPConv 3D refiner raises nuScenes val 73.83 → 74.60. — [RangeViT](https://arxiv.org/html/2301.10222v2) [HTML]
  - RangeFormer's RangePost is reported better than KNN, but only in a figure. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
- **TTA:** +1.1 mIoU on SemanticKITTI and +1.3 on nuScenes for FRNet. — [FRNet](https://arxiv.org/html/2312.04484) [HTML]

### Inferences
- PoleSight evaluates in 2D, so KNN back-projection is irrelevant. Its "many-to-one" problem only matters if masks are lifted to 3D later.
- RangePaste and WPD are directly portable to PoleSight. Copying a pole instance mask (pixels from all channels) to the **same row band** of another image keeps the elevation and range statistics consistent, because range images are not translation-invariant vertically. Pasting at random rows would break that. The MaskRange result suggests that the more query/transformer-like the head, the more paste augmentation matters. For per-pixel CNNs, expect ~+1–2 points.
- RangeMix and LaserMix (row-band swaps) can also be used, but they cut instances crossing band boundaries. For instance labels, the swap boundaries should avoid cutting through pole masks, or the masks must be re-split.

### Gaps
- Exact per-augmentation and RangePost-vs-KNN numbers from RangeFormer (figures only) were not extracted.
- No study of PolarMix in a pure 2D range-image setting with per-class pole numbers was retrieved.
- No instance-level copy-paste study for range-view **instance** segmentation was found.

---

## Q5. Pretraining and self-supervision; low-label regimes

### Takeaway
2D image pretraining transfers to range images with modest gains: RangeViT +2.8 mIoU from Cityscapes over random init, RangeFormer +1.5 / +1.0 from Cityscapes. Cityscapes beats ImageNet in both cases. Most label-efficiency evidence for range view is semi-supervised mixing (LaserMix, FrustumMix: +4 to +11 mIoU at 1–10% labels), not self-supervised pretraining. No range-image masked-autoencoder paper with SemanticKITTI 1%/10% results was found.

### Cited Findings
- RangeViT pretraining, nuScenes val: random 72.37; DINO-IN1k 73.33; IN21k 74.77; **Cityscapes 75.21**. — [RangeViT Table 4](https://arxiv.org/html/2301.10222v2) [HTML]
- RangeFormer pretraining (val, SemanticKITTI / nuScenes): none 68.1 / 77.1; ImageNet 68.9 / 77.6; **Cityscapes 69.6 / 78.1**. Cityscapes pretraining runs 20 epochs before 60 epochs on SemanticKITTI. — [RangeFormer Table 6](https://arxiv.org/html/2303.05367v3) [HTML]
- MaskRange trains its backbone from scratch, arguing that "the ImageNet pre-trained model is not suitable" for range images because of the different statistics and channel counts. — [MaskRange Sec. 3.1](https://arxiv.org/abs/2206.12073) [PDF-T]
- Occupancy-MAE (voxel) and MAELi (WACV'24) are masked-autoencoder pretraining for LiDAR, aimed at **voxel/point** detectors, not range images. Occupancy-MAE reports reaching detection parity with ~50% (car) / ~75% (pedestrian) of the labels. — search snippets for [MAELi](https://mlanthology.org/wacv/2024/krispel2024wacv-maeli) [Unverified]
- Low-label range-view numbers: LaserMix and FrustumMix (see Q4).

### Inferences
- For PoleSight (~870 images), the closest analogue is RangeViT/RangeFormer's "segmentation-pretrained 2D weights on range images" result. Since COCO-pretrained YOLO already uses this, the literature suggests a few points at most from a better 2D source (Cityscapes over ImageNet). An in-domain gain from self-supervised pretraining on unlabelled PoleSight scans is plausible but untested in the literature for range images.
- A LaserMix/FrustumMix-style **semi-supervised** loop (mean teacher on unlabelled MLS range images, with row-band mixing) is the method with the strongest evidence for range view in low-label regimes. It is applicable if PoleSight has unlabelled scans.

### Gaps
- I found no reliable source for range-image MAE or ALSO-style pretraining evaluated at SemanticKITTI 1%/10% with range-view backbones. ALSO and Occupancy-MAE target voxel/point backbones.

---

## Q6. Which methods are easy to adapt to 2D instance masks?

### Takeaway
The easiest to transplant into a 2D instance pipeline such as YOLO-seg or Mask R-CNN are **input/stem design** (stride-1 or anisotropic stem, validity channel, horizontal min-range hole filling), **range-view paste augmentation** (RangePaste/WPD with row-preserving placement), **inclination-band mixing** with instance-aware boundaries, **Cityscapes-style segmentation pretraining**, and **TTA**. Architectures that are inherently semantic, such as CENet/RangeFormer/FRNet, need an instance head. The proven options are a centre+offset head (Panoptic-RangeFormer, Panoptic-PolarNet style), a mask-classification decoder (MaskRange), or Mask R-CNN on range images (EfficientLPS baselines).

### Cited Findings
- Mask R-CNN trained directly on projected range images and back-projected was a working nuScenes panoptic baseline. — [EfficientLPS](https://arxiv.org/abs/2102.08009) [PDF-T]
- MaskRange's mask-classification decoder yields panoptic output "without any bounding-box supervision". — [MaskRange](https://arxiv.org/abs/2206.12073) [PDF-T]
- Panoptic-RangeFormer: centre heatmap + offset head, fused with semantics by majority vote. — [RangeFormer](https://arxiv.org/html/2303.05367v3) [HTML]
- FRNet's frustum-point fusion and RangeViT's 3D refiner exist to fix 3D back-projection, which PoleSight does not need for 2D evaluation. — [FRNet](https://arxiv.org/html/2312.04484), [RangeViT](https://arxiv.org/html/2301.10222v2) [HTML]

### Inferences (transferability ranking for PoleSight; my judgement)
1. **High value, low effort:** native-resolution training (no 1024 → 640 downscale; STR-style crops), a stride-1 or (1,2)-stride stem (FMVNet: +8.5 mIoU in semantic seg), a validity channel, and min-range horizontal hole filling.
2. **High value, medium effort:** row-preserving pole copy-paste (RangePaste/WPD) with class-frequency weighting, plus focal/Lovász or boundary loss on masks.
3. **Medium:** a CENet/FMVNet-style semantic backbone with a centre+offset instance head. Poles are vertically compact and rarely overlap in range images, so centre grouping should work and may beat box-based NMS on thin, tall boxes.
4. **Uncertain:** MaskRange-style query decoders. Its own data shows they underperform CENet without heavy augmentation (59.1 vs 62.7), a warning for an 870-image dataset.
5. **Low relevance:** KNN/RangePost/3D refiners (3D-only problems) and nuScenes evidence (no pole class).

### Gaps
- No paper evaluates any of these range-view techniques with a COCO-style instance mAP metric. Every transfer estimate above is an extrapolation from semantic mIoU or stuff-PQ.
