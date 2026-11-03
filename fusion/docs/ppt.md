---
marp: true
title: PoleSight thin-pole segmentation, status
paginate: true
---

# PoleSight: thin-pole instance segmentation in LiDAR range images

**Status update for the project meeting.** Intensity–range fusion and the mask-head bottleneck.

- **Task:** instance masks for 4 pole classes (fence, gantry-sign, light, traffic) in 1024×128 range-view images. 870 train / 109 test frames.
- **Metric:** mask mAP50-95 scored at the **native 1024×128 frame**. Ultralytics' default scores masks on an imgsz/4 grid and overstates thin-object quality 2–4.5×: the 15 IVCNZ baselines, retrained, score 6–11 on that grid and 1.7–3.9 at the native frame. The native scorer was cross-checked against pycocotools on the same masks: 0.4–0.7 points apart, identical ranking.
- **Result:** a second-stage refiner that also sees the detector's mask, on RF-DETR-Seg box fusion, takes the best pipeline to **27.66** mask mAP50-95 on the test split (pycocotools; one refiner seed), from 4.5 for the original range-only baseline. That is the level of the ground truth itself moved by 1 px (27.3). The YOLO line alone: native mask mAP50-95 went from **3.9 to 18.9** (YOLO11) and **4.5 to 19.4** (YOLO26), 5-seed means: about 4–5× the original 640-px range-only baseline. The gain from the mask-head fix holds on 5 seeds.

---

## 1. Current approaches

What we use and the published work each component builds on. Links open the paper; the full references with DOIs are on the last slide. All are peer-reviewed.

| # | Approach | What it does in PoleSight | Builds on |
|---|---|---|---|
| A | YOLO-seg prototype masks | Base instance segmenter (YOLO11m-seg, YOLO26m-seg, COCO-pretrained). A mask is a linear combination of 32 prototypes, cropped to the box | [Bolya et al., *YOLACT*, ICCV 2019](https://arxiv.org/abs/1904.02689) |
| B | Early fusion (channel stacking) | Packed 8-bit `[I, R, I]` image into the unchanged 3-channel model | [Casado-Coscolla et al., *Point-cloud instance segmentation for spinning laser sensors*, J. Imaging 2024](https://doi.org/10.3390/jimaging10120325) |
| C | Late fusion | Intensity and range models fused at test time with Weighted Boxes Fusion; masks are score-weighted mean probabilities | [Solovyev et al., *Weighted boxes fusion*, Image and Vision Computing 2021](https://doi.org/10.1016/j.imavis.2021.104117) |
| D | Mid fusion (two-stream) | Two backbones, zero-init 1×1 fusion at P3–P5, warm-started per modality; range+range control | [Shen et al., *ICAFusion*, Pattern Recognition 2024](https://doi.org/10.1016/j.patcog.2023.109913); [Yuan & Wei, *C²Former*, IEEE TGRS 2024](https://doi.org/10.1109/TGRS.2024.3376819) |
| E | Native resolution | Train at 1024 px (native width) instead of 640 | [Milioto et al., *RangeNet++*, IROS 2019](https://doi.org/10.1109/IROS40897.2019.8967762) (pole IoU rises with range-image width) |
| F | Stride-2 P2 prototype head | Prototypes at stride 2 with a lateral from stride-4 backbone features (P2) | [Lin et al., *Feature Pyramid Networks*, CVPR 2017](https://arxiv.org/abs/1612.03144); [Tian et al., *CondInst*, ECCV 2020](https://arxiv.org/abs/2003.05664) (mask-branch stride ablation) |
| G | Box-cropped full-resolution mask loss | In-box BCE sampled with RoIAlign, so full-resolution targets fit in memory | [He et al., *Mask R-CNN*, ICCV 2017](https://arxiv.org/abs/1703.06870) (RoIAlign) |
| H | Dice term in the mask loss | Overlap loss normalised by object size | [Milletari et al., *V-Net*, 3DV 2016](https://arxiv.org/abs/1606.04797) |
| I | Mixed-precision stability | bf16 instead of fp16 for two-stream fine-tunes (fp16 NaN epochs) | [Micikevicius et al., *Mixed precision training*, ICLR 2018](https://arxiv.org/abs/1710.03740) |
| J | Evaluation | COCO mask mAP at the native frame; boundary-aware metrics as context | [Lin et al., *Microsoft COCO*, ECCV 2014](https://arxiv.org/abs/1405.0312); [Cheng et al., *Boundary IoU*, CVPR 2021](https://arxiv.org/abs/2103.16562) |
| K | Zero-shot refiner (tested) | SAM 2.1 prompted with YOLO boxes on 8× crops | [Kirillov et al., *Segment Anything*, ICCV 2023](https://arxiv.org/abs/2304.02643); [Ravi et al., *SAM 2*, ICLR 2025](https://arxiv.org/abs/2408.00714) |

---

## 2. Current results

Test split, mAP50-95 in points, mean of 3 seeds (5 where marked), masks scored at the native frame. **Baseline: range only (`RRR`), 640 px, stock head, `mask_ratio` 4.** Δ = change against the baseline, shown as box / mask.

| Approach | YOLO11m-seg box | YOLO11m-seg mask | YOLO11m-seg Δ box / mask | YOLO26m-seg box | YOLO26m-seg mask | YOLO26m-seg Δ box / mask |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline:** range only, 640 px, `mask_ratio` 4 | 26.6 | 3.9 | — | 29.3 | 4.5 | — |
| Finer mask grid (`mask_ratio` 2), 640 px | 26.3 | 6.2 | −0.2 / +2.3 | 29.7 | 7.2 | +0.5 / +2.7 |
| Native resolution (1024 px), `mask_ratio` 4 | 31.3 | 12.4 | +4.7 / +8.5 | 31.3 | 12.5 | +2.1 / +7.9 |
| 1024 px + `mask_ratio` 2 | 31.3 | 14.7 | +4.7 / +10.9 | 31.1 | 14.6 † | +1.8 / +10.1 |
| + Dice term (range only) | 31.9 | 15.4 | +5.3 / +11.5 | 32.3 | 15.8 | +3.0 / +11.3 |
| Intensity only (`III`), 1024 / mr2 | 27.6 | 13.3 | +1.1 / +9.4 | 28.6 | 13.9 | −0.7 / +9.4 |
| **Early fusion `IRI`**, 1024 / mr2 | 32.7 | **16.6** | +6.2 / +12.7 | 32.3 | **16.6** | +3.1 / +12.1 |
| Early fusion + Dice | 31.8 | 15.9 | +5.3 / +12.0 | 32.3 | 16.8 | +3.0 / +12.3 |
| Late fusion (WBF, 2 models) | 33.0 | 16.5 | +6.5 / +12.7 | 33.3 | 16.8 | +4.1 / +12.3 |
| Mid fusion, two-stream (bf16) | 31.0 | 15.8 | +4.4 / +12.0 | 30.9 | 16.0 | +1.6 / +11.5 |
| Mid-fusion control: range in both streams (bf16) | 29.6 | 14.3 | +3.1 / +10.5 | 29.9 | 15.2 | +0.6 / +10.7 |
| Zero-shot SAM 2.1 refiner on `IRI` | 32.7 | 8.9 | +6.2 / +5.0 | — | — | — |
| Stride-2 head without P2 (control), `IRI` | 31.8 | 17.1 | +5.3 / +13.2 | — | — | — |
| **Stride-2 P2 prototype head**, `IRI` | 33.1 | **18.1** | +6.5 / +14.2 | 32.5 | **18.2** | +3.3 / +13.7 |
| **+ full-res targets + box-cropped loss (best)** | 32.2 | **19.1** | +5.7 / **+15.3** | 32.5 | **19.5** | +3.2 / **+14.9** |
| **Best recipe, 5 seeds** (`IRI`) | 32.1 | **18.9** | +5.5 / +15.0 | 32.7 | **19.4** | +3.4 / +14.9 |
| Best recipe, range only (`RRR`), 5 seeds | 31.3 | 18.3 | +4.8 / +14.4 | 32.1 | 18.6 | +2.8 / +14.1 |
| *Ceiling: perfect masks on the best model's detections* | 32.2 | 59.2 | — | 32.5 | 59.2 | — |

† One YOLO26 range-only seed hit an fp16 NaN epoch (11.9 vs ≈ 16 for the other two seeds), which pulls this row down.

**Takeaways**
1. **Resolution and the mask head dominate.** Native width plus the mask grid gave about +11 mask, and the stride-2 P2 head plus full-resolution targets +2.5 (YOLO11) / +2.9 (YOLO26) more.
2. **Intensity's gain shrinks once the mask head is fixed.** At the stock head, early fusion beat range only by about +1.9 mask. At the best recipe (5 seeds) the gain is +0.6 (YOLO11) / +0.8 (YOLO26) and **not significant**. Intensity still clearly helps `fence_pole` (+2.6 / +3.7 mask). Range only with the fixed head already beats stock-head early fusion. Among the fusion methods, early fusion ties with late fusion (which needs 2 models); mid fusion beats its own control but not early fusion.
3. **YOLO11 and YOLO26 tie on the best recipe** (18.9 vs 19.4 over 5 seeds). The best recipe beats the stock head by +2.2 / +2.7 mask (paired, 5 seeds; 95% CIs +1.1 to +3.3 and +1.7 to +3.4).
4. **Detection is not the limit.** Box mAP is flat on the last steps; perfect masks on the same detections would score about 59.

*Metric check:* pycocotools on the same masks scores 0.4–0.7 lower on every run, with identical ranking and gains (best − stock: +2.59 COCO vs +2.51 native).

---

## 2b. Route-held-out cross-validation (YOLO26m-seg)

5 folds, each holding out whole survey routes; all 1,088 frames are scored once, by a model that never saw their route. **2 seeds**, native mask mAP50-95, seed-mean Δ with paired 95% CI over the frames.

| Comparison | Mask Δ [95% CI] | fence_pole Δ | light_pole Δ |
|---|---|---|---|
| Best recipe − stock head (`IRI`) | +0.61 [+0.35, +0.95] | +0.14 | +1.27 |
| Best recipe − stock head (`RRR`) | +0.74 [+0.47, +1.06] | −0.06 | +1.09 |
| Intensity (`IRI` − `RRR`), best recipe | +0.38 [−0.07, +0.85] (n.s.) | **+1.80** | +1.43 |
| Intensity (`IRI` − `RRR`), stock head | +0.50 [+0.19, +0.87] | **+1.59** | +1.25 |

1. **Route shift dominates:** on unseen routes every arm drops to about 10–11 mask, against 16–19 on the released split.
2. **The mask-head gain is real on unseen routes but small** (+0.61 / +0.74, both seeds positive), about a quarter of the +2.7 on the released split.
3. **Intensity's fence-pole gain is route-independent:** +1.6 to +1.8 under both heads and both seeds. This settles the earlier vt7 confound as a class effect.
4. **Best model on unseen routes:** early fusion with the best recipe, 11.3 mask (stock range-only: 10.2).

### RF-DETR + refiner on unseen routes (experiment 19, same folds, seed 0, pycocotools)

| Pipeline (out of fold, 1,088 frames) | `IRI` | `RRR` (range only) |
|---|---:|---:|
| YOLO26 best recipe | 10.55 | 10.29 |
| YOLO26 + refiner | 14.85 | 11.66 |
| RF-DETR-Seg 1248² | 15.44 | 15.14 |
| **RF-DETR-Seg 1248² + refiner** | **16.35** | 12.55 |

- **The ranking holds on unseen routes:** RF-DETR + refiner leads YOLO26 + refiner by +1.5 [+0.9, +2.0].
- **The refiner's gain on RF-DETR shrinks** from +1.6 on the released split to +0.9, and it hurts on 3 of 5 folds. On YOLO26 it stays at +4.3.
- **Intensity:** RF-DETR's fence-pole AP gains +3.9. A refiner that sees only range loses 12.6 on light poles.

---

## 2c. Baselines and head ablations (same data, same scorer)

`IRI` input, native 1024×128, test split. Mask mAP50-95 by **pycocotools against identical native ground truth for every framework** (≈ 0.5 below our native scorer). Latency: batch 1, end to end, fp32, RTX 6000 Ada.

| Model | Seeds | Mask | Δ vs YOLO26 best | Box | Params (M) | ms / frame |
|---|---:|---:|---:|---:|---:|---:|
| Mask R-CNN + PointRend [12] (MMDetection) | 3 | 13.3 ± 0.5 | −5.6 | 25.9 | 55.9 | 14.7 |
| RTMDet-Ins-m [21] (MMDetection) | 3 | 4.5 ± 0.3 | −14.5 | 30.2 | 27.5 | 15.6 |
| YOLO26m-seg, stock head | 5 | 16.2 ± 0.5 | −2.7 | — | 23.5 | 6.2 |
| **YOLO26m-seg, best recipe** | 5 | **18.9 ± 0.3** | — | — | 23.9 | 6.5 |
| Ablation: stride-2 width 64 / 256 (default 128) | 3 | 18.4 / 18.8 | −0.5 / −0.2 (n.s.) | — | 23.7 / 24.4 | 6.4 / 6.8 |
| Ablation: box-crop grid 24 (default 48) | 3 | 18.2 ± 0.3 | −0.8 (p = 0.02) | — | 23.9 | 6.7 |
| Ablation: box-crop grid 96 | — | out of memory (48 GB) | — | — | — | — |

1. **Our model beats both standard baselines at under half their latency.** PointRend is below even the stock YOLO head; fence poles score 1.5 on it.
2. **RTMDet-Ins detects well (box 30) but its masks fail (4.5).** It builds masks from stride-8 prototypes, the same coarse-grid failure our stride-2 head fixes.
3. **The head defaults hold up:** a narrower stage or a coarser loss grid is worse; a wider stage adds nothing.

---

## 2d. Model screen, refiner and box fusion (pycocotools, native ground truth)

| Pipeline | Mask | Notes |
|---|---:|---|
| YOLO26m-seg best recipe (5 seeds) | 18.94 ± 0.31 | larger YOLO26-l / -x: no gain |
| Mask DINO R50 / Mask2Former R50 / PointRend | 16.11 / 14.68 / 13.30 | below the YOLO best recipe; Mask DINO + refiner 22.96 |
| RF-DETR-Seg Medium 1008² / 1248² (3 seeds) | 22.23 ± 0.43 / **24.17 ± 0.25** | resolution helps, XLarge does not |
| YOLO26m + refiner (1.9 M-param U-Net on box crops) | **23.62 ± 0.39** | +4.7 on every seed, ≈ 18 ms |
| RF-DETR 1248² + refiner | 25.81 ± 0.64 | |
| RF-DETR 1248² + mask-input refiner (sees the detector mask) | **26.46 ± 0.50** | 3 seeds |
| 3 × 1248² + 3 × 1008² RF-DETR boxes → refiner (chosen on valid) | 26.85 | 6 passes |
| Same box fusion → mask-input refiner | **27.66** | one refiner seed; label-noise reference 27.3 |
| RF-DETR + YOLO26m boxes → refiner, top-100 boxes | 26.0 | ≈ 63 ms per frame |

Details: `fusion/RESULTS.md` (experiments 13–17, 22).

---

## 3. Future approaches

| Category | Approach | Target | Evidence |
|---|---|---|---|
| **Cross k-fold** | Route-level k-fold cross-validation (3–5 folds; no route in both train and test) | A credible headline: the test set is 109 frames, and `fence_pole` is confounded with one route (`fusion/ANALYSIS.md`) | [Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, Ecography 2017](https://doi.org/10.1111/ecog.02881) |
| | 5 seeds per headline cell, paired comparisons per fold | Separating training variance from test-set sampling | [Kohavi, *A study of cross-validation and bootstrap for accuracy estimation and model selection*, IJCAI 1995](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf) |
| **Cross dataset** | Second LiDAR dataset with pole / sign instances, rendered to range images | Whether the head and loss generalise beyond PoleSight's sensor and routes | [Behley et al., *SemanticKITTI*, ICCV 2019](https://doi.org/10.1109/ICCV.2019.00939); [Liao et al., *KITTI-360*, TPAMI 2023](https://doi.org/10.1109/TPAMI.2022.3179507) |
| | Mobile-mapping point clouds with pole classes | Same sensor type as PoleSight (MLS) | [Roynard et al., *Paris-Lille-3D*, IJRR 2018](https://doi.org/10.1177/0278364918767506); [Tan et al., *Toronto-3D*, CVPRW 2020](https://doi.org/10.1109/CVPRW50498.2020.00109) |
| | 2D thin-object instance dataset (power lines) | Whether the head is a thin-object fix, not LiDAR-specific | [Abdelfattah et al., *TTPLA*, ACCV 2020](https://doi.org/10.1007/978-3-030-69544-6_36) |
| | 3D evaluation: back-project masks to points, per-pole 3D F1 | Ties the result to the mapping use case | [Milioto et al., *RangeNet++*, IROS 2019](https://doi.org/10.1109/IROS40897.2019.8967762) (range image ↔ point projection) |
| **Non-YOLO models** | Query-based segmenters: done (Mask2Former 14.7, Mask DINO 16.1, RF-DETR-Seg 24.2) | Transformer segmenters on the same native metric (known to need more data) | [Cheng et al., *Mask2Former*, CVPR 2022](https://doi.org/10.1109/CVPR52688.2022.00135); [Li et al., *Mask DINO*, CVPR 2023](https://doi.org/10.1109/CVPR52729.2023.00297) |
| | RTMDet-Ins with a stride-2 mask branch | Whether the head fix transfers beyond YOLO (RTMDet masks fail at stride 8, slide 2c) | [21] |
| | Range-view LiDAR segmenter: RangeFormer | Positions the 2D result against range-view segmentation (semantic) | [Kong et al., *Rethinking range view representation for LiDAR segmentation*, ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.00028) |
| | Second-stage mask refiners on YOLO boxes: fine-tuned HQ-SAM / high-resolution SAM decoder, boundary-patch / crop U-Net | The mask-prediction gap (19.5 vs a ceiling of about 59) | [Ke et al., *HQ-SAM*, NeurIPS 2023](https://doi.org/10.52202/075280-1303); [Chen et al., *Adapting SAM for power transmission corridor hazard segmentation* (ELE-SAM), Pattern Recognition 2027](https://doi.org/10.1016/j.patcog.2026.114742); [Tang et al., *Boundary Patch Refinement*, CVPR 2021](https://doi.org/10.1109/CVPR46437.2021.01371); [Ronneberger et al., *U-Net*, MICCAI 2015](https://doi.org/10.1007/978-3-319-24574-4_28) |
| **Training add-ons** (any model) | Data augmentation: instance copy-paste, LaserMix | Few training examples of thin classes | [Ghiasi et al., *Simple Copy-Paste*, CVPR 2021](https://doi.org/10.1109/CVPR46437.2021.00294); [Kong et al., *LaserMix*, CVPR 2023](https://doi.org/10.1109/CVPR52729.2023.02079) |
| | Thin-structure losses: clDice, Skeleton Recall | Topology of 1–3 px shafts | [Shit et al., *clDice*, CVPR 2021](https://doi.org/10.1109/CVPR46437.2021.01629); [Kirchhoff et al., *Skeleton Recall Loss*, ECCV 2024](https://doi.org/10.1007/978-3-031-72980-5_13) |

**Ruled out by our own tests:** a centreline + constant-width representation (ceiling 15.6 vs 59.9 for perfect masks); zero-shot SAM (−7.7 mask); crop padding on the current heads (−1 to −4 mask).

---

## References

Cross-checked October 2026 with the `academic-paper` citation-check protocol (academic-research-skills): every DOI resolved on Crossref; titles, first authors, years and venues matched; arXiv-only entries checked on Semantic Scholar; no retractions or corrections recorded. DOI first where one exists, then arXiv.

1. Abdelfattah, R. et al. TTPLA: An aerial-image dataset for detection and segmentation of transmission towers and power lines. ACCV 2020. https://doi.org/10.1007/978-3-030-69544-6_36 · https://arxiv.org/abs/2010.10032
2. Behley, J. et al. SemanticKITTI: A dataset for semantic scene understanding of LiDAR sequences. ICCV 2019. https://doi.org/10.1109/ICCV.2019.00939 · https://arxiv.org/abs/1904.01416
3. Bolya, D. et al. YOLACT: Real-time instance segmentation. ICCV 2019. https://doi.org/10.1109/ICCV.2019.00925 · https://arxiv.org/abs/1904.02689
4. Casado-Coscolla, A. et al. Point-cloud instance segmentation for spinning laser sensors. Journal of Imaging 10(12):325, 2024. https://doi.org/10.3390/jimaging10120325 · https://pmc.ncbi.nlm.nih.gov/articles/PMC11728245/
5. Chen, H. et al. Adapting segment anything model for power transmission corridor hazard segmentation (ELE-SAM). Pattern Recognition 182:114742, 2027 (arXiv 2025). https://doi.org/10.1016/j.patcog.2026.114742 · https://arxiv.org/abs/2505.22105
6. Cheng, B. et al. Boundary IoU: Improving object-centric image segmentation evaluation. CVPR 2021. https://doi.org/10.1109/CVPR46437.2021.01508 · https://arxiv.org/abs/2103.16562
7. Cheng, B. et al. Masked-attention mask transformer for universal image segmentation (Mask2Former). CVPR 2022. https://doi.org/10.1109/CVPR52688.2022.00135 · https://arxiv.org/abs/2112.01527
8. Ghiasi, G. et al. Simple copy-paste is a strong data augmentation method for instance segmentation. CVPR 2021. https://doi.org/10.1109/CVPR46437.2021.00294 · https://arxiv.org/abs/2012.07177
9. He, K. et al. Mask R-CNN. ICCV 2017. https://doi.org/10.1109/ICCV.2017.322 · https://arxiv.org/abs/1703.06870
10. Ke, L. et al. Segment anything in high quality (HQ-SAM). NeurIPS 2023, 29914–29934. https://doi.org/10.52202/075280-1303 · https://arxiv.org/abs/2306.01567
11. Kirchhoff, Y. et al. Skeleton recall loss for connectivity conserving and resource efficient segmentation of thin tubular structures. ECCV 2024, LNCS, 218–234. https://doi.org/10.1007/978-3-031-72980-5_13 · https://arxiv.org/abs/2404.03010
12. Kirillov, A. et al. PointRend: Image segmentation as rendering. CVPR 2020. https://doi.org/10.1109/CVPR42600.2020.00982 · https://arxiv.org/abs/1912.08193
13. Kirillov, A. et al. Segment anything. ICCV 2023. https://doi.org/10.1109/ICCV51070.2023.00371 · https://arxiv.org/abs/2304.02643
14. Kohavi, R. A study of cross-validation and bootstrap for accuracy estimation and model selection. IJCAI 1995. https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf
15. Kong, L. et al. LaserMix for semi-supervised LiDAR semantic segmentation. CVPR 2023. https://doi.org/10.1109/CVPR52729.2023.02079 · https://arxiv.org/abs/2207.00026
16. Kong, L. et al. Rethinking range view representation for LiDAR segmentation (RangeFormer). ICCV 2023. https://doi.org/10.1109/ICCV51070.2023.00028 · https://arxiv.org/abs/2303.05367
17. Li, F. et al. Mask DINO: Towards a unified transformer-based framework for object detection and segmentation. CVPR 2023. https://doi.org/10.1109/CVPR52729.2023.00297 · https://arxiv.org/abs/2206.02777
18. Liao, Y. et al. KITTI-360: A novel dataset and benchmarks for urban scene understanding in 2D and 3D. IEEE TPAMI 2023. https://doi.org/10.1109/TPAMI.2022.3179507 · https://arxiv.org/abs/2109.13410
19. Lin, T.-Y. et al. Feature pyramid networks for object detection. CVPR 2017. https://doi.org/10.1109/CVPR.2017.106 · https://arxiv.org/abs/1612.03144
20. Lin, T.-Y. et al. Microsoft COCO: Common objects in context. ECCV 2014. https://doi.org/10.1007/978-3-319-10602-1_48 · https://arxiv.org/abs/1405.0312
21. Lyu, C. et al. RTMDet: An empirical study of designing real-time object detectors. arXiv 2022 (not peer-reviewed). https://arxiv.org/abs/2212.07784
22. Micikevicius, P. et al. Mixed precision training. ICLR 2018. https://arxiv.org/abs/1710.03740
23. Milioto, A. et al. RangeNet++: Fast and accurate LiDAR semantic segmentation. IROS 2019. https://doi.org/10.1109/IROS40897.2019.8967762
24. Milletari, F. et al. V-Net: Fully convolutional neural networks for volumetric medical image segmentation. 3DV 2016. https://doi.org/10.1109/3DV.2016.79 · https://arxiv.org/abs/1606.04797
25. Ravi, N. et al. SAM 2: Segment anything in images and videos. ICLR 2025. https://arxiv.org/abs/2408.00714
26. Roberts, D. R. et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40(8), 2017. https://doi.org/10.1111/ecog.02881
27. Ronneberger, O. et al. U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015. https://doi.org/10.1007/978-3-319-24574-4_28 · https://arxiv.org/abs/1505.04597
28. Roynard, X. et al. Paris-Lille-3D: A large and high-quality ground-truth urban point cloud dataset for automatic segmentation and classification. IJRR 2018. https://doi.org/10.1177/0278364918767506 · https://arxiv.org/abs/1712.00032
29. Shen, J. et al. ICAFusion: Iterative cross-attention guided feature fusion for multispectral object detection. Pattern Recognition 145:109913, 2024. https://doi.org/10.1016/j.patcog.2023.109913 · https://arxiv.org/abs/2308.07504
30. Shit, S. et al. clDice: A novel topology-preserving loss function for tubular structure segmentation. CVPR 2021. https://doi.org/10.1109/CVPR46437.2021.01629 · https://arxiv.org/abs/2003.07311
31. Solovyev, R. et al. Weighted boxes fusion: Ensembling boxes from different object detection models. Image and Vision Computing 107:104117, 2021. https://doi.org/10.1016/j.imavis.2021.104117 · https://arxiv.org/abs/1910.13302
32. Tan, W. et al. Toronto-3D: A large-scale mobile LiDAR dataset for semantic segmentation of urban roadways. CVPRW 2020. https://doi.org/10.1109/CVPRW50498.2020.00109 · https://arxiv.org/abs/2003.08284
33. Tang, C. et al. Look closer to segment better: Boundary patch refinement for instance segmentation. CVPR 2021. https://doi.org/10.1109/CVPR46437.2021.01371 · https://arxiv.org/abs/2104.05239
34. Tian, Z. et al. Conditional convolutions for instance segmentation (CondInst). ECCV 2020. https://doi.org/10.1007/978-3-030-58452-8_17 · https://arxiv.org/abs/2003.05664
35. Yuan, M. & Wei, X. C²Former: Calibrated and complementary transformer for RGB-infrared object detection. IEEE TGRS 2024. https://doi.org/10.1109/TGRS.2024.3376819 · https://arxiv.org/abs/2306.16175
