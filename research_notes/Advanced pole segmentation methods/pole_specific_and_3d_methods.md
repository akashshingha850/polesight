# Pole-specific detection/segmentation in MLS/LiDAR, and 3D point/voxel/panoptic alternatives to 2D range-image segmentation

Scope note: this file adds to the earlier notes in `/home/akashshingha/polesight/fusion/docs/research_notes/`. Those notes already cover Dong et al. 2023 (range-image pole extractor, P/R/F1), Pole-NN, the ITC Twente rule-based work, Plachetka 2021, 2DPASS distillation, the LaserMix range-view pole numbers, and FMVNet hole filling. Those items are repeated here only where needed for comparison. Tags: [FT] = numbers read from the full text or PDF table; [ABS] = abstract or search snippet only; [UNVERIFIED] = secondary or partial source.

Important caveat for every comparison below: SemanticKITTI, nuScenes and Toronto-3D numbers are **point-level semantic IoU** (or PQ). PoleSight reports **instance mask mAP50-95** on tiny 2D masks with 4 fine-grained pole classes. The two scales cannot be compared directly. A pole IoU of 60 on SemanticKITTI does not mean a 3D model would score "6x better" than mAP 10.

---

## Q1. Pole-like object (PLO) detection in MLS: classical pipelines, deep methods, and reported P/R/F1

### Takeaway
Classical MLS pole pipelines report high detection rates (roughly 0.8–0.99 completeness/correctness) on single, curated street datasets. They rely on the same few priors: ground removal, horizontal slicing, vertical continuity, an isolation ring or cylinder test, and height or PCA-eigenvalue features. Their weak point is fine-grained classification and attached or occluded furniture. Deep and learned methods mostly report point-IoU on generic "pole" classes (Toronto-3D pole 73.1 with KPConv) or few-shot classification F1 of about 0.8. A 2026 benchmark (WHU-Infra3D) shows that even the best pipelines fall to F1 of about 0.37–0.64 for street lights and traffic signs when they cross cities.

### Cited Findings
**Classical (rule- or feature-based)**
- [FT] Ordóñez, Cabo & Sanz-Ablanedo, *Sensors* 17(7):1465 (2017).
  - Method: voxelises the cloud (10 cm) and analyses horizontal slices. A ring around each cell centroid rejects sections with too many points (isolation test). Voxel groups must be vertically continuous and reach a minimum height. LDA or SVM then classify using Z-range plus three PCA-eigenvalue indices.
  - Data: Lynx MLS, Ourense, about 1 km and 203 M points.
  - Detection: 91% of poles detected, about 3% false objects (mostly near-vertical branches).
  - Classification of 6 classes (tree, lamppost, advertising signal, small/large traffic light, traffic sign), test n=49: OA 0.94 (LDA) and 0.96 (SVM). Advertising panels were weakest (omission error 0.25).
  - The paper cites Lehtomäki et al. at 81.0% average correctness for vertical PLOs.
  - [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5539469/)
- [ABS] Li, Oude Elberink & Vosselman, "Pole-like road furniture detection in sparse and unevenly distributed MLS data", ISPRS Annals IV-2 (2018): a slicing check plus cylinder masking for pole candidates, with average completeness and correctness above 0.83. — [ISPRS Annals](https://isprs-annals.copernicus.org/articles/IV-2/185/2018/)
- [ABS, via search snippet] Talebi Nahr et al., ISPRS Archives XLII-4/W4 (2017), street-light poles: completeness 0.80, correctness 0.72, quality 0.62 on a rural test area. — [ISPRS Archives PDF](https://isprs-archives.copernicus.org/articles/XLII-4-W4/265/2017/isprs-archives-XLII-4-W4-265-2017.pdf)
- [ABS, via search snippet; UNVERIFIED] A 2022 *Laser & Optoelectronics Progress* hierarchical method for lamp-head/pole adhesion reports 100% correctness and completeness on one dataset and 87.5% on another. A 2021 conference paper claims completeness above 99% and correctness above 97% for street-light poles. These are single-site results, and the second could not be traced to a primary source. — [researching.cn](https://researching.cn/articles/OJb3899358bccb4e0e)
- [ABS] Hybrid DL + classical pipeline, ISPRS Archives XLVIII-1/W2-2023 (Univ. Luxembourg): deep-learning ground removal, then spatial clustering, then DBSCAN to isolate vertical parts, then RD-PCA region growing to segment PLOs. The PDF could not be parsed, so no metrics are verified. — [uni.lu PDF](https://www.uni.lu/wp-content/uploads/sites/8/2024/01/isprs-archives-XLVIII-1-W2-2023-27-2023.pdf); [ResearchGate](https://www.researchgate.net/publication/376496030_DETECTION_AND_SEGMENTATION_OF_POLE-LIKE_OBJECTS_IN_MOBILE_LASER_SCANNING_POINT_CLOUDS)
- [ABS, snippet; venue and year unverified] A hierarchical directed-graph method for under-represented PLOs (light poles on rural Alberta highways) reports average P/R/F1 above 98% on test segments. — [ResearchGate](https://www.researchgate.net/publication/383807255_Automatic_Point_Cloud_Classification_of_Under-Represented_Pole-Like_Objects_Based_On_Hierarchical_Directed_Graph)

**Deep / learned, and datasets**
- [FT via Toronto-3D paper, reproduced in DGFA-Net] Toronto-3D (MLS, Teledyne Optech Maverick, 8 classes, **no traffic-sign class**): KPConv (KPFCNN) reaches 60.3 mIoU with **pole IoU 73.06**, the best of the baselines in the original paper. Road markings get 0.0 and fence 21.57. — [Toronto-3D arXiv 2003.08284](https://arxiv.org/pdf/2003.08284); [DGFA-Net arXiv 2204.04944](https://arxiv.org/pdf/2204.04944)
- [ABS, snippet] OnePole (Taylor & Francis, *Big Earth Data*-type journal, 2026): one-shot PLO recognition evaluated on Toronto-3D and two other datasets over 50 randomised trials. It reports PLO F1 0.83 and overall F1 0.82 with half the points removed. Full text was 403-blocked. — [tandfonline](https://www.tandfonline.com/doi/full/10.1080/20964471.2026.2674407)
- [FT] Huang, Gu, Xu, Kong, "Why semantics matters: semantic particle-filtering localization in a LiDAR semantic pole-map" (arXiv 2305.14038).
  - Model: a range-view **mask-classification transformer** for 3 pole-like classes (pole, trunk, traffic-sign), with "Weighted Paste Drop" (WPD) augmentation. WPD pastes long-tail objects such as poles into other frames and drops non-long-tail points.
  - SemanticKITTI val (Table 1), range-view pixels only (†) vs re-projected to all points. Pole IoU: SalsaNext 58.7 / 56.7; FIDNet 60.1 / 57.6; **SalsaNext+WPD 64.3 / 61.3**; theirs 65.0 / 61.9. Traffic-sign: SalsaNext 44.9 → +WPD 49.3.
  - **WPD alone gives SalsaNext +5.6 pole IoU and +4.4 sign IoU.**
  - Pole-map F1 on seq 08: Dong 2021 0.54, Dong 2023 0.60, SalsaNext 0.76, theirs 0.81.
  - [arXiv 2305.14038](https://arxiv.org/pdf/2305.14038)
- [FT] WHU-Infra3D (Liu, Fu, Feng, Dong, Yang; LIESMARS Wuhan; arXiv 2606.09882, June 2026).
  - Data: MMS LiDAR plus panoramas, 53.8 km over three cities, 175k 2D boxes, thousands of 3D instances with 2D–3D instance association. Classes include traffic sign, street light, signal light, surveillance camera, cylindrical bollard and others.
  - The 3D point segmentation baseline (Table 8) is a **training-free open-set pipeline**: 2D detection boxes prompt SAM, the 2D masks are projected into the point cloud through calibration, then refined in 3D.
  - Per-class F1 / IoU by city:

    | Class | Wuhan F1 / IoU | Shanghai F1 / IoU | Nanjing F1 / IoU |
    |---|---|---|---|
    | Street light | 0.91 / 0.80 | 0.75 / 0.59 | 0.37 / 0.29 (heavy tree occlusion) |
    | Traffic sign | 0.64 / 0.74 | 0.38 / 0.47 | 0.56 / 0.44 |
    | City average | 0.74 / mIoU 0.65 | 0.63 / 0.58 | 0.51 / 0.42 |

  - [arXiv 2606.09882](https://arxiv.org/pdf/2606.09882)
- [FT] Xiang, Yue, Peters, Schindler, "A Review of Panoptic Segmentation for Mobile Mapping Point Clouds" (arXiv 2304.13980, ETH).
  - Data: NPM3D (Paris-Lille) extended with instance labels. 10 classes, where "pole" includes road signs and traffic lights. Things include pole, bollard, trash can, barrier, pedestrian and car.
  - Overall results (4-fold CV):

    | Backbone | PQ | PQ_things | mIoU |
    |---|---|---|---|
    | KPConv | 66.4 | 60.4 | 74.3 |
    | Sparse CNN | 63.0 | 57.9 | 73.2 |
    | PointNet++ | 40.1 | – | 61.9 |

  - **Sparse CNN gave the highest pole IoU.** KPConv mistook a short sign pole next to a tree crown for part of the crown.
  - Embedding-feature clustering beats offset (shifted-coordinate) clustering. For KPConv, F1 is 67.2 vs 58.2. Offset clustering split a lamp head from its pole.
  - [arXiv 2304.13980](https://arxiv.org/pdf/2304.13980)

### Inferences
- The classical pipelines' priors (vertical continuity, isolation ring, minimum height, Z-range, eigenvalue linearity) are cheap to compute from PoleSight's back-projected range images. They are natural candidates for (a) extra input channels and (b) post-hoc filtering of 2D predictions (see Q4–Q5).
- The WHU-Infra3D pipeline (2D masks → project to 3D → refine) is structurally the same as what PoleSight could do with its 2D predictions. Its cross-city F1 of 0.37–0.91 for street lights is a realistic ceiling for "2D then lift" without 3D training.
- Paste/drop augmentation of pole instances (WPD) gave +5.6 pole IoU in range view, which is larger than PoleSight's measured 2D fusion gain (≤1.2). It is cheap to replicate in range-image space.

### Gaps
- No MLS dataset found with **PoleSight's 4-way pole taxonomy** (fence / gantry-sign / light / traffic pole) and deep instance-segmentation results. Parkville-3D (Pole-NN) is the closest fine-grained set, but it is used for classification of pre-segmented objects only.
- Full-text P/R/F1 not verified for the Luxembourg 2023 hybrid, OnePole, the 2021 ">99%" street-light claim, or the Fang et al. 2022 ISPRS-J multi-view roadside classifier (not located).
- KITTI-360 and TUM-MLS pole per-class numbers were not found in the time available.

---

## Q2. 3D / hybrid semantic segmenters: per-class pole, traffic-sign and trunk IoU, compute, and label efficiency

### Takeaway
On SemanticKITTI test, **pole IoU spans only about 54–68 across all modern representations**. Range-view models are not clearly behind 3D models on poles: CENet scores 61.5, RangeFormer 66.4, Cylinder3D 62.4, SPVNAS 64.2, and the best multi-view model (UniSeg) 68.3. **Traffic-sign is often better in range view than in voxel models** (RangeFormer 66.6, CENet 67.6 vs RPVNet 61.4, Cylinder3D 66.2). A switch from 2D range to 3D points or voxels is therefore not expected to bring a large gain on thin poles. Gains come more from augmentation, post-processing and resolution. Pole IoU is also label-efficient: with 1% of SemanticKITTI (about 190 scans), a supervised voxel net already reaches pole 55.0 vs about 59 at 10%.

### Cited Findings
- [FT] SemanticKITTI **test** per-class IoU, as compiled in the FRNet paper (Xu et al., arXiv 2312.04484, Table X). Columns are mIoU / trunk / pole / traffic-sign:

  | Method | Representation | mIoU | Trunk | Pole | Traffic-sign |
  |---|---|---|---|---|---|
  | RangeNet++ | range | 52.2 | 55.1 | 47.9 | 55.9 |
  | SalsaNext | range | 59.5 | 63.6 | 54.3 | 62.1 |
  | KPConv | points | 58.8 | 69.2 | 56.4 | 47.4 |
  | RandLA-Net | points | 50.3 | 60.3 | 44.2 | 38.1 |
  | FIDNet | range | 59.5 | 64.4 | 53.3 | 62.8 |
  | RangeViT | range | 64.0 | 70.6 | 60.8 | 64.7 |
  | CENet | range | 64.7 | 69.7 | 61.5 | 67.6 |
  | SPVNAS | voxel | 66.4 | 73.4 | 64.2 | 66.9 |
  | Cylinder3D | voxel | 68.9 | 72.5 | 62.4 | 66.2 |
  | AF2S3Net | voxel | 69.7 | 68.5 | 61.5 | 71.0 |
  | RPVNet | point+voxel+range | 70.3 | 75.1 | 64.8 | 61.4 |
  | PVKD | voxel | 71.2 | 73.8 | 64.9 | 65.8 |
  | 2DPASS | multi-view | 72.9 | 73.9 | 65.0 | 70.4 |
  | RangeFormer | range | 73.3 | 73.3 | 66.4 | 66.6 |
  | FRNet | frustum-range | 73.3 | 73.2 | 64.7 | 67.3 |
  | SphereFormer | multi-view | 74.8 | 75.1 | 66.8 | 72.9 |
  | UniSeg | multi-view | 75.2 | 76.3 | 68.3 | 68.5 |
  | GASN | sparse | 70.7 | 73.0 | 66.1 | 71.6 |

  — [FRNet arXiv 2312.04484](https://arxiv.org/html/2312.04484)
- [FT] Compute and overall mIoU from FRNet Table I (RTX 2080Ti; SemanticKITTI val/test, nuScenes val):

  | Method | Params (M) | FPS | SemKITTI val | SemKITTI test | nuScenes val |
  |---|---|---|---|---|---|
  | MinkUNet | 21.7 | 9.1 | 62.8 | 63.7 | 75.8 |
  | SPVNAS | 21.8 | 8.9 | 62.5 | 66.4 | – |
  | Cylinder3D | 55.9 | 6.2 | 65.9 | 67.8 | 76.1 |
  | PTv2 | 12.8 | 4.7 | 70.3 | 72.6 | – |
  | WaffleIron | 6.8 | 7.4 | 68.0 | 70.8 | 79.1 |
  | PTv3 | 46.2 | 20.2 | 70.8 | 74.2 | 80.4 |
  | 2DPASS | 26.5 | 8.4 | – | 72.2 | 79.4 |
  | SphereFormer | 32.3 | 4.9 | – | 74.8 | – |
  | UniSeg | 147.6 | 6.9 | – | 75.2 | – |
  | TASeg | 46.7 | 6.1 | – | 76.5 | – |
  | CENet | 6.8 | 33.4 | – | 64.7 | – |
  | RangeFormer | 24.3 | 6.2 | – | 73.3 | – |
  | FRNet | 10.0 | 29.1 | – | 73.3 | – |

  — [FRNet](https://arxiv.org/html/2312.04484)
- [FT] **Label efficiency, SemanticKITTI val (LaserMix, CVPR 2023, Table 9).** Supervised-only baselines (pole / traffic-sign / trunk IoU):

  | Split | Range view (FIDNet) | Voxel |
  |---|---|---|
  | 1% (≈190 scans) | 52.5 / 35.7 / 38.1 (mIoU 36.2) | 55.0 / 40.6 / 49.1 (mIoU 45.4) |
  | 10% | 59.0 / 44.2 / 59.3 | 56.2 / 46.0 / 56.0 |
  | 20% | 56.9 / 45.3 (range) | 61.8 / 47.5 (voxel) |

  LaserMix semi-supervision at 1%: voxel pole 59.8 and sign 47.6; range pole 59.0 and sign 41.7. In overall mIoU at 1%, voxel beats range by +9.2, but **on pole only by +2.5, and at 10% range beats voxel on pole (59.0 vs 56.2)**. — [LaserMix arXiv 2207.00026](https://arxiv.org/abs/2207.00026)
- [FT] PTv3 supervised on limited nuScenes (from the NOMAE paper, Table 6): mIoU 28.2 @0.1% (1 scene), 41.6 @1%, 68.7 @10%, 78.7 @50%, 80.4 @100%. NOMAE self-supervised pretraining then fine-tuning reaches 48.1 @1%. — [NOMAE arXiv 2502.20316](https://arxiv.org/pdf/2502.20316)
- [ABS] Sonata (CVPR 2025, Pointcept/Meta): self-supervised PTv3 pretraining. It claims to triple ScanNet linear-probe accuracy (21.8 → 72.5%) and nearly double performance with 1% of the data. Those are **indoor** numbers. Outdoor gains are claimed for full fine-tuning, but no outdoor low-label per-class numbers were verified. — [CVPR 2025 poster](https://cvpr.thecvf.com/virtual/2025/poster/32912); [arXiv 2503.16429](https://arxiv.org/abs/2503.16429v1)
- [ABS] PSA-SSL: with SSL pretraining, fine-tuning on 10% of SemanticKITTI labels matches BEVContrast/MAELi trained on 100%. — [arXiv 2503.13914](https://arxiv.org/pdf/2503.13914)

### Inferences
- PoleSight's ~870 frames sit between the 1% (≈190) and 10% (≈1,913) SemanticKITTI splits, but with a 1024×128 sensor. In that regime, 3D voxel models are **not** reliably better than range models on the pole class, and range models were better at 10%.
- The large 3D advantages in overall mIoU come from vehicles, cyclists and other large or dynamic classes, not from poles or signs.
- Code is available for all major candidates: Pointcept (PTv3, OA-CNNs, SphereFormer, Sonata, MinkUNet/SPVCNN wrappers), 2DPASS, Cylinder3D, WaffleIron and FRNet. FRNet is the most PoleSight-compatible: it is range-image based, runs at 29 FPS with 10 M parameters, and its pole IoU (64.7) is competitive with voxel models.

### Gaps
- OA-CNNs, LidarMultiNet, WaffleIron and PTv3 **per-class** pole and sign test IoUs were not located in a verified table. FRNet lists PTv3 and WaffleIron only by overall mIoU.
- No study was found that trains 3D segmenters on **2D-mask-derived (back-projected)** labels for poles and quantifies the loss against native 3D labels.
- No 1024×128 (128-beam) low-label per-class result was found. All per-class small-data numbers are on 64-beam SemanticKITTI.

---

## Q3. LiDAR panoptic/instance segmentation for thin "things"

### Takeaway
In the main autonomous-driving benchmark (SemanticKITTI), **pole, traffic-sign and trunk are "stuff" classes**, so panoptic "PQ" for them is region-level and no instance separation is evaluated. Pole instance results exist mainly on MLS sets (NPM3D-instance, WHU-Infra3D). There, sparse-conv or KPConv backbones with **embedding-based clustering** do best, and offset/center clustering tends to split lamp heads from poles. Mask-transformer 3D panoptic models (Mask4Former, Mask-PLS) do not beat center-based models on SemanticKITTI overall PQ.

### Cited Findings
- [FT] Panoptic-PolarNet (Zhou, Zhang, Foroosh, CVPR 2021; arXiv 2103.14962), Table 7, SemanticKITTI **test** class-wise:

  | Class | PQ | RQ | SQ | IoU |
  |---|---|---|---|---|
  | Pole | 48.5 | 66.0 | 73.4 | 56.8 |
  | Traffic-sign | 56.4 | 75.2 | 75.0 | 58.5 |
  | Trunk | 54.5 | 73.6 | 74.1 | 66.7 |
  | Mean | 54.1 | 65.0 | 81.4 | 59.5 |

  The authors note duplicated instance predictions at short distances and suggest "class-wise prior knowledge in the grouping stage". — [arXiv 2103.14962](https://arxiv.org/pdf/2103.14962)
- [FT] Mask4Former (Yilmaz et al., ICRA 2024; arXiv 2309.16133), Table V, 3D panoptic, SemanticKITTI val, PQ:

  | Method | PQ |
  |---|---|
  | DS-Net | 57.7 |
  | Panoptic-PolarNet | 59.1 |
  | EfficientLPS | 59.2 |
  | Mask-PLS | 59.8 |
  | Panoptic-PHNet | 61.7 |
  | Mask4Former | 61.7 |
  | GP-S3Net | 63.3 |
  | PUPS | 64.4 |

  — [arXiv 2309.16133](https://arxiv.org/pdf/2309.16133)
- [FT] NPM3D-instance (Xiang et al.): sparse CNN had the best pole IoU. Embedding clustering beat offsets (KPConv PQ 66.4 vs 60.0; sparse CNN 63.0 vs 59.7). Offset clustering split lamp head and pole into two instances. — [arXiv 2304.13980](https://arxiv.org/pdf/2304.13980)
- [ABS] The same review notes that outdoor LiDAR instance datasets are mostly limited to vehicles and pedestrians, whereas mapping needs poles, trees and street lamps. — [arXiv 2304.13980v2](https://arxiv.org/html/2304.13980v2)

### Inferences
- For PoleSight's attached structures (gantry-sign poles carry sign panels, light poles carry heads), center/offset voting is risky because the center of a lamp-plus-pole lies off the pole. Embedding or mask-query grouping is the better-evidenced choice in 3D, which is consistent with YOLO-seg's mask-prototype design in 2D.
- PoleSight's instance taxonomy has no direct counterpart in SemanticKITTI panoptic. Results there say little about distinguishing four pole subtypes.

### Gaps
- No per-class pole PQ was found for DS-Net, Panoptic-PHNet or Mask4Former. Pole is stuff in their benchmark.
- The NPM3D-instance per-class pole PQ values are shown only in a figure (Fig. 9), not a table.

---

## Q4. Geometric priors usable in a 2D range-image model (verticality, height above ground, normals, row/column structure, ground removal)

### Takeaway
Direct ablations of "normals / verticality / height-above-ground as extra range-image channels" for poles are still missing (consistent with the earlier review). The strongest new evidence is indirect:
- Classical pole detectors succeed almost entirely on vertical-continuity, isolation and height priors.
- Range-view networks already include x, y, z in their standard 5-channel input, so z (a height prior) is the default rather than an add-on.
- Pole-targeted augmentation such as WPD gives larger gains (+4–6 IoU) than added channels typically do.

### Cited Findings
- [FT] Classical priors that work: vertical continuity of voxel columns, an isolation ring test, minimum height, Z-range and PCA linearity give 91% detection and 0.94–0.96 classification OA. — [Ordóñez et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5539469/)
- [FT] Dong et al. 2023 build a geometric range-image pole extractor from neighbour range differences plus cluster height/width and max(z)−min(z) filters. It was already cited in earlier notes. The semantic pole-map paper uses the same SemanticKITTI pole/trunk/sign classes and shows that **augmentation targeted at poles (WPD) adds +5.6 pole IoU to SalsaNext**. — [arXiv 2305.14038](https://arxiv.org/pdf/2305.14038)
- [ABS] Point-normal features have been used to separate road from non-road points before light-pole and sign extraction in MLS (Univ. at Buffalo). No ablation was found. — [Buffalo record](https://researchconnect.buffalo.edu/en/publications/automated-traffic-sign-and-light-pole-detection-in-mobile-lidar-s/)
- [FT] RangeNet++ shows how much range-image resolution matters for poles. RangeNet53 **without** post-processing reaches pole IoU 38.9 at 64×2048, 33.4 at 64×1024 and 25.5 at 64×512. Traffic-sign falls from 52.2 to 43.4 to 38.1. — [RangeNet++ (Milioto et al., IROS 2019)](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf)

### Inferences
- Cheap PoleSight channels to try one at a time:
  1. Height above a local ground estimate: back-project, fit ground per column (lowest valid rows) or use Patchwork-style ground removal, then z − z_ground.
  2. Verticality |n_z| from range-image normals (cross-product of neighbouring back-projected points).
  3. A per-column "vertical run length" feature: the number of consecutive rows with similar horizontal distance. This directly encodes the classical vertical-continuity test in image form and is easy to compute with 128 rows.
- Expectation: modest gains. The classical cues are things a CNN can partly learn from xyz, and SemanticKITTI pole IoU is fairly insensitive to representation (Q2). Instance copy-paste of poles in range space (WPD-like) is likely the higher-value experiment.

### Gaps
- No verified ablation was found of height-above-ground, verticality or normals channels for pole IoU in a range-image network.
- No evidence was found on 128-beam (1024×128) MLS range images specifically.

---

## Q5. Back-projection workflow: 2D predictions → 3D points → refinement, and evaluation implications

### Takeaway
Lifting range-image predictions to 3D is lossless for pixels that hold a point. Points that **lose the pixel competition** (several points per pixel, or the boundary "shadow" behind thin objects) are mislabelled, and **thin classes suffer most**. A range-image KNN vote recovers about 4–11 pole IoU points. Evaluating only on range-view pixels inflates pole IoU by about 2–3 points versus evaluating all points. 2D-mask-to-3D projection with 3D refinement is also the zero-training baseline used in the newest MMS infrastructure benchmark.

### Cited Findings
- [FT] RangeNet++ Table I (SemanticKITTI test), RangeNet53 → RangeNet53++ with GPU projective kNN post-processing:

  | Resolution | Pole IoU | Traffic-sign IoU | Trunk IoU | mIoU |
  |---|---|---|---|---|
  | 64×2048 | 38.9 → 47.9 (**+9.0**) | 52.2 → 55.9 | 50.1 → 55.1 | 49.9 → 52.2 |
  | 64×1024 | 33.4 → 43.8 (**+10.4**) | 43.4 → 47.2 | – | 45.4 → 48.0 |
  | 64×512 | 25.5 → 37.1 (**+11.6**) | – | – | 39.3 → 41.9 |

  The kNN uses a search window S in the range image, k neighbours, a range cut-off, and range-weighted (Gaussian σ) voting. It "is consistently better for all but one class", unlike CRF. — [RangeNet++ PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf)
- [FT] Huang et al. (pole-map), SemanticKITTI val. Pole IoU evaluated on range-view pixels only (†) vs all points after re-projection: SalsaNext 58.7 vs 56.7; FIDNet 60.1 vs 57.6; theirs 65.0 vs 61.9. Traffic-sign moves less, e.g. 48.4 vs 47.6. — [arXiv 2305.14038](https://arxiv.org/pdf/2305.14038)
- [FT] FMVNet (earlier notes): KNN hole filling before the network raises RangeNet53++ val mIoU 61.5 → 64.4. — see `range_view_channel_ablations.md`
- [FT] WHU-Infra3D 3D baseline: 2D boxes → SAM masks → project to the point cloud via calibration → 3D refinement. It reaches street-light IoU 0.80 in-city and 0.29–0.59 cross-city. — [arXiv 2606.09882](https://arxiv.org/pdf/2606.09882)
- [FT] NPM3D-instance pipeline: points with stuff labels are removed before clustering. Clusters below a minimum size get no instance at first, and leftover points are assigned by nearest neighbour. This is a reusable template for refining lifted instance masks. — [arXiv 2304.13980](https://arxiv.org/pdf/2304.13980)

### Inferences
- Because PoleSight's images are rendered from MLS points, each pixel probably corresponds to a nearest or first-return point. Back-projection gives 3D instance point sets directly. A practical refinement chain:
  1. Lift the mask.
  2. Drop pixels whose range is not consistent with the instance median (removes the background bleed that dominates thin-mask boundary errors).
  3. Run a range-image kNN vote (RangeNet++-style) or 3D DBSCAN/Euclidean clustering to keep the dominant vertical cluster.
  4. Optionally grow along the vertical axis inside a radius (cylinder-masking prior, Li et al. 2018) to recover missed pole pixels.
- Evaluation: report both the 2D mask mAP (current metric) and a **3D point-level metric** (per-instance point IoU or P/R/F1 at an IoU threshold, as in WHU-Infra3D). Expect 2D-only scoring to differ by a few points from all-points scoring (2–3 IoU in Huang et al.).
- The large kNN gains at lower horizontal resolution (+10.4 pole IoU at 1024 width) suggest that boundary/shadow errors, not recognition, cost the most for poles at PoleSight's 1024-px width. This matches the low strict-IoU mAP50-95 on tiny masks.

### Gaps
- No study was found that quantifies 2D-instance-mAP vs 3D-instance-IoU for the same predictions on poles.
- The exact rendering of PoleSight images (one point per pixel? aggregation rule?) determines the lift error. This must be checked in the project's data pipeline rather than in the literature.

---

## Q6. Practical path with ~870 labelled frames (2D masks only)

### Takeaway
Literature evidence does not support expecting a **large** jump from switching to a 3D point or voxel segmenter for poles. Pole IoU is close across representations (Q2), and at 1–10% label budgets range and voxel are within ±3 IoU on poles. The best-evidenced gains for thin poles are:
- pole-targeted paste/drop augmentation (+4–6 IoU);
- semi-supervised mixing (LaserMix: pole +3.5–6.5 IoU at 1%);
- range-aware kNN post-processing (+9–11 pole IoU in RangeNet++);
- class-aware grouping for attached heads and signs.

A 3D model becomes attractive mainly as a **second-stage refiner or classifier** on lifted candidates. Few-shot PLO classifiers (Pole-NN, OnePole F1 ≈ 0.83) show that subtype classification of segmented pole objects can work with very few examples.

### Cited Findings
- Low-label pole IoU (SemanticKITTI val, sup-only) at 1% / 10%: range 52.5 / 59.0; voxel 55.0 / 56.2. — [LaserMix](https://arxiv.org/abs/2207.00026)
- PTv3 needs data. Its supervised nuScenes mIoU is 41.6 at 1% vs 68.7 at 10%, and SSL pretraining (NOMAE) adds +6.5 at 1%. — [NOMAE](https://arxiv.org/pdf/2502.20316)
- WPD pole paste/drop: SalsaNext pole 58.7 → 64.3 and sign 44.9 → 49.3 (val, range pixels). — [arXiv 2305.14038](https://arxiv.org/pdf/2305.14038)
- kNN post-processing: pole +9.0 to +11.6 IoU. — [RangeNet++](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf)
- Few-shot or one-shot PLO classification: Pole-NN (1 support sample per class; earlier notes) and OnePole (F1 0.83 [ABS]). — [Pole-NN](https://isprs-annals.copernicus.org/articles/X-4-W5-2024/333/2024/isprs-annals-X-4-W5-2024-333-2024.pdf); [OnePole](https://www.tandfonline.com/doi/full/10.1080/20964471.2026.2674407)
- Training-free 2D→3D lifting baseline: WHU-Infra3D, street light F1 0.37–0.91 by city. — [arXiv 2606.09882](https://arxiv.org/pdf/2606.09882)

### Inferences (ranked by evidence and effort; hypotheses, not tested results)
1. **Stay 2D and add pole-specific training and post-processing.**
   - Pole instance copy-paste and drop in range-image space (WPD-like, respecting range occlusion).
   - LaserMix-style row-band mixing between frames.
   - A depth-consistency + kNN cleanup of masks after inference.
2. **Lift 2D predictions to 3D for refinement and evaluation.**
   - Back-project, apply range-consistency filtering, DBSCAN, and vertical cylinder growth.
   - Score 3D point P/R/F1 per instance alongside mask mAP.
3. **Hybrid classifier.** Use 2D (or geometric) detection for "is a pole", then a small 3D point classifier on each lifted instance for the 4 subtypes. Height, Z-range, attachments (sign panel, lamp head) and linearity are exactly the features classical LDA/SVM used to reach 0.94–0.96 OA on 6 classes. A PointNet++/DGCNN or Pole-NN-style few-shot classifier on lifted instances is cheap with 870 frames, since there are many instances per frame.
4. **Full 3D segmenter** (MinkUNet/SPVCNN/PTv3 via Pointcept) trained on back-projected 2D labels. This is feasible, because each frame yields labelled points. The evidence suggests similar pole IoU to range-view at this data scale, plus label noise from lifting (Q5), and PTv3 likely needs SSL pretraining (Sonata/NOMAE) to pay off at ~1–5% data scale. It is worth doing only if the end product needs 3D instances anyway.
5. Single-scan-to-aggregated-map approaches (classical MLS pipelines on accumulated point clouds) can exploit multi-frame density. That is a different problem setting from per-frame range images and may be the real source of very high classical completeness numbers.

### Gaps
- No published experiment trains a 3D segmenter purely on labels lifted from 2D range-image masks and compares it to the 2D model on thin poles.
- No evidence was found on fine-grained pole subtype instance segmentation (fence vs gantry vs light vs traffic pole) in any representation.
- Sonata and PPT outdoor low-label **per-class** results were not verified.
