# Cross-modal feature-fusion modules for two pixel-registered modalities (candidates for LiDAR intensity + range fusion in PoleSight)

Scope and provenance. These notes add to the earlier review in `/home/akashshingha/polesight/fusion/docs/` (`literature_review.md`, `fusion_sota.md`, `research_notes/fusion_architectures.md`, `research_notes/fusion_training_strategies.md`). Numbers the earlier notes already give (CMX Tables VIII/IX/XI, CMNeXt/DeLiVER Table 1, GeminiFusion Table 1, DFormerv2 Tables 1–3, Sigma, TokenFusion concat baseline, ProbEn, SuperYOLO, RSDet, ICAFusion, DAMSDet, Fusion-Mamba, YOLOv11-RGBT, ConD, UniBEV, PDMP) are only summarised here, with a pointer. **New in this file:**
- C²Former tables, read from the PDF text.
- CFT README ablation.
- DPLNet, StitchFusion, AsymFormer, MultiMAE and IAM numbers. IAM is the only RGB-D *instance-segmentation* fusion benchmark found.
- A same-sensor dual-polarisation SAR ablation.
- Auxiliary unimodal-head ablations (RSC-MD, MO R-CNN).
- Verified GitHub licences and star counts (GitHub API, 2026-10-16).

PoleSight context: about 870 training images; intensity and range on one 1024×128 grid; tiny pole masks. The best result so far is about +1.2 mask mAP50-95 over range-only, using zero-initialised 1×1 additive two-stream fusion at P3–P5.

## Q1. What the main RGB-X fusion modules do mechanically, and their reported gains over single modality and over naive concat/add

### Takeaway
Dedicated modules (CMX FRM+FFM, GeminiFusion, C²Former ICA, CFT, IAM, DPLNet MPG) usually beat a *same-backbone add/concat two-stream baseline* by **+0.9 to +3.8 points**. Typical values: CMX +3.8 mIoU over averaging; C²Former +2.7 mAP over addition; DPLNet +0.9 mIoU over additive fusion; IAM +0.4 to +1.6 mask AP over the next-best fusion on NYUDv2-IS. The large headline gains (+5 to +9) are measured against a *single modality* or a *weak early-fusion* baseline. On these benchmarks, the gain from the module itself is roughly 1–3 points. PoleSight's current +1.2 sits in that range.

### Cited Findings

**Mechanisms (one line each) and the key controlled numbers**

- **CMX (T-ITS 2023).** Two streams (MiT/SegFormer). At each stage a Cross-Modal Feature Rectification Module (FRM) recalibrates each stream with channel-wise and spatial-wise weights computed from both modalities. A Feature Fusion Module (FFM) then does efficient cross-attention (global exchange) followed by channel mixing. NYUv2 MiT-B2 ablation: average fusion 50.3 → +FRM 52.8 → +FFM 51.5 → both 54.1 mIoU. RGB-LiDAR on KITTI-360: 61.3 → 64.3 over SegFormer RGB-only. CMX-B2 has 66.6M params and 67.6 GFLOPs. Already covered in [fusion_architectures.md] — [arXiv 2203.04838](https://arxiv.org/abs/2203.04838). Code: [huaaaliu/RGBX_Semantic_Segmentation](https://github.com/huaaaliu/RGBX_Semantic_Segmentation), **MIT**, 444★ (GitHub API, 2026-10-16).
- **CMNeXt (CVPR 2023).** The RGB branch is the hub. All auxiliary modalities share one branch, and a Self-Query Hub selects informative features from each before a Parallel Pooling Mixer. Fusion is then CMX-style FRM/FFM. On DeLiVER/KITTI-360 RGB-LiDAR it scores 65.26/58.04 vs CMX 64.31/56.37 mIoU. Already covered — [arXiv 2303.01480](https://arxiv.org/abs/2303.01480). Code: [jamycheung/DELIVER, now InSAI-Lab/DELIVER](https://github.com/InSAI-Lab/DELIVER), **Apache-2.0**, 211★.
- **TokenFusion (CVPR 2022).** Scores each token's informativeness and replaces pruned tokens with projected tokens from the other modality. Concat 50.8 → TokenFusion 53.3 mIoU on NYUDv2 SegFormer-Ti. Already covered — [arXiv 2204.08721](https://arxiv.org/abs/2204.08721). Code: [yikaiw/TokenFusion](https://github.com/yikaiw/TokenFusion), **MIT**, 186★, last push 2022.
- **GeminiFusion (ICML 2024).** Pixel-wise fusion: each token attends only to itself and its *spatially co-located* token in the other modality. A learnable noise-and-relation-discriminator layer adaptively controls the cross-modal term. Cost is linear in the number of tokens. NYUDv2 MiT-B5 TokenFusion 55.1 → 57.7. DeLiVER RGB+LiDAR MiT-B2 55.5 → 58.6 mIoU. Already covered — [arXiv 2406.01210](https://arxiv.org/abs/2406.01210). Code: [JiaDingCN/GeminiFusion](https://github.com/JiaDingCN/GeminiFusion), **MIT**, 96★.
- **DFormer (ICLR 2024) / DFormerv2 (CVPR 2025).** DFormer pretrains an RGB-D backbone on ImageNet with depth, so fusion blocks are pretrained rather than bolted on. DFormerv2 drops the depth encoder and uses depth plus spatial distance as a *geometry prior that decays self-attention weights*. DFormerv2-S: 26.7M params, 56.0 mIoU on NYUv2. Already covered — [arXiv 2504.04701](https://arxiv.org/abs/2504.04701). Code: [VCIP-RGBD/DFormer](https://github.com/VCIP-RGBD/DFormer), **MIT**, 514★, active (pushed 2026-09).
- **Sigma (WACV 2025).** Siamese VMamba encoders. Fusion first uses a Cross-Mamba block (each modality's state-space "C" matrix is swapped with the other's), then a Concat-Mamba block. MFNet Sigma-T scores 60.2 mIoU at 48.3M params. Without the fusion blocks: 58.4. Already covered — [arXiv 2404.04256](https://arxiv.org/abs/2404.04256). Code: [zifuwan/Sigma](https://github.com/zifuwan/Sigma), **MIT**, 289★. Needs the mamba-ssm CUDA build.
- **AsymFormer (CVPR 2024 Workshop USM).** Asymmetric backbones: a heavy ConvNeXt for RGB and a light Mix-Transformer for depth. It adds **LAFS** (Local Attention-Guided Feature Selection: channel and spatial attention selection between modalities) and **CMA** (Cross-Modal Attention with key/value tokens from both modalities). NYUv2 ablation: baseline 47.0 mIoU at 77.5 FPS; +LAFS 49.1 (75.7 FPS); +CMA 49.6 (67.4 FPS); both 54.1 (65.5 FPS, RTX 3090, 480×640). Full model: 54.1 NYUv2, 49.1 SUN-RGBD, 65 FPS (79 FPS with mixed precision). An earlier arXiv version reports 52.0 on NYUv2, so cite the version used. — [CVF open access, CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/USM/html/Du_AsymFormer_Asymmetrical_Cross-Modal_Representation_Learning_for_Mobile_Platform_Real-Time_RGB-D_CVPRW_2024_paper.html); [arXiv 2309.14065](https://arxiv.org/abs/2309.14065) (ablation numbers from search-result summary of the paper; not cross-checked against the PDF table). Code: [Fourier7754/AsymFormer](https://github.com/Fourier7754/AsymFormer), **Apache-2.0**, 57★.
- **MultiMAE (arXiv 2204.01678; the paper page names no venue. My recollection is ECCV 2022, which I did not confirm).** Multi-modal multi-task masked-autoencoder pretraining with a shared ViT. Modality-specific patch projections; masking is spread across modalities, so the model learns cross-modal prediction. Pretrained on pseudo-labelled ImageNet (pseudo-depth, pseudo-segmentation). NYUv2 semantic segmentation fine-tuning:
  - RGB only: MAE 50.8 vs MultiMAE 52.0.
  - RGB+GT depth: MAE 49.3 (*worse* than its RGB-only result) vs MultiMAE 56.0.
  - RGB+pseudo-depth: 49.1 vs 53.6.
  - Hypersim RGB+GT depth: 36.9 vs 47.6.
  — [ar5iv 2204.01678, Tables 2–3](https://ar5iv.labs.arxiv.org/html/2204.01678). Code: [EPFL-VILAB/MultiMAE](https://github.com/EPFL-VILAB/MultiMAE), licence reported as NOASSERTION by the GitHub API (custom licence; check before use), 640★.
- **DPLNet (arXiv 2312.00360, Dec 2023; venue not stated on the page).** Freezes a pretrained RGB transformer (SegFormer-style). A **Multimodal Prompt Generator** (channel-reduce/expand fusion of auxiliary and RGB features, chained across stages and added residually) and a **Multimodal Feature Adapter** (learnable prompt tokens cross-attending to self-attention queries) are the only trained encoder parts. Trainable parameters: 7.15M total (3.88M adapters + 3.27M decoder).
  - NYUDv2: 58.3 mIoU, vs full fine-tuning 58.1 (88.6M trainable), CMX-B5 56.9 (181M), DFormer-L 57.2.
  - MFNet: 59.3 vs CMNeXt 59.9 (119.6M).
  - PST900: 86.7.
  - Ablation: without MPG (i.e., additive fusion) 57.4; without MFA 57.4; frozen decoder 55.1.
  — [arXiv 2312.00360 HTML, ablation table](https://arxiv.org/html/2312.00360). Code: [ShaohuaDong2021/DPLNet](https://github.com/ShaohuaDong2021/DPLNet), **no licence file**, 29★.
- **StitchFusion (ACM MM 2025, arXiv 2408.01343).** Each modality passes through the *same frozen pretrained encoder*. Low-rank bidirectional "MoA" adapters (down-proj → GELU → up-proj, LoRA-like) are inserted after attention and after the FFN in every block. Each adds the processed feature of one modality to the other.
  - Overhead: about 0.47%/0.89%/1.73% extra params at rank 4/8/16 (Swin-T). About 0.15M for MiT-B2 with 2 modalities at r=4.
  - DeLiVER RGB-D-E-L: 68.18 mIoU at 26.5M params vs CMNeXt 66.30 at 58.7M.
  - MFNet: 57.8 (MiT-B4) is *below* CMX-B4 59.7.
  - FMB: 63.30 → 64.32 when CMX-style FFMs are added on top.
  - Adapters at all stages beat a single stage (MCubeS 49.72 vs 49.27).
  — [arXiv 2408.01343 HTML](https://arxiv.org/html/2408.01343). Code: [LiBingyu01/StitchFusion](https://github.com/LiBingyu01/StitchFusion), **Apache-2.0**, 62★.
- **MMSFormer (arXiv 2309.04001).** A multimodal fusion block (parallel convolutions of different kernel sizes plus channel attention over concatenated features). MCubeS RGB-A-D-N: 53.11 mIoU. FMB: 61.7 (as listed by StitchFusion). — [arXiv 2309.04001](https://arxiv.org/pdf/2309.04001) (numbers via search summary; not cross-checked). Code: [csiplab/MMSFormer](https://github.com/csiplab/MMSFormer), **Apache-2.0**.

**Detection modules (YOLO / Faster-R-CNN style), new numbers**

- **C²Former (IEEE TGRS vol. 62, 2024).** Inter-modality Cross-Attention (ICA) uses one modality's queries over the other's keys/values, with "modality normalisation" that re-maps IR feature statistics to RGB statistics. Adaptive Feature Sampling (AFS) uses learned offsets and bilinear sampling to shrink the attention cost. Outputs are *added back* into the opposite backbone (ResNet-50) stage-wise. Numbers from the PDF text:
  - Table I, DroneVehicle, two-stream S²A-Net. **Add-fusion baseline 71.5 mAP (97.8 GFLOPs) → +ICA 73.8 (139.8G) → +ICA+AFS 74.2 (100.9G)**, i.e., +2.7 mAP for +3 GFLOPs. The largest per-class gains are on harder classes (Truck 64.5→68.3, Van 53.2→58.5); Car is unchanged (90.0→90.2).
  - Table II, stage placement: last stage only 72.1 (115.7M params); stages 2–4 74.2 (132.5M); all four stages 74.1 (133.3M). Adding it to the earliest stage does not help.
  - Table IV, single modality: S²A-Net RGB 61.0, IR 67.5, add-fusion 71.5, C²Former 74.2.
  - Table V, KAIST MR (lower is better), Cascade R-CNN feature-addition baseline → C²Former: All 33.35 → 28.39; **Far (height < 45 px) 52.21 → 48.14**; Medium 19.73 → 13.71.
  — [arXiv 2306.16175 v3 PDF, Tables I, II, IV, V](https://arxiv.org/abs/2306.16175). Code: [yuanmaoxun/C2Former](https://github.com/yuanmaoxun/C2Former) (the old long repo name redirects here), **no licence file**, 128★.
- **CFT (Cross-Modality Fusion Transformer, arXiv 2111.00273; listed as submitted to Image and Vision Computing).** Concatenates the two streams' tokens (after pooling to a fixed small grid) and runs transformer self-attention. The result is upsampled and added back into each stream at several YOLOv5 stages. README ablation, CFT vs their two-stream baseline (mAP50 / mAP):
  - FLIR: 73.0/37.4 → 78.7/40.2.
  - LLVIP: 95.8/62.3 → 97.5/63.6.
  - **VEDAI: 79.7/46.8 → 85.3/56.0, with mAP75 47.7 → 65.9 (+18.2)**. A large localisation gain on small vehicles.
  - LLVIP LAMR: YOLOv5-IR 10.66% → baseline fusion 6.91% → CFT 5.40%.
  — [GitHub DocF/multispectral-object-detection README](https://github.com/DocF/multispectral-object-detection). **AGPL-3.0**, 480★. The RSDet paper puts CFT at about 196.9M params on Faster R-CNN; Fusion-Mamba lists 206M on YOLOv5 (see fusion_architectures.md).
- **MS-DETR (IEEE T-ITS 2024, DOI 10.1109/TITS.2024.3450584).** A multispectral pedestrian DETR with "loosely coupled fusion" (deformable attention samples each modality separately) and "modality-balanced optimisation". KAIST numbers are not in the README text and were not extracted. — [YinghuiXing/MS-DETR](https://github.com/YinghuiXing/MS-DETR), **Apache-2.0**, 30★.
- **DEYOLO (arXiv 2412.04931, ICPR 2024 per my recollection, not verified).** YOLOv8 dual stream with DECA (channel re-weighting) and DEPA (pixel re-weighting) cross-modal enhancement modules plus a bi-directional decoupled focus. Claims SOTA on M3FD and LLVIP. Exact numbers were not extracted. — [arXiv 2412.04931](https://arxiv.org/abs/2412.04931); code [chips96/DEYOLO](https://github.com/chips96/DEYOLO) (licence not checked).
- **ICAFusion / DAMSDet / Fusion-Mamba / RSDet / WaveMamba / YOLOv11-RGBT:** numbers are in fusion_architectures.md and fusion_sota.md. Licences checked today:
  - [ICAFusion](https://github.com/chanchanchan97/ICAFusion): **AGPL-3.0**.
  - [DAMSDet](https://github.com/gjj45/DAMSDet): **Apache-2.0**.
  - [RSDet](https://github.com/Zhao-Tian-yi/RSDet): no licence file.
  - [YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT): **AGPL-3.0**, 729★.
  - [SuperYOLO](https://github.com/icey-zhang/SuperYOLO): no licence file.
  - [ShaPE early-fusion](https://github.com/XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection): no licence file.
  - [ProbEn](https://github.com/Jamie725/Multimodal-Object-Detection-via-Probabilistic-Ensembling): **Apache-2.0**.
  - A GitHub repository search found no official Fusion-Mamba repo.

### Inferences
- Measured against the right baseline (two-stream add/concat with the same backbone), the realistic expectation for a better fusion module is +1–3 points on benchmarks with 4k–50k pairs. On 870 images the gain is likely smaller and noisier. The earlier notes found a run-to-run std of 1–3 points in the multispectral bag-of-tricks paper.
- The mechanisms that suit *pixel-registered, same-grid* data are the ones that do not spend capacity on alignment:
  - GeminiFusion: co-located token attention.
  - CMX FRM: channel and spatial rectification.
  - IAM: attention computed within each modality, then mixed.
  - DFormerv2: geometry prior.
  - AsymFormer LAFS: local attention selection.
  
  C²Former's AFS offsets, DAMSDet's deformable sampling and the "calibration" parts of C²Former and MS-DETR address misalignment PoleSight does not have.
- The new *parameter-efficient* family is the most attractive for 870 images: frozen pretrained encoder plus small cross-modal adapters or prompts (DPLNet 3.9M encoder-side params; StitchFusion about 0.15M at r=4). It matches or beats full fine-tuning on NYUDv2 and DeLiVER. PoleSight's zero-init 1×1 additive fusion is already a minimal version of this idea. The natural upgrade is a low-rank bidirectional adapter in *every* block (StitchFusion-style), not just at P3–P5. Its residual can be zero-initialised.

### Gaps
- C²Former per-size (small-object) DroneVehicle AP is not reported; only KAIST distance bins exist.
- DEYOLO and MS-DETR numeric results were not extracted.
- MultiMAE's venue was not confirmed from a primary page.
- AsymFormer's ablation numbers come from a search-tool summary of the paper, not a direct table read.
- No primary source gives FLOPs for GeminiFusion or StitchFusion at a 1024×128 input. All FLOP numbers are at the benchmarks' native resolutions.

## Q2. Evidence on RGB-LiDAR projection, depth or thermal *small/thin* objects, on small datasets, and ablations showing when modules beat simple early fusion

### Takeaway
The clearest new evidence is IAM (arXiv 2025), the only RGB-D *instance-segmentation* fusion benchmark found.
- Early fusion (input concat) was **5–7 mask AP worse than RGB-only** on NYUDv2-IS.
- Late fusion gave +0.7 to +1.8.
- Attention modules gave up to +2.7 over RGB-only, with small-object mask AP roughly doubling on SUN-RGBD-IS with SOLQ (2.7 → 5.9).

Small-object evidence in detection (C²Former KAIST far pedestrians, CFT VEDAI mAP75) also favours attention fusion over addition. Every one of these datasets has ≥1k–28k images, and all are cross-sensor.

### Cited Findings
- **IAM: "Enhancing RGB-D Instance Segmentation with New Benchmarks" (arXiv 2501.01685, Jan 2025, preprint).** New NYUDv2-IS, SUN-RGBD-IS and Box-IS benchmarks; DETR and SOLQ instance-seg models with a parallel depth stream. Mask AP:

  | Model / dataset | RGB-only | Early (concat) | Late | Intra-modal attention | Inter-modal attention | SA-Gate | CMX | IAM |
  |---|---|---|---|---|---|---|---|---|
  | DETR / NYUDv2-IS | 31.2 | **25.6** | 31.9 | 29.5 | 30.1 | 30.7 | 31.4 | 32.3 |
  | SOLQ / NYUDv2-IS | 33.1 | **28.6** | 34.9 | 35.3 | 35.1 | 35.4 | 32.5 | 35.8 |
  | SOLQ / SUN-RGBD-IS | 23.6 | 23.4 | 24.2 | 24.4 | 24.7 | – | – | 25.7 |

  - Small-object mask AP_S: SUN-RGBD-IS SOLQ RGB 2.7 → IAM 5.9; NYUDv2-IS DETR 5.3 → 6.2.
  - On Box-IS, IAM's AP_S (7.2) was *below* RGB (7.9), while plain intra- or inter-modal attention reached 14.0/14.6.
  - CMX on SOLQ (32.5) fell below RGB-only.
  
  IAM mechanism: concatenate RGB and depth tokens, compute attention from *within-modality* query-key products only (Q_rgb·K_rgbᵀ + Q_d·K_dᵀ), then channel-wise dynamic fusion. — [arXiv 2501.01685 HTML](https://arxiv.org/html/2501.01685). No code link for the model; dataset repos are under github.com/AIM-SKKU.
- **C²Former, KAIST "Far" pedestrians (height < 45 px), MR: 52.21 (Cascade R-CNN feature addition) → 48.14.** DroneVehicle add → ICA+AFS: +2.7 mAP. — [arXiv 2306.16175, Tables I, V](https://arxiv.org/abs/2306.16175)
- **CFT on VEDAI (small vehicles, about 1.1k training images): mAP75 47.7 → 65.9 and mAP 46.8 → 56.0 over the authors' two-stream baseline.** This is unusually large. The baseline's architecture is not described in the README, so treat it as unverified. — [DocF README](https://github.com/DocF/multispectral-object-detection). Contrast with SuperYOLO on the same VEDAI, where pixel-level early fusion beat every feature-level fusion point (see fusion_architectures.md).
- **RGB-LiDAR projection (DeLiVER, KITTI-360).** StitchFusion RGB-D-E-L 68.18 vs CMNeXt 66.30. StitchFusion RGB-D 65.75 on DeLiVER. — [arXiv 2408.01343](https://arxiv.org/html/2408.01343). Earlier notes show that on KITTI-360 every *bimodal* CMX/CMNeXt fusion scored below RGB-only SegFormer (67.04). LiDAR projection is sparse, and module fusion did not beat the strong modality there (fusion_training_strategies.md §1).
- **Parameter-efficient adapters beat full fine-tuning on mid-size RGB-D data.** DPLNet 58.3 (7.15M trainable) vs full fine-tuning 58.1 (88.6M) on NYUDv2, which has 795 training images, the closest size to PoleSight's 870. Replacing the MPG prompt fusion with plain addition cost 0.9 mIoU. — [arXiv 2312.00360](https://arxiv.org/html/2312.00360)
- **MultiMAE: naive extra-modality fine-tuning can hurt without multimodal pretraining.** MAE (RGB-only pretrained) dropped from 50.8 to 49.3 mIoU on NYUv2 (795 train images) when GT depth was added. MultiMAE, pretrained to fuse, rose to 56.0. — [ar5iv 2204.01678](https://ar5iv.labs.arxiv.org/html/2204.01678)

### Inferences
- The IAM table is the best published analogue to PoleSight's instance-seg setting. Early fusion was the *worst* option there, while PoleSight found early stacking roughly competitive. The likely difference is that RGB and depth have different statistics, while intensity and range come from one sensor. Inference, not tested.
- IAM's "intra-modal attention then mix" design is attractive for same-sensor channels. Each modality's attention map comes from its own features, so a noisy modality cannot corrupt the other's attention pattern. Only the outputs are mixed.
- Two results point the same way, at 795 training images: MultiMAE (adding depth to an RGB-pretrained model hurt) and DPLNet (frozen backbone plus prompts ≥ full fine-tuning). For PoleSight, keep the strong pretrained/warm-started single-modality network frozen or near-frozen and train only small fusion modules. The current warm-start is consistent with this. Freezing more, e.g. the range branch, has not been tried and is the cheap next step. Inference.

### Gaps
- No fusion-module study on LiDAR range + intensity *2D images* with an ablation against channel stacking was found. DS-RangeNet (MDPI Electronics, 2026) describes two-stage fusion: a convolutional attention block for shallow fusion and cross-attention for deep fusion, at 73.2% mIoU with 5.69M params. Its ablation tables were not retrieved (MDPI 403). — [DS-RangeNet](https://doi.org/10.3390/electronics15173983) (search-snippet level).
- No paper reports per-class "pole" IoU gains from fusion on KITTI-360 or DeLiVER in the material read.
- No instance-segmentation fusion paper on a dataset under 1k images was found.

## Q3. Same-sensor redundancy: fusing two renderings of one sensor with attention modules

### Takeaway
Evidence is sparse but consistent. Attention fusion of two renderings from one sensor beats channel concatenation by a modest **+1.0 to +1.7 IoU** in the one clean controlled study found (Sentinel-1 VV/VH SAR, IGARSS 2026). Concatenation itself beats element-wise addition, and both beat the best single channel by about 2 IoU. This matches the size of PoleSight's gains.

### Cited Findings
- **Cross-Polarization Fusion for flood mapping (IGARSS 2026, arXiv 2605.02153).** Same Sentinel-1 sensor, VV and VH channels. CPF applies spatial and channel attention with bidirectional VV↔VH attention, then concatenates and applies a 3×3 conv, inserted at the input stage. IoU / F1 (%), U-Net:

  | Input / fusion | IoU | F1 |
  |---|---|---|
  | VV only | 66.2 | 79.7 |
  | VH only | 62.5 | 76.9 |
  | Addition fusion | 67.4 | 79.9 |
  | Concatenation | 68.1 | 80.5 |
  | CPF | **69.8** | **82.2** |

  The convolutional autoencoder shows the same ordering: 60.4 / 57.1 / 61.1 / 61.8 / 63.2. Data: DeepFlood (Hurricane Florence, 80/20 split; Hurricane Matthew as an unseen test event). The dataset size is not stated. — [arXiv 2605.02153 HTML](https://arxiv.org/html/2605.02153)
- **Same-sensor controls from earlier notes.**
  - CMX RGB+RGB 47.2 and RGB+noise 47.7 vs RGB 46.7. A second branch gains up to +1 mIoU without new information.
  - HHA (re-encoded depth) +0.9 over raw depth.
  - Ouster range+reflectivity stacking was best in YOLOv8-seg (Casado-Coscolla 2024).
  
  See fusion_architectures.md Q3 — [arXiv 2203.04838](https://arxiv.org/abs/2203.04838).
- **MultiMAE pseudo-depth:** depth predicted from the *same RGB image* (no new sensor information) still gave +1.6 mIoU on NYUv2 (52.0 → 53.6) with a multimodally pretrained model. A derived rendering of the same signal can help when the fusion network was trained to use it. — [ar5iv 2204.01678](https://ar5iv.labs.arxiv.org/html/2204.01678)
- Other dual-pol SAR work fuses VV/VH at feature level with attention: content-guided attention for rice mapping ([egusphere-2025-4613](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-4613)) and cross-attention co-/cross-pol fusion ([MDPI Electronics 14(4):791](https://www.mdpi.com/2079-9292/14/4/791/htm)). Per-scheme numbers were not retrieved.

### Inferences
- For same-sensor pairs, the ordering *addition < concat < light attention* with total spread of 1–2 points is the best-supported expectation. PoleSight's additive zero-init fusion is the weakest of the three operators in the SAR study. Two cheap swaps are worth testing:
  1. Concat + 1×1 conv instead of add.
  2. A CBAM/CPF-style bidirectional channel+spatial attention gate at the input or P3.
- Because the CMX "RGB+noise" control gives about +1, any same-sensor gain ≤1 point needs a capacity-matched control (a duplicated-input two-stream model) before it is attributed to fusion.

### Gaps
- No same-sensor study tested heavy transformer or Mamba fusion (CMX FFM, GeminiFusion) against concat. The SAR evidence covers only light CBAM-like attention.
- No study on LiDAR range + intensity (or multi-echo) with attention fusion and numbers was found. Depth+HHA as two attention-fused streams was also not found.

## Q4. Detection / instance-seg-specific fusion modules and reported small-object gains

### Takeaway
Small-object-specific numbers are rare. The ones that exist are:
- C²Former: KAIST far pedestrians −4.1 MR vs addition.
- IAM: mask AP_S 2.7 → 5.9 on SUN-RGBD-IS; mixed on Box-IS.
- CFT: VEDAI mAP75 +18.2.
- 2025–2026 lightweight UAV RGB-IR detectors (2.5–5M params) report 82–92 mAP50 on DroneVehicle and VEDAI, without controlled module ablations against concat.

For YOLO-family plug-in, the code-ready options are CFT, ICAFusion, YOLOv11-RGBT (all AGPL-3.0, Ultralytics-derived) and DEYOLO. C²Former and DAMSDet are MMDetection/PaddleDetection-based.

### Cited Findings
- C²Former, CFT and IAM numbers: see Q1/Q2 — [arXiv 2306.16175](https://arxiv.org/abs/2306.16175); [CFT README](https://github.com/DocF/multispectral-object-detection); [arXiv 2501.01685](https://arxiv.org/html/2501.01685).
- **MO R-CNN (arXiv 2509.16957, Sep 2025), DroneVehicle Table V.**
  - Single-modal Oriented R-CNN 67.00 mAP50 (41.1M).
  - Dual-stream LSK backbone 75.49 (47.1M).
  - +RFA 76.89; +SMFF (deformable-alignment plus CBAM-weighted fusion) 76.60; both 77.17 (54.9M).
  - +training-only single-modality supervision 78.03.
  
  So the *dual-stream backbone* gave +8.5, and all fusion modules together added only +1.7 more. — [arXiv 2509.16957 HTML](https://arxiv.org/html/2509.16957). Code: [Iwill-github/MORCNN](https://github.com/Iwill-github/MORCNN).
- **2025–2026 lightweight small-object RGB-IR detectors (no controlled ablation against concat retrieved; numbers from abstracts or search snippets):**
  - TDSF-Net (J. Real-Time Image Processing 2026): DroneVehicle 86.4 mAP50 / 66.3 mAP50-95, 49 FPS; sparse fusion focused on candidate small-target regions. — [Springer](https://link.springer.com/article/10.1007/s11554-026-01972-3)
  - ATM-Net (Drones 2025): VEDAI 92.4 mAP50 / 64.7 mAP50-95, DroneVehicle 83.7, 4.83M params. — [Drones 10(1):67](https://doi.org/10.3390/drones10010067)
  - DVIF-Net (Remote Sensing 2025): DroneVehicle 85.8, VEDAI 62.0 mAP50, 2.49M params. — [Remote Sens. 17(20):3411](https://doi.org/10.3390/rs17203411)
  - Mask-enhanced attention fusion for small targets. — [arXiv 2603.06925](https://arxiv.org/pdf/2603.06925)
  
  VEDAI splits differ across papers, so these numbers are not comparable.
- **DAMSDet (ECCV 2024):** modality-competitive query selection gives +1.1 mAP50 and +0.7 mAP. Other numbers are in fusion_architectures.md — [arXiv 2403.00326](https://arxiv.org/abs/2403.00326).
- No Mask2Former-style multimodal *instance* segmenter with public code was found. IAM (DETR/SOLQ) is the closest query-based design.

### Inferences
- MO R-CNN, like PoleSight's own results, suggests that most of the dual-stream gain comes from having a second warm-started branch. Fusion-operator choice adds about 1–2 points on top. For PoleSight, a module that targets *small-object recall at high resolution* is more likely to pay than a heavier global-attention block. Options: fusion at P2/P3 (YOLOv11-RGBT found P3-only fusion often best), or sparse fusion restricted to candidate regions (TDSF-Net idea). Inference.
- For a Mask2Former route: the IAM results show that query-based instance segmenters gain from mid-level attention fusion where early concat hurts. But PoleSight's tiny masks (median 71 px²) are a known weakness of query-based segmenters at stride 8 and above. Not tested here.

### Gaps
- Fusion-Mamba, WaveMamba, ICAFusion and DAMSDet do not report object-size-binned AP in the material read.
- DroneVehicle per-size AP for any fusion method was not found.

## Q5. Training tricks for fusion in small-data regimes (modality dropout, missing-modality training, gradient modulation, warm-start, auxiliary per-modality heads)

### Takeaway
New evidence here is on **auxiliary per-modality heads**, the trick with the clearest detection numbers:
- RSC-MD: auxiliary unimodal YOLO heads add **+2.4 mAP50-95 on FLIR** over naive-addition fusion; gradient decoupling adds +1.9 more.
- MO R-CNN: training-only per-modality heads add +0.9 mAP50.

Modality dropout (≈0 to +1 on full input) and OGM-GE/PMR, which *hurt* when one modality dominates, are covered in fusion_training_strategies.md. Parameter-efficient frozen-backbone fusion (DPLNet, StitchFusion) is the strongest small-data recipe found.

### Cited Findings
- **RSC-MD, "Representation Space Constrained Learning with Modality Decoupling" (arXiv 2511.15433, Nov 2025, preprint).** YOLOv8-style RGB-IR detector with naive-addition fusion as the baseline.
  - RSC: auxiliary detection heads on each unimodal backbone, to amplify gradients that fusion suppresses.
  - MD: each backbone receives only its own head's gradients, decoupled from the fusion path.
  
  | Dataset | Baseline (mAP50 / mAP) | + RSC | + RSC + MD |
  |---|---|---|---|
  | FLIR | 75.5 / 43.5 | 79.9 / 45.9 | 81.5 / 47.8 |
  | LLVIP | 96.9 / 65.9 | 97.3 / 67.3 | 97.7 / 69.5 |

  The authors argue auxiliary heads only *partly* fix gradient suppression. — [arXiv 2511.15433 HTML](https://arxiv.org/html/2511.15433). Code announced: [yikangshao/RSC-MD](https://github.com/yikangshao/RSC-MD) (may be empty).
- **MO R-CNN single-modality supervision (SMS):** training-only visible and IR heads with loss weight λ = η = 0.0625 raised DroneVehicle mAP50 from 77.17 to 78.03. Weight 1.0 gave only 77.25, so small auxiliary weights were better. — [arXiv 2509.16957](https://arxiv.org/html/2509.16957)
- **Frozen backbone + prompts/adapters.**
  - DPLNet: 7.15M trainable ≥ 88.6M full fine-tuning on NYUDv2 (58.3 vs 58.1). Freezing the decoder too drops to 55.1. — [arXiv 2312.00360](https://arxiv.org/html/2312.00360)
  - StitchFusion: rank 4–8 adapters suffice. — [arXiv 2408.01343](https://arxiv.org/html/2408.01343)
- **Pretraining for fusion.** MultiMAE multimodal pretraining turned depth from harmful (−1.5 mIoU with MAE) into helpful (+4.0). — [ar5iv 2204.01678](https://ar5iv.labs.arxiv.org/html/2204.01678). DFormer/DFormerv2 RGB-D ImageNet pretraining makes the same point (see fusion_architectures.md).
- **OGM-GE code:** [GeWu-Lab/OGM-GE_CVPR2022](https://github.com/GeWu-Lab/OGM-GE_CVPR2022), **MIT**. Earlier notes found no detection or segmentation results, and PDMP shows OGM-GE/PMR below concat when one modality is about 2× stronger (fusion_training_strategies.md §1).
- **Modality dropout / ConD:** +0.1 to +1.0 mIoU full-modality on NYUv2 and SUN-RGBD with DFormer-B and Sigma-S. Large gains appear only under missing modalities (fusion_training_strategies.md §2).

### Inferences
- For PoleSight, **auxiliary per-branch YOLO-seg heads** (training-only, small loss weight around 0.06–0.25) are the most directly supported trick. They come from YOLO-style detectors, add no inference cost, and target the same failure (the fused gradient starving the weaker intensity branch). They are cheaper and better evidenced in detection than OGM-GE. Inference, from RSC-MD and MO R-CNN.
- Recommended stack for 870 images, inferred:
  1. Warm-start both branches (already done) and freeze most of the range branch.
  2. Low-rank or zero-init bidirectional adapters, or light CBAM/GeminiFusion-style co-located attention, at P2/P3–P5.
  3. Auxiliary per-modality seg heads with a small weight.
  4. Mild branch-level modality dropout as a safety net.
- Add a 3–5 seed evaluation, since every expected gain is ≤2 points.

### Gaps
- No paper applies auxiliary unimodal heads or gradient decoupling to *instance segmentation*.
- No study tests these tricks on two channels of one sensor or under 1k training images.
- RSC-MD's M3FD ablation and comparison to OGM-GE were not reported.

## Q6. Code repositories, licences and parameter/FLOP overheads (consolidated)

### Takeaway
Most RGB-X segmentation encoders are MIT or Apache-2.0 (CMX, CMNeXt, DFormer, GeminiFusion, TokenFusion, Sigma, AsymFormer, StitchFusion, MMSFormer, DAMSDet). Ultralytics-derived YOLO fusion repos are AGPL-3.0 (CFT, ICAFusion, YOLOv11-RGBT), which matches PoleSight's existing Ultralytics dependency. Several popular repos (C²Former, SuperYOLO, RSDet, DPLNet, ShaPE) have no licence file, so by default reuse rights are not granted.

### Cited Findings
Licences and stars are from the GitHub REST API, queried 2026-10-16. Params and FLOPs are from the papers as cited above.

| Method | Repo | Licence | ★ | Extra cost reported |
|---|---|---|---|---|
| CMX | [huaaaliu/RGBX_Semantic_Segmentation](https://github.com/huaaaliu/RGBX_Semantic_Segmentation) | MIT | 444 | B2: 66.6M / 67.6G; B5: 181M |
| CMNeXt | [InSAI-Lab/DELIVER](https://github.com/InSAI-Lab/DELIVER) | Apache-2.0 | 211 | B4: 119.6M (RGB-X); hub ≈0.1M per extra modality |
| DFormer / v2 | [VCIP-RGBD/DFormer](https://github.com/VCIP-RGBD/DFormer) | MIT | 514 | v2-S 26.7M / 33.9G |
| GeminiFusion | [JiaDingCN/GeminiFusion](https://github.com/JiaDingCN/GeminiFusion) | MIT | 96 | MiT-B5 137.2M / 256.1G |
| TokenFusion | [yikaiw/TokenFusion](https://github.com/yikaiw/TokenFusion) | MIT | 186 | — |
| Sigma | [zifuwan/Sigma](https://github.com/zifuwan/Sigma) | MIT | 289 | Sigma-T 48.3M |
| AsymFormer | [Fourier7754/AsymFormer](https://github.com/Fourier7754/AsymFormer) | Apache-2.0 | 57 | 65 FPS at 480×640 (3090); LAFS+CMA cost about 12 FPS vs baseline |
| MultiMAE | [EPFL-VILAB/MultiMAE](https://github.com/EPFL-VILAB/MultiMAE) | custom (NOASSERTION) | 640 | ViT-B |
| DPLNet | [ShaohuaDong2021/DPLNet](https://github.com/ShaohuaDong2021/DPLNet) | none | 29 | 7.15M trainable |
| StitchFusion | [LiBingyu01/StitchFusion](https://github.com/LiBingyu01/StitchFusion) | Apache-2.0 | 62 | +0.47–1.73% params (r = 4–16) |
| MMSFormer | [csiplab/MMSFormer](https://github.com/csiplab/MMSFormer) | Apache-2.0 | 33 | — |
| CFT | [DocF/multispectral-object-detection](https://github.com/DocF/multispectral-object-detection) | AGPL-3.0 | 480 | ≈197–206M total (per RSDet / Fusion-Mamba) |
| ICAFusion | [chanchanchan97/ICAFusion](https://github.com/chanchanchan97/ICAFusion) | AGPL-3.0 | 276 | ≈120M total |
| C²Former | [yuanmaoxun/C2Former](https://github.com/yuanmaoxun/C2Former) | none | 128 | +3 GFLOPs over add baseline; 100.8M (Oriented R-CNN) |
| DAMSDet | [gjj45/DAMSDet](https://github.com/gjj45/DAMSDet) | Apache-2.0 | 73 | — |
| RSDet | [Zhao-Tian-yi/RSDet](https://github.com/Zhao-Tian-yi/RSDet) | none | 95 | 68.5M |
| MS-DETR | [YinghuiXing/MS-DETR](https://github.com/YinghuiXing/MS-DETR) | Apache-2.0 | 30 | — |
| YOLOv11-RGBT | [wandahangFY/YOLOv11-RGBT](https://github.com/wandahangFY/YOLOv11-RGBT) | AGPL-3.0 | 729 | x-Midfusion 80.0M vs P3-only 58.7M |
| SuperYOLO | [icey-zhang/SuperYOLO](https://github.com/icey-zhang/SuperYOLO) | none | 490 | 4.85M |
| ProbEn | [Jamie725/…ProbEn](https://github.com/Jamie725/Multimodal-Object-Detection-via-Probabilistic-Ensembling) | Apache-2.0 | 177 | zero (late fusion) |
| OGM-GE | [GeWu-Lab/OGM-GE_CVPR2022](https://github.com/GeWu-Lab/OGM-GE_CVPR2022) | MIT | 326 | zero (training-only) |
| MO R-CNN | [Iwill-github/MORCNN](https://github.com/Iwill-github/MORCNN) | not checked | — | +13.8M over single-modal |

Sources for the cost column: CMX [arXiv 2203.04838](https://arxiv.org/abs/2203.04838); DFormerv2 [arXiv 2504.04701](https://arxiv.org/abs/2504.04701); DPLNet [arXiv 2312.00360](https://arxiv.org/html/2312.00360); StitchFusion [arXiv 2408.01343](https://arxiv.org/html/2408.01343); C²Former [arXiv 2306.16175](https://arxiv.org/abs/2306.16175); MO R-CNN [arXiv 2509.16957](https://arxiv.org/html/2509.16957). Others are as cited in fusion_architectures.md.

### Inferences
- PoleSight already depends on AGPL Ultralytics, so porting CFT, ICAFusion or YOLOv11-RGBT blocks adds no licence burden. The MIT/Apache segmentation modules (GeminiFusion, CMX FRM/FFM, StitchFusion adapters, AsymFormer LAFS) are small enough to reimplement inside the YOLO backbone.
- In parameter terms, the heavy options (CFT, ICAFusion, Fusion-Mamba at 120–290M total) are 5–10× a YOLO11m-seg model and not justified at 870 images. The adapter family (StitchFusion about 0.15M; DPLNet about 3.9M) and C²Former-style reduced attention (+3 GFLOPs) are proportionate.

### Gaps
- Licences of DEYOLO, MO R-CNN and RSC-MD were not checked. The existence of official Fusion-Mamba and WaveMamba code was not confirmed.
- FLOPs at PoleSight's 1024×128 input were not computed for any module.
