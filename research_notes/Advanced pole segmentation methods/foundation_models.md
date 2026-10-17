# Foundation models (SAM / DINO / open-vocabulary) for PoleSight thin-pole instance segmentation

Scope note: the earlier review (`fusion/docs/fusion_sota.md` §2.6, `literature_review.md`) already covers MM-SAM, RangeViT (16×16 patches 68.45 vs 2×8 patches 75.21 mIoU; conv stem +4.3), the existence of RangeSAM and DINOv3, and the general warning that /14–/16 patch embeddings destroy sub-patch poles. These notes add numbers and recipes that review lacks. Claims marked **[unverified]** come from my background knowledge or secondary summaries and could not be checked against a primary source in this session.

## Q1. SAM-family models on non-RGB images, adapters, and box-prompted refinement: could YOLO boxes + SAM masks beat YOLO masks?

### Takeaway
Feeding detector boxes into a frozen, zero-shot SAM does **not** beat a trained instance-segmentation head on out-of-domain imagery. On remote sensing, SAM-det scored about 8 mask AP *below* Mask R-CNN. Learned prompting or adapters (RSPrompter, LoRA with an unfrozen decoder) recover and exceed the baseline. Still, the YOLO box→SAM mask route is the cheapest experiment for PoleSight, because the box/mask gap is large (box 26–31 vs mask 10–11 mAP50-95). It is only worth running with a mask decoder fine-tuned on PoleSight masks and box prompts.

### Cited Findings
- **RSPrompter (IEEE TGRS 2024).** SAM-det trains a Faster R-CNN, then gives its boxes to SAM as prompts. With oracle (ground-truth) boxes, mask AP was 52.6, and with predicted boxes it was 51.5. Box quality was therefore not the bottleneck: "accurate box prompts don't guarantee complete masks," which the authors attribute to domain shift — [RSPrompter arXiv 2306.16269](https://arxiv.org/pdf/2306.16269)
- On NWPU VHR-10, a third-party reproduction lists mask AP ≈ 59.7 for Mask R-CNN (R50), 51.5 for SAM-det and 67.5 for RSPrompter-query (SAM ViT-B frozen, learned prompter). The table extraction was messy, so treat the exact values as **[verify against Table II of the original]** — [Efficient RS instance segmentation, arXiv 2606.25324](https://arxiv.org/pdf/2606.25324); [RSPrompter](https://arxiv.org/pdf/2306.16269); code: [KyanChen/RSPrompter](https://deepwiki.com/KyanChen/RSPrompter/2.3-samdet-and-samseg-variants)
- **HQ-SAM (NeurIPS 2023)** targets SAM's failures on thin structures (kite lines are its motivating example). With FocalNet-DINO boxes on COCO and ViT-B, boundary AP rose 28.2→31.3 and mask AP 44.4→46.7, with +1.1% parameters — [HQ-SAM arXiv 2306.01567](https://arxiv.org/pdf/2306.01567); [NeurIPS supplement](https://papers.neurips.cc/paper_files/paper/2023/file/5f828e38160f31935cfe9f67503ad17c-Supplemental-Conference.pdf)
- That gain is contradicted under a different protocol. SAMRefiner found HQ-SAM roughly equal to SAM on COCO: boundary AP 11.8 vs 12.2 and mask AP 18.4 vs 18.4. It attributes this to COCO's many small objects — [SAMRefiner arXiv 2502.06756](https://arxiv.org/pdf/2502.06756)
- **SAM-based instance segmentation with LoRA (structural damage, 2024).** LoRA added about 4 mask AP points. Unfreezing the SAM mask decoder raised mask AP from 0.613 to 0.695. LoRA rank made little difference — [arXiv 2401.15266](https://arxiv.org/pdf/2401.15266)
- **Multimodal SAM-adapter (Univ. Bologna, arXiv 2025).** On DeLiVER RGB+LiDAR, frozen SAM plus LoRA with **LiDAR only** scored 49.77 mIoU, against 54.90 for a ConvNeXt-S adapter with LiDAR only. A full fine-tune of SAM plus a head scored 53.32 (RGB). The authors write that "a single LoRA layer is insufficient to integrate a modality like LiDAR into the RGB-based SAM backbone." Their full model reached 57.14 (vs GeminiFusion 50.57), and training the SAM encoder from scratch dropped it to 53.73, so the pretraining helps — [arXiv 2509.10408](https://arxiv.org/html/2509.10408v1)
- **Conv-LoRA (ICLR 2024)** adds lightweight convolutional experts inside LoRA to give SAM's plain ViT local priors. Evaluated on medical and remote-sensing benchmarks, not on depth, thermal or LiDAR — [Conv-LoRA arXiv 2401.17868](https://arxiv.org/abs/2401.17868)
- Infrared small targets: IRSAM (2024) reports that SAM struggles on small infrared targets because of low SNR and needs architectural changes, not just LoRA. Scalpel-SAM (2025) instead distils SAM into a teacher that pseudo-labels a lightweight student — [IRSAM arXiv 2407.07520](https://arxiv.org/pdf/2407.07520); [Scalpel-SAM arXiv 2512.22483](https://arxiv.org/html/2512.22483v1)
- RGB-thermal SAM work uses LoRA on SAM/SAM2 (SARTM, TASeg) and reports semantic mIoU, not instance AP on small objects — [SARTM arXiv 2505.01950](https://arxiv.org/html/2505.01950v1); [SAMSOD arXiv 2510.03689](https://arxiv.org/pdf/2510.03689)
- **[unverified, background knowledge]** In the original SAM paper's zero-shot instance segmentation (ViTDet-H boxes as prompts), SAM scored *lower* mask AP than ViTDet's own mask head on COCO (≈46.5 vs ≈51.0), including on small objects. It was rated higher by humans for boundary quality. Source to check: [SAM arXiv 2304.02643](https://arxiv.org/abs/2304.02643)

### Inferences
- PoleSight's mask AP is far below its box AP (≈11 vs ≈28). If boxes are this good, a mask head that fills them better could gain a lot, which is the opposite of RSPrompter's situation. A cheap upper-bound test is to give GT boxes (oracle) and then YOLO boxes to (a) zero-shot SAM/SAM2/HQ-SAM and (b) SAM with a decoder fine-tuned on the 870 training images, and compute mask mAP. The RSPrompter oracle-vs-predicted gap (52.6 vs 51.5) suggests the oracle number will tell you most of what you need.
- Expect zero-shot SAM to do poorly. The input is 1024×128 grayscale LiDAR, SAM resizes the long side to 1024, and a 128-px-tall image becomes a 1024×128 strip padded to 1024×1024, so each 16-px patch covers 1/8 of the image height. Poles a few pixels wide fall inside one patch column. Upsample vertically (e.g. ×4–8) and crop around each box before prompting. That is what SAM-style box refinement effectively needs.
- A reasonable adapter recipe from the evidence: freeze the image encoder, add LoRA or Conv-LoRA (rank has little effect), **unfreeze the mask decoder** (the largest single gain in arXiv 2401.15266), and train with jittered GT boxes as prompts.

### Gaps
- No paper found that reports YOLO-box→SAM mask AP on LiDAR range or intensity images, or on thin poles.
- No SAM3 (concept-prompted SAM, late 2025) numbers on non-RGB data were found. I did not verify SAM3 details in this session.
- EfficientSAM, MobileSAM and EdgeSAM numbers on thin or small objects were not found.
- RSPrompter APs (small-object) values were not retrieved.

## Q2. DINOv2/DINOv3/RADIO/SigLIP backbones, ViT-Adapter + Mask2Former, patch-size limits and feature upsamplers

### Takeaway
DINO-family backbones mainly improve medium and large objects. DEIMv2, a DINOv3-based real-time detector, barely moved small-object AP. Feature upsamplers (LoftUp, JAFAR) claim 10–20% gains, but an independent CVPR 2026 rerun found them equal to bilinear on Cityscapes. For 2–6-px-wide poles in 128-row images, a frozen /16 ViT is a poor fit unless the input is upsampled heavily or a high-resolution CNN path is added.

### Cited Findings
- **DEIMv2 (DINOv3 backbone + Spatial Tuning Adapter, 2025).** DEIMv2-S reached 50.9 COCO AP at 9.71M params. AP_S was 31.4 vs 30.4 for DEIM-S, while AP_M rose 52.6→55.3 and AP_L 65.7→70.3. The authors conclude its advantage is "medium-to-large objects, whereas small-object detection remains a challenge." DEIMv2-X: 57.8 AP, AP_S 39.2 — [DEIMv2 arXiv 2509.20787](https://arxiv.org/pdf/2509.20787); repo: github.com/Intellindust-AI-Lab/DEIMv2
- **RF-DETR** (Roboflow, DINOv2 backbone) has a segmentation family scoring 43.1 (Seg-S) to 49.9 (Seg-2XL) COCO mask AP. RF-DETR-M scored 60.6 AP50:95 *detection* on the RF100-VL fine-tuning benchmark of 100 small datasets. I found no RF100-VL mask AP — [RF-DETR docs](https://rfdetr.roboflow.com/latest/); [README](https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md)
- **LoftUp (ICCV 2025 oral)** is a coordinate-based cross-attention upsampler and claims 10–20% gains over prior upsamplers — [LoftUp arXiv 2504.14032](https://arxiv.org/html/2504.14032v1). **JAFAR (NeurIPS 2025)** upsamples any encoder to any resolution, guided by the image — [JAFAR arXiv 2506.11136](https://arxiv.org/pdf/2506.11136)
- A contradiction: the Upsample Anything (CVPR 2026) supplement re-ran the official pipelines on Cityscapes and got bilinear 57.90, LoftUp 57.89 and JAFAR 57.91 mIoU. The authors expect benefits only on datasets with small objects and fine boundaries — [Upsample Anything CVPR 2026 supp.](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Seo_Upsample_Anything_A_CVPR_2026_supplemental.pdf); see also [UPLiFT CVPR 2026 supp.](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Walmer_UPLiFT_Efficient_Pixel-Dense_CVPR_2026_supplemental.pdf)
- **RangeSAM** (SAM2 Hiera-tiny on range view) avoids the patch problem by replacing the patch stem with **overlapping 7×7, stride-1** patches at full 64×2048 resolution, adding asymmetric attention windows (8×64, 16×128) and a (4,128) positional embedding — [RangeSAM arXiv 2509.15886](https://arxiv.org/html/2509.15886v4)

### Inferences
- If a ViT backbone is tried, copy the RangeSAM/RangeViT pattern: a stride-1 or stride-2 conv stem, then the pretrained transformer blocks. Do not use a native /14–/16 patch embedding on 128-row inputs.
- DEIMv2's flat AP_S suggests that swapping YOLO11m's backbone for DINOv3 will not fix PoleSight's thin-object masks. The gap is spatial resolution, not semantics.
- Feature upsamplers are a low-cost add-on but have contested evidence. Test them only after a resolution baseline (imgsz 1024, vertical upsampling).

### Gaps
- No ViT-Adapter + Mask2Former results on LiDAR range or intensity images were found.
- No RADIO or SigLIP results on non-RGB or thin-structure segmentation were found.
- No numbers were found for register tokens' effect on thin-object dense prediction.
- No small-dataset (~1k image) mask AP comparison between DINOv2-based detectors (RF-DETR-Seg) and YOLO-seg was found.

## Q3. Foundation models on LiDAR range images: pole and traffic-sign results

### Takeaway
On SemanticKITTI, the SAM2-based RangeSAM matches but does not beat range-view CNNs on poles: 58.9 pole IoU vs 61.5 (CENet) and 66.4 (RangeFormer). VFM-pretrained LiDAR methods (Seal) mainly help in the low-label regime. That regime matches PoleSight's ~870 images, but all the evidence is for 3D semantic segmentation, not 2D instance masks.

### Cited Findings
- **RangeSAM, SemanticKITTI val (Table 4).** mIoU 60.9, against RangeViT 64.0, CENet 64.7, MaskRange 66.1 and RangeFormer 73.3. Pole IoU: RangeSAM 58.9, RangeViT 60.8, CENet 61.5, MaskRange 60.2, RangeFormer 66.4. Traffic-sign IoU: RangeSAM 62.4, CENet 67.6, RangeFormer 66.6. Setup: 64×2048 input, 6-channel stem, about 63M params, 8×A100-40GB, batch 16, 60 epochs of nuScenes pretraining. Code was "to be released" — [RangeSAM](https://arxiv.org/html/2509.15886v4)
- **Seal (NeurIPS 2023 spotlight)** distils VFMs (SAM, X-Decoder, OpenSeeD, SEEM) from camera images into LiDAR with no labels. nuScenes linear probing reached 45.0% mIoU, +36.9 over random init and +6.1 over prior methods. It also reports gains on 20 few-shot fine-tuning tasks across 11 datasets — [Seal arXiv 2306.09347](https://arxiv.org/html/2306.09347v1); code: github.com/youquanl/segment-any-point-cloud
- **LaserMix (CVPR 2023)**, semi-supervised and usable on range-view backbones, reports up to +3.5 mIoU on SemanticKITTI and +5.7 on nuScenes over prior SSL methods. It averages +10.8% over supervised-only, matching full supervision with 2–5× fewer labels — [LaserMix CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Kong_LaserMix_for_Semi-Supervised_LiDAR_Semantic_Segmentation_CVPR_2023_paper.pdf)
- No SAM-on-MLS-intensity-image pole work was found. Prior MLS pole instance segmentation is 3D and geometric: supervoxel-based pole instances at F1 90.2% (TGRS 2025), and the road-furniture framework at 83.7–96.4% OA — [PolyU TGRS 2025](https://research.polyu.edu.hk/en/publications/supervoxel-based-instance-segmentation-of-pole-like-facilities-fr/); [U. Twente T-ITS](https://research.utwente.nl/en/publications/instance-aware-semantic-segmentation-of-road-furniture-in-mobile-/)

### Inferences
- The range-view evidence says VFM encoders are competitive, not superior, on poles. A SAM2 or DINO encoder is unlikely to beat a tuned CNN by itself at PoleSight's data scale.
- Seal and PPT/Sonata-style LiDAR foundation models need 3D points (and Seal needs synchronized cameras). They do not apply directly to a 2D-only pipeline unless the original MLS point clouds are available.

### Gaps
- No PPT, Sonata or LiDAR-SAM numbers for pole or traffic-sign classes were retrieved in this session.
- LaserMix's per-class pole IoU at 10% labels was not retrieved.
- RangeSAM's code was not released at the time of the paper, so it cannot be reproduced yet.

## Q4. Open-vocabulary detectors (Grounding DINO, YOLO-World, OWLv2, YOLOE) on LiDAR intensity images

### Takeaway
I found no benchmark of open-vocabulary detectors on LiDAR intensity or range images. The one candidate (ISPRS 2024, zero-shot building detection in MLS with a language-vision model) could not be checked. Treat zero-shot use on PoleSight as untested and probably weak. These models are better used as fine-tunable detectors or as pseudo-labellers after fine-tuning.

### Cited Findings
- Goo, Zeng & Boehm, "Zero-Shot Detection of Buildings in Mobile LiDAR using Language Vision Model," ISPRS Archives XLVIII-2-2024. Only the title was retrievable, so its method and input rendering are unverified — [ISPRS 2024](https://isprs-archives.copernicus.org/articles/XLVIII-2-2024/107/2024/isprs-archives-XLVIII-2-2024-107-2024-metrics.html)
- Grounding DINO reports 52.5 COCO zero-shot AP (authors' README). OWLv2 scaled self-training to over 1B pseudo-labelled examples. All three detectors are trained on RGB — [Grounding DINO](https://playground.roboflow.com/models/idea-research/grounding-dino); [comparison](https://playground.roboflow.com/models/compare/grounding-dino-vs-yolo-world)

### Inferences
- A one-hour zero-shot sanity check (prompts such as "pole", "street light", "traffic sign pole" on intensity images rescaled to 8-bit) is cheap, but expect low recall for 2–6-px-wide objects. YOLOE and YOLO-World fine-tune inside Ultralytics, which makes them drop-in alternatives to YOLO11-seg, but there is no evidence they beat it here.

### Gaps
- No evidence was found for any open-vocabulary detector on LiDAR intensity, reflectivity or range imagery, or for YOLOE segmentation on non-RGB data.

## Q5. Small-data fine-tuning recipes: LoRA vs full fine-tuning, frozen backbone, semi-supervised learning, active learning

### Takeaway
With ~1k images, the evidence favours (a) a frozen or LoRA-tuned encoder with a **trainable decoder**, (b) adapters with a separate conv branch for the non-RGB modality rather than LoRA alone, and (c) semi-supervised learning or distillation (LaserMix-style mixing, SAM-teacher pseudo-labels), each worth several points.

### Cited Findings
- LoRA gave about +4 mask AP. Unfreezing the SAM mask decoder gave 0.613→0.695 mask AP. LoRA rank barely mattered — [arXiv 2401.15266](https://arxiv.org/pdf/2401.15266)
- On LiDAR-only input, frozen SAM + LoRA scored 49.77 mIoU vs a conv adapter at 54.90 and a full fine-tune at 53.32 (RGB). Freezing SAM in the full model cost 1.8 mIoU (57.14→55.35) — [arXiv 2509.10408](https://arxiv.org/html/2509.10408v1)
- RSPrompter keeps SAM frozen and trains only a prompter, and beats Mask R-CNN by about 8 mask AP on NWPU **[exact values to verify]** — [RSPrompter](https://arxiv.org/pdf/2306.16269)
- LaserMix semi-supervision: +10.8% average over supervised-only, and full-supervision parity with 2–5× fewer labels — [LaserMix](https://openaccess.thecvf.com/content/CVPR2023/papers/Kong_LaserMix_for_Semi-Supervised_LiDAR_Semantic_Segmentation_CVPR_2023_paper.pdf)
- SAM teacher → lightweight student pseudo-labelling for infrared small objects (Scalpel-SAM) — [arXiv 2512.22483](https://arxiv.org/html/2512.22483v1)

### Inferences
- A concrete PoleSight recipe follows from the evidence.
  1. Keep YOLO11m-seg as the detector.
  2. Fine-tune a SAM/SAM2/HQ-SAM mask decoder (encoder frozen, optional LoRA) on PoleSight GT boxes, with crops vertically upsampled ×4.
  3. At test time, replace YOLO masks with SAM masks from YOLO boxes, and compare against an oracle-box upper bound.
  4. If unlabeled MLS frames exist, apply LaserMix-style row-band mixing with a mean teacher to YOLO, or use the refined SAM masks as pseudo-labels.
- Active learning has no numbers in this evidence. Do not prioritise it.

### Gaps
- No numbers were found for active learning on LiDAR-image instance segmentation.
- No direct LoRA-vs-full fine-tuning comparison was found for ~1k-image *instance* segmentation on non-RGB data.

## Q6. Compute, memory and code

### Takeaway
SAM-decoder fine-tuning with a frozen encoder fits on one consumer GPU. RangeSAM-style full adaptation needed 8×A100-40GB.

### Cited Findings
- RangeSAM: about 63M params, 8×A100-40GB, batch 16; code not yet released — [RangeSAM](https://arxiv.org/html/2509.15886v4)
- HQ-SAM adds only +1.1% parameters over SAM ViT-B — [HQ-SAM supplement](https://papers.neurips.cc/paper_files/paper/2023/file/5f828e38160f31935cfe9f67503ad17c-Supplemental-Conference.pdf)
- DEIMv2-S: 9.71M params, 50.9 COCO AP; DEIMv2-X: about 50.3M params — [DEIMv2](https://arxiv.org/pdf/2509.20787)
- Repositories: RSPrompter (github.com/KyanChen/RSPrompter), Seal (github.com/youquanl/segment-any-point-cloud), LaserMix (github.com/ldkong1205/LaserMix), RF-DETR ([rfdetr docs](https://rfdetr.roboflow.com/latest/)), DEIMv2 (github.com/Intellindust-AI-Lab/DEIMv2), HQ-SAM ([github.com/SysCV/sam-hq](https://github.com/wizd/sam-hq) mirror listed in search)

### Inferences
- Zero-shot SAM ViT-H inference on 109 test images is trivial. Decoder-only fine-tuning with a cached encoder is feasible on a single 24 GB GPU **[inference, not measured]**.

### Gaps
- No measured memory or latency figures were found for SAM2, SAM3 or EfficientSAM on 1024×128 inputs.
