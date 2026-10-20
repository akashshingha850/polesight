# Second-stage mask refiners for PoleSight (detector boxes + coarse masks to accurate thin pole masks)

Scope note. This file adds to `Advanced pole segmentation methods/foundation_models.md` and `thin_object_instance_segmentation.md` and does not repeat them. Already covered there: RSPrompter oracle-box vs predicted-box mask AP, HQ-SAM COCO boundary-AP gains, LoRA vs unfrozen-decoder on structural damage (0.613 to 0.695), the Bologna LiDAR-LoRA result, and the Boundary-IoU Table 4 numbers for PointRend, BMask and Mask R-CNN. New in this file: SAMRefiner/SegRefiner/BPR/CascadePSP numbers, protocols and costs; ELE-SAM, a power-equipment thin-structure SAM fine-tune; crop-and-segment evidence; and a concrete bolt-on recipe for Ultralytics.

Project numbers used throughout: box mAP50-95 ≈ 32, native-resolution mask mAP50-95 ≈ 16.6, and a GT-mask oracle on the same detections ≈ 58–60. So about 42 mask-AP points are lost purely in the mask step.

Claims marked **[unverified]** come from background knowledge and were not checked against a primary source in this session. Tool budget was about 18 calls.

---

## Q1. Box-prompted SAM-family models (SAM, SAM2/2.1, HQ-SAM, EfficientSAM, MobileSAM, HQ-SAM2, RobustSAM, MedSAM/SAM-Med2D) fine-tuned on small non-RGB or thin-structure data

### Takeaway
SAM used zero-shot with box prompts is a weak baseline on thin structures. Fine-tuning the mask decoder, and especially adding an HQ-SAM-style output token and a higher-resolution decoder, gives large gains on thin power-grid structures. On ELE-40K, mIoU went from 63.2 (zero-shot SAM) to 65.4 (decoder fine-tuned) to 74.6 (HQ-SAM fine-tuned) to 80.0 (ELE-SAM, with a 512×512 decoder). That recipe fits on 2×24 GB GPUs. For PoleSight, the right recipe is: per-box crops, upsampled heavily, frozen image encoder, a trainable decoder plus an HQ token, and optionally a mask prompt from YOLO.

### Cited Findings
- **ELE-SAM (2025, power-grid/transmission-corridor equipment and hazards; the closest published analogue to poles and wires).**
  - Dataset: ELE-40K, 44,094 binary image–mask pairs (31,205 equipment, 12,889 hazard), split 80/20.
  - Average mIoU / mBIoU: SAM zero-shot 63.2 / 53.5; SAM-FineTune (whole mask decoder fine-tuned) 65.4 / 56.5; HQ-SAM zero-shot 57.7 / 46.5; **HQ-SAM-FineTune 74.6 / 69.8**; PA-SAM-FineTune 76.0 / 68.6; **ELE-SAM 80.0 / 74.1**.
  - Image encoder and prompt encoder are frozen.
  - The "High-Fidelity Mask Decoder" upsamples SAM's 256×256 mask features with a transposed conv to 512×512 (16 channels), adds a 4-layer conv refinement block, and applies Dice loss at both 256 and 512.
  - On the HQSeg-44K **ThinObject** subset: ELE-SAM 95.3 / 90.0 vs PA-SAM 92.7 / 84.0 vs HQ-SAM 89.5 / 79.9.
  - Compute: 2× RTX 3090 (24 GB), batch 8, 30 epochs (lr 1e-3 for 20 epochs, then 1e-4), SAM-L base, about 16.9 GB training memory, 6.85 FPS (vs 8.31 FPS for SAM-FineTune). Code and data at github.com/Hhaizee/ELE-SAM; licence not stated.
  - [ELE-SAM arXiv 2505.22105](https://arxiv.org/html/2505.22105v1)
- Decoder-only fine-tuning gives only a small gain (+2.2 mIoU) on thin power structures, while the HQ token or a high-resolution decoder adds +9 to +15. Plain decoder fine-tuning therefore cannot fix the 256×256 (stride-4) output resolution limit — [ELE-SAM Table 2](https://arxiv.org/html/2505.22105v1)
- **HQ-SAM training recipe.**
  - Trained only on HQSeg-44K (44k fine-grained masks), in "only 4 hours on 8 GPUs".
  - SAM weights are reused and preserved. A learnable High-Quality Output Token is added, fused with early and final ViT features.
  - Licence Apache-2.0.
  - Light HQ-SAM (TinyViT): 45.0 COCO AP at 41.2 FPS and 3.7 GB, vs MobileSAM 44.3 AP at 44.8 FPS.
  - HQ-SAM 2 (SAM2-based) beta checkpoints were released 2024-11-17 in `sam-hq2/`. I did not retrieve its numbers.
  - [SysCV/sam-hq README](https://github.com/SysCV/sam-hq)
- The HQ-SAM paper reports that fully fine-tuning SAM's decoder, or replacing it with a new decoder, *hurts zero-shot* performance. That matters for general-purpose use, but not for a single-domain refiner like PoleSight's — [HQ-SAM arXiv 2306.01567](https://arxiv.org/pdf/2306.01567)
- Zero-shot HQ-SAM gains vanish on small COCO objects. SAMRefiner Table 8 gives SAM vs HQ-SAM on NB-COCO AP/bAP of 18.4/11.8 vs 18.4/12.2, but DAVIS-585 IoU of 87.7 vs 90.6 (large objects) — [SAMRefiner arXiv 2502.06756](https://arxiv.org/html/2502.06756)
- **Box prompts on thin, low-contrast objects.** A transmission-line bolt study found box prompts pull in background in low-resolution, low-contrast images and switched to point prompts — [arXiv 2508.10509](https://arxiv.org/pdf/2508.10509). SAM-PTx reports mask leakage near thin or elongated regions — [arXiv 2508.00213](https://arxiv.org/pdf/2508.00213). RoBox-SAM shows SAM degrades with low-quality boxes — [arXiv 2407.21284](https://arxiv.org/html/2407.21284v1)
- **Tree-like and low-contrast objects.** "Quantifying the Limits of Segmentation Foundation Models" studies SAM/HQ-SAM on tree-like structures using tight box prompts on synthetic images. The PDF was too large to fetch, so no numbers were retrieved — [arXiv 2412.04243](https://arxiv.org/pdf/2412.04243)
- **Cracks.** A Detectron2 detector with boxes fed to zero-shot SAM reports mIoU 0.83 on CFD and 0.75 on Crack500 — [JIPR 2024](https://jipr.springeropen.com/articles/10.1186/s43065-024-00103-1). On masonry (MCrack1300), LoRA on the SAM encoder gives about +3% across classes and about +6% on cracks — [Birmingham](https://research.birmingham.ac.uk/en/publications/caac30a5-72ac-43a4-816f-d89c55c26bad). CrackSAM (adapter plus LoRA) appears in a crack review — [arXiv 2508.10256](https://arxiv.org/pdf/2508.10256). All three are snippet-level, and I did not check their tables.
- **Retinal vessels (1–5 px structures).** SAM2LoRA puts LoRA in both the SAM2 encoder and decoder (<5% trainable parameters) and reports vessel Dice up to 0.86 across 11 fundus datasets — [arXiv 2510.10288](https://arxiv.org/pdf/2510.10288). Per-dataset training sizes were not retrieved.
- **MedSAM (grayscale medical).**
  - Starts from the SAM ViT-B checkpoint. Images are min-max normalised and resampled to 1024×1024 `.npy`.
  - Training used 20× A100-80GB. Single-GPU and multi-GPU scripts are provided. Licence Apache-2.0.
  - LiteMedSAM is claimed "10× faster".
  - [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM)
  - **[unverified, background knowledge]** The MedSAM paper freezes the prompt encoder, trains the image encoder and mask decoder, uses Dice + BCE loss, and jitters GT box prompts by 0–20 px.
- **RobustSAM (CVPR 2024 Highlight)** targets degraded images, with extra parameters trainable in about 30 h on 8 GPUs and a 688K-pair Robust-Seg dataset. No thin-object numbers were found — [PyPI robust-segment-anything](https://pypi.org/project/robust-segment-anything/)
- **EfficientSAM** (S/Ti variants) accepts box prompts — [EfficientSAM docs](https://docsearch.algolia.com/mcp/docs/repo/yformer/efficientsam). No thin or small-object numbers were found.
- **SAM 2.1 small-data fine-tuning.** Aggregator-level reports cite lr 1e-5, batch 1, heavy augmentation, and Dice + IoU loss, plus a 94-example fine-tune in the HF docs. Box + point prompts beat box-only by 5–15 points on one fire-segmentation study. All of this is **secondary** — [emergentmind SAM2.1 summary](https://www.emergentmind.com/topics/sam2-1); [HF transformers mask-generation docs](https://huggingface.co/docs/transformers/v5.8.0/tasks/mask_generation)

### Inferences
- **Which parts to train (ranked by evidence for thin structures):**
  1. Add an HQ output token and a high-resolution (512) decoder branch with Dice loss, as in ELE-SAM.
  2. Unfreeze the mask decoder (ELE-SAM; arXiv 2401.15266 in the earlier notes).
  3. Optionally add LoRA or Conv-LoRA to the encoder. The earlier notes show plain LoRA is weak at bringing in LiDAR, while a conv adapter is better.
  4. Leave the prompt encoder frozen. No source shows a benefit from training it.
  With an encoder frozen and its embeddings cached, decoder and HQ-token training on PoleSight (~870 images, a few thousand pole instances) should take minutes to an hour on one RTX 6000 Ada **[inference]**.
- **Data quantity.** ELE-SAM used about 35k training masks and HQ-SAM 44k. PoleSight has roughly 10× fewer. That favours keeping SAM's decoder initialisation, or HQ-SAM's (which was trained on ThinObject-5K-type data), and training only the token, the decoder and a small high-resolution branch, with heavy box-jitter augmentation. Starting from **HQ-SAM weights** rather than vanilla SAM is the better prior for thin objects **[inference]**.
- **Handling 1024×128 images.** Do *not* feed the whole strip. SAM resizes the long side to 1024 and pads to 1024×1024, leaving the pole about 2–5 px wide on a 64×64 token grid with 16 px per token. Instead:
  1. Crop per box with context padding (for example ±max(8 px, 0.5·w) horizontally and ±4 px vertically).
  2. Resize the crop to SAM's 1024 input. A 12×48 px pole box padded to about 30×56 becomes roughly an 18× upsample, so the pole is about 36–90 px wide at the encoder and spans several tokens.
  3. Paste the output back at native resolution.
  This is essentially what SegRefiner (box + 20 px, resized to 256×256) and BPR (64 px patches resized to 128–256) do. If encoder cost matters, use 512 px crops with SAM2-Hiera-T or EfficientSAM-Ti **[inference]**.
- **1-channel inputs.** Put range in R, intensity in G, and either a second rendering or the YOLO coarse mask or box mask in B. Then normalise with SAM's pixel mean and std (or min-max like MedSAM). Feeding the coarse mask through SAM's native `mask_input` (256×256 logits) is the other route. **[inference; channel-packing has no PoleSight evidence]**
- Expect zero-shot SAM or HQ-SAM on these crops to be **below** YOLO masks or barely above them. The fine-tuned decoder is the actual experiment.

### Gaps
- No paper reports box-prompted SAM fine-tuning on LiDAR range or intensity images for poles, or instance mask AP (rather than mIoU) for thin structures.
- No HQ-SAM 2, SAM 2.1 or EfficientSAM numbers on ThinObject-5K or other thin-object benchmarks were retrieved.
- The minimum number of images for SAM decoder fine-tuning on thin structures was not found. No paper gives a learning curve.
- I did not retrieve SAM-Med2D's adapter recipe (it is a 4.6M-image medical fine-tune), so it is not covered here.

---

## Q2. Class-agnostic refiners (PointRend, RefineMask, Mask Transfiner, BPR, SegFix, CascadePSP, CRM, SegRefiner, SAMRefiner): gains, plug-in suitability, code, licence, cost

### Takeaway
True plug-in refiners that take another model's boxes and masks, with no retraining of the detector, include BPR, SegFix, CascadePSP, CRM, SegRefiner and SAMRefiner. Their gains are largest when the coarse masks are poor. SAMRefiner (training-free) adds +5.0 to +6.7 mask AP and +6.6 to +9.5 boundary AP over Mask R-CNN, SOLO and CondInst on LVIS-annotated COCO, but only +2.2 on Mask2Former. BPR adds +4.3 AP on Cityscapes and transfers across detectors. PointRend, RefineMask and Transfiner are *heads* trained jointly with their own detector, not plug-ins.

### Cited Findings
- **SAMRefiner (ICLR 2025).**
  - **Training-free.** Uses SAM ViT-H. From the coarse mask it builds a distance-guided point, a "context-aware elastic" box and a Gaussian-style mask prompt. A split-then-merge step handles multi-object semantic masks.
  - LVIS-annotated COCO val, AP / bAP:

    | Base model | Base | + SegRefiner | + SAMRefiner |
    |---|---|---|---|
    | Mask R-CNN R50 | 39.8 / 27.3 | 41.9 / 32.6 | 45.3 / 35.9 |
    | Mask R-CNN R101 | 41.6 / 29.0 | 43.6 / 34.1 | 46.6 / 36.9 |
    | PointRend | 41.5 / 30.6 | 42.8 / 33.7 | 45.5 / 36.0 |
    | SOLO | 37.4 / 24.7 | 40.5 / 31.3 | 44.1 / 34.2 |
    | CondInst | 39.8 / 29.2 | 41.1 / 32.2 | 45.2 / 35.8 |
    | Mask2Former | 46.8 / 37.0 | 47.4 / 38.8 | 49.0 / 39.0 |

  - On human-annotated COCO val: 38.3 / 27.3 → 41.5 / 33.0.
  - Weak-supervision coarse masks (PointWSSIS 1%): 15.1 / 6.7 → 25.4 / 16.3.
  - Runtime on COCO train5K (about 5K images, 37K masks, one RTX 3090), in hours: SAMRefiner 0.6, CascadePSP 3.4, CRM 1.5, SegRefiner 1.4. That is about 0.06 s per mask.
  - **SAMRefiner++** adds a rank-4 LoRA on the last layer of SAM's IoU MLP, trained with a margin-ranking loss on coarse-mask IoU. No annotations are needed: 1 epoch, SGD lr 0.01, batch 5. DAVIS-585: 81.4 → 87.1 IoU.
  - Code at github.com/linyq2117/SAMRefiner; licence not verified.
  - [SAMRefiner arXiv 2502.06756](https://arxiv.org/html/2502.06756)
- **SAMRefiner Table 5 (mIoU of refined masks).** COCO Mask R-CNN coarse 35.2 → CRF 31.5, CascadePSP 34.6, CRM 31.7, SegRefiner 35.4, SAMRefiner 36.5. **CascadePSP and CRM *degrade* COCO instance masks**: they were built for high-resolution semantic and salient masks — [SAMRefiner](https://arxiv.org/html/2502.06756)
- **SegRefiner (NeurIPS 2023), discrete diffusion, model-agnostic.**
  - Instance mode: each box expanded by 20 px is resized to **256×256** and refined over T=6 steps. There is no patch stage.
  - LVIS-COCO, Mask R-CNN R50: 39.8 / 27.3 → SegFix 40.6 / 29.1, BPR 41.0 / 30.4, SegRefiner 41.9 / 32.6.
  - Gains carry over to RefineMask (41.2 → 41.9 AP, 30.5 → 33.0 bAP), Mask Transfiner (42.2 → 43.3, 31.6 → 34.4), QueryInst (42.4 → 44.2, 29.9 → 34.9) and Mask2Former (46.8 → 47.4).
  - Training: 120k iterations on LVIS, plus 40k high-resolution fine-tuning on DIS5K and ThinObject-5K; 8× RTX 3090, batch 8 per GPU, AdamW 4e-4.
  - Speed: 0.52 s per image at 1 step, **2.94 s per image at 6 steps**, about 249 GFLOPs per step.
  - [SegRefiner arXiv 2312.12425](https://arxiv.org/html/2312.12425); code at [MengyuWang826/SegRefiner](https://github.com/MengyuWang826/SegRefiner)
- **BPR, Boundary Patch Refinement (CVPR 2021).**
  - Method: extract 64×64 boundary patches along the predicted mask, feed image patch + mask patch (4 channels) to HRNet resized to 128 or 256, predict binary foreground, reassemble.
  - Cityscapes val, Mask R-CNN: 36.4 → 39.8 AP and AF 54.9 → 66.8 (HRNet-W18s). The final W48 at 256: 36.8 → **41.1** val, 32.6 → 36.9 test.
  - **The mask patch input is essential**: without it AP is 20.1, with it 39.8.
  - Input size 64 / 128 / 256 / 512 gives AP 39.1 / 39.8 / 40.0 / 39.7.
  - **Transfer.** Trained on Mask R-CNN outputs and applied to PointRend: 35.6 → 38.6. To PolyTransform: 44.6 → 46.9. Reverse transfer works too.
  - Training: Cityscapes fine split (2,975 images), about 280k patches, 160k iterations, batch 32, 4 GPUs, about 10 h.
  - Inference: about 211 ms per 1024×2048 image on a 2080Ti.
  - COCO gain is only +0.8 AP and +1.7 AP*, which the authors blame on coarse COCO polygons.
  - Code: github.com/chenhang98/BPR; licence not verified.
  - [BPR ar5iv 2104.05239](https://ar5iv.labs.arxiv.org/html/2104.05239)
- **CascadePSP.** MIT licence. pip package `segmentation-refinement`: `refiner = refine.Refiner(device='cuda:0'); refiner.refine(image, mask, fast=False, L=900)`. Trained for high-resolution semantic refinement (BIG dataset, relabelled VOC) — [hkchengrex/CascadePSP](https://github.com/hkchengrex/CascadePSP). On BIG it reaches 92.2 IoU / 74.6 mBA, against CRM 91.8 / 75.0 and SAMRefiner 93.9 / 74.8 — [SAMRefiner Table 9a](https://arxiv.org/html/2502.06756)
- **PointRend, RefineMask and Mask Transfiner** are integrated RoI heads (Detectron2 or MMDetection) trained with their own detector. Their numbers are in `thin_object_instance_segmentation.md`. In SegRefiner's table they appear only as *base* models that SegRefiner improves further — [SegRefiner](https://arxiv.org/html/2312.12425)

### Inferences
- PoleSight's coarse masks are far worse relative to the oracle (16.6 vs 58–60) than Mask2Former's on COCO. The SAMRefiner/SegRefiner pattern says the worst coarse masks gain most (SOLO +6.7, PointWSSIS +10.3), so the headroom is large.
- None of these refiners was trained on 1–5 px objects in grayscale LiDAR. SAMRefiner and CascadePSP used zero-shot will likely mis-handle the domain. BPR and SegRefiner must be retrained on PoleSight crops. BPR is cheap: an HRNet-W18s on 4-channel patches, about 10 h on Cityscapes-scale data and much less here.
- BPR's 64-px boundary patches are larger than an entire PoleSight pole box at native resolution, so "boundary patches" collapse to "the whole box crop". A BPR-style refiner on PoleSight is effectively a crop-and-segment network (see Q3).

### Gaps
- BPR, SegRefiner, SAMRefiner and ELE-SAM licences were not verified.
- No refiner reports AP_S or results on thin-object *instance* benchmarks such as TTPLA or iSAID-small.
- I found no paper on CRM (Continuous Refinement Model) beyond SAMRefiner's comparison numbers. "MaskRefiner" was not found as a distinct published method in this session.

---

## Q3. Simple crop-and-segment second stage (U-Net/HRNet on upsampled box crops): evidence for thin objects

### Takeaway
Direct thin-object evidence is indirect but consistent. Every effective refiner works on box or boundary crops resized up (BPR 64 to 128–256, SegRefiner box to 256), and a coarse-mask input channel doubles BPR's AP. On wires, full-resolution local prediction beats global prediction. Detect-then-segment U-Nets beat Mask R-CNN on Dice in histopathology. No paper directly compares a crop U-Net with a single-stage YOLO-seg head on poles or wires. PoleSight would have to run that comparison itself.

### Cited Findings
- **High-resolution wire segmentation (Adobe, 2023).** A local sliding-window DeepLabv3+ "consistently outperforms" the global variant because it predicts at the original resolution, but over-predicts without global context. That motivates a coarse global stage followed by a fine local stage. — [arXiv 2304.00221](https://arxiv.org/pdf/2304.00221)
- **Whole-slide imaging (glomeruli).** Detect-then-segment U-Net or DeepLabv3 on crops gave mean Dice 0.953 vs 0.902 for end-to-end Mask R-CNN, and beat it at 512, 256 and 128 crop resolutions. The objects are large, not thin. — [arXiv 2007.03593](https://arxiv.org/pdf/2007.03593)
- **FaultNet rail valves.** A two-step U-Net (ROI first, then full-resolution crop) was motivated by "initial downsampling … results in less accurate segmentation, especially at edges" — [arXiv 1912.04219](https://arxiv.org/pdf/1912.04219)
- **BPR ablation.** Image-only patches: 20.1 AP. Image + coarse mask: 39.8 AP. 32-px vs 64-px patches: 39.4 vs 39.8. Input resolution beyond 256 does not help — [BPR](https://ar5iv.labs.arxiv.org/html/2104.05239)
- **SegRefiner.** For instances, a single 256×256 box crop (+20 px) is enough. Most of the gain arrives by step 1–2: 0.52 s per image at 1 step — [SegRefiner](https://arxiv.org/html/2312.12425)
- TTPLA power lines (earlier notes): YOLACT box AP 22.96 vs mask AP 15.72, the same box-good/mask-bad pattern — [TTPLA arXiv 2010.10032](https://arxiv.org/pdf/2010.10032)

### Inferences
- **A concrete PoleSight crop refiner ("BPR-lite").**
  - **Input.** A crop around each YOLO box, padded about 6 px horizontally and 4 px vertically (more for light-pole arms, e.g. 0.5·w), resized to a fixed **64×256 (W×H)** or a 4× native upsample. Channels: range, intensity, YOLO coarse mask (soft probabilities if `retina_masks` is used), and a box-indicator mask.
  - **Network.** A small U-Net (ResNet18/34 encoder from `segmentation_models_pytorch`, 3–4 M params) or HRNet-W18s. The output is a binary logit at crop resolution, downsampled back to native with area averaging and then thresholded.
  - **Loss.** BCE + Dice, optionally plus clDice or Skeleton Recall for shaft continuity.
  - **Training data.** Use (a) YOLO predictions on train images matched to GT at IoU ≥ 0.5 and (b) GT boxes jittered ±2–3 px with GT masks degraded by dilation, erosion, downsampling or dropout as synthetic coarse masks. YOLO's own train-set masks are overfit and too clean, so use **k-fold out-of-fold predictions** (e.g. 5-fold YOLO) to get realistic coarse masks. This mirrors BPR, which trained on Mask R-CNN train-set outputs. The k-fold step is my addition.
  - **Cost.** Probably a few thousand crops and under 1 GPU-hour per run **[inference]**.
- **Why it might beat the YOLO head.** YOLO's prototype grid is stride 4 (a 256×32 grid at 1024×128), so a 2-px shaft is half a prototype pixel. A crop refiner at 4× upsampling gives 8 output pixels across the shaft. The oracle gap (16.6 vs 58–60) is almost entirely a mask-resolution and shape problem.
- Compare three refiners on identical detections: (1) the crop U-Net, (2) fine-tuned HQ-SAM on crops, (3) zero-shot SAMRefiner. Expect (1) or (2) to win **[hypothesis]**.

### Gaps
- No head-to-head study of crop-and-segment vs single-stage YOLO-seg masks on thin objects (wires, poles, cracks) with instance AP was found.
- No learning-curve evidence was found for how few crops such a refiner needs.

---

## Q4. Integration with Ultralytics predictions, batching, latency, fair evaluation, and a ranked catalogue

### Takeaway
Treat the refiner as a pure mask replacement. Keep YOLO's boxes, classes and scores fixed, swap only the masks, and score with the same native-resolution COCO evaluator. The headroom is then bounded exactly by the GT-mask oracle (58–60). Every candidate's per-pole latency is in the 5–60 ms range, which is negligible for offline evaluation on 109 test images.

### Cited Findings
- Refiner speeds reported by the sources:
  - SAMRefiner (ViT-H): about 0.06 s per mask on a 3090 (0.6 h for 37K masks) — [SAMRefiner](https://arxiv.org/html/2502.06756)
  - SegRefiner: 0.52 s per image at 1 step, 2.94 s per image at 6 steps — [SegRefiner](https://arxiv.org/html/2312.12425)
  - BPR: about 211 ms per Cityscapes image, refinement net 9.4 FPS at 128 input — [BPR](https://ar5iv.labs.arxiv.org/html/2104.05239)
  - Light HQ-SAM: 41 FPS, 3.7 GB — [sam-hq](https://github.com/SysCV/sam-hq)
  - ELE-SAM (ViT-L): 6.85 FPS — [ELE-SAM](https://arxiv.org/html/2505.22105v1)
- HQ-SAM's evaluation protocol is the fair-comparison template: give SAM, MobileSAM and HQ-SAM identical detector boxes (FocalNet-DINO on COCO) and use single-mask output — [sam-hq](https://github.com/SysCV/sam-hq)
- RSPrompter-style oracle-box vs predicted-box comparison isolates box error from mask error (earlier notes) — [RSPrompter](https://arxiv.org/pdf/2306.16269)
- **[unverified, background knowledge] APIs.**
  - Ultralytics: `results[0].boxes.xyxy`, `.cls` and `.conf`, and `results[0].masks.data` (at inference resolution; `retina_masks=True` returns native size).
  - Ultralytics wraps SAM/SAM2 (`from ultralytics import SAM; SAM("sam2.1_b.pt")(img, bboxes=[...])`).
  - SAM's `SamPredictor.predict(box=..., mask_input=low_res_logits_1x256x256, multimask_output=False)`, and `predict_torch(boxes=Bx4)` for batched boxes on one image embedding.
  - SAM2's `SAM2ImagePredictor.predict(box=Nx4, mask_input=..., multimask_output=False)`.
  - Licences: segment-anything and sam2 are Apache-2.0; Ultralytics is AGPL-3.0.

### Inferences
- **Evaluation protocol.**
  1. Run YOLO once (conf 0.001, as for mAP), save boxes, classes, scores and native-resolution masks.
  2. For each refiner, produce a mask per detection, pasted into a 1024×128 canvas *without* re-cropping to the YOLO box. Re-cropping to the box re-introduces the "1-px-too-narrow box crops the mask" failure.
  3. Score with pycocotools segm against native GT, with identical scores. Report mask AP50, mAP50-95, the per-class breakdown (light poles with arms will behave differently), and optionally clDice or skeleton-F1.
  4. Also report (a) the GT-box variant (refiner upper bound given a perfect box) and (b) the existing GT-mask oracle (58–60).
  5. Optionally rescore by the refiner's predicted IoU (SAM's IoU head or SAMRefiner++), since mask-quality scoring alone can move AP.
- **Batching.**
  - For SAM-family models on per-box crops, each crop needs its own encoder pass (about 0.05–0.1 s for ViT-B at 1024, less for Hiera-T or EfficientSAM at 512). With about 10 poles per image that is about 1 s per image, fine offline.
  - Alternatively, encode the whole strip once at a vertical upsample (e.g. 1024×128 resized to 2048×256 and tiled into 1024×1024 windows), then batch all boxes through the decoder in one call. This is cheaper but gives a lower effective resolution.
  - A crop U-Net batches all crops from all images as one tensor: under 5 ms per crop.
- **Decoder fine-tuning with a cached encoder.** Precompute image embeddings per crop with augmentation variants. Then train the decoder, HQ token and a 512 head on one 48 GB RTX 6000 Ada, using DDP across both GPUs if the encoder gets LoRA.

### Ranked catalogue for PoleSight

| Rank | Refiner | Plug-in on YOLO output? | Reported gain (source) | Training data needed | Compute | Licence | Fit for 1–5 px poles |
|---|---|---|---|---|---|---|---|
| 1 | **Crop U-Net/HRNet ("BPR-lite") with coarse-mask channel** | Yes (box + mask) | BPR +4.3 AP Cityscapes; mask channel 20.1→39.8 | PoleSight crops (out-of-fold YOLO + synthetic) | <1 GPU-h | own code | Best: native-resolution control, cheap |
| 2 | **Fine-tuned HQ-SAM / SAM with high-res decoder (ELE-SAM style), box (+mask) prompt** | Yes (box, mask_input) | ELE-40K mIoU 63.2→74.6 (HQ-SAM FT)→80.0 (ELE-SAM) | ~870 images; frozen encoder | 2×24 GB in the paper; fits one 48 GB | Apache-2.0 (HQ-SAM); ELE-SAM unverified | Strong prior on thin objects; domain gap |
| 3 | **SAMRefiner (zero-shot) / SAMRefiner++** | Yes (mask only) | +5.0 to +6.7 AP, +6.6 to +9.5 bAP on LVIS-COCO | None / unlabelled | ~0.06 s/mask | unverified | Quick baseline; likely hurt by grayscale domain and tiny width |
| 4 | **SegRefiner (retrained on PoleSight)** | Yes | +1.3 to +3.1 AP over 7 detectors | LVIS pretraining + fine-tune | 8×3090 for pretraining; 2.9 s/img | unverified | Diffusion is heavy; 256 crop is fine |
| 5 | **BPR (original)** | Yes | +4.3 AP Cityscapes, +0.8 COCO | Retrain needed | ~10 h on 4 GPUs (Cityscapes) | unverified | Patches ≥ object; collapses to rank 1 |
| 6 | Zero-shot SAM2.1 / HQ-SAM / EfficientSAM box prompt | Yes | HQ-SAM ≈ SAM on small COCO objects | None | trivial | Apache-2.0 | Sanity baseline only |
| 7 | CascadePSP / CRM / SegFix | Yes | Degrade COCO instance mIoU (35.2→34.6/31.7) | None | 3.4 h / 5K imgs (PSP) | MIT (PSP) | Built for high-res semantic; not recommended |
| 8 | PointRend / RefineMask / Transfiner | No (joint heads) | See earlier notes | Full detector retrain in Detectron2/MMDet | Medium | Apache-2.0 [unverified] | Would mean leaving Ultralytics |

### Gaps
- No measured latency or memory was found for SAM2.1 or EfficientSAM on 1024×128 strips or on per-pole crops.
- I did not verify the exact current Ultralytics SAM wrapper argument names, or whether SAM2's predictor accepts `mask_input` together with batched boxes.
