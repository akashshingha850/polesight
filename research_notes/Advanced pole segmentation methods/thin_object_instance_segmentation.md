# 2D instance-segmentation methods and design choices for thin, elongated and small objects (PoleSight)

Scope note. This file adds to `/home/akashshingha/polesight/fusion/docs/research_notes/thin_small_objects.md` (called "prior notes" below). It does not repeat the findings there: NWD Table 4, DQ-DETR, SAHI, SuperYOLO, RangeFormer W ablation, RangeViT patches, Mask2Former AP_S, clDice/Skeleton Recall Dice numbers. It covers five things: (a) how the Ultralytics mask loss and head work, from source code; (b) new numbers from Ultralytics issue #26436; (c) mask-quality heads (PointRend, BMask, RefineMask, Mask Transfiner) with Boundary-AP numbers; (d) contour methods, power-line benchmarks, and real-time DETR-seg; (e) evaluation metrics. Tool budget was about 15 calls, so several items are flagged as secondary or snippet-level.

## Q1. Why do YOLO-seg masks underperform on thin objects, and which fixes have evidence?

### Takeaway
In Ultralytics, the instance-mask loss is plain BCE. It is computed against prototypes on an imgsz/4 grid and cropped to the GT box. Nothing in the head can predict a structure finer than about 4 input pixels, and nothing in the loss rewards thin-structure continuity (there is no Dice term). The only fix with a measured gain on 2-px structures is raising the input size. In issue #26436, mask mAP50-95 went from 0.02 at imgsz 640 to 0.18 at 1280 (with mask_ratio=2), while box mAP50-95 was already 0.76 at 640. That is the same "boxes fine, masks broken" pattern PoleSight shows.

### Cited Findings
- **Mask loss = BCE only, box-cropped, area-normalised.** `v8SegmentationLoss.single_mask_loss` computes `F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")` on `einsum(coeffs, proto)`, then returns `(crop_mask(loss, xyxy).mean(dim=(1,2)) / area).sum()`. The loss counts only pixels inside the GT box and has no Dice or IoU term. When the GT mask size differs from the prototype size, the code bilinearly **upsamples the prototypes** to the mask size. The comment says "downsample", which does not match what the code does. — [ultralytics/utils/loss.py (main)](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/utils/loss.py)
- The same file contains a **semantic auxiliary branch** trained with `BCEDiceLoss(weight_bce=0.5, weight_dice=0.5)` (`loss[4]`). This is separate from the instance mask loss. — [loss.py](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/utils/loss.py). (Inference, unverified: this is probably the YOLO26-seg semantic head. The source does not say which model it belongs to.)
- **Defaults** (Ultralytics cfg docs): `mask_ratio=4` ("does not change predicted mask resolution"); `overlap_mask=True` (all instance masks are merged into one index map, and "on overlap, the smaller mask is drawn over the larger one"); `retina_masks=False` (if True, the output mask is resized to the original image size, which is only resampling); `rect=False` for training, but segment validation always uses rect; `multi_scale=0.0`. Predict `imgsz` accepts an `(h, w)` tuple. — [Ultralytics configuration docs](https://docs.ultralytics.com/usage/cfg/)
- **Issue #26436 numbers (new, not in prior notes).** Bands 2 px wide: at imgsz 640, box mAP50-95 0.76, mask mAP50 0.16, mask mAP50-95 **0.02**. At imgsz 1280 with mask_ratio=2: mask mAP50 **0.82**, mAP50-95 **0.18**. Rasterised at stride 4, a 2-px band slanted 10° covers only 409 of 640 rows (mean width 3.49 px), against 640/640 rows (3.00 px) at full resolution. FLOPs for yolo11l-seg: 535.7 G at imgsz 1280, against 170.6 G (+0.27 M params) for a proposed extra prototype ×2 upsample at 640. — [ultralytics issue #26436](https://github.com/ultralytics/ultralytics/issues/26436)
- **Maintainer position.** Y-T-G argued that extra prototype upsampling "adds no information": the prototype input is 80×80 at 640 against 160×160 at 1280. A higher-resolution prototype head is "not on the roadmap", and the maintainers asked for evidence that it raises mAP. PR #26441 only clarified the docs. — [issue #26436](https://github.com/ultralytics/ultralytics/issues/26436); [PR #26441](https://github.com/ultralytics/ultralytics/pull/26441)
- **Box crop as an amplifier.** In YOLACT-style heads such as YOLOv8 and FastSAM, k=32 prototypes come from a high-resolution feature map that is upsampled once and convolved, and the masks are then cropped by the predicted box. — [FastSAM paper](https://arxiv.org/pdf/2306.12156) (describes the YOLOv8-seg head). Older YOLOv5 segment utilities likewise "crop predicted masks to their bounding boxes and then threshold". — [YOLOv5 segment/general.py mirror](https://huggingface.co/spaces/JishnuSetia/OBJ-DETECTION/blob/main/yolov5/utils/segment/general.py)
- **Analogue: power lines with YOLACT (TTPLA, ACCV 2020).** On 1–3 px-wide power lines and towers, the best YOLACT reached **22.96 box AP but 15.72 mask AP**. The authors attribute this to "thin, long" lines, one box/mask not covering the whole line, and one line being split into several instances. Inputs were 640×360, 550×550 and 700×700, taken from 3840×2160 originals. — [Abdelfattah et al., TTPLA](https://arxiv.org/pdf/2010.10032). A non-peer-reviewed Hugging Face card reports a YOLO11-seg at about 62.8 mAP50-95 on a 2-class remap of TTPLA. It is not comparable to the paper. — [ethan0502/ttpla-yolo11-seg](https://huggingface.co/ethan0502/ttpla-yolo11-seg)
- **Crack-segmentation YOLO-seg modifications** (dynamic upsampling, snake-conv head; "efficient prototype mask branch" in LCA-YOLOv8-Seg) report custom-dataset mAPs, e.g. 0.856 mAP50 / 0.479 mAP50-95 on stone-slab cracks. None isolates prototype resolution. — search snippets only: [YOLOv8-AFPN-MPD-IoU (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11244210/), [Applied Sciences 2025 15/15/8610](https://www.mdpi.com/2076-3417/15/15/8610/xml)

### Inferences
- PoleSight geometry from the prior notes: the pole shaft is about 1–2 px wide at 640×80, the predicted mask grid is about 160×20, and the box is about 6×13 px. Two effects stack. (1) The shaft covers less than one prototype pixel, so after bilinear upsampling and a 0.5 threshold it is either lost or fattened. (2) A predicted box 1 px too narrow crops away a large share of a 2-px mask. Small width errors therefore turn into large mask-IoU losses while box IoU stays high. This fits box mAP50-95 ≈ 30 against mask ≈ 9–11.
- **Ranked Ultralytics-only actions**, with effort:
  1. `imgsz=1024, rect=True` (native width, 1024×128). This is a config change; cost is about 2.5× FLOPs over 640. Then try 2048 (2× upscale) so the shaft is about 1 prototype pixel wide. #26436 is the only direct evidence (0.02→0.18). *Low effort.*
  2. `mask_ratio=1` or `2` together with (1): the targets are no longer downsampled before the loss, and the prototypes are upsampled to them. This does not raise output resolution, but it removes target-rasterisation loss. *Config only.*
  3. `overlap_mask=False`. With overlap=True, the smaller mask overwrites the larger one. Poles rarely overlap, so expect little gain. *Config only; low priority.*
  4. Add a Dice or Lovász term to `single_mask_loss`. BCE on a few positive pixels inside a box is dominated by background. This is about 20 lines in a subclassed loss. *No published YOLO-seg ablation found.*
  5. Prototype branch with P2 input and ×2 extra upsampling, i.e. stride 2: a YAML plus `Proto` module change of about 50–100 lines. The maintainers dispute the benefit and there is no published mAP evidence, so it needs an in-house ablation.
  6. Expand GT boxes by a few pixels for mask cropping, and at inference crop with a padded box. *Small code change; my inference, untested.*
- `retina_masks=True` changes only how the output is resampled. It cannot recover the shaft if the stride-4 logits never contained it, though it should reduce the error introduced when masks are resized back to 1024 for evaluation.

### Gaps
- No peer-reviewed ablation of `mask_ratio`, `overlap_mask`, or prototype stride on mask AP for thin objects.
- I could not verify the TTPLA per-class Table 3 (power-line vs tower mask AP).

## Q2. Do boundary- and topology-aware losses help thin structures? (clDice, Boundary loss, Skeleton Recall, Lovász, Dice/Tversky)

### Takeaway
For thin, connected networks (vessels, roads), the published gains from topology losses are small, under one Dice point. Boundary loss (Kervadec) reports up to +8% Dice, but on highly imbalanced *blob* lesions. The literature gives no instance-segmentation result for these losses on pole-like objects. For PoleSight, the most defensible loss change is adding a region overlap term (Dice/Lovász) to YOLO's BCE-only mask loss. Topology losses come second.

### Cited Findings
- Boundary loss + GDL, compared with GDL alone, gives "up to 8% improvement in Dice score and 10% improvement in Hausdorff score" on ISLES and WMH. In WMH the foreground "may be 500 times smaller than the background". The paper also reports more stable training. Code: [LIVIAETS/boundary-loss](https://github.com/LIVIAETS/boundary-loss). — [Kervadec et al., MIDL 2019 / MedIA 2021](https://arxiv.org/abs/1812.07032). (Abstract-level; per-dataset tables not retrieved. The "8%" is the maximum across datasets.)
- clDice and Skeleton Recall: see the prior notes for Table 2 numbers (Roads Dice 78.99→79.15 with clDice; Skeleton Recall at about +8% time vs about +88% for clDice). — [Kirchhoff et al., ECCV 2024](https://arxiv.org/html/2404.03010v1)
- BMask R-CNN adds a boundary-prediction branch, while keeping Mask R-CNN's 28×28 output. With GT boxes it gets **Boundary AP_S 52.7, against 46.5 for Mask R-CNN and 52.5 for PointRend-224**, so it beats PointRend on small objects. — [Boundary IoU paper, Table 4d](https://arxiv.org/abs/2103.16562)

### Inferences
- A boundary-supervised branch at the same output resolution (BMask) helped small objects as much as an 8× higher output resolution did (PointRend-224). An auxiliary boundary or edge loss on the YOLO prototypes is therefore plausible and cheap. This is my inference.
- Lovász-hinge directly optimises IoU, so it matches the mask-mAP objective, and Tversky (β>α) favours recall of thin positives. I retrieved no thin-object numbers for either. Treat them as hypotheses to ablate.

### Gaps
- No retrieved study applies clDice, Skeleton Recall, Lovász or Tversky to **instance** masks of thin objects such as power lines, poles or cracks with mask-AP numbers.
- I did not retrieve cbDice or other 2024–25 topology losses.

## Q3. Which instance segmenters do better on thin or small objects?

### Takeaway
Of the evaluated methods, high-resolution *refinement* heads (PointRend, RefineMask, Mask Transfiner) have the clearest measured gains in boundary quality: +3 to +8 Boundary AP, and +6.6 boundary AP on Cityscapes for Transfiner. On small objects specifically, the gain is +3.4 to +4.1 Boundary AP_S with GT boxes. Query-based models (Mask2Former, Mask DINO) are not better on COCO AP_S (see prior notes). Contour methods (E2EC, PolySnake) trail mask methods on COCO AP and are a poor fit for 1–2 px shafts. RF-DETR-Seg is the newest real-time option with code. I found no small-object breakdown for it.

### Cited Findings
- **Boundary IoU paper, Table 4** (COCO val, GT boxes, R50, Detectron2). Columns: Mask AP / Boundary AP / Boundary AP_S / AP_M / AP_L.
  - Mask R-CNN (28×28): 52.5 / 36.1 / 44.8 / 46.5 / 25.9
  - PointRend-28: 57.0 (+4.5) / 41.6 (+5.5) / 48.2 (+3.4) / 52.3 / 33.3
  - PointRend-224: 57.2 (+4.7) / 42.1 (+6.0) / 48.3 (+3.5) / 52.5 / 34.4 (+8.5)
  - BMask R-CNN: 57.4 (+4.9) / 42.3 (+6.2) / 48.7 (+4.1) / 52.7 / 33.9
  - Source: [Cheng et al., CVPR 2021](https://arxiv.org/abs/2103.16562). Note: Mask R-CNN Boundary AP_S (44.8) is higher than Boundary AP_L (25.9), so for small objects the boundary is most of the mask.
- **RefineMask (CVPR 2021):** +2.6 / +3.4 / +3.8 AP over Mask R-CNN on COCO / LVIS / Cityscapes. In the appendix, RefineMask R50 reaches **40.9 boundary AP**, against 36.8 for Mask R-CNN R50 and 40.1 for Mask R-CNN X101. — [RefineMask](https://arxiv.org/abs/2104.08569); [supplement](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Zhang_RefineMask_Towards_High-Quality_CVPR_2021_supplemental.pdf); code in MMDetection-based [repo](https://github.com/zhanggang001/RefineMask) (repo link not opened).
- **Mask Transfiner (CVPR 2022):** "+3.0 mask AP on COCO and BDD100K, and +6.6 boundary AP on Cityscapes". Official reimplementation, COCO test-dev R50-FPN: Mask R-CNN 34.2 → Transfiner 37.0 (1x) / 39.2 (3x). A secondary review gives Cityscapes Mask R-CNN boundary AP of 11.4 → 18.0. — [paper](https://arxiv.org/abs/2111.13673); [SysCV/transfiner (Detectron2)](https://github.com/SysCV/transfiner); 11.4/18.0 is from a secondary review ([Liner](https://liner.com/review/mask-transfiner-for-highquality-instance-segmentation)) and unverified.
- **Mask DINO.** The DI-MaskDINO paper's table lists a MaskDINO baseline at 47.2 mask AP / **26.3 AP_S** (12 ep) and 51.0 / **31.3 AP_S** (50 ep). DI-MaskDINO gets 47.9 / 27.7 AP_S at 12 ep. — [DI-MaskDINO (NeurIPS 2024)](https://arxiv.org/pdf/2410.16707). The search summary called this a Swin-L baseline. Given the AP levels it is probably R50 (unverified). Original Mask DINO: 54.5 AP (Swin-L), with code at [IDEA-Research/MaskDINO](https://github.com/IDEACVR/MaskDINO). For comparison, Mask R-CNN R50 has AP_S 23.8 and Mask2Former R50 23.4 (prior notes), so Mask DINO 50 ep at about 31 AP_S would be a real small-object gain if the backbone is R50.
- **Contour methods.** E2EC reaches 33.8 AP on COCO test-dev and 34.0 on Cityscapes val (at 1216×2432) — [E2EC repo](https://github.com/xubangwu/e2ec). PolySnake reaches 34.8 val / 34.9 test-dev, +1.2 / +1.1 over E2EC — [PolySnake](https://arxiv.org/pdf/2301.08898). Both are below Mask R-CNN-level COCO AP.
- **RF-DETR-Seg (Roboflow, ICLR 2026):** a lightweight mask head that takes dot products of queries with a pixel-embedding map, with SAM2 pseudo-label pretraining on Objects365. A secondary review reports Seg-nano at 40.3 COCO mask AP, "outperforming YOLOv8/v11 at all reported sizes". Apache-2.0 code, pip `rfdetr`. — [RF-DETR README](https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md); [review (secondary)](https://www.themoonlight.io/en/review/rf-detr-neural-architecture-search-for-real-time-detection-transformers). The official docs list Seg-S…2XL with paired numbers (e.g. 43.1 → 49.9) whose columns I could not confirm — [rfdetr docs](https://rfdetr.roboflow.com/latest/).
- D-FINE and DEIM: I found **no published instance-segmentation variant** with mask AP (only detection).

### Inferences
- In the PoleSight regime (box about 6×13 px at 640, about 10×21 at native resolution), RoI-based refiners only help if the RoI is sampled at native or upscaled resolution. PointRend and Transfiner refine at points or quadtree nodes on stride-4 or finer features, which is the right mechanism. Effort: medium. Use MMDetection or Detectron2 with a custom dataset in COCO format; the 4-class, roughly 1k-image setup is easy to port. They can run at 1024×128 natively via `img_scale`.
- Contour or polygon methods with 128-point contours are poorly suited to objects 1–3 px wide, because a closed contour degenerates to a line. They are not recommended. (This is reasoning; it has not been measured.)
- A cheap test of the "mask head is the bottleneck" hypothesis: feed the YOLO26 predicted boxes as prompts to a box-prompted segmenter (SAM2/HQ-SAM, ideally fine-tuned), or to a PointRend head at native resolution, and compare mask mAP. This is my suggestion and has not been evaluated.

### Gaps
- No PointRend, Transfiner or RefineMask results on tiny-object instance benchmarks (iSAID small, TTPLA).
- I did not get the per-size table of RF-DETR-Seg, OneFormer, Co-DETR or SOLOv2/CondInst AP_S in this pass.

## Q4. Detection-side small-object techniques (new numbers beyond NWD/DQ-DETR in prior notes)

### Takeaway
Label assignment built for tiny objects (RFLA) roughly doubles Faster R-CNN AP on AI-TOD (11.1 → 21.1). Since PoleSight boxes are already fine (about 30 box mAP50-95), detection-side changes matter less than mask-side ones here. They would mainly raise recall of the smallest fence poles.

### Cited Findings
- RFLA (ECCV 2022): +4.0 AP over the previous best method on AI-TOD. In the official repo table, Faster R-CNN goes 11.1 → 21.1 mAP and FCOS 12.0 → 13.3. On TinyPerson, tiny AP50 rises +3.1 (FCOS) and +1.4 (Faster R-CNN). The repo says the method is not meant for COCO or VOC. — [RFLA paper](https://arxiv.org/abs/2208.08738v2); [mmdet-RFLA](https://github.com/Small-Object-Detection/mmdet-RFLA) (repo table is secondary relative to the paper)
- The YOLO equivalent (replacing CIoU in TaskAlignedAssigner with NWD) has no official Ultralytics implementation. Community ports exist but I did not verify them.

### Inferences
- Effort for NWD/RFLA in Ultralytics: medium, about 50–150 lines in `TaskAlignedAssigner` / `bbox_iou`. Expected effect on PoleSight: some gain in recall for small fence poles, little effect on mask quality.

### Gaps
- No STAL, SOD-head or feature-super-resolution numbers were retrieved in this pass (budget). The prior notes cover SuperYOLO SR.

## Q5. Is COCO mask mAP50-95 appropriate for few-pixel-wide objects?

### Takeaway
Not on its own. For a 2-px-wide shaft, a 1-px width error alone costs about 33–50% of IoU, so mask mAP at IoU 0.75–0.95 is dominated by sub-pixel effects and rasterisation choices. Boundary IoU does not fix this: for small objects it collapses to Mask IoU by design. Report mask AP50 (and possibly AP at IoU 0.25–0.5) plus a centreline or skeleton metric alongside mAP50-95, and evaluate at native 1024×128 resolution.

### Cited Findings
- Mask IoU has a "preferential bias for large objects". A dilation or erosion of a fixed number of pixels "significantly decreases Mask IoU for small objects". — [Boundary IoU paper, Sec. 3–4](https://arxiv.org/abs/2103.16562)
- Boundary IoU uses d = 2% of the image diagonal, about 15 px on COCO. "For small objects, Boundary IoU is very close or even equivalent to Mask IoU depending on the parameter d". It is defined as min(Mask IoU, Boundary IoU). — [Boundary IoU paper](https://arxiv.org/abs/2103.16562); code: [bowenc0221/boundary-iou-api](https://github.com/bowenc0221/boundary-iou-api)
- Synthetic test: GT masks downsampled to 28×28 and upsampled back still give high mask AP for small objects. Mask AP "show[s] little sensitivity" to the resolution cap, while Boundary AP_L drops a lot (e.g. AP_L 95.0 mask vs 73.0 boundary). — [Boundary IoU, Table 3](https://arxiv.org/abs/2103.16562)
- The TTPLA authors evaluate power lines (1–3 px) with standard COCO AP and get 15.72 mask AP, and they call such scores "low in general". — [TTPLA](https://arxiv.org/pdf/2010.10032)

### Inferences
- My arithmetic for a 2×20 px shaft, predicted at 3×20 and offset by 0: IoU = 40/60 = 0.67, so the prediction fails every threshold ≥0.7, i.e. 6 of the 10 COCO thresholds, despite being visually correct. Mask mAP50-95 ≈ 10 for PoleSight may therefore understate usable quality. Report mask AP50, AP@[0.25:0.5], and a tolerance-based metric: clDice / skeleton-F1 with 1–2 px tolerance (the clDice paper metric, [Shit et al.](https://openaccess.thecvf.com/content/CVPR2021/papers/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.pdf)).
- Evaluate at native resolution. Ultralytics rescales masks to the original image for validation. Make sure the GT is not itself rasterised at 640, otherwise the metric bakes in the downscale.

### Gaps
- I found no published paper that analyses mAP50-95's suitability specifically for line-like instances, or that proposes a thin-instance AP. The recommendation above is my inference from Boundary IoU and TTPLA.
