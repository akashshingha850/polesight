# Alternative instance-segmentation frameworks to Ultralytics YOLO-seg for thin/small-object masks (PoleSight)

Scope note. This file adds to `research_notes/Advanced pole segmentation methods/thin_object_instance_segmentation.md` ("thin notes") and `foundation_models.md` ("FM notes"). It does not repeat what they already hold: the Boundary-IoU Table 4 (Mask R-CNN / PointRend / BMask Boundary AP_S), RefineMask, Mask Transfiner, the DI-MaskDINO AP_S figures, E2EC/PolySnake, the TTPLA YOLACT result (22.96 box / 15.72 mask AP), issue #26436, HQ-SAM, RSPrompter's SAM-det oracle, and DEIMv2 AP_S. What is new here: (1) RF-DETR-Seg's full per-size COCO table, AP_S included, against YOLOv8/11-seg; (2) RTMDet-Ins and its R50 comparison table; (3) SparseInst/SOLOv2/CondInst AP_S; (4) a **small-data, non-RGB benchmark**: the RSPrompter tables covering 11 segmenters on NWPU VHR-10 (800 images) and SSDD SAR (1,160 images), the closest public analogue to PoleSight's ~1k images; (5) YOLO26-seg COCO numbers; (6) licences and practical notes. I used about 15 tool calls. Items marked **[unverified]** come from background knowledge or secondary sources.

PoleSight recap (from the task): 1024×128 range-view images, ~870 train / 109 test, 4 pole classes. Native-resolution mask mAP50-95 is ≈16.6 against box ≈32, and the GT-mask oracle is ≈58–60. Pole shafts are about 2–4 px wide at native width.

## Q1. Mask AP, AP_S, output mask resolution and mask-vs-box gap of candidate segmenters (COCO and small/thin datasets)

### Takeaway
On COCO, the strongest real-time small-object mask result is RF-DETR-Seg: AP_S 21.9–28.4 at S–L sizes, against 18.0 for YOLO11m-seg, under the paper's own retraining. CondInst (AP_S 21.0) and Mask DINO (≈26 AP_S, R50) also beat YOLO-seg on small objects. SOLOv2 (10.3) and SparseInst (14.3) are worse. None of the COCO gains is larger than roughly +4–10 AP_S, and no candidate has published numbers on objects 1–3 px wide except YOLACT on TTPLA (poor). The output-resolution ceiling of every candidate is 1/4 input stride or coarser. The exception is PointRend/RefineMask/Transfiner-style point or quadtree refinement, which is the one family whose mechanism goes below stride 4.

### Cited Findings
- **RF-DETR-Seg vs YOLO-seg, COCO val (RF-DETR paper, Table 3 / Table 13; YOLO latencies include proto→mask).** Columns: mask AP / AP50 / AP75 / **AP_S** / AP_M / AP_L, with params and GFLOPs.
  - YOLOv8m-seg: 37.3 / 58.2 / 39.9 / **16.7** / 43.0 / 56.1 (27.3M, 110 GFLOPs)
  - YOLO11m-seg: 38.5 / 60.0 / 40.9 / **18.0** / 44.3 / 57.6 (22.4M, 123 GFLOPs, 6.9 ms)
  - FastInst R50: 34.9 / – / – / **13.3**
  - MaskDINO R50: 46.3 / 69.0 / 50.7 / **26.1** / 49.3 / 66.1 (52.1M, 586 GFLOPs, 242 ms)
  - RF-DETR-Seg N / S / M / L / XL / 2XL / Max: AP 40.3 / 43.1 / 45.3 / 47.1 / 48.8 / 49.9 / 50.5; **AP_S 16.3 / 21.9 / 25.5 / 28.4 / 30.6 / 33.9 / 34.6**; latency 3.4–21.8 ms (Max 95.6 ms); 33.6–40.1M params.
  - Architecture: a DINOv2-S backbone (patch 12, or 10 for Max) at **square** inputs of 312–890 px. The mask head bilinearly upsamples the single-scale encoder output, applies a light projector to get a pixel-embedding map, and forms each mask as a query·pixel-embedding dot product. The authors call the pixel embeddings "segmentation prototypes", so this is a YOLACT/YOLO-proto-like design. It **does not use multi-scale backbone features** (MaskDINO does), to save latency. Pretraining: Objects365 pseudo-labelled with SAM2 masks. The paper gives no mask output stride. — [RF-DETR, arXiv 2511.09554 (ICLR 2026)](https://arxiv.org/html/2511.09554)
- **RF-DETR small-data note.** The paper's "architecture augmentation" regulariser "needs more than 100 epochs to converge on small datasets". No segmentation fine-tuning results on RF100-VL are reported; those are detection-only. — [RF-DETR paper](https://arxiv.org/html/2511.09554)
- **YOLO26m-seg COCO**: box 52.5 / mask 44.1 mAP50-95, 23.6M params, 121.5 GFLOPs, 6.7 ms on T4 TensorRT. Across the n–x range, mask mAP runs from 33.9 to 47.0. A secondary export page lists the prototype tensor as 32×160×160 at 640, i.e. **stride 4**. — [YOLO26 analysis, arXiv 2601.12882](https://arxiv.org/pdf/2601.12882); [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/); proto shape: [AMD HF export (secondary)](https://huggingface.co/AMD-PAVS-AI/yolo26_segment). Note that YOLO26m-seg's COCO mask AP (44.1) is close to RF-DETR-Seg M/L (45.3/47.1). I found no YOLO26-seg AP_S figure.
- **RTMDet-Ins (MMDetection).** A CondInst-like design: a 4-conv mask-feature head gives **8-channel** mask features, plus a 169-dim dynamic kernel per instance (three dynamic convs) and relative-coordinate channels. The masks are trained with **Dice loss**, not BCE as in YOLO. COCO val mask AP: tiny 35.4, s 38.7, **m 42.1**, l 43.7, x 44.6, all at 640×640 and 300 epochs. YOLOv5m-seg scores 37.1 for comparison. With an R50-FPN backbone at 36 epochs and 800–1333 input: SparseInst 34.2, SOLOv2 37.5, CondInst 38.2, Cascade Mask R-CNN 38.5, **RTMDet-Ins 39.7**. The paper reports no AP_S and does not state the mask feature stride. — [RTMDet, arXiv 2212.07784](https://ar5iv.labs.arxiv.org/html/2212.07784)
- **SparseInst / SOLOv2 / CondInst AP_S, COCO test-dev R50 (as reproduced in the FastInst table).** Columns: mask AP / AP_S / AP_L.
  - SparseInst (608 px): 34.7 / **14.3** / 50.7
  - SOLOv2 (448 px): 34.0 / **10.3** / 54.4
  - CondInst (800 px): 37.8 / **21.0** / 48.7
  - Source: [FastInst, arXiv 2303.08594](https://arxiv.org/pdf/2303.08594). DiffusionInst's table gives different R50 values (SOLOv2 38.2 / AP_S 16.0; CondInst 37.8 / AP_S 18.2), with a different schedule or input size — [DiffusionInst, arXiv 2212.02773](https://arxiv.org/pdf/2212.02773). The pattern is consistent across both: AP_S tracks input size, and CondInst's 800 px row is the best R50 one-stage AP_S.
- **SOLOv2's own claim**: Mask R-CNN's 28×28 mask head leads to "inferior prediction at object boundaries". SOLOv2 predicts masks from a unified 1/4-scale mask feature. — [SOLOv2, arXiv 2003.10152](https://arxiv.org/pdf/2003.10152v2)
- **Box-vs-mask gap on small/remote-sensing data (RSPrompter tables; see Q2 for the full list).** On NWPU VHR-10, Mask R-CNN gets 62.3 box / 59.7 mask and CondInst 62.3 / 59.0, a gap of only about 3 AP. On SSDD (SAR ships), Mask R-CNN gets 67.7 / 64.3. These are compact objects. For thin structures the only published gap is TTPLA YOLACT (22.96 / 15.72, see thin notes), close to PoleSight's ratio (32 / 16.6). — [RSPrompter, arXiv 2306.16269](https://arxiv.org/html/2306.16269)
- **Box2Mask on iSAID** (box-supervised, R101, 1×): 25.8 mask AP, "on par with SOLOv2", AP_S 10.6, "lower than fully supervised Mask R-CNN". This is the only iSAID AP_S figure I found for a mask-from-feature method. — [Box2Mask, arXiv 2212.01579](https://arxiv.org/pdf/2212.01579)
- **Output mask resolution by family** [mostly from background knowledge; **unverified** unless cited]:
  - Mask R-CNN / Cascade: 28×28 per RoI ([SOLOv2](https://arxiv.org/pdf/2003.10152v2)).
  - PointRend: 7×7 coarse mask refined by adaptive subdivision to 224×224, using point features from P2, i.e. stride 4 (Boundary-IoU Table 4 in thin notes).
  - Mask2Former / Mask DINO / OneFormer: 1/4-scale per-pixel decoder output.
  - SOLOv2: 1/4.
  - CondInst: mask branch at 1/8, upsampled to 1/4.
  - SparseInst: 1/8.
  - YOLACT / YOLOv8 / YOLO11 / YOLO26-seg: prototypes at 1/4.
  - RF-DETR-Seg: upsampled single-scale ViT tokens. Patch 12 at 384 px gives a 32×32 token grid, so the effective information resolution is 1/12 even if the output is upsampled.

### Inferences
- PoleSight shafts are about 2–4 px wide at 1024 native width, so they are 0.5–1 px on a stride-4 grid and 0.25–0.5 px on a stride-8 grid. **Every mask-from-feature-map model (YOLO-seg, RTMDet-Ins, CondInst, SOLOv2, SparseInst, Mask2Former, RF-DETR-Seg) shares YOLO-seg's sub-pixel problem**, and SparseInst (1/8) and RF-DETR-Seg (1/12 tokens) are structurally worse. A COCO AP_S gain, on objects under 32² px, is not the same as a gain on 2-px-wide objects. Most COCO "small" objects are compact blobs.
- RF-DETR-Seg's COCO AP_S lead over YOLO11m-seg (+7.5 for S, +10.4 for L) probably comes from a DINOv2 backbone with SAM2-pseudo-label O365 pretraining, i.e. semantics and recall, not finer masks. It would also have to run 1024×128 on a square-input ViT; see Q3.
- The best fit to PoleSight's failure mode remains RoI/point refinement at stride ≤4 (PointRend, RefineMask, Mask Transfiner) or a Dice-trained dynamic-conv head run at an upscaled input (RTMDet-Ins / CondInst, e.g. at 2048×256). RTMDet-Ins is the most interesting "YOLO-like but different" candidate: Dice loss, dynamic kernels, an Apache licence, and MMDetection native. Its mask AP at m-size (42.1) is close to YOLO11m-seg's (38.5 by RF-DETR's protocol; Ultralytics docs report higher [unverified]).

### Gaps
- No AP_S for RTMDet-Ins, YOLO26-seg, QueryInst, OneFormer or Cascade Mask R-CNN was retrieved.
- No published mask AP for any of these candidates on TTPLA (beyond YOLACT), on iSAID beyond Box2Mask/Mask R-CNN, on LVIS rare for thin categories, or on cracks with COCO AP. Cityscapes has no pole "thing" class, so it offers no instance AP for poles. I found no per-class instance AP for pole, street light or traffic sign on Mapillary Vistas, only semantic IoU (pole 57.8 mIoU at 1920×2560 in a panoptic model, [arXiv 2007.10202](https://arxiv.org/pdf/2007.10202)).
- D-FINE / DEIM: still no segmentation variant found (consistent with thin notes).

## Q2. Small-data fine-tuning evidence (hundreds to ~1k images)

### Takeaway
The best small-data evidence is the RSPrompter benchmark on NWPU VHR-10 (800 images) and SSDD (1,160 SAR images), both near PoleSight's size and SSDD non-RGB. There, **two-stage RoI methods (Mask R-CNN, MS R-CNN, HTC, CATNet) lead or tie the one-stage and query models.** Mask2Former loses about 5 box AP and about 1 mask AP to Mask R-CNN on NWPU, and the authors attribute this to small data hurting transformers. SOLOv2 trails by 9 mask AP. Fine-tuned SAM-based heads (SAM-seg, RSPrompter) add +5 to +8 mask AP over Mask R-CNN. YOLO-seg was not in that benchmark. Small-data YOLOv8-seg vs Mask R-CNN studies are mixed, and the one crack study favours Mask R-CNN on mask IoU.

### Cited Findings
- **RSPrompter Tables I–III (box AP / mask AP).**
  - NWPU VHR-10 (800 optical images, 80/20 split):
    - Mask R-CNN 62.3 / 59.7; MS R-CNN 62.3 / 60.7; HTC 63.9 / 60.9; CATNet 63.2 / 60.4; HQ-ISNet 63.5 / 60.4
    - CondInst 62.3 / 59.0; **SOLOv2 – / 50.9**; BoxInst 64.8 / 47.6
    - **Mask2Former 57.4 / 58.8**
    - SAM-seg (Mask R-CNN) 68.8 / 65.2; SAM-det 64.2 / 51.5
    - RSPrompter-query 68.4 / **67.5**
  - SSDD (1,160 SAR images, 2,540 ships):
    - Mask R-CNN 67.7 / 64.3; HTC 69.3 / 64.1; SCNet 66.9 / 64.9
    - CondInst 68.1 / 62.5; SOLOv2 – / 58.5
    - Mask2Former 62.7 / 64.4
    - SAM-det 70.0 / 46.0
    - RSPrompter-query 66.0 / **67.3**
  - WHU (8,188 images, larger) for contrast: Mask2Former 69.3 / 69.2, the best non-SAM entry. **Mask2Former's ranking therefore improves as the data grows**, which supports the small-data penalty.
  - The authors' wording on NWPU: the drop of single-stage methods, "especially Mask2Former", is "especially true for Transformer-based methods, which require a substantial volume of training data".
  - Training: 1024×1024 input, AdamW lr 1e-4, batch 16, 300–500 epochs for RSPrompter on NWPU and SSDD. Baseline backbones are not stated in the tables.
  - Source: [RSPrompter, arXiv 2306.16269 (TGRS 2024)](https://arxiv.org/html/2306.16269)
- **Structural damage dataset** (custom, COCO evaluator): Mask2Former 0.667 mask AP > SOLOv2 0.651 > Mask R-CNN (ResNeXt) 0.619. A SAM-based model with an unfrozen decoder reached 0.695. In this case Mask2Former won on a small custom set. — [arXiv 2401.15266](https://arxiv.org/pdf/2401.15266) (dataset size not retrieved). This contradicts the RSPrompter NWPU ordering, so the evidence is mixed.
- **Concrete cracks, 1,203 images (IEEE Access 2024):** Mask R-CNN averaged 96.5% IoU (minimum 77%). YOLOv8-seg averaged 90.6% and "often failed outright with IoU 0%". — [IEEE Access 2024 (DOAJ)](https://doaj.org/article/ec7cc6e5799445fdb9fc206cf2a0fc16) (search-snippet level; **verify**).
- **Orchards (two small custom sets):** YOLOv8-seg beat Mask R-CNN on precision/recall at IoU 0.5 (0.90/0.95 vs 0.81/0.81) and was faster. It reports no mask AP. — [arXiv 2312.07935](https://arxiv.org/abs/2312.07935). **PCB laser cleaning:** the two were close, but YOLOv8-seg masks "had gaps on a few small regions". — [Sci. Rep. 2025](https://www.nature.com/articles/s41598-025-02131-7).
- **RF-DETR**: >100 epochs to converge on small datasets because of its architecture augmentation; it is pretrained on O365 with SAM2 masks. — [RF-DETR paper](https://arxiv.org/html/2511.09554)
- **Schedules**: RTMDet-Ins COCO models use 300 epochs; R50 baselines use 36 epochs ("3×") — [RTMDet](https://ar5iv.labs.arxiv.org/html/2212.07784). Mask2Former COCO uses 50 epochs (the thin notes cite its AP_S 23.4 at R50). [unverified] For ~1k images, Detectron2/MMDet Mask R-CNN fine-tunes from COCO weights typically converge in roughly 5–20k iterations, i.e. about 50–150 epochs at batch 8–16.

### Inferences
- At ~870 training images, COCO-pretrained two-stage models (Mask R-CNN or Cascade + PointRend) are the safest non-YOLO choice. Query models (Mask2Former, Mask DINO, OneFormer) are the riskiest: about 1–6 AP worse on NWPU in RSPrompter, and slow to converge. RF-DETR-Seg is a query model too, but its strong O365/SAM2 pretraining may offset this. That is untested on segmentation.
- The +5–8 mask AP from SAM-based heads on NWPU and SSDD is the largest small-data gain in this evidence. Combined with RSPrompter's oracle-box result (FM notes), it reinforces the FM-notes recommendation: keep the YOLO detector and fine-tune a box-prompted mask decoder.

### Gaps
- No small-data (≤1k) head-to-head of YOLO11/YOLO26-seg vs RTMDet-Ins vs RF-DETR-Seg with mask AP was found.
- RSPrompter's AP_S per method and its baseline backbones/epochs were not retrieved (the page was truncated past 100k characters).

## Q3. Practical: frameworks, licence, 1024×128 inputs, compute, COCO export, multi-channel input

### Takeaway
MMDetection 3.x covers almost every candidate (Mask R-CNN, Cascade, PointRend, CondInst, SOLOv2, QueryInst, Mask2Former, RTMDet-Ins, SparseInst via projects) under Apache-2.0, with arbitrary non-square input scales. That makes it the cheapest platform for a 2–3 model bake-off. RF-DETR-Seg is Apache-2.0 for all segmentation sizes, but it is a square-input DINOv2 ViT, which is a poor match for 1024×128. Ultralytics is AGPL-3.0.

### Cited Findings
- **RF-DETR licence**: the `rfdetr` package and **all segmentation models are Apache-2.0**. The XL/2XL *detection* models and the Atto/Femto/Pico models are PML-1.0 (`rfdetr[plus]`). Seg resolutions are listed as square only (312² to 768²). The README does not cover non-square input, dataset format, multi-channel input or GPU memory. — [roboflow/rf-detr GitHub](https://github.com/roboflow/rf-detr)
- RTMDet-Ins latency: m-size 2.69 ms (FP16 TensorRT, RTX 3090, including mask post-processing) — [RTMDet](https://ar5iv.labs.arxiv.org/html/2212.07784). MaskDINO R50 needs 586 GFLOPs and 242 ms, against 123 GFLOPs for YOLO11m-seg — [RF-DETR Table 3](https://arxiv.org/html/2511.09554).
- RTMDet-Ins configs ship in MMDetection 3.x — [mmdetection rtmdet README](https://github.com/open-mmlab/mmdetection/blob/3.x/configs/rtmdet/README.md). A third-party "LibreYOLO" repackaging of RTMDet-Ins weights exists on HF (licence not checked) — [LibreRTMDetm-seg](https://huggingface.co/LibreYOLO/LibreRTMDetm-seg).
- **Licences [background knowledge, unverified in this session]**:
  - Apache-2.0: MMDetection; Detectron2; Mask DINO (IDEA-Research); RF-DETR (as cited above).
  - MIT: Mask2Former (FAIR); SparseInst (hustvl).
  - Non-commercial: the AdelaiDet repo (CondInst, SOLOv2, BoxInst, for Detectron2) is released for non-commercial use, but the MMDetection reimplementations of CondInst and SOLOv2 are Apache-2.0.
  - AGPL-3.0: Ultralytics (with an enterprise licence available).
  - OneFormer: MIT.
- **1024×128 handling [inference / background, unverified]**:
  - MMDetection/Detectron2 accept any `scale=(1024,128)` (or upscaled `(2048,256)`) with `keep_ratio=True`. FPN needs H and W divisible by 32 (P5) or 64/128 (P6/P7), and 128 is fine.
  - DINOv2-based RF-DETR needs inputs divisible by patch×window (the docs say 56 for some sizes [unverified]). 128 is not divisible by 56, so it would need padding or resizing (e.g. 1008×112, or upscaling to 2016×224) and possibly code changes for non-square positional embeddings.
  - Ultralytics already handles `rect=True` at 1024.
- **COCO export from YOLO polygons**: YOLO-seg labels are normalised polygons per line (`cls x1 y1 …`). Conversion to COCO `segmentation` polygons is a short script: denormalise by 1024×128 and compute bbox and area with pycocotools. The `globox` and `Roboflow/supervision` tools do this too [unverified]. For 1–3 px poles, prefer **RLE** from rasterised masks at native resolution, so that thin polygons are not re-rasterised differently by each framework.
- **Multi-channel input**: PoleSight is already a 3-channel 8-bit packing, so all frameworks accept it as RGB with no change. For >3 channels, MMDetection needs a custom `LoadImageFromFile`/`to_float32` plus a changed `in_channels` and normalisation `mean/std`, and the first conv of the pretrained weights must be inflated [background].
- **Compute (48 GB RTX 6000 Ada) [inference]**: Mask R-CNN/Cascade+PointRend R50 at 2048×256 with batch 16 easily fits in 48 GB, since COCO training at 1333×800 with batch 2 uses about 4–5 GB per GPU. Assuming ~870 images and 100 epochs, that is roughly 1–2 GPU-hours. Mask2Former Swin-L at batch 16 is the only option that might pressure memory.

### Inferences
- The cheapest switch test is MMDetection 3.x with one COCO-format export and three configs: (a) Mask R-CNN R50 + PointRend, (b) RTMDet-Ins-m, (c) Mask2Former R50 or CondInst. All run at `(2048,256)`, which upscales so the shafts are about 1 px at stride 4. This is about 1–2 days of setup plus a few GPU-hours. RF-DETR-Seg is a separate track that needs non-square input work.
- Licence: moving off Ultralytics removes the AGPL obligation. That matters if PoleSight is deployed commercially.

### Gaps
- No measured memory or time numbers for any candidate at 1024×128 or 2048×256 were found.
- I did not confirm whether `rfdetr` supports non-square training resolutions or a YOLO-format dataset loader.

## Q4. Evidence on LiDAR range images or other non-RGB imagery

### Takeaway
I found no paper that applies any of these instance segmenters (Mask R-CNN, PointRend, RTMDet-Ins, Mask2Former, RF-DETR-Seg) to 2D LiDAR range or intensity images of poles. The non-RGB instance-segmentation evidence is SAR (SSDD, see Q2): there, Mask R-CNN-family ≈ Mask2Former > CondInst > SOLOv2, and fine-tuned SAM heads were best. SAR-specific Mask2Former work explicitly reports small-target and boundary weaknesses.

### Cited Findings
- On SSDD (SAR), Mask R-CNN 64.3, Mask2Former 64.4, CondInst 62.5, SOLOv2 58.5, RSPrompter-query 67.3 mask AP — [RSPrompter](https://arxiv.org/html/2306.16269).
- O2Former (a Mask2Former extension for SAR ships): the base Mask2Former "exhibits limitations in detecting small targets and achieving clear boundary segmentation" on SAR imagery — [arXiv 2506.11913](https://arxiv.org/html/2506.11913v1) (search-snippet level).
- SAR small-ship instance segmentation work generally builds on Mask R-CNN/HTC (SISNet, HTC+) — [Scale in Scale, Remote Sens. 15/3/629](https://0-www-mdpi-com.brum.beds.ac.uk/2072-4292/15/3/629).
- LiDAR range-image pole work is semantic or geometric, not instance-mask AP. One example extracts poles from range images (32×256) as pseudo-labels for a segmentation network — [Online Pole Segmentation on Range Images, arXiv 2208.07364](https://arxiv.org/pdf/2208.07364). Another packs reflectivity, near-IR and signal into pseudo-RGB and runs YOLO instance segmentation on cars — [arXiv 2501.13960](https://arxiv.org/html/2501.13960v1). RangeSeg uses decoders plus DBSCAN for instances — [arXiv 2205.01570](https://arxiv.org/pdf/2205.01570).

### Inferences
- PoleSight would be the first instance-AP benchmark of these frameworks on range-view poles. Expect the RoI-based and Dice-trained heads to transfer like they do on SAR. Do not count on transformer query models without strong pretraining.

### Gaps
- No thermal or depth instance-segmentation comparison with mask AP_S was retrieved this pass.
- No per-class (pole-like) instance AP on any non-RGB dataset.

## Decision-oriented summary (inference, for the report writer)
| Candidate | COCO mask AP (size) | COCO AP_S | Mask output | Small-data evidence | Licence | Fit to 1024×128 thin poles |
|---|---|---|---|---|---|---|
| YOLO11m-seg (baseline) | 38.5 (RF-DETR protocol) | 18.0 | 1/4 protos, BCE | mixed vs Mask R-CNN | AGPL-3.0 | known: mask 16.6 vs box 32 |
| YOLO26m-seg | 44.1 | n/a | 1/4 protos (secondary) | none | AGPL-3.0 | baseline |
| RTMDet-Ins-m | 42.1 | n/a | dynamic conv, Dice | none | Apache-2.0 | good: any aspect, Dice loss |
| CondInst R50 | 37.8–38.2 | 18.2–21.0 | 1/4 (from 1/8) | NWPU 59.0, SSDD 62.5 | Apache (MMDet) / non-comm. (AdelaiDet) | medium |
| SOLOv2 R50 | 34.0–37.5 | 10.3–16.0 | 1/4 | NWPU 50.9 (worst) | same as CondInst | poor |
| SparseInst R50 | 34.2–34.7 | 14.3 | 1/8 | none | MIT [unverified] | poor (stride 8) |
| Mask R-CNN / Cascade (+PointRend) | ~37–38.5 (R50) | 23.8 (MR, thin notes) | 28×28 → 224² points at stride 4 | NWPU 59.7, SSDD 64.3; best two-stage group | Apache-2.0 | best mechanism for sub-stride refinement |
| Mask2Former R50 | ~43.7 [unverified] | 23.4 (thin notes) | 1/4 | NWPU 58.8 (box 57.4); worse on small data | MIT | medium-poor |
| Mask DINO R50 | 46.3 | 26.1 | 1/4 | none; 586 GFLOPs | Apache-2.0 | heavy |
| RF-DETR-Seg S/M/L | 43.1/45.3/47.1 | 21.9/25.5/28.4 | upsampled ViT/12 tokens | none for seg; >100 ep | Apache-2.0 | poor: square ViT, patch 12 |
| YOLACT | — | — | 1/4 protos | TTPLA 15.72 mask vs 22.96 box | MIT | same failure as YOLO |

- My overall reading: **no framework has evidence of fixing the 2-px-shaft problem by itself.** The measured COCO AP_S gains (+4 to +10) come from better recall and semantics on compact small objects. PoleSight's masks fall about 40 points short of the GT-mask oracle and about 15 points below its own box AP, which points to resolution and loss. Fixes inside or alongside YOLO-seg target exactly that: higher input resolution, a Dice term (RTMDet-Ins uses Dice by default), a stride-2 prototype branch, or a box-prompted mask refiner. An MMDetection bake-off of PointRend vs RTMDet-Ins at 2048×256 is the right low-cost check before any full framework switch.
