# YOLO-seg prototype mask head for thin objects, and resolution / aspect-ratio handling for wide, short range images

Scope: these notes add to `research_notes/Advanced pole segmentation methods/thin_object_instance_segmentation.md` and `range_view_architectures_training.md`. Those files already cover several points, which are not repeated here: BCE-only box-cropped loss, issue #26436 numbers, the TTPLA/YOLACT power-line result, PointRend/BMask boundary-AP numbers, FMVNet/CENet stems, and RangeNet++ kNN gains.

New here:
1. A line-by-line audit of the **installed Ultralytics 8.4.19** mask pipeline (`/home/akashshingha/polesight/.venv/lib/python3.12/site-packages/ultralytics/`). It turns up five concrete thin-object failure modes.
2. Prototype-count and mask-resolution ablations from YOLACT, BlendMask and CondInst.
3. Memory arithmetic and an exact recipe for a box-cropped / point-sampled loss that makes full-resolution masks affordable.
4. Evidence and Ultralytics mechanics for anisotropic and rect training.

Labels used throughout:
- **[CODE]**: verified by reading the installed 8.4.19 source. Paths below are relative to `site-packages/ultralytics/`. The equivalent GitHub files are https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/loss.py, `.../nn/modules/block.py`, `.../nn/modules/head.py`, `.../utils/ops.py`, `.../data/utils.py`, `.../data/augment.py`. Line numbers are for 8.4.19 and may differ on main.
- **[PAPER]**: read from the paper's PDF text.
- **[INFERRED]**: my reasoning or arithmetic, not measured.

---

## Q1. Higher-resolution prototypes (stride 2/1, P2 input, 64 protos, extra upsampling) and dynamic mask heads: reported gains and cost; Ultralytics forks, issues and YAMLs

### Takeaway
The literature says **mask resolution matters a lot and prototype count does not**:
- YOLACT: going from k=32 to k=64 prototypes adds +0.1 AP.
- BlendMask: going from 4 to 8 bases adds −0.1 AP.
- CondInst: making the mask output 2× finer (stride 8 → 4) adds +1.4 AP and +1.9 AP_S on COCO. Going further, to stride 2, gives nothing on COCO. But COCO "small" objects are ~10–30 px wide, while PoleSight shafts are 1–3 px.

So the right change is a **stride-2 prototype map that takes real stride-4 (or stride-2) backbone features**, not more prototypes. A stride-2 map built only by upsampling P3 adds pixels but no information. Ultralytics has no official P2-seg YAML. P2-seg models currently break in validation, because the segment validator assumes a proto stride of 4. A custom Segment subclass with its own proto input is needed.

### Cited Findings
**Ultralytics Proto as it stands [CODE]**
- `nn/modules/block.py:83`. `Proto(c1, c_=256, c2=32)` = `Conv3×3(c1→256)` → `ConvTranspose2d(256,256,k=2,s=2)` → `Conv3×3` → `Conv1×1(→32)`. YOLO11 `Segment.__init__` builds `self.proto = Proto(ch[0], npr, nm)` (`nn/modules/head.py:289`). So the prototypes come from the **first head input (P3, stride 8)** and are upsampled once to **stride 4**. At 1024×128 input that is a 256×32 proto grid, so a 2–3 px pole shaft is <1 proto pixel wide.
- `Proto26` (`block.py:1974`), YOLO26. It first fuses P4 and P5 into P3: 1×1 conv, nearest-upsample, add. It then runs the same Proto (stride 4). It also adds a **training-only semantic-seg head on the stride-8 P3 feature** (`self.semseg = Conv3×3, Conv3×3, Conv1×1→nc`).
- The YOLO26 semseg loss is `BCEDiceLoss`. It resizes the target to the prediction size with `F.interpolate(target, mode="nearest")` (`utils/loss.py:~308`). For poles this means **sem-seg targets are nearest-subsampled to stride 8** (128×16 at 1024×128). Nearest sampling at stride 8 drops most 1–3 px-wide shafts from the auxiliary target entirely.
- The semseg loss is weighted by `hyp.box` (7.5) (`loss.py`, `loss[4] *= self.hyp.box`). On PoleSight, YOLO26's auxiliary head is probably being taught "no pole here" in many shaft pixels. [CODE for the mechanism; the effect on PoleSight is INFERRED]

**Prototype count**
- YOLACT Table 2b (COCO val2017, 400k iterations). Mask AP for k = 8 / 16 / 32 / 64 / 128 / 256 is **26.8 / 27.1 / 27.7 / 27.8 / 27.6 / 27.7**, and FPS is 33.0 / 32.8 / 32.4 / 31.7 / 31.5 / 29.8. The authors' explanation: "increasing k is ineffective most likely because predicting coefficients is difficult … for higher values of k, the network simply adds redundant prototypes with small edge-level variations that slightly increase AP95, but not much else." — [YOLACT, arXiv 1904.02689](https://arxiv.org/abs/1904.02689) [PAPER]
- BlendMask number-of-bases ablation, K = 1 / 2 / 4 / 8: AP **30.6 / 31.2 / 33.1 / 33.0** (COCO). Performance in the R/M-resolution table "increases as the attention resolution grows, saturating at resolutions of near 1/4 of the region sizes." — [BlendMask, arXiv 2001.00309](https://arxiv.org/abs/2001.00309) [PAPER]

**Prototype / mask resolution**
- YOLACT: "higher resolution prototypes result in both higher quality masks and better performance on smaller objects … we upsample [P3] to one fourth the dimensions of the input image to increase performance on small objects." Ultralytics copied this design: P3 → ×2 → stride 4. — [YOLACT](https://arxiv.org/abs/1904.02689) [PAPER]
- CondInst Table 4 (COCO val2017, R-50). The mask-upsampling factor is varied on a stride-8 mask-branch output:

  | Factor | Resolution | AP | AP_S | AP_M | AP_L |
  |---|---|---|---|---|---|
  | 1 | 1/8 | 34.4 | 15.1 | 38.4 | 50.8 |
  | 2 | 1/4 | 35.8 (+1.4) | 17.0 (+1.9) | 39.3 | 51.1 |
  | 4 | 1/2 | 35.7 | 17.1 | 39.1 | 50.2 |

  The authors: "the improvement on small objects is large … upsampling can greatly retain the details of objects." The mask head is tiny: 3 dynamic convs × 8 channels, with C_mask = 8 bases (2–16 all similar). Relative coordinates are crucial: 31.4 AP without them vs 35.7 with them. — [CondInst, arXiv 2003.05664](https://arxiv.org/abs/2003.05664) [PAPER]
- Note on the CondInst stride-2 row: it is **bilinear upsampling of stride-8 logits**, not new high-resolution features, which is why it plateaus. The same applies to adding a second ConvTranspose to Ultralytics' Proto without a higher-resolution input. This matches the Ultralytics maintainer's view, recorded in the earlier notes, that extra proto upsampling "adds no information." [INFERRED from the CondInst design]
- RangeNet++ on SemanticKITTI test shows how strongly thin classes depend on horizontal resolution in range images. It downsamples **only horizontally**, and was trained at three widths:

  | Width (RangeNet53, no kNN) | Pole IoU | Traffic-sign IoU | mIoU |
  |---|---|---|---|
  | 512 | 25.5 | 38.1 | 39.3 |
  | 1024 | 33.4 | 43.4 | 45.4 |
  | 2048 | 38.9 | 52.2 | 49.9 |

  With kNN post-processing, pole IoU is 37.1 / 43.8 / **47.9**. — [RangeNet++, Milioto et al. IROS 2019](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf) [PAPER]

**Real-time YOLACT-family speed**
- YOLACT++ reaches 34.1 mAP at 33.5 fps on COCO by adding deformable convolutions, better anchor scales and aspect ratios, and a fast mask re-scoring branch. — [YOLACT++, arXiv 1912.06218](https://arxiv.org/abs/1912.06218) [PAPER]
- I did not extract YOLACT++'s per-component AP_S, and its components are not resolution changes.

**Ultralytics P2-seg status**
- Official YAMLs in 8.4.19 `cfg/models/*/` are: `yolov8-seg.yaml`, `yolov8-seg-p6.yaml`, `yolo11-seg.yaml`, `yolo12-seg.yaml`, `yolo26-seg.yaml`, `yoloe-*-seg.yaml`, `yolov9c/e-seg.yaml`. There is **no `-seg-p2`**. [CODE: directory listing]
- Community thread "Yolo26 seg p2 available? possible?" (Jan 2026):
  - Putting P2 first in the Segment inputs causes a validation crash ("mat1 and mat2 shapes cannot be multiplied") in `mask_iou`.
  - One contributor (Toxite) attributes it to a hardcoded proto downsample of 4: "it needs to be 2 for P2 model."
  - PR #23156 ("Determine mask scaling factor from stride during validation") is described as incomplete.
  - A user-posted workaround keeps P3 first: `[[22, 19, 25, 28], 1, Segment26, [nc, 32, 256]]` (P3, P2, P4, P5). It was reported only as "functioning", with no mAP.
  - Related issue #23316 (YOLOv8m-seg-p2) hit the same error.
  - Source: [Ultralytics community thread 1760](https://community.ultralytics.com/t/yolo26-seg-p2-available-possible/1760)
- The hardcoded 4 exists in 8.4.19 [CODE]. In `models/yolo/segment/val.py:137`: `mask_size = [s if self.process is ops.process_mask_native else s // 4 for s in prepared_batch["imgsz"]]`. Line 111 sizes the empty prediction mask from `proto.shape` in the non-native case. The **training loss is stride-agnostic**: everything in `v8SegmentationLoss` derives from `proto.shape` and the GT mask shape. A proto stride ≠ 4 therefore trains fine, and only the non-native val path needs patching. Setting `save_json=True` switches val to `process_mask_native`, which avoids the `//4` path. PoleSight's own native-resolution scorer avoids it too.

### Inferences
- **Recommended "Proto-P2s2" head** [INFERRED design]. Add a custom `SegmentP2` subclass of `Segment` / `Segment26`, with input list `[P2feat, P3, P4, P5]`. Detection uses `x[1:]`. Proto uses:

  ```
  cv1(P3) → ConvT×2 → concat(1×1(P2feat)) → C3k2/Conv3×3 (c_=128) → ConvT×2 (or bilinear+Conv) → Conv3×3 (c_=64) → Conv1×1 → 32 protos at stride 2
  ```

  - In YOLO11 YAML terms, `P2feat` is backbone layer 2 (C3k2 at P2/4, 256 ch for scale m). It is already computed, so nothing extra is needed in the backbone.
  - The YAML only adds the layer index: e.g. `[[2, 16, 19, 22], 1, SegmentP2, [nc, 32, 256]]`. The head must treat `ch[0]` as the P2 channels and `ch[1:]` as the detect channels.
  - Also keep `self.stride` from the detect levels only. `Segment.forward` passes `x` to `Detect.forward`, so slice `x[1:]` there.
  - About 60–100 lines in a project-local module registered into `ultralytics.nn.tasks` (the same way PoleSight registers its dual-stream modules).
- **Stride-1 prototypes** would need stride-2 features (backbone layer 0: 64 ch) and a third upsample. That is probably only worth it after anisotropic upscaling (Q3), because at 1024×256 the stride-2 grid is already 512×128, i.e. 1 cell ≈ 1 native column. [INFERRED]
- **Do not spend a run on 64 prototypes.** The YOLACT and BlendMask ablations put the gain at ≤0.1 AP. 32 linear bases are enough to express a 1–2 px vertical line, provided the prototype grid can represent it at all. [INFERRED from PAPER]
- **YOLO26 semseg auxiliary fix** (cheap, ~5 lines). Downsample sem targets with `F.adaptive_max_pool2d` / `max_pool2d(kernel=stride)` instead of nearest, or disable the semseg loss by zeroing `loss[4]`. Then compare. This may explain why YOLO26 does not beat YOLO11 on masks here. [INFERRED]
- **Dynamic heads (CondInst/BoxInst-style).** The evidence is weaker for PoleSight. CondInst's gain over a YOLACT-style head is mostly from relative-coordinate inputs and per-instance filters, and needs AdelaiDet/Detectron2, not Ultralytics. A cheap Ultralytics analogue [INFERRED] is to append 2 relative-coordinate channels (x−cx, y−cy, normalised by box size) to the prototypes inside the box crop and apply a small per-instance 1×1 dynamic layer (coefficients → 2×K extra weights). I found no implementation of this in an Ultralytics fork.

### Gaps
- No published ablation of YOLACT/YOLO-seg prototype stride 2 vs 4 on any thin-object dataset (TTPLA, crack, wire). SparseInst AP_S values were in the PDF, but I could not reliably align table columns from the text extraction, so they are omitted.
- The SparseInst / BlendMask / CondInst comparison on 1–3 px objects is not in any paper I found.
- No mAP numbers for any Ultralytics P2-seg YAML were found. Community reports only say "it runs."

---

## Q2. How Ultralytics computes the mask loss and the crop, the failure modes for thin objects, and cheap fixes

### Takeaway
The installed loss has four thin-object traps, all verified in code, plus the YOLO26 semseg trap from Q1:
1. GT polygons are **truncated to integer pixels** before rasterisation, then downsampled by bilinear `cv2.resize`.
2. The box crop uses `x ≥ x1 & x < x2` on pixel indices, which **shifts the crop half a pixel up and left** and can delete a mask column.
3. At default val (`process_mask`), masks are cropped at the stride-4 proto grid **before** upsampling.
4. The loss is computed over the **whole canvas for every positive anchor**, which is why `mask_ratio=1` is so expensive.

The memory cost goes away if the prototypes are cropped and interpolated **inside each (padded) box**, or point-sampled. Bilinear upsampling commutes with the linear coefficient combination, so this is mathematically identical to the current loss restricted to the box.

### Cited Findings (all [CODE], Ultralytics 8.4.19)
**Loss pipeline (`utils/loss.py:471–620`, `v8SegmentationLoss`)**
1. GT masks arrive at `imgsz / mask_ratio`. If they differ from the proto size, **the proto tensor (B×32×h×w) is bilinearly upsampled to the GT size for the whole batch**: `proto = F.interpolate(proto, masks.shape[-2:], mode="bilinear", align_corners=False)` (line 498). Masks are never downsampled.
2. For each image, `single_mask_loss` computes `pred_mask = einsum("in,nhw->ihw", coef, proto)` for **every positive anchor `i`** (`pred_masks_i[fg_mask_i]`). That is up to `tal_topk=10` anchors per GT, not one mask per instance. It then computes full-canvas BCE (`reduction="none"`), zeroes outside the GT box with `crop_mask`, takes `.mean(dim=(1,2)) / area` (normalised box area), sums, and divides by `fg_mask.sum()`. This is a per-pixel mean inside the box.
3. The crop box is the **TAL-assigned GT box** (`target_bboxes`), not the predicted box, during training. At inference the **predicted box** is used.
4. `overlap_mask=True` (default): all instances of an image are drawn into one index map, sorted by area (largest first) and clipped, so smaller instances are drawn on top (`data/utils.py:352 polygons2masks_overlap`). A per-instance GT is then recovered as `masks_i == idx+1`. Pixels shared by two instances belong only to the smaller one.

**GT rasterisation (`data/utils.py:310 polygon2mask`)**
- `polygons = np.asarray(polygons, dtype=np.int32)` **truncates** vertex coordinates (floor for positive values). It then runs `cv2.fillPoly` at full image resolution and `cv2.resize(mask, (nw, nh))` with the default INTER_LINEAR to `imgsz/mask_ratio`. The code comment says this keeps loss behaviour consistent with mask_ratio=1.
- For a 2 px-wide shaft, truncation shifts edges by up to 1 px left/up. Bilinear 2× downsampling of a 0/1 uint8 mask gives 0.5-valued pixels that round to 0 or 1 depending on phase, so the shaft can **flicker between 0 and 2 columns along its height**. [CODE for the operations; the flicker is INFERRED]

**Crop (`utils/ops.py:453 crop_mask`)**
- `masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))`, where `r, c` are integer pixel indices and the boxes are continuous coordinates.
- Pixel `r` covers [r, r+1), centre r+0.5. Pixel 10 is therefore **excluded** when x1 = 10.3, even though its centre (10.5) is inside the box. Pixel 10 is **included** when x2 = 10.2, although its centre is outside. The crop is biased by about −0.5 px in x and y.
- With a box only 1–2 mask pixels wide (a pole at mask_ratio=2 or at the stride-4 proto grid), this can remove the left column of the GT or prediction, or leave a 0-width crop. A 0-width crop gives zero loss for that anchor while it still counts in `fg_mask.sum()`. [CODE for the condition; consequence INFERRED]

**Inference / val (`utils/ops.py:480 process_mask`, `:507 process_mask_native`; `models/yolo/segment/val.py:75`)**
- Val uses `process_mask` unless `save_json` or `save_txt` is set. It crops at **proto resolution** (box × proto/img ratio, i.e. stride 4), upsamples bilinearly and thresholds at 0. A 3 px-wide predicted box is 0.75 proto pixels wide, so the crop may keep 0 or 1 proto columns.
- `process_mask_native` (also predict with `retina_masks=True`) upsamples first, then crops at image resolution. That is better for poles.
- PoleSight's native-resolution scorer should be confirmed to use the native path, with a crop that is padded or not truncated.

**Memory arithmetic for the current loss [INFERRED from CODE shapes]**
- Training uses stock augmentation, i.e. mosaic with a **1024×1024 square canvas**. At most ~2/8 of the canvas is image, because each 1024×128 tile is letterboxed. The mosaic places four tiles into a 2048² canvas and the affine step crops it to 1024².
- At `mask_ratio=1`, the upsampled proto is 16×32×1024×1024 ≈ 537 M elements, about 1.07 GB in bf16, plus the same for its gradient.
- Per image, `einsum` + BCE + crop keep about 3–4 tensors of size n_pos×1024×1024 alive for autograd. With n_pos ≈ 50–150 positive anchors per image and ~10–12 bytes per element across those tensors, that is ~0.5–1.8 GB per image. The Python loop holds all 16 images' graphs until backward, so roughly **8–29 GB just for the mask loss**. This is consistent with the observed ~27–34 GB at mask_ratio=2 and the 2.5 s/iter at mask_ratio=1.
- A pole box is ~10×30 px ≈ 300 px out of a 1,048,576 px canvas. More than 99.9% of that loss memory and compute is spent on pixels that `crop_mask` then multiplies by 0.

**Literature on the cheap fixes**
- YOLACT itself: "During training, we instead crop with the ground truth bounding box, and divide [the loss] by the ground truth bounding box area" — Ultralytics replicates this exactly. — [YOLACT](https://arxiv.org/abs/1904.02689) [PAPER]

### Inferences: cheap fixes, in order of effort
1. **Exact box-cropped loss (makes mask_ratio=1 or super-resolution affordable).** Replace `single_mask_loss` with an RoI version:

   ```python
   from torchvision.ops import roi_align
   # boxes in proto-pixel coords, padded by p (e.g. 1 native px each side), aspect-preserving output
   Hc, Wc = 64, 16                                   # pole boxes are ~3:1 tall; or 56x56 for generic
   rois = torch.cat([torch.zeros_like(xyxy[:, :1]), pad(xyxy)], 1)
   pc = roi_align(proto_i[None], rois, (Hc, Wc), spatial_scale=1.0, sampling_ratio=2, aligned=True)  # (n,32,Hc,Wc)
   logits = (coef[:, :, None, None] * pc).sum(1)     # (n,Hc,Wc)
   gt = roi_align(gt_full_res[:, None].float(), rois_fullres, (Hc, Wc), aligned=True)[:, 0]  # soft GT from FULL-RES mask
   loss = F.binary_cross_entropy_with_logits(logits, gt)  # + dice on the same crop
   ```

   - Run it on the **non-upsampled proto** (stride 4 or stride 2), so the batch-wide `F.interpolate` on line 498 goes away.
   - Sample GT from **full-resolution** masks, i.e. use `mask_ratio=1` in the dataset. Memory is only B×H×W uint8 (16 MB for 16×1024²), or per-instance with `overlap_mask=False`. Better still, rasterise each instance polygon directly into its RoI.
   - Memory falls from n_pos×H×W to n_pos×32×Hc×Wc (~150×32×1024 = 5 M elements per image), a reduction of ~100–1000×.
   - The supervision resolution then follows the RoI size (64 rows over a ~30 px box ≈ 2× super-resolution), not `mask_ratio`.
   - Because `bilinear(Σ coef·proto) = Σ coef·bilinear(proto)`, this is the same objective as the current code inside the box, up to roi_align sampling.
   - The same cropped tensor can be reused for Dice, boundary or Lovász terms.
   - Inference keeps `process_mask_native`. Optionally, apply the same RoI upsample-then-paste so that train and test match.
2. **Pad the crop.** Pad by 1–2 native px (or ~10% of width, minimum 1 px) at train **and** inference. Also fix the half-pixel bias by using pixel centres: `(r+0.5 >= x1) & (r+0.5 <= x2)`.
   - This protects against predicted boxes that are 1 px too narrow. Box mAP50-95 ≈ 32 implies many boxes have IoU < 0.75, and for a 3 px-wide box, one pixel of horizontal error alone costs 33% IoU.
   - Cost: zero. It can be evaluated on existing checkpoints first, at inference only.
3. **Sub-pixel GT rasterisation.** Use `np.round` instead of truncation. Better, use `cv2.fillPoly(..., shift=4)` with polygons scaled ×16 for 1/16-px vertex precision, then `cv2.INTER_AREA` (soft) downsampling, keeping the soft targets as BCE labels. Alternatively, train at mask_ratio=1 through fix 1.
   - Two lines in `polygon2mask`, monkey-patched from the training script.
   - Note: if the PoleSight labels were exported from pixel masks with integer vertices, truncation is harmless. It matters only for float polygon vertices, so check the label files.
4. **`overlap_mask=False`.** GT is then a per-instance (N_inst×H×W) tensor. Overlaps between pole instances are rare (gantry legs and adjacent signs), so the accuracy effect is probably small. The memory is also small, and it is required anyway if per-instance full-resolution GT is used in fix 1.
5. **Point-sampled loss (Mask2Former/PointRend style)** as an alternative to fix 1. Inside each padded box, draw kN candidates (k=3), keep the βN = 0.75N most uncertain (|logit| smallest) and add (1−β)N uniform points. Use `grid_sample` on proto (n×32×N) and nearest/bilinear on the full-resolution GT. N ≈ 196–1024 points per box. See Q4 for the evidence.
6. **YOLO26 semseg target**: max-pool instead of nearest (see Q1).

### Gaps
- No public Ultralytics issue or PR implementing an RoI-cropped segmentation loss was found in this pass. I could not verify the GitHub issue tracker directly; the search surfaced only the P2 thread.
- The memory numbers are estimates from tensor shapes, not profiled. A `torch.cuda.max_memory_allocated()` print around `self.criterion` would confirm them.
- Whether PoleSight's GT-mask oracle (58–60) cropped with predicted boxes is unknown. If it did not, part of the oracle gap is crop error, not prototype quality. Fix 2 tests this directly.

---

## Q3. Anisotropic resizing and rect vs mosaic for wide, short images: evidence and Ultralytics mechanics

### Takeaway
Range-view networks treat the short axis as precious:
- SqueezeSeg and RangeNet++ never downsample the 64-row height.
- RangeNet++ pole IoU rises 25.5 → 33.4 → 38.9 as width goes from 512 to 1024 to 2048.

PoleSight does the opposite, in two ways. First, YOLO strides of 8–32 apply to both axes of a 128-row image. Second, **mosaic training puts every 1024×128 tile into a 1024×1024 canvas**, so ~75–88% of training pixels and mask-loss memory are padding.

`rect=True` in 8.4.19 really trains at 1024×128 with affine augmentation kept. Mosaic, mixup and cutmix are disabled. Shuffle is kept because all batch shapes are equal. A 2× vertical pre-resize of images on disk gives 1024×256 with no code change, because labels are normalised.

### Cited Findings
**Evidence from range-view work**
- SqueezeSeg (64×512 input): "since our input tensor's height is much smaller than its width, we only down-sample the width". It upsamples back in width only, with transposed convolutions. — [SqueezeSeg, arXiv 1710.07368](https://arxiv.org/abs/1710.07368) [via search excerpt of the PDF]
- RangeNet++: "To retain information in vertical direction, we therefore only perform downsampling in horizontal direction. … an OS of 32 means a reduction in w of a factor of 32, but 64 pixels still remain intact in vertical direction". Encoder outputs are 64×64 / 64×32 / 64×16 for widths 2048 / 1024 / 512. Pole IoU by width is 25.5 / 33.4 / 38.9 (no kNN) and 37.1 / 43.8 / 47.9 (kNN). — [RangeNet++](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/milioto2019iros.pdf) [PAPER]
- RangeSeg reportedly does the opposite on KITTI 64×512×3: "we only perform the stride and downsample operations on the vertical dimension to minimize information loss". It targets small, far objects with a decoder on the top rows. — [RangeSeg, arXiv 2205.01570](https://arxiv.org/abs/2205.01570). Taken from a search-result excerpt and not read in full, so it contradicts SqueezeSeg/RangeNet++ only nominally. The architectures and goals differ.
- The earlier notes (`range_view_architectures_training.md`) already record FMVNet's +8.5 mIoU from a stride-1 stem and CENet's stride-1 stem.

**Ultralytics mechanics [CODE, 8.4.19]**
- `engine/trainer.py:341`: `check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)`. **Training `imgsz` must be a single int.** `imgsz=[256,1024]` is rejected or reduced for training (lists are only for predict/export).
- `data/dataset.py:216`: when `rect=True`, `mosaic`, `mixup` and `cutmix` are set to 0. `RandomPerspective` (scale, translate, degrees), HSV and flip remain (`v8_transforms`).
- `data/base.py:395` sets `label["rect_shape"]` from the batch shape. `LetterBox` uses `labels.pop("rect_shape", self.new_shape)` (`augment.py:1597`). `RandomPerspective` output size = input size when there is no mosaic border (`augment.py:1272–1273`). So **a rect training batch is genuinely 1024×128**: batch shape = ceil(ar·imgsz/32 + pad)·32, with pad=0.0 for train and 0.5 for val, giving 1024×128 train and 1024×160 val.
- `models/yolo/detect/train.py:95`: shuffle is only disabled when batch shapes differ. Every PoleSight image is 1024×128, so shuffle stays on. `engine/trainer.py:224`: rect is forced off for multi-GPU DDP, which is not relevant on one GPU.
- Images are loaded with the long side resized to `imgsz` (`data/base.py:240`, `rect_mode`). With 1024×256 files on disk and `imgsz=1024`, training is 1024×256. With 1024×128 files and `imgsz=2048`, training is an isotropic 2048×256.
- Validation already runs rect (`rect=mode=="val"`). **PoleSight currently trains on mosaic squares but validates on 1024×160 strips**, a train/test distribution mismatch.

### Inferences
- **Cost of rect alone** at imgsz=1024 [INFERRED]: pixels per image fall from 1024² to 1024×128 (8×). The mask-loss canvas falls the same 8×. `mask_ratio=1` then needs ≤ the memory that mask_ratio=2 needs today, even before the cropped loss.
- **What rect loses:** mosaic. The earlier notes and range-view augmentation literature suggest replacing it with range-specific mixing: RangePaste-style same-row instance paste, and horizontal roll or crop. Both are easy as a custom transform that keeps the strip shape.
- **Anisotropic 1024×256 recipe.**
  1. Pre-resize every channel image vertically ×2 with `cv2.resize(img, (1024, 256), interpolation=cv2.INTER_NEAREST)` (or LINEAR for intensity). Range and intensity are packed channels, so NEAREST avoids mixing foreground and background ranges at edges.
  2. Keep the label txt unchanged (normalised).
  3. Train with `imgsz=1024, rect=True`.
  4. At eval, run on the same upscaled images and downsample the predicted masks ×2 vertically (area / OR pooling) before native scoring, or score on the upscaled GT.

  Effect: the vertical stride per native row halves (P3 = 8 px becomes 4 native rows; proto stride 4 becomes 2 native rows). Pole widths, which are horizontal, are unchanged. **So vertical upscaling alone does not widen the shaft**, which is the dimension that is lost.
- **2048×256 (isotropic 2×) is the variant that addresses shaft width.** A 2 px shaft becomes 4 px, i.e. 1 cell at proto stride 4 and 2 cells at proto stride 2. With rect, this is 2048×256 = 4× the pixels of 1024×128, still half of today's 1024² mosaic canvas. It is affordable at batch 16 with the cropped loss. RangeNet++'s 1024 → 2048 width doubling gave +5.5 pole IoU (+4.1 with kNN), although that was from real higher-resolution scans, not upsampling.
- **Asymmetric strides as the alternative to upsampling.** Change the stem `Conv(…, 3, 2)` for P1 and P2 to stride `(2,1)` or `(1,2)` kernels so that horizontal (shaft-width) resolution is preserved longer. In Ultralytics YAML, `Conv` takes `s` as an int or tuple and passes it to `nn.Conv2d`. But Detect/anchor generation assumes square strides (`self.stride` scalar per level, `make_anchors` uses one stride). **Anisotropic strides at P3–P5 therefore need anchor/stride code changes.** Limiting the change to P1/P2 (before any detect level), and then compensating so that P3 has the same total stride in both axes, is not possible without changing the detect strides. The practical path is **isotropic upscaling (2048 wide) plus rect**, not asymmetric strides. [INFERRED from CODE structure; not tested]

### Gaps
- No paper found that ablates *vertical interpolation* of range images for segmentation. TULIP (CVPR 2024) upsamples range images as a generation task, not for segmentation. — [TULIP](https://arxiv.org/abs/2312.06733)
- No line-scan or panoramic instance-segmentation paper with an anisotropic-resize ablation was found in this pass.
- RangeFormer's Scalable Training from Range view (STR) splits range images horizontally into views to trade resolution for cost. I did not re-verify its numbers here; see the earlier notes.

---

## Q4. Memory and speed tricks so higher mask resolution fits in 48 GB

### Takeaway
In order of payoff:
1. `rect=True`: 8× fewer pixels, a config flag.
2. An RoI/box-cropped loss: ~100–1000× less mask-loss memory, ~40 lines.
3. Point-sampled loss: Mask2Former reports a 3× memory cut, 18 GB → 6 GB per image, with no accuracy loss.
4. Gradient checkpointing of the Proto branch: needed only if a stride-2/stride-1 proto with 256 channels is used on large canvases.

Together, these make stride-2 prototypes + full-resolution GT + 2048×256 inputs fit comfortably.

### Cited Findings
- Mask2Former: "we calculate the mask loss with sampled points in both the matching and the final loss calculation … importance sampling … K = 12544, i.e., 112 × 112 points. This new training strategy effectively reduces training memory by 3×, from 18GB to 6GB per image." Table 5: "Calculating the final training loss with sampled points reduces training memory by 3× without affecting the performance. Additionally, calculating the matching loss with sampled points improves performance across all three tasks." — [Mask2Former, arXiv 2112.01527](https://arxiv.org/abs/2112.01527) [PAPER]
  - Hugging Face defaults: `importance_sample_ratio=0.75`, `oversample_ratio=3.0` — [HF Mask2Former docs](https://huggingface.co/docs/transformers/main/en/model_doc/mask2former)
- PointRend training:
  - It samples 14² points per box with "mildly biased" sampling (k=3 over-generation, β=0.75 most-uncertain, the rest uniform), where uncertainty is |p − 0.5| of the coarse prediction.
  - Table 4 (training point selection, 14² points per box): mildly biased performs best, and "heavily biased sampling performs even worse than" uniform. The PDF text extraction of the per-row values was ambiguous, so treat those values as approximate.
  - Source: [PointRend, arXiv 1912.08193](https://arxiv.org/abs/1912.08193) [PAPER]
- The Ultralytics loss loop already notes the trade-off: "The batch loss can be computed for improved speed at higher memory usage" (`loss.py` docstring). The current per-image loop already trades speed for memory, yet still materialises full-canvas masks. [CODE]

### Inferences
- **Budget at 2048×256, rect, batch 16, stride-2 protos** [INFERRED arithmetic]:
  - The proto map is 32×1024×128 per image, 67 M elements per batch, ~134 MB in bf16.
  - The stride-2 Proto intermediate with c_=64 is 64×1024×128×16 = 134 M elements per activation, ~0.27 GB each. With c_=256 it would be ~1.1 GB per activation. **Use c_=64–128 at the stride-2 stage.**
  - The RoI-cropped loss at 64×16 is ~150 anchors×32×1024×16 images ≈ 79 M elements, ~0.3 GB including the graph.
  - The backbone at 4× today's per-image pixels (vs 1024×128), but ½ of today's mosaic canvas, should land **below the current 27–34 GB**.
- **Gradient checkpointing.** Wrap the Proto forward in `torch.utils.checkpoint.checkpoint(self.proto, x, use_reentrant=False)` inside the custom Segment head during training. This recomputes the up-convs in backward, roughly +5–10% step time for the head, and saves the stride-2 activations. It is only worth it if stride 1 is attempted.
- **Point loss in YOLO-seg.** Per positive anchor:
  1. Box → padded box.
  2. Sample 3N uniform points in the box.
  3. `grid_sample(proto_i[None], pts)` gives (32×3N); compute logits.
  4. Keep the 0.75N points with smallest |logit| plus 0.25N uniform points.
  5. Sample the GT from the full-resolution mask with `grid_sample(mode="nearest")` or bilinear-soft.
  6. Apply BCE + Dice on the points.

  N = 256–1024 is sufficient for boxes of ~300–1200 native px. This covers the boundary pixels of 1–3 px shafts nearly exhaustively. A **uniform-only** variant is safer for thin objects: PointRend found heavy biasing hurts, and a thin shaft is "all boundary".
- **Where the time currently goes.** The 2.5 s/iter at mask_ratio=1 is the mask loss (full-canvas einsum + BCE for every positive anchor), not the network. The cropped loss should bring mask_ratio=1 back to roughly the mask_ratio=4 iteration time. [INFERRED; profile to confirm]

### Gaps
- No published numbers on point-sampled vs full-mask loss specifically for YOLACT-style prototype heads or for objects 1–3 px wide.
- The memory and time estimates are unprofiled. The first experiment should log peak memory and seconds per iteration for: (a) current loss + rect; (b) cropped loss + rect at mask_ratio=1; (c) (b) + Proto-P2s2; (d) (c) at 2048×256.
