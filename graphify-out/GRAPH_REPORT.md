# Graph Report - polesight  (2026-10-27)

## Corpus Check
- 411 files · ~267,342 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1033 nodes · 1747 edges · 73 communities (49 shown, 19 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 65 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 17
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Community 24
- Community 25
- Community 26
- Community 27
- Community 28
- Community 29
- Community 30
- Community 31
- Community 32
- Community 33
- Community 34
- Community 35
- Community 36
- Community 37
- Community 38
- Community 39
- Community 40
- Community 41
- Community 42
- Community 43
- Community 44
- Community 45
- Community 46
- Community 47
- Community 48
- Community 49
- Community 50
- Community 51
- Community 52
- Community 53
- Community 58
- Community 59
- Community 60
- Community 61
- Community 62
- Community 63
- Community 64
- Community 65
- Community 66
- Community 67
- Community 69
- Community 70
- Community 71
- Community 72

## God Nodes (most connected - your core abstractions)
1. `Shared baseline Ultralytics hyperparameters` - 20 edges
2. `build_report()` - 16 edges
3. `Range-filtered LiDAR range-image modality` - 16 edges
4. `data/data_range_filtered.yaml dataset` - 16 edges
5. `fused()` - 16 edges
6. `main()` - 15 edges
7. `FrameIntrinsics` - 13 edges
8. `Pose` - 13 edges
9. `generate_figures()` - 13 edges
10. `Literature review: fix resolution first, stack channels early` - 12 edges

## Surprising Connections (you probably didn't know these)
- `intensity_filtered modality` --semantically_similar_to--> `III arm (intensity-only input)`  [INFERRED] [semantically similar]
  results/result.md → fusion/results/results_yolo11m-seg_640.md
- `range_filtered modality` --semantically_similar_to--> `RRR arm (range-only input)`  [INFERRED] [semantically similar]
  results/result.md → fusion/results/results_yolo11m-seg_640.md
- `_run()` --indirect_call--> `best()`  [INFERRED]
  scripts/train.py → fusion/train_mid.py
- `RangeImageGenerator README` --shares_data_with--> `Fusion results yolo11m-seg @ 640`  [INFERRED]
  rangegen/README.md → fusion/results/results_yolo11m-seg_640.md
- `Fusion results yolo11m-seg @ 640` --semantically_similar_to--> `Fusion results yolo26m-seg @ 640`  [INFERRED] [semantically similar]
  fusion/results/results_yolo11m-seg_640.md → fusion/results/results_yolo26m-seg_640.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Mixed-modality pair compared against same-modality controls** — fusion_results_figures_complementarity_ir_pair, fusion_results_figures_complementarity_rr_control, fusion_results_figures_complementarity_ii_control [EXTRACTED 1.00]
- **Fusion arms and controls evaluated at 640 px** — fusion_arm_iii, fusion_arm_rrr, fusion_arm_iri, fusion_arm_midir, fusion_arm_midrr, fusion_late_fusion_wbf_nms [EXTRACTED 1.00]
- **Fusion strategies compared against range-only baseline** — fusion_results_figures_ap_by_iou_mid_fusion_ir, fusion_results_figures_ap_by_iou_early_irg_fusion, fusion_results_figures_ap_by_iou_late_wbf_ir_fusion, fusion_results_figures_ap_by_iou_intensity_only, fusion_results_figures_ap_by_iou_range_only_baseline [EXTRACTED 1.00]
- **Best pipeline: RF-DETR + YOLO boxes + refiner** — polesight_rfdetr_seg, polesight_box_fusion, polesight_mask_refiner, polesight_yolo26m [EXTRACTED 1.00]
- **Mask-head literature set** — fusion_docs_mask_head_advanced_methods_report, fusion_docs_mask_head_bottleneck_solutions_report, fusion_docs_README [EXTRACTED 1.00]
- **Mask-head fixes stack** — polesight_stride2_p2_head, polesight_box_cropped_loss, polesight_mask_refiner [EXTRACTED 1.00]
- **Intensity/range fusion strategies compared by recall** — fusion_results_figures_recall_by_size_i_only, fusion_results_figures_recall_by_size_r_only, fusion_results_figures_recall_by_size_early_irg, fusion_results_figures_recall_by_size_late_wbf, fusion_results_figures_recall_by_size_mid_ir [EXTRACTED 1.00]
- **Intensity-filtered baseline runs** — results_intesity_filtered_yolov8l_seg_args_run, results_intesity_filtered_yolov8m_seg_args_run, results_intesity_filtered_yolov8n_seg_args_run, results_intesity_filtered_yolov8s_seg_args_run, results_intesity_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Range-filtered baseline runs** — results_results_range_filtered_yolo11l_seg_args_run, results_results_range_filtered_yolo11m_seg_args_run, results_results_range_filtered_yolo11n_seg_args_run, results_results_range_filtered_yolo11s_seg_args_run, results_results_range_filtered_yolo11x_seg_args_run, results_results_range_filtered_yolo26l_seg_args_run, results_results_range_filtered_yolo26m_seg_args_run, results_results_range_filtered_yolo26n_seg_args_run, results_results_range_filtered_yolo26s_seg_args_run, results_results_range_filtered_yolo26x_seg_args_run, results_results_range_filtered_yolov8l_seg_args_run, results_results_range_filtered_yolov8m_seg_args_run, results_results_range_filtered_yolov8n_seg_args_run, results_results_range_filtered_yolov8s_seg_args_run, results_results_range_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Mask mAP comparison of two scoring grids across fusion variants** — fusion_results_figures_scoring_grid_default_imgsz4_grid, fusion_results_figures_scoring_grid_full_letterbox_resolution, fusion_results_figures_scoring_grid_fusion_variants, fusion_results_figures_scoring_grid_mask_map50_95 [EXTRACTED 1.00]
- **Stage 1 input channel encoding comparison (III, RRR, IRI, IRG)** — fusion_results_figures_training_curves_iii, fusion_results_figures_training_curves_rrr, fusion_results_figures_training_curves_iri, fusion_results_figures_training_curves_irg [EXTRACTED 1.00]
- **Research notes feeding the literature review** — fusion_docs_research_notes_fusion_architectures_note, fusion_docs_research_notes_fusion_training_strategies_note, fusion_docs_research_notes_laser_scanning_raster_fusion_note, fusion_docs_research_notes_lidar_as_camera_2d_note, fusion_docs_research_notes_range_view_channel_ablations_note, fusion_docs_research_notes_thin_small_objects_note [INFERRED 0.85]

## Communities (73 total, 19 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.06
Nodes (34): Fusion ladder at 640 px, mask_ratio 4 (README "Results", "YOLO26m-seg vs…, Range-only resolution x mask_ratio grid (README "Mask scoring at native…, Round 2 (README "Round 2 at 1024 px / mask_ratio 2"): Dice mask loss, fusion…, Round 3 (README "Round 3 at 1024 px / mask_ratio 2"): early fusion + Dice, bf16…, Round 4 (README "Round 4: the yolo26m-seg column"): yolo26m-seg III, IRI and…, Stride-2 prototype head on yolo11m-seg (README "Stride-2 prototype head"): p2…, Box-cropped loss with full-resolution targets on the yolo11m-seg p2 head…, Stride-2 P2 prototype head on yolo26m-seg (p2_seg26.Proto26P2), README "YOLO26… (+26 more)

### Community 1 - "Community 1"
Cohesion: 0.07
Nodes (49): Exception, _dataset_summary(), _environment(), _eval_checkpoint(), eval_existing(), _find_checkpoint(), _is_oom(), load_config() (+41 more)

### Community 2 - "Community 2"
Cohesion: 0.06
Nodes (41): check_gt(), coco_dets(), main(), Check the native-resolution mask metric against pycocotools (experiment 09).…, Native scoring as usual, plus a copy of the compared masks for pycocotools., The recorded predictions as COCO detections, keyed to ``gt``'s image ids by…, The native ground truth the validator compared must equal the shared COCO…, Native scoring of a run or ensemble spec on ``split`` (a data.yaml key: train /… (+33 more)

### Community 3 - "Community 3"
Cohesion: 0.07
Nodes (41): _box_iou_np(), _box_masks(), evaluate(), FusedValidator, _gt_native(), main(), _mask_probs(), _native_logits() (+33 more)

### Community 4 - "Community 4"
Cohesion: 0.08
Nodes (28): Step 1 diagnostics: where mask points go, Experiment 01: 640-px fusion ladder (yolo11m-seg), Experiment 02: resolution and mask grid, Experiments 03-05: Dice loss, bf16 mid fusion, yolo26 column at 1024, Experiment 06: stride-2 P2 prototype head, Experiment 07: box-cropped loss and full-resolution targets, Experiment 08: stride-2 head on yolo26, Experiment 09: five seeds, fusion at best recipe (+20 more)

### Community 5 - "Community 5"
Cohesion: 0.09
Nodes (36): best_pt(), boot_idx(), boot_scores(), cached(), delta_ci(), main(), ms(), pair() (+28 more)

### Community 6 - "Community 6"
Cohesion: 0.07
Nodes (33): enable_box_crop(), Optional Dice term for the YOLO-seg instance-mask loss. Ultralytics'…, Box-cropped mask loss: BCE on an ``out`` x ``out`` grid sampled inside each…, _block(), crop_region(), crop_targets(), load_frame(), make_inputs() (+25 more)

### Community 7 - "Community 7"
Cohesion: 0.09
Nodes (27): DualStreamSegModel, DualStreamTrainer, SegmentationModel, SegmentationTrainer, Mid-level fusion: a two-stream YOLO11-seg (fusion_sota.md, Tier 3, fusion…, Warm-start: main stream from ``main_ckpt`` (whole model), aux stream from…, SegmentationTrainer that builds the two-stream model and warm-starts it., arm_name() (+19 more)

### Community 8 - "Community 8"
Cohesion: 0.10
Nodes (26): Instance, create_progress_pountclouds(), update_classification(), DeprojectionTask, FrameIntrinsics, Instance, parse_pose(), Utility structures and helper functions for LiDAR frame generation, including… (+18 more)

### Community 9 - "Community 9"
Cohesion: 0.08
Nodes (32): III arm (intensity-only input), IRI / IRG early-stack channel arms, MIDIR fusion arm (zero-init additive mid fusion, intensity+range), MIDRR control arm (duplicated range mid fusion), RRR arm (range-only input), Late fusion (WBF / NMS) of intensity and range models, Paired bootstrap evaluation via fuse_eval.py, Fusion results yolo11m-seg @ 640 (+24 more)

### Community 10 - "Community 10"
Cohesion: 0.10
Nodes (30): build(), conditions(), infer_modality(), main(), per_class(), primary_rows(), provenance(), pval() (+22 more)

### Community 11 - "Community 11"
Cohesion: 0.07
Nodes (32): Fusion research brief (fusion.md), 2DPASS cross-modal distillation, CMX cross-modal fusion, DFormerv2 geometry self-attention, HSV augmentation remixes packed channels, OGM-GE gradient modulation, ProbEn probabilistic ensembling, Fusion SOTA review (fusion_sota.md) (+24 more)

### Community 12 - "Community 12"
Cohesion: 0.07
Nodes (17): Proto26P2, Module, Tensor, Stride-2 prototypes fed from P2 for the YOLO26 ``Segment26`` head…, Wrap a stock ``Proto26`` ``base``; ``c_p2`` is the channel width of the P2…, As ``Proto26.fuse``: the semantic branch is training-only., P2SegModel, P2SegTrainer (+9 more)

### Community 13 - "Community 13"
Cohesion: 0.23
Nodes (28): Shared baseline Ultralytics hyperparameters, data/data.yaml dataset (intensity_filtered), data/data_range_filtered.yaml dataset, YOLO11-seg family, YOLO26-seg family, YOLOv8-seg family, Intensity-filtered LiDAR range-image modality, Range-filtered LiDAR range-image modality (+20 more)

### Community 14 - "Community 14"
Cohesion: 0.12
Nodes (26): batched_frame_randomizer(), randomize_frames(), High‑level frame generation pipeline for LiDAR data. This module provides the…, Pertubates position and orientation and calls tranform_and_project from each…, Core pipeline to transform a point cloud using a pose, project it to a range…, Batched version of frame randomizer. Saves time when working with huge…, save_images(), transform_and_project() (+18 more)

### Community 15 - "Community 15"
Cohesion: 0.13
Nodes (23): Flag, calculate_sampling_points(), generate_tasks(), label_pointcloud(), main(), pipelineenum, frame_randomizer(), Entry to randomize_frames, deals with cropping before calling randomize_frames.… (+15 more)

### Community 16 - "Community 16"
Cohesion: 0.13
Nodes (21): ap_by_iou(), best_iou(), curves(), figures(), gt_px(), main(), native_gt(), objects_pair() (+13 more)

### Community 17 - "Community 17"
Cohesion: 0.13
Nodes (22): dtype, memmap, Read a .laz or .las file in chunks and return an Nx8 array holding: x, y, z,…, read_laz_file_chunked(), _build_dtype(), _chunk_to_recarray(), _fill_array(), iter_las_chunks() (+14 more)

### Community 18 - "Community 18"
Cohesion: 0.14
Nodes (19): lidar_processing A modular LiDAR processing toolkit for: - Reading LAS/LAZ…, encode_mask(), generate_coco(), generate_coco_annotation(), get_bbox_from_mask(), Encode binary mask using COCO RLE., Compute bounding box [x,y,w,h] from binary mask., write_coco_json() (+11 more)

### Community 19 - "Community 19"
Cohesion: 0.16
Nodes (20): The drive an indexed image was captured on, e.g. 'alakylantie/isko-university'.…, source_route(), build_rows(), fetch_roboflow(), index_archive(), load_class_names(), main(), Counter (+12 more)

### Community 20 - "Community 20"
Cohesion: 0.17
Nodes (14): Input/output utilities for LiDAR datasets, including LAS/LAZ parsing,…, Read a trajectory file formatted as: timestamp unused y x z roll pitch yaw The…, Save a range/intensity/RGB image and optionally embed minimal GPS EXIF.…, read_trajectory_file(), save_image(), ETRSTM35FINxy_to_WGS84lalo(), nmea_to_decimal(), parse_gga() (+6 more)

### Community 21 - "Community 21"
Cohesion: 0.15
Nodes (17): build_label_index(), build_roboflow_label_index(), copy_sample(), needs_rgb_conversion(), polygonize_boxes(), Path, True if this image is not already an 8-bit, 3-channel file., Write source as an 8-bit RGB PNG, pixel-for-pixel as the trainer loads it.… (+9 more)

### Community 22 - "Community 22"
Cohesion: 0.26
Nodes (15): encode(), fit_encoding(), _gradient(), link_labels(), main(), ndarray, Point ``<layout>/<split>/labels`` at the released labels instead of copying…, One ``<layout>/data.yaml`` per layout; ``nc`` and ``names`` come from the… (+7 more)

### Community 23 - "Community 23"
Cohesion: 0.17
Nodes (15): Request, last_annotation_change(), prepared_image_names(), project_image_names(), Send one Roboflow REST request, retrying the failures worth retrying. The API…, GET one Roboflow REST endpoint and return the decoded JSON., POST one Roboflow REST endpoint and return the decoded JSON., Every image in the project as {id: filename}. A single pagination pass is not… (+7 more)

### Community 24 - "Community 24"
Cohesion: 0.16
Nodes (16): add_image_size_figure(), add_sample_montage(), add_validation_figure(), calc_stats(), class_name(), generate_figures(), _load_intensity_display(), TAO's 'image size' graph: resolution mix plus width/height spread. (+8 more)

### Community 25 - "Community 25"
Cohesion: 0.16
Nodes (14): analyze_image_properties(), _aspect_label(), build_report(), check_modality_mirrors(), list_images(), list_labels(), _mode_color_space(), Verify the two modalities still hold the same frames and the same labels. The… (+6 more)

### Community 26 - "Community 26"
Cohesion: 0.16
Nodes (16): _apply_paper_style(), _apply_style(), class_color(), generate_paper_figures(), paper_fig_instance_shape(), paper_fig_mask_area_ecdf(), paper_fig_sample_frames(), _polygon_mask() (+8 more)

### Community 27 - "Community 27"
Cohesion: 0.19
Nodes (14): _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml(), main(), _md_table(), Load class names from data.yaml. (+6 more)

### Community 28 - "Community 28"
Cohesion: 0.20
Nodes (12): crop_points_by_distance(), Transformation utilities for LiDAR point clouds, including pose-based…, Transform 3D points from global/world coordinates into the local sensor…, transform_points(), PoleDetectionTask, ndarray, Generate range image poses around poles detected along a trajectory. This…, Run pole detection along a vehicle trajectory. The trajectory is sampled into… (+4 more)

### Community 29 - "Community 29"
Cohesion: 0.18
Nodes (14): fetch_project_state(), generate_roboflow_version(), project_stamp(), Rewrite (or append) KEY=value in .env, leaving every other line alone., Roboflow's epoch 'updated' field as a comparable, readable UTC stamp., polesight/polesight-7kgwj/9' -> 9., Return (project image count, last-modified epoch, newest version metadata).…, Say why this version cannot represent the project, or None if it can. Nothing… (+6 more)

### Community 30 - "Community 30"
Cohesion: 0.24
Nodes (11): expand_cluster(), expand_labels(), load_config(), Remove 3D spatial outliers using nearest-neighbor distances. Parameters…, Perform 1D distance-based filtering to select the closest dense cluster.…, Iteratively expand a cluster using fixed-radius KD-tree queries. Parameters…, Cluster candidate points using DBSCAN and return one cluster. Parameters…, register_step() (+3 more)

### Community 31 - "Community 31"
Cohesion: 0.20
Nodes (11): Namespace, load_class_names(), main(), parse_args(), Recreate the generated split directories unless this is a dry run., Read class names from a Roboflow data.yaml list or mapping., Regenerate data/data.yaml from the export's class names + .env config., Keep unmatched labels for inspection, replacing leftovers from the last run.… (+3 more)

### Community 32 - "Community 32"
Cohesion: 0.18
Nodes (11): yolo11l-seg training args (intensity_filtered), yolo11m-seg training args (intensity_filtered), yolo11n-seg training args (intensity_filtered), yolo11s-seg training args (intensity_filtered), yolo11x-seg training args (intensity_filtered), yolo26l-seg training args (intensity_filtered), yolo26m-seg training args (intensity_filtered), yolo26n-seg training args (intensity_filtered) (+3 more)

### Community 33 - "Community 33"
Cohesion: 0.24
Nodes (11): class_counts(), describe_tags(), _deviation_delta(), Counter, Render one label's class counts as "light_pole x2; fence_pole x1"., Log every label whose image was not found, together with its tags. A bare count…, Return the number of instances of each class in one YOLO label file., Increase in normalized squared deviation after adding a sample. (+3 more)

### Community 34 - "Community 34"
Cohesion: 0.24
Nodes (10): download_from_roboflow(), download_roboflow_export(), load_env(), load_roboflow_config(), Parse a simple KEY=VALUE environment file without another dependency., Roboflow export coordinates, read from .env with sane fallbacks., Download or reuse the raw YOLO export for one version., Resolve the Roboflow version for this run and download its export. (+2 more)

### Community 35 - "Community 35"
Cohesion: 0.44
Nodes (6): f16(), f17(), k16(), r(), run(), score.sh script

### Community 36 - "Community 36"
Cohesion: 0.31
Nodes (9): Training Curves Figure (Stage 1 and Stage 2), III variant (intensity-only, lowest ~7.5 points), IRG fused channel variant (best, ~11.5 points), IRI fused channel variant (~9.8 points), MIDIR mid-fusion fine-tune (peaks ~11.6, ends ~11.2), MIDRR mid-fusion fine-tune (~10.8 end, noisier), RRR variant (range-only, ~10 points), Stage 1: validation mask mAP50-95 over 100 epochs (+1 more)

### Community 37 - "Community 37"
Cohesion: 0.46
Nodes (7): dataset_view(), evaluate(), main(), model_class(), Path, Train an RF-DETR-Seg model on the packed PoleSight frames and score it with the…, RF-DETR's COCO layout over the existing packed images and COCO ground truth (no…

### Community 38 - "Community 38"
Cohesion: 0.25
Nodes (8): parse_label_file(), _polygon_centroid(), Pick sample images that together cover as many classes as possible, preferring…, Signed polygon area (normalized units) via the shoelace formula., Area centroid of a polygon; falls back to the vertex mean when degenerate., Parse one YOLO label file into instances plus any per-row issues found. An even…, _select_sample_images(), _shoelace()

### Community 39 - "Community 39"
Cohesion: 0.32
Nodes (7): clean_log(), main(), Path, Assemble a publishable results tree from a train.py sweep directory. A sweep…, Absolute sweep paths -> repository-relative published paths., Collapse progress bars to their finished frame. Ultralytics redraws each bar…, rewrite()

### Community 40 - "Community 40"
Cohesion: 0.48
Nodes (6): frames(), link(), main(), Path, Route-grouped cross-validation folds over all 1,088 PoleSight frames (ROADMAP…, role()

### Community 41 - "Community 41"
Cohesion: 0.52
Nodes (7): Mask AP gain over range-only by IoU threshold (figure), Early fusion IRG (+2.1 AP at IoU 0.5, gains shrink at high IoU), Finding: fusion gains concentrate at loose IoU thresholds and vanish near 0.8-0.95, Intensity-only model (-3.7 AP at IoU 0.5, converges to range-only at high IoU), Late fusion WBF I+R (+1.3 at IoU 0.5, slightly negative at high IoU), Mid-level fusion I+R (best at low IoU, +2.6 AP at IoU 0.5), Range-only baseline (delta zero reference)

### Community 42 - "Community 42"
Cohesion: 0.33
Nodes (7): Recall by native mask area figure (IoU>=0.5, conf>=0.25), early IRG fusion, Finding: recall is low for small masks (0-40 px2, ~12-19%) and rises with size (~47-55% at >=160); mid I+R best on smallest bin, R only/early IRG best on largest; I only weakest, I only (intensity) model, late WBF I+R fusion, mid I+R fusion, R only (range) model

### Community 43 - "Community 43"
Cohesion: 0.47
Nodes (6): Scoring Grid Figure: Mask mAP50-95 under two scoring grids, Default imgsz/4 mask scoring grid, Finding: coarse imgsz/4 grid inflates mask mAP by roughly 4-6 points for thin objects, Full letterbox resolution mask scoring, Fusion channel variants III, RRR, IRI, IRG, MIDIR, MIDRR, Mask mAP50-95 (seed mean)

### Community 44 - "Community 44"
Cohesion: 0.33
Nodes (3): Instance, One annotated object, with geometry derived from its polygon extent., Polygon area / bounding-box area — how tightly the mask fits its box.

### Community 45 - "Community 45"
Cohesion: 0.60
Nodes (5): Complementarity figure: which test objects two single models find, I + I control (two intensity models): 27% both, 5% first only, 5% second only, 63% neither, I + R pair (intensity model + range model): 26% both, 6% first only, 11% second only, 57% neither, Intensity/range modality complementarity, R + R control (two range models): 32% both, 5% first only, 5% second only, 58% neither

### Community 46 - "Community 46"
Cohesion: 0.50
Nodes (3): MODEL, env.sh script, WANDB_MODE

### Community 47 - "Community 47"
Cohesion: 0.50
Nodes (4): build_image_index(), is_source_image(), True for an image this dataset is allowed to take pixels from. See the…, Recursively index source images, failing on ambiguous duplicate stems.

### Community 48 - "Community 48"
Cohesion: 0.67
Nodes (3): train_default.yaml stock-defaults sweep, No-hyperparameters stock-defaults design, train_range_filtered.yaml sweep

## Knowledge Gaps
- **64 isolated node(s):** `MODEL`, `env.sh script`, `WANDB_MODE`, `run_stage1.sh script`, `run_stage2.sh script` (+59 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 430 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **19 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `best()` connect `Community 7` to `Community 1`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Why does `_run()` connect `Community 1` to `Community 7`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **What connects `MODEL`, `env.sh script`, `WANDB_MODE` to the rest of the system?**
  _64 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.05878084179970972 - nodes in this community are weakly interconnected._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.06711915535444947 - nodes in this community are weakly interconnected._
- **Should `Community 2` be split into smaller, more focused modules?**
  _Cohesion score 0.057624113475177305 - nodes in this community are weakly interconnected._
- **Should `Community 3` be split into smaller, more focused modules?**
  _Cohesion score 0.07123034227567067 - nodes in this community are weakly interconnected._