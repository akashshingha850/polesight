# Graph Report - polesight  (2026-10-17)

## Corpus Check
- 187 files · ~170,377 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 833 nodes · 1456 edges · 62 communities (55 shown, 6 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 67 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Training & eval scripts
- Two-stream fusion model
- RangeGen frame generation
- Modality comparison script
- Fused evaluator (fuse_eval)
- Fusion analysis (analyze.py)
- Baseline YOLO hyperparameters
- RangeGen main pipeline
- Extra analysis and figures
- LAS/LAZ chunked reader
- LiDAR I/O utilities
- Roboflow image indexing
- RangeGen README concepts
- Deprojection utilities
- Dataset sample copying
- Fusion data builder
- Roboflow API client
- Dataset figures
- Image property analysis
- Paper figure styling
- Dataset report generator
- Research report and plan
- Pole detection deprojection
- Roboflow version sync
- Published baselines
- Fusion arms and stats
- Fusion literature notes
- Range image projection
- Label expansion
- Dataset prepare CLI
- GPS/NMEA coordinates
- Intensity run args
- Class count stats
- Fusion research briefs
- Roboflow download
- Fusion module upgrades
- Range-view architectures
- Training curves figure
- Mask head fix
- Scoring grid and oracles
- Label polygon parsing
- Publish results
- Resolution bottleneck
- Method ladder and dual_stream
- AMP NaN divergence
- AP by IoU finding
- Recall by size figure
- COCO writer
- Foundation-model refiners
- Boundary IoU and Transfiner
- Scoring grid figure
- Instance polygon geometry
- Complementarity figure
- Env config
- Source image index
- Model comparison script
- EXIF reader
- YOLO26 vs YOLO11
- Stage 1 runner
- Stage 2 runner
- RangeGen

## God Nodes (most connected - your core abstractions)
1. `Shared baseline Ultralytics hyperparameters` - 20 edges
2. `build_report()` - 16 edges
3. `Range-filtered LiDAR range-image modality` - 16 edges
4. `data/data_range_filtered.yaml dataset` - 16 edges
5. `main()` - 15 edges
6. `FrameIntrinsics` - 13 edges
7. `Pose` - 13 edges
8. `generate_figures()` - 13 edges
9. `Literature review: fix resolution first, stack channels early` - 13 edges
10. `Fusion SOTA review (fusion_sota.md)` - 12 edges

## Surprising Connections (you probably didn't know these)
- `GeminiFusion (co-located pixel-wise fusion)` --semantically_similar_to--> `MIDIR fusion arm (zero-init additive mid fusion, intensity+range)`  [INFERRED] [semantically similar]
  research_notes/Advanced pole segmentation methods/cross_modal_fusion_modules.md → fusion/results/results_yolo11m-seg_640.md
- `range_filtered modality` --semantically_similar_to--> `RRR arm (range-only input)`  [INFERRED] [semantically similar]
  results/result.md → fusion/results/results_yolo11m-seg_640.md
- `intensity_filtered modality` --semantically_similar_to--> `III arm (intensity-only input)`  [INFERRED] [semantically similar]
  results/result.md → fusion/results/results_yolo11m-seg_640.md
- `Box mAP ~3x mask mAP gap` --semantically_similar_to--> `TTPLA power-line dataset / YOLACT analogue`  [INFERRED] [semantically similar]
  reports/Advanced pole segmentation methods.md → research_notes/Advanced pole segmentation methods/thin_object_instance_segmentation.md
- `RangeSAM (SAM2 on range view)` --semantically_similar_to--> `Stride-preserving stem (FMVNet 1x1 stride-1)`  [INFERRED] [semantically similar]
  research_notes/Advanced pole segmentation methods/foundation_models.md → reports/Advanced pole segmentation methods.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Fusion arm ladder (III, RRR, IRI, IRG, late, MIDIR, MIDRR)** — fusion_readme_arm_iii_rrr, fusion_readme_arm_iri, fusion_readme_arm_irg, fusion_readme_late_wbf_nms, fusion_readme_midir_two_stream, fusion_readme_midrr_control [EXTRACTED 0.95]
- **Mask quality levers (native scoring, resolution/mask_ratio, Dice loss)** — fusion_readme_native_mask_scoring, fusion_readme_resolution_mask_ratio_grid, fusion_readme_dice_mask_loss, fusion_readme_gt_mask_oracle [EXTRACTED 0.95]
- **Research notes feeding the literature review** — fusion_docs_research_notes_fusion_architectures_note, fusion_docs_research_notes_fusion_training_strategies_note, fusion_docs_research_notes_laser_scanning_raster_fusion_note, fusion_docs_research_notes_lidar_as_camera_2d_note, fusion_docs_research_notes_range_view_channel_ablations_note, fusion_docs_research_notes_thin_small_objects_note [INFERRED 0.85]
- **Ranked mask-quality improvement experiments** — native_resolution_anisotropic_input, oracle_box_mask_test, finer_mask_head_and_loss, sam_box_prompted_refiner, range_view_pole_copy_paste, stride_preserving_stem [EXTRACTED 1.00]
- **Fusion arms and controls evaluated at 640 px** — fusion_arm_iii, fusion_arm_rrr, fusion_arm_iri, fusion_arm_midir, fusion_arm_midrr, fusion_late_fusion_wbf_nms [EXTRACTED 1.00]
- **Range-view segmentation architectures benchmarked on pole classes** — cenet, fmvnet, rangeformer, rangevit, maskrange, frnet, rangenet_plus_plus [EXTRACTED 1.00]
- **Range-filtered baseline runs** — results_results_range_filtered_yolo11l_seg_args_run, results_results_range_filtered_yolo11m_seg_args_run, results_results_range_filtered_yolo11n_seg_args_run, results_results_range_filtered_yolo11s_seg_args_run, results_results_range_filtered_yolo11x_seg_args_run, results_results_range_filtered_yolo26l_seg_args_run, results_results_range_filtered_yolo26m_seg_args_run, results_results_range_filtered_yolo26n_seg_args_run, results_results_range_filtered_yolo26s_seg_args_run, results_results_range_filtered_yolo26x_seg_args_run, results_results_range_filtered_yolov8l_seg_args_run, results_results_range_filtered_yolov8m_seg_args_run, results_results_range_filtered_yolov8n_seg_args_run, results_results_range_filtered_yolov8s_seg_args_run, results_results_range_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Intensity-filtered baseline runs** — results_intesity_filtered_yolov8l_seg_args_run, results_intesity_filtered_yolov8m_seg_args_run, results_intesity_filtered_yolov8n_seg_args_run, results_intesity_filtered_yolov8s_seg_args_run, results_intesity_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Fusion strategies compared against range-only baseline** — fusion_results_figures_ap_by_iou_mid_fusion_ir, fusion_results_figures_ap_by_iou_early_irg_fusion, fusion_results_figures_ap_by_iou_late_wbf_ir_fusion, fusion_results_figures_ap_by_iou_intensity_only, fusion_results_figures_ap_by_iou_range_only_baseline [EXTRACTED 1.00]
- **Mixed-modality pair compared against same-modality controls** — fusion_results_figures_complementarity_ir_pair, fusion_results_figures_complementarity_rr_control, fusion_results_figures_complementarity_ii_control [EXTRACTED 1.00]
- **Intensity/range fusion strategies compared by recall** — fusion_results_figures_recall_by_size_i_only, fusion_results_figures_recall_by_size_r_only, fusion_results_figures_recall_by_size_early_irg, fusion_results_figures_recall_by_size_late_wbf, fusion_results_figures_recall_by_size_mid_ir [EXTRACTED 1.00]
- **Mask mAP comparison of two scoring grids across fusion variants** — fusion_results_figures_scoring_grid_default_imgsz4_grid, fusion_results_figures_scoring_grid_full_letterbox_resolution, fusion_results_figures_scoring_grid_fusion_variants, fusion_results_figures_scoring_grid_mask_map50_95 [EXTRACTED 1.00]
- **Stage 1 input channel encoding comparison (III, RRR, IRI, IRG)** — fusion_results_figures_training_curves_iii, fusion_results_figures_training_curves_rrr, fusion_results_figures_training_curves_iri, fusion_results_figures_training_curves_irg [EXTRACTED 1.00]

## Communities (62 total, 6 thin omitted)

### Community 0 - "Training & eval scripts"
Cohesion: 0.07
Nodes (49): Exception, _dataset_summary(), _environment(), _eval_checkpoint(), eval_existing(), _find_checkpoint(), _is_oom(), load_config() (+41 more)

### Community 1 - "Two-stream fusion model"
Cohesion: 0.08
Nodes (25): DualStreamSegModel, DualStreamTrainer, Mid-level fusion: a two-stream YOLO11-seg (fusion_sota.md, Tier 3, fusion…, Warm-start: main stream from ``main_ckpt`` (whole model), aux stream from…, SegmentationTrainer that builds the two-stream model and warm-starts it., Optional Dice term for the YOLO-seg instance-mask loss. Ultralytics'…, Dice term in mask loss (+0.65 / +1.17), mask_loss.py Dice mask loss (+17 more)

### Community 2 - "RangeGen frame generation"
Cohesion: 0.12
Nodes (29): lidar_processing A modular LiDAR processing toolkit for: - Reading LAS/LAZ…, batched_frame_randomizer(), frame_randomizer(), randomize_frames(), High‑level frame generation pipeline for LiDAR data. This module provides the…, Entry to randomize_frames, deals with cropping before calling randomize_frames.…, Pertubates position and orientation and calls tranform_and_project from each…, Core pipeline to transform a point cloud using a pose, project it to a range… (+21 more)

### Community 3 - "Modality comparison script"
Cohesion: 0.10
Nodes (30): build(), conditions(), infer_modality(), main(), per_class(), primary_rows(), provenance(), pval() (+22 more)

### Community 4 - "Fused evaluator (fuse_eval)"
Cohesion: 0.11
Nodes (28): _box_iou_np(), _box_masks(), evaluate(), FusedValidator, _gt_native(), main(), _mask_probs(), _native_logits() (+20 more)

### Community 5 - "Fusion analysis (analyze.py)"
Cohesion: 0.12
Nodes (28): best_pt(), boot_idx(), boot_scores(), cached(), delta_ci(), main(), ms(), pair() (+20 more)

### Community 6 - "Baseline YOLO hyperparameters"
Cohesion: 0.23
Nodes (28): Shared baseline Ultralytics hyperparameters, data/data.yaml dataset (intensity_filtered), data/data_range_filtered.yaml dataset, YOLO11-seg family, YOLO26-seg family, YOLOv8-seg family, Intensity-filtered LiDAR range-image modality, Range-filtered LiDAR range-image modality (+20 more)

### Community 7 - "RangeGen main pipeline"
Cohesion: 0.14
Nodes (22): Flag, calculate_sampling_points(), generate_tasks(), label_pointcloud(), main(), pipelineenum, write_coco_json(), load_pointcloud() (+14 more)

### Community 8 - "Extra analysis and figures"
Cohesion: 0.13
Nodes (21): ap_by_iou(), best_iou(), curves(), figures(), gt_px(), main(), native_gt(), objects_pair() (+13 more)

### Community 9 - "LAS/LAZ chunked reader"
Cohesion: 0.13
Nodes (22): dtype, memmap, Read a .laz or .las file in chunks and return an Nx8 array holding: x, y, z,…, read_laz_file_chunked(), _build_dtype(), _chunk_to_recarray(), _fill_array(), iter_las_chunks() (+14 more)

### Community 10 - "LiDAR I/O utilities"
Cohesion: 0.13
Nodes (20): Instance, create_progress_pountclouds(), Input/output utilities for LiDAR datasets, including LAS/LAZ parsing,…, Read a trajectory file formatted as: timestamp unused y x z roll pitch yaw The…, Save a range/intensity/RGB image and optionally embed minimal GPS EXIF.…, Read a .laz or .las file and return a memory‑mapped Nx8 array holding: x, y, z,…, read_laz_file(), read_trajectory_file() (+12 more)

### Community 11 - "Roboflow image indexing"
Cohesion: 0.16
Nodes (20): The drive an indexed image was captured on, e.g. 'alakylantie/isko-university'.…, source_route(), build_rows(), fetch_roboflow(), index_archive(), load_class_names(), main(), Counter (+12 more)

### Community 12 - "RangeGen README concepts"
Cohesion: 0.13
Nodes (19): COCO annotation generation and label expansion, Frame generation pipelines (random, trajectory, poles, coco, detected), LAS/LAZ point clouds and trajectory input, Pose perturbation augmentation, RangeImageGenerator README, rangegen requirements.txt, Spherical range projection (KITTI/RangeNet++ style), HSV mode mapping (A=hue, B=saturation, V=average) (+11 more)

### Community 13 - "Deprojection utilities"
Cohesion: 0.16
Nodes (12): DeprojectionTask, FrameIntrinsics, Instance, MemmapMetadata, parse_pose(), Utility structures and helper functions for LiDAR frame generation, including…, Spherical LiDAR range image parameters., Task passed to a deprojection worker. (+4 more)

### Community 14 - "Dataset sample copying"
Cohesion: 0.15
Nodes (17): build_label_index(), build_roboflow_label_index(), copy_sample(), needs_rgb_conversion(), polygonize_boxes(), Path, True if this image is not already an 8-bit, 3-channel file., Write source as an 8-bit RGB PNG, pixel-for-pixel as the trainer loads it.… (+9 more)

### Community 15 - "Fusion data builder"
Cohesion: 0.26
Nodes (15): encode(), fit_encoding(), _gradient(), link_labels(), main(), ndarray, Point ``<layout>/<split>/labels`` at the released labels instead of copying…, One ``<layout>/data.yaml`` per layout; ``nc`` and ``names`` come from the… (+7 more)

### Community 16 - "Roboflow API client"
Cohesion: 0.17
Nodes (15): Request, last_annotation_change(), prepared_image_names(), project_image_names(), Send one Roboflow REST request, retrying the failures worth retrying. The API…, GET one Roboflow REST endpoint and return the decoded JSON., POST one Roboflow REST endpoint and return the decoded JSON., Every image in the project as {id: filename}. A single pagination pass is not… (+7 more)

### Community 17 - "Dataset figures"
Cohesion: 0.16
Nodes (16): add_image_size_figure(), add_sample_montage(), add_validation_figure(), calc_stats(), class_name(), generate_figures(), _load_intensity_display(), TAO's 'image size' graph: resolution mix plus width/height spread. (+8 more)

### Community 18 - "Image property analysis"
Cohesion: 0.16
Nodes (14): analyze_image_properties(), _aspect_label(), build_report(), check_modality_mirrors(), list_images(), list_labels(), _mode_color_space(), Verify the two modalities still hold the same frames and the same labels. The… (+6 more)

### Community 19 - "Paper figure styling"
Cohesion: 0.16
Nodes (16): _apply_paper_style(), _apply_style(), class_color(), generate_paper_figures(), paper_fig_instance_shape(), paper_fig_mask_area_ecdf(), paper_fig_sample_frames(), _polygon_mask() (+8 more)

### Community 20 - "Dataset report generator"
Cohesion: 0.19
Nodes (14): _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml(), main(), _md_table(), Load class names from data.yaml. (+6 more)

### Community 21 - "Research report and plan"
Cohesion: 0.18
Nodes (14): Classical MLS pole-like object pipelines (Ordonez et al.), Lift-and-refine 3D post-processing, Panoptic segmentation review for mobile mapping point clouds, Native/anisotropic resolution (imgsz 1024 rect, mask_ratio 1-2), Oracle-box mask test, Range-view pole copy-paste (Weighted Paste Drop style), RangeNet++, Ranked PoleSight experiment plan (+6 more)

### Community 22 - "Pole detection deprojection"
Cohesion: 0.19
Nodes (13): crop_points_by_distance(), decode_segmentation(), deprojection_worker(), Decode COCO-style segmentation into a binary mask. Parameters ----------…, Perform deprojection and clustering for all annotations in an image. Parameters…, PoleDetectionTask, ndarray, Generate range image poses around poles detected along a trajectory. This… (+5 more)

### Community 23 - "Roboflow version sync"
Cohesion: 0.18
Nodes (14): fetch_project_state(), generate_roboflow_version(), project_stamp(), Rewrite (or append) KEY=value in .env, leaving every other line alone., Roboflow's epoch 'updated' field as a comparable, readable UTC stamp., polesight/polesight-7kgwj/9' -> 9., Return (project image count, last-modified epoch, newest version metadata).…, Say why this version cannot represent the project, or None if it can. Nothing… (+6 more)

### Community 24 - "Published baselines"
Cohesion: 0.19
Nodes (13): train_default.yaml stock-defaults sweep, No-hyperparameters stock-defaults design, train_range_filtered.yaml sweep, fence_pole / route vt7 confound, Single-modality controls III and RRR, fence_pole intensity advantage, Fifteen published YOLO baselines (v8/11/26 n-x), intensity_filtered modality (+5 more)

### Community 25 - "Fusion arms and stats"
Cohesion: 0.21
Nodes (13): III arm (intensity-only input), IRI / IRG early-stack channel arms, MIDIR fusion arm (zero-init additive mid fusion, intensity+range), MIDRR control arm (duplicated range mid fusion), RRR arm (range-only input), Late fusion (WBF / NMS) of intensity and range models, Paired bootstrap evaluation via fuse_eval.py, Fusion results yolo11m-seg @ 640 (+5 more)

### Community 26 - "Fusion literature notes"
Cohesion: 0.15
Nodes (13): OGM-GE gradient modulation, Casado-Coscolla Ouster 1024x128 YOLOv8-seg, 16-bit to 8-bit encoding as a factor, Literature review: fix resolution first, stack channels early, Modality dropout, Validity mask channel, Note: fusion architectures, Modality imbalance methods hurt when one modality dominates (+5 more)

### Community 27 - "Range image projection"
Cohesion: 0.21
Nodes (12): save_images(), filter_invalid_points(), proj_class_from_idx(), proj_color_from_idx(), proj_intensity_from_idx(), proj_range_from_idx(), Range image projection utilities for LiDAR point clouds. This module provides:…, Reconstruct projected range image from proj_idx. (+4 more)

### Community 28 - "Label expansion"
Cohesion: 0.24
Nodes (11): expand_cluster(), expand_labels(), load_config(), Remove 3D spatial outliers using nearest-neighbor distances. Parameters…, Perform 1D distance-based filtering to select the closest dense cluster.…, Iteratively expand a cluster using fixed-radius KD-tree queries. Parameters…, Cluster candidate points using DBSCAN and return one cluster. Parameters…, register_step() (+3 more)

### Community 29 - "Dataset prepare CLI"
Cohesion: 0.20
Nodes (11): Namespace, load_class_names(), main(), parse_args(), Recreate the generated split directories unless this is a dry run., Read class names from a Roboflow data.yaml list or mapping., Regenerate data/data.yaml from the export's class names + .env config., Keep unmatched labels for inspection, replacing leftovers from the last run.… (+3 more)

### Community 30 - "GPS/NMEA coordinates"
Cohesion: 0.25
Nodes (7): nmea_to_decimal(), parse_gga(), Created on Fri Aug 27 12:36:32 2021 @author: timo, WGS84lalo_to_ETRSTM35FINxy(), dm_to_dd(), parse_nmea_file(), Convert NMEA degree-minute format to decimal degrees.

### Community 31 - "Intensity run args"
Cohesion: 0.18
Nodes (11): yolo11l-seg training args (intensity_filtered), yolo11m-seg training args (intensity_filtered), yolo11n-seg training args (intensity_filtered), yolo11s-seg training args (intensity_filtered), yolo11x-seg training args (intensity_filtered), yolo26l-seg training args (intensity_filtered), yolo26m-seg training args (intensity_filtered), yolo26n-seg training args (intensity_filtered) (+3 more)

### Community 32 - "Class count stats"
Cohesion: 0.24
Nodes (11): class_counts(), describe_tags(), _deviation_delta(), Counter, Render one label's class counts as "light_pole x2; fence_pole x1"., Log every label whose image was not found, together with its tags. A bare count…, Return the number of instances of each class in one YOLO label file., Increase in normalized squared deviation after adding a sample. (+3 more)

### Community 33 - "Fusion research briefs"
Cohesion: 0.22
Nodes (10): Fusion second-pass analysis (ANALYSIS.md), Fusion research brief (fusion.md), 2DPASS cross-modal distillation, CMX cross-modal fusion, Fusion SOTA review (fusion_sota.md), SuperYOLO, Ultralytics N-channel stem not transferred, Weighted Boxes Fusion (+2 more)

### Community 34 - "Roboflow download"
Cohesion: 0.24
Nodes (10): download_from_roboflow(), download_roboflow_export(), load_env(), load_roboflow_config(), Parse a simple KEY=VALUE environment file without another dependency., Roboflow export coordinates, read from .env with sane fallbacks., Download or reuse the raw YOLO export for one version., Resolve the Roboflow version for this run and download its export. (+2 more)

### Community 35 - "Fusion module upgrades"
Cohesion: 0.25
Nodes (9): Per-modality auxiliary heads (RSC-MD, MO R-CNN), C2Former (inter-modality cross-attention), CMX (FRM + FFM cross-modal fusion), Fusion upgrade (concat/CBAM/GeminiFusion/adapters/aux heads), DPLNet (prompt-based frozen-encoder fusion), GeminiFusion (co-located pixel-wise fusion), IAM (RGB-D instance segmentation fusion), Notes: cross-modal fusion modules (+1 more)

### Community 36 - "Range-view architectures"
Cohesion: 0.28
Nodes (9): CENet (stride-1 stem range-view segmenter), FMVNet, FRNet (frustum-range network), MaskRange, RangeFormer (RangeAug, RangePost), RangeSAM (SAM2 on range view), RangeViT, Notes: range-view architectures and training (+1 more)

### Community 37 - "Training curves figure"
Cohesion: 0.31
Nodes (9): Training Curves Figure (Stage 1 and Stage 2), III variant (intensity-only, lowest ~7.5 points), IRG fused channel variant (best, ~11.5 points), IRI fused channel variant (~9.8 points), MIDIR mid-fusion fine-tune (peaks ~11.6, ends ~11.2), MIDRR mid-fusion fine-tune (~10.8 end, noisier), RRR variant (range-only, ~10 points), Stage 1: validation mask mAP50-95 over 100 epochs (+1 more)

### Community 38 - "Mask head fix"
Cohesion: 0.39
Nodes (8): Boundary IoU and mask-quality heads (PointRend, BMask, RefineMask, Transfiner), Box mAP ~3x mask mAP gap, Finer prototype head with Dice/Lovasz/boundary loss, Report: Fix the mask head before fusing harder, Notes: thin-object instance segmentation, Topology/boundary losses (clDice, Skeleton Recall, Boundary loss), TTPLA power-line dataset / YOLACT analogue, Ultralytics box-cropped BCE mask loss

### Community 39 - "Scoring grid and oracles"
Cohesion: 0.25
Nodes (8): Coarse 168x24 scoring grid problem, I+R complementarity oracle (42.9% vs 41.9%), fuse_eval.py unified per-image scorer, GT-mask oracle (mask head ceiling), Late fusion WBF / NMS with mask-probability averaging, Native-resolution mask scoring, Oracle results yolo26m-seg, Resolution grid yolo11m-seg

### Community 40 - "Label polygon parsing"
Cohesion: 0.25
Nodes (8): parse_label_file(), _polygon_centroid(), Pick sample images that together cover as many classes as possible, preferring…, Signed polygon area (normalized units) via the shoelace formula., Area centroid of a polygon; falls back to the vertex mean when degenerate., Parse one YOLO label file into instances plus any per-row issues found. An even…, _select_sample_images(), _shoelace()

### Community 41 - "Publish results"
Cohesion: 0.32
Nodes (7): clean_log(), main(), Path, Assemble a publishable results tree from a train.py sweep directory. A sweep…, Absolute sweep paths -> repository-relative published paths., Collapse progress bars to their finished frame. Ultralytics redraws each bar…, rewrite()

### Community 42 - "Resolution bottleneck"
Cohesion: 0.29
Nodes (7): Resolution is the bottleneck, not modality, SAHI slicing aided inference, Resolution outweighs fusion operator, Note: thin and small objects, NWD Normalized Gaussian Wasserstein Distance, Resolution x mask_ratio grid (1024 / mr2 best), Resolution grid yolo26m-seg

### Community 43 - "Method ladder and dual_stream"
Cohesion: 0.29
Nodes (7): DFormerv2 geometry self-attention, Tier 0-5 candidate method ladder, Small data favours early/late over multi-stage mid fusion, dual_stream.py two-stream model and trainer, MIDIR two-stream mid fusion, MIDRR capacity control (range in both streams), Zero-initialised 1x1 fusion at P3-P5, warm-started

### Community 44 - "AMP NaN divergence"
Cohesion: 0.29
Nodes (7): HSV augmentation remixes packed channels, AMP NaN divergence (IRG yolo26 seed 2, MIDIR 1024), IRG early fusion [I,R,dlogR/dcol], IRI early fusion [I,R,I], Packed 8-bit channel encoding (build_fusion_data), Round 2 fusion ladder at 1024 / mr2 (IRI best), Fusion ladder results 1024 mr2 native

### Community 45 - "AP by IoU finding"
Cohesion: 0.52
Nodes (7): Mask AP gain over range-only by IoU threshold (figure), Early fusion IRG (+2.1 AP at IoU 0.5, gains shrink at high IoU), Finding: fusion gains concentrate at loose IoU thresholds and vanish near 0.8-0.95, Intensity-only model (-3.7 AP at IoU 0.5, converges to range-only at high IoU), Late fusion WBF I+R (+1.3 at IoU 0.5, slightly negative at high IoU), Mid-level fusion I+R (best at low IoU, +2.6 AP at IoU 0.5), Range-only baseline (delta zero reference)

### Community 46 - "Recall by size figure"
Cohesion: 0.33
Nodes (7): Recall by native mask area figure (IoU>=0.5, conf>=0.25), early IRG fusion, Finding: recall is low for small masks (0-40 px2, ~12-19%) and rises with size (~47-55% at >=160); mid I+R best on smallest bin, R only/early IRG best on largest; I only weakest, I only (intensity) model, late WBF I+R fusion, mid I+R fusion, R only (range) model

### Community 47 - "COCO writer"
Cohesion: 0.43
Nodes (6): encode_mask(), generate_coco(), generate_coco_annotation(), get_bbox_from_mask(), Encode binary mask using COCO RLE., Compute bounding box [x,y,w,h] from binary mask.

### Community 48 - "Foundation-model refiners"
Cohesion: 0.40
Nodes (6): DEIMv2 (DINOv3 detector), Feature upsamplers (LoftUp, JAFAR), HQ-SAM, Notes: foundation models, RSPrompter (SAM-det / learned prompter), Box-prompted SAM/HQ-SAM mask refiner

### Community 49 - "Boundary IoU and Transfiner"
Cohesion: 0.33
Nodes (6): Boundary IoU / Boundary AP, Mask Transfiner, Ranked next steps A-D, ProbEn probabilistic ensembling, Range-view mixing augmentation (RangeAug, PolarMix, LaserMix), Late fusion beating learned mid fusion (KAIST/FLIR)

### Community 50 - "Scoring grid figure"
Cohesion: 0.47
Nodes (6): Scoring Grid Figure: Mask mAP50-95 under two scoring grids, Default imgsz/4 mask scoring grid, Finding: coarse imgsz/4 grid inflates mask mAP by roughly 4-6 points for thin objects, Full letterbox resolution mask scoring, Fusion channel variants III, RRR, IRI, IRG, MIDIR, MIDRR, Mask mAP50-95 (seed mean)

### Community 51 - "Instance polygon geometry"
Cohesion: 0.33
Nodes (3): Instance, One annotated object, with geometry derived from its polygon extent., Polygon area / bounding-box area — how tightly the mask fits its box.

### Community 52 - "Complementarity figure"
Cohesion: 0.60
Nodes (5): Complementarity figure: which test objects two single models find, I + I control (two intensity models): 27% both, 5% first only, 5% second only, 63% neither, I + R pair (intensity model + range model): 26% both, 6% first only, 11% second only, 57% neither, Intensity/range modality complementarity, R + R control (two range models): 32% both, 5% first only, 5% second only, 58% neither

### Community 53 - "Env config"
Cohesion: 0.50
Nodes (3): MODEL, env.sh script, WANDB_MODE

### Community 54 - "Source image index"
Cohesion: 0.50
Nodes (4): build_image_index(), is_source_image(), True for an image this dataset is allowed to take pixels from. See the…, Recursively index source images, failing on ambiguous duplicate stems.

## Knowledge Gaps
- **78 isolated node(s):** `env.sh script`, `WANDB_MODE`, `MODEL`, `run_stage1.sh script`, `run_stage2.sh script` (+73 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 337 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Fusion second-pass analysis (ANALYSIS.md)` connect `Fusion research briefs` to `Extra analysis and figures`, `Fusion literature notes`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Why does `best()` connect `Two-stream fusion model` to `Training & eval scripts`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Why does `_run()` connect `Training & eval scripts` to `Two-stream fusion model`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **What connects `env.sh script`, `WANDB_MODE`, `MODEL` to the rest of the system?**
  _78 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Training & eval scripts` be split into smaller, more focused modules?**
  _Cohesion score 0.06711915535444947 - nodes in this community are weakly interconnected._
- **Should `Two-stream fusion model` be split into smaller, more focused modules?**
  _Cohesion score 0.0784313725490196 - nodes in this community are weakly interconnected._
- **Should `RangeGen frame generation` be split into smaller, more focused modules?**
  _Cohesion score 0.12310606060606061 - nodes in this community are weakly interconnected._