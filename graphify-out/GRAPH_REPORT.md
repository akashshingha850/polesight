# Graph Report - polesight  (2026-11-02)

## Corpus Check
- 483 files · ~335,448 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1414 nodes · 2483 edges · 103 communities (69 shown, 28 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 225 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Box Fusion & Refiner
- Mask Oracles & Scoring
- Training Script
- Config & Study Analysis
- Figures & Result Classes
- RangeGen Frame Generation
- Dual-Stream Model
- Point Cloud Projection
- P2 Prototype Head
- Detection Gate Eval
- Modality Comparison
- Fusion Literature Brief
- Roboflow Dataset Prep
- Bootstrap Analysis
- Baseline Datasets & Families
- Route-Grouped CV
- CV COCO Eval
- RangeGen Pipeline Main
- CSPNeXt Mask Head
- Extra Analysis Curves
- Refiner Evaluation
- Label Index Utilities
- LAS/LAZ Reader
- RangeGen IO Utils
- Mask Loss & Refiner Training
- Image Metadata
- RangeGen Docs
- Fusion Data Builder
- Resolution Grid Experiments
- Baselines & Scale Experiments
- Metrics Eval
- Dataset Figures
- Image Property Analysis
- Paper Figures
- COCO Native Check
- Native COCO Metric
- Pipeline mAP Results
- Dataset Analysis Report
- Release Pack & Sync
- MaskDINO Training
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
- Community 54
- Community 55
- Community 56
- Community 57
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
- Community 68
- Community 69
- Community 70
- Community 71
- Community 72
- Community 73
- Community 74
- Community 75
- Community 76
- Community 77
- Community 78
- Community 79
- Community 80
- Community 81
- Community 82
- Community 83
- Community 84
- Community 85
- Community 86
- Community 87
- Community 88
- Community 89
- Community 90
- Community 91
- Community 92
- Community 93
- Community 94
- Community 95
- Community 101

## God Nodes (most connected - your core abstractions)
1. `Refiner refiner_w32_st3000_s0` - 42 edges
2. `Mask refiner on detector boxes` - 24 edges
3. `Mask refiner on detector boxes (test split)` - 21 edges
4. `fused()` - 20 edges
5. `Shared baseline Ultralytics hyperparameters` - 20 edges
6. `Native-resolution scoring` - 20 edges
7. `IRI recipe` - 20 edges
8. `build_report()` - 16 edges
9. `Range-filtered LiDAR range-image modality` - 16 edges
10. `data/data_range_filtered.yaml dataset` - 16 edges

## Surprising Connections (you probably didn't know these)
- `route_cv()` --conceptually_related_to--> `Unseen route generalisation limit`  [INFERRED]
  fusion/figures.py → fusion/release/MODEL_CARD.md
- `scoring()` --conceptually_related_to--> `Native-resolution pycocotools scoring`  [INFERRED]
  fusion/figures.py → fusion/release/MODEL_CARD.md
- `oracles()` --conceptually_related_to--> `Crop U-Net mask refiner`  [INFERRED]
  fusion/figures.py → fusion/release/MODEL_CARD.md
- `route_cv()` --references--> `RF-DETR IRI`  [EXTRACTED]
  fusion/figures.py → fusion/figures/route_cv.png
- `route_cv()` --references--> `RF-DETR IRI + refiner`  [EXTRACTED]
  fusion/figures.py → fusion/figures/route_cv.png

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Research notes feeding the literature review** — fusion_docs_research_notes_fusion_architectures_note, fusion_docs_research_notes_fusion_training_strategies_note, fusion_docs_research_notes_laser_scanning_raster_fusion_note, fusion_docs_research_notes_lidar_as_camera_2d_note, fusion_docs_research_notes_range_view_channel_ablations_note, fusion_docs_research_notes_thin_small_objects_note [INFERRED 0.85]
- **Intensity-filtered baseline runs** — results_intesity_filtered_yolov8l_seg_args_run, results_intesity_filtered_yolov8m_seg_args_run, results_intesity_filtered_yolov8n_seg_args_run, results_intesity_filtered_yolov8s_seg_args_run, results_intesity_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Range-filtered baseline runs** — results_results_range_filtered_yolo11l_seg_args_run, results_results_range_filtered_yolo11m_seg_args_run, results_results_range_filtered_yolo11n_seg_args_run, results_results_range_filtered_yolo11s_seg_args_run, results_results_range_filtered_yolo11x_seg_args_run, results_results_range_filtered_yolo26l_seg_args_run, results_results_range_filtered_yolo26m_seg_args_run, results_results_range_filtered_yolo26n_seg_args_run, results_results_range_filtered_yolo26s_seg_args_run, results_results_range_filtered_yolo26x_seg_args_run, results_results_range_filtered_yolov8l_seg_args_run, results_results_range_filtered_yolov8m_seg_args_run, results_results_range_filtered_yolov8n_seg_args_run, results_results_range_filtered_yolov8s_seg_args_run, results_results_range_filtered_yolov8x_seg_args_run [EXTRACTED 1.00]
- **Mask-head fix pipeline (stride-2 head, box-cropped loss, refiner)** — fusion_readme_stride2_p2_head, fusion_readme_box_cropped_loss, fusion_readme_mask_refiner [EXTRACTED 1.00]
- **Mask-head literature: two reports and their notes** — fusion_docs_mask_head_advanced_methods_report, fusion_docs_mask_head_bottleneck_solutions_report, fusion_docs_readme [EXTRACTED 1.00]
- **IVCNZ m-variant retraining configs** — fusion_configs_ivcnz_m_range_yaml, fusion_configs_ivcnz_m_intensity_yaml, fusion_configs_stock_defaults_baseline [INFERRED 0.85]
- **Resolution/dice native-scoring result tables** — fusion_results_resolution_dice_best_vs_rrr_mr2_yolo11m_seg, fusion_results_resolution_dice_best_vs_rrr_mr2_yolo26m_seg, fusion_results_resolution_dice_dice_yolo11m_seg [INFERRED 0.75]
- **Pipeline progression from stock YOLO26m to box fusion + refiner** — fusion_figures_metrics_yolo26m_stock, fusion_figures_metrics_yolo26m_best_recipe, fusion_figures_metrics_yolo26m_refiner, fusion_figures_metrics_rfdetr_gated_refiner, fusion_figures_metrics_box_fusion_refiner [INFERRED 0.75]
- **Oracle ablations bounding mask quality** — fusion_figures_oracles_perfect_masks, fusion_figures_oracles_perfect_prototypes, fusion_figures_oracles_perfect_stride4, fusion_figures_oracles_perfect_stride2, fusion_figures_oracles_perfect_cut_box [EXTRACTED 1.00]
- **Refiner variants compared in route CV** — fusion_figures_route_cv_yolo26_iri_refiner, fusion_figures_route_cv_rfdetr_iri, fusion_figures_route_cv_rfdetr_iri_refiner, fusion_figures_route_cv_rfdetr_iri_gated_refiner [EXTRACTED 1.00]
- **Fusion variants compared against range-only** — fusion_results_ladder_640_figures_ap_by_iou_mid_fusion, fusion_results_ladder_640_figures_ap_by_iou_early_irg, fusion_results_ladder_640_figures_ap_by_iou_late_wbf, fusion_results_ladder_640_figures_ap_by_iou_i_only [EXTRACTED 0.90]
- **Fusion variants compared by recall vs object size** — fusion_results_ladder_640_figures_recall_by_size_early_irg, fusion_results_ladder_640_figures_recall_by_size_late_wbf, fusion_results_ladder_640_figures_recall_by_size_mid_ir [EXTRACTED 1.00]
- **Ladder 640 variant evaluation figures** — fusion_results_ladder_640_figures_scoring_grid, fusion_results_ladder_640_figures_training_curves, fusion_results_ladder_640_figures_scoring_grid_variants [INFERRED 0.85]

## Communities (103 total, 28 thin omitted)

### Community 0 - "Box Fusion & Refiner"
Cohesion: 0.05
Nodes (39): Box fusion, Box-crop (bc) mask training, Class-gated refiner, Per-detection refiner gate, Dice loss, Fusion ladder arms (III/RRR/IRI/MIDIR/late fusion), Ground-truth mask oracle ceiling, IRI recipe (+31 more)

### Community 1 - "Mask Oracles & Scoring"
Cohesion: 0.06
Nodes (45): Dice loss, Mask-head oracles (gt mask, box fill), Native-resolution mask scoring, Range/intensity fusion (mr2 recipe), _box_iou_np(), _box_masks(), evaluate(), FusedValidator (+37 more)

### Community 2 - "Training Script"
Cohesion: 0.07
Nodes (49): Exception, _dataset_summary(), _environment(), _eval_checkpoint(), eval_existing(), _find_checkpoint(), _is_oom(), load_config() (+41 more)

### Community 3 - "Config & Study Analysis"
Cohesion: 0.07
Nodes (50): ivcnz_m_intensity config (exp 20, intensity_filtered), ivcnz_m_range config (exp 20, range_filtered), Stock-defaults baseline sweep (YOLOv8/YOLO11/YOLO26 m), Fusion study analysis at 640 px, Route effects and fence_pole confound, Scoring grid coarser than objects, Notes: cross-modal fusion modules, Notes: foundation models (+42 more)

### Community 4 - "Figures & Result Classes"
Cohesion: 0.07
Nodes (43): metrics(), oracles(), qualitative(), Pole classes: fence, gantry sign, light, traffic, RF-DETR 1248 + gated refiner, YOLO26m best recipe, YOLO26m stock, range, 640 px, Figures for the model paper, drawn from the result files (no new numbers except… (+35 more)

### Community 5 - "RangeGen Frame Generation"
Cohesion: 0.09
Nodes (40): lidar_processing A modular LiDAR processing toolkit for: - Reading LAS/LAZ…, generate_coco(), batched_frame_randomizer(), frame_randomizer(), randomize_frames(), High‑level frame generation pipeline for LiDAR data. This module provides the…, Entry to randomize_frames, deals with cropping before calling randomize_frames.…, Pertubates position and orientation and calls tranform_and_project from each… (+32 more)

### Community 6 - "Dual-Stream Model"
Cohesion: 0.09
Nodes (29): DualStreamSegModel, DualStreamTrainer, SegmentationModel, SegmentationTrainer, Mid-level fusion: a two-stream YOLO11-seg (fusion_sota.md, Tier 3, fusion…, Warm-start: main stream from ``main_ckpt`` (whole model), aux stream from…, SegmentationTrainer that builds the two-stream model and warm-starts it., arm_name() (+21 more)

### Community 7 - "Point Cloud Projection"
Cohesion: 0.10
Nodes (28): Instance, create_progress_pountclouds(), update_classification(), range_projection_idx_only(), Project a point cloud to a spherical range image and return only proj_idx.…, DeprojectionTask, FrameIntrinsics, Instance (+20 more)

### Community 8 - "P2 Prototype Head"
Cohesion: 0.07
Nodes (20): Proto26P2, Module, Tensor, Stride-2 prototypes fed from P2 for the YOLO26 ``Segment26`` head…, Stride 2 -> 1 (ablation ``p1``): ConvTranspose 2x and Conv3x3; None when…, Wrap a stock ``Proto26`` ``base``; ``c_p2`` is the channel width of the P2…, As ``Proto26.fuse``: the semantic branch is training-only., s1_stage() (+12 more)

### Community 9 - "Detection Gate Eval"
Cohesion: 0.08
Nodes (28): fit(), main(), paired(), ndarray, Per-detection refiner gate on RF-DETR-Seg 1248² detections, released split…, Per detection (own order): features, GT IoU of both masks (nan when unmatched),…, Logistic regression on standardised features (the class one-hots and bias…, fused_records() (+20 more)

### Community 10 - "Modality Comparison"
Cohesion: 0.10
Nodes (30): build(), conditions(), infer_modality(), main(), per_class(), primary_rows(), provenance(), pval() (+22 more)

### Community 11 - "Fusion Literature Brief"
Cohesion: 0.07
Nodes (32): Fusion research brief (fusion.md), 2DPASS cross-modal distillation, CMX cross-modal fusion, DFormerv2 geometry self-attention, HSV augmentation remixes packed channels, OGM-GE gradient modulation, ProbEn probabilistic ensembling, Fusion SOTA review (fusion_sota.md) (+24 more)

### Community 12 - "Roboflow Dataset Prep"
Cohesion: 0.11
Nodes (29): Request, fetch_project_state(), generate_roboflow_version(), last_annotation_change(), prepared_image_names(), project_image_names(), project_stamp(), Rewrite (or append) KEY=value in .env, leaving every other line alone. (+21 more)

### Community 13 - "Bootstrap Analysis"
Cohesion: 0.13
Nodes (27): best_pt(), boot_idx(), boot_scores(), cached(), delta_ci(), main(), ms(), pair() (+19 more)

### Community 14 - "Baseline Datasets & Families"
Cohesion: 0.23
Nodes (28): Shared baseline Ultralytics hyperparameters, data/data.yaml dataset (intensity_filtered), data/data_range_filtered.yaml dataset, YOLO11-seg family, YOLO26-seg family, YOLOv8-seg family, Intensity-filtered LiDAR range-image modality, Range-filtered LiDAR range-image modality (+20 more)

### Community 15 - "Route-Grouped CV"
Cohesion: 0.14
Nodes (18): Route-grouped cross-validation, frames(), link(), main(), Path, Route-grouped cross-validation folds over all 1,088 PoleSight frames (ROADMAP…, role(), main() (+10 more)

### Community 16 - "CV COCO Eval"
Cohesion: 0.13
Nodes (22): available(), fold_dets(), gate(), main(), pooled_gt(), ndarray, Path, The fold model's native test-split detections: per frame boxes, classes, scores… (+14 more)

### Community 17 - "RangeGen Pipeline Main"
Cohesion: 0.14
Nodes (22): Flag, calculate_sampling_points(), generate_tasks(), label_pointcloud(), main(), pipelineenum, write_coco_json(), load_pointcloud() (+14 more)

### Community 18 - "CSPNeXt Mask Head"
Cohesion: 0.10
Nodes (14): CSPNeXtPAFPN, CSPNeXtPAFPNP2, MaskFeatS2, Tensor, RTMDet-Ins with the YOLO mask fix: stride-2 prototypes fed from P2 and a box-…, As the parent, with masks upsampled from the prototype stride and cropped to…, The stock neck on inputs[1:], with inputs[0] (backbone stride 4) appended to…, Stock fusion and convs at stride 8, then stride 4 (+ P2 lateral) and stride 2,… (+6 more)

### Community 19 - "Extra Analysis Curves"
Cohesion: 0.13
Nodes (21): ap_by_iou(), best_iou(), curves(), figures(), gt_px(), main(), native_gt(), objects_pair() (+13 more)

### Community 20 - "Refiner Evaluation"
Cohesion: 0.21
Nodes (24): Score detector boxes with the second-stage mask refiner (``refiner.py``), on…, Refined-mask result: m0_k100 (mAP 23.60), Refined-mask result: q0_m0 (mAP 26.07), Refined-mask result: q3 (mAP 26.41), Refined-mask result: q3_ens7tta (mAP 27.20), Refined-mask result: q3_rf3 (mAP 26.85), Refined-mask result: q3_rf3_ens7tta (mAP 27.53), Refined-mask result: r1248_0 (mAP 25.11) (+16 more)

### Community 21 - "Label Index Utilities"
Cohesion: 0.12
Nodes (24): Namespace, build_image_index(), build_label_index(), build_roboflow_label_index(), is_source_image(), load_class_names(), main(), parse_args() (+16 more)

### Community 22 - "LAS/LAZ Reader"
Cohesion: 0.13
Nodes (22): dtype, memmap, Read a .laz or .las file in chunks and return an Nx8 array holding: x, y, z,…, read_laz_file_chunked(), _build_dtype(), _chunk_to_recarray(), _fill_array(), iter_las_chunks() (+14 more)

### Community 23 - "RangeGen IO Utils"
Cohesion: 0.13
Nodes (17): Input/output utilities for LiDAR datasets, including LAS/LAZ parsing,…, Read a trajectory file formatted as: timestamp unused y x z roll pitch yaw The…, Save a range/intensity/RGB image and optionally embed minimal GPS EXIF.…, Read a .laz or .las file and return a memory‑mapped Nx8 array holding: x, y, z,…, read_laz_file(), read_trajectory_file(), save_image(), ETRSTM35FINxy_to_WGS84lalo() (+9 more)

### Community 24 - "Mask Loss & Refiner Training"
Cohesion: 0.14
Nodes (19): enable_box_crop(), Optional Dice term for the YOLO-seg instance-mask loss. Ultralytics'…, Box-cropped mask loss: BCE on an ``out`` x ``out`` grid sampled inside each…, batch(), jitter(), load_split(), loss_fn(), main() (+11 more)

### Community 25 - "Image Metadata"
Cohesion: 0.16
Nodes (20): The drive an indexed image was captured on, e.g. 'alakylantie/isko-university'.…, source_route(), build_rows(), fetch_roboflow(), index_archive(), load_class_names(), main(), Counter (+12 more)

### Community 26 - "RangeGen Docs"
Cohesion: 0.13
Nodes (19): COCO annotation generation and label expansion, Frame generation pipelines (random, trajectory, poles, coco, detected), LAS/LAZ point clouds and trajectory input, Pose perturbation augmentation, RangeImageGenerator README, rangegen requirements.txt, Spherical range projection (KITTI/RangeNet++ style), HSV mode mapping (A=hue, B=saturation, V=average) (+11 more)

### Community 27 - "Fusion Data Builder"
Cohesion: 0.26
Nodes (15): encode(), fit_encoding(), _gradient(), link_labels(), main(), ndarray, Point ``<layout>/<split>/labels`` at the released labels instead of copying…, One ``<layout>/data.yaml`` per layout; ``nc`` and ``names`` come from the… (+7 more)

### Community 28 - "Resolution Grid Experiments"
Cohesion: 0.12
Nodes (9): Range-only resolution x mask_ratio grid (README "Mask scoring at native…, Stride-2 prototype head on yolo11m-seg (README "Stride-2 prototype head"): p2…, Box-cropped loss with full-resolution targets on the yolo11m-seg p2 head…, Five seeds and fusion at the best recipe (README "Five seeds, fusion at the…, Route-grouped cross-validation (README "Route-grouped cross-validation";…, Second seed for the route-grouped cross-validation (README "Route-grouped…, Experiment 22 reruns: TTPLA best recipe at batch 8, and one collapsed fp16 run…, fused() (+1 more)

### Community 29 - "Baselines & Scale Experiments"
Cohesion: 0.15
Nodes (10): MMDetection baselines and mask-head ablations (README "Baselines and…, Non-YOLO screen on the unchanged dataset (README "Model screen"; complements…, Experiment 17: RF-DETR-Seg beyond Medium at 1008 (README "RF-DETR scale"). Two…, Experiment 20: the IVCNZ 2026 baselines re-scored at the native frame…, Model-paper P2/P3 GPU work, part 2: head ablations, the head on RTMDet-Ins,…, Job, mmdet(), One MMDetection baseline run (fusion/mmdet/train.py) in the separate .venv-… (+2 more)

### Community 30 - "Metrics Eval"
Cohesion: 0.23
Nodes (15): dilate(), label_noise(), main(), _map_masks(), pipelines(), Module, ndarray, The main pipelines under metrics beyond COCO mask mAP50-95, and what 1-px label… (+7 more)

### Community 31 - "Dataset Figures"
Cohesion: 0.16
Nodes (16): add_image_size_figure(), add_sample_montage(), add_validation_figure(), calc_stats(), class_name(), generate_figures(), _load_intensity_display(), TAO's 'image size' graph: resolution mix plus width/height spread. (+8 more)

### Community 32 - "Image Property Analysis"
Cohesion: 0.16
Nodes (14): analyze_image_properties(), _aspect_label(), build_report(), check_modality_mirrors(), list_images(), list_labels(), _mode_color_space(), Verify the two modalities still hold the same frames and the same labels. The… (+6 more)

### Community 33 - "Paper Figures"
Cohesion: 0.16
Nodes (16): _apply_paper_style(), _apply_style(), class_color(), generate_paper_figures(), paper_fig_instance_shape(), paper_fig_mask_area_ecdf(), paper_fig_sample_frames(), _polygon_mask() (+8 more)

### Community 34 - "COCO Native Check"
Cohesion: 0.16
Nodes (12): check_gt(), coco_dets(), main(), Check the native-resolution mask metric against pycocotools (experiment 09).…, Native scoring as usual, plus a copy of the compared masks for pycocotools., The recorded predictions as COCO detections, keyed to ``gt``'s image ids by…, The native ground truth the validator compared must equal the shared COCO…, Native scoring of a run or ensemble spec on ``split`` (a data.yaml key: train /… (+4 more)

### Community 35 - "Native COCO Metric"
Cohesion: 0.23
Nodes (14): _boxes(), coco_map(), gt_dataset(), label_masks(), label_rows(), ndarray, Path, Shared COCO-format tools for scoring any framework on the native PoleSight… (+6 more)

### Community 36 - "Pipeline mAP Results"
Cohesion: 0.18
Nodes (15): Box fusion + refiner (mAP50-95 ~27, best; mAP50 ~64), Mask AP by pipeline and metric (test) chart, Perfect masks moved 1 px yields 27.3 mAP50-95 (boundary sensitivity ceiling), RF-DETR 1248 + gated refiner (mAP50-95 ~26), RF-DETR-Seg 1248 (mAP50-95 ~24), YOLO26m best recipe (mAP50-95 ~19), YOLO26m best + refiner (mAP50-95 ~24), YOLO26m stock range 640 px (mAP50-95 ~4) (+7 more)

### Community 37 - "Dataset Analysis Report"
Cohesion: 0.19
Nodes (14): _esc(), generate_html_report(), generate_markdown_report(), _img_data_uri(), load_classes_from_yaml(), main(), _md_table(), Load class names from data.yaml. (+6 more)

### Community 38 - "Release Pack & Sync"
Cohesion: 0.31
Nodes (11): Collect the released checkpoints, the model card and the results folder into…, files(), gh(), main(), pack(), parts(), pull(), push() (+3 more)

### Community 39 - "MaskDINO Training"
Cohesion: 0.22
Nodes (11): build_cfg(), dataset_dicts(), FlipMapper, main(), predict(), Path, Train Mask DINO (Li et al., CVPR 2023) on the packed PoleSight frames and score…, detectron2 records over the shared COCO ground truth (native RLE masks,… (+3 more)

### Community 40 - "Community 40"
Cohesion: 0.17
Nodes (8): Fusion ladder at 640 px, mask_ratio 4 (README "Results", "YOLO26m-seg vs…, Round 2 (README "Round 2 at 1024 px / mask_ratio 2"): Dice mask loss, fusion…, Round 3 (README "Round 3 at 1024 px / mask_ratio 2"): early fusion + Dice, bf16…, Round 4 (README "Round 4: the yolo26m-seg column"): yolo26m-seg III, IRI and…, best(), mid(), One ``train_mid.py`` two-stream run; waits for the Stage 1 checkpoints it warm-…, Path of a run's best checkpoint (a dependency for warm-started jobs).

### Community 41 - "Community 41"
Cohesion: 0.17
Nodes (12): coco_dets_with_boxes(), fuse(), load_dets(), main(), no_grad, ``check_native_coco.coco_dets`` plus each detection's native xywh box, so box…, Records with ``masks`` replaced by the refiner's masks (same detections), and…, Records (in ``gt`` image order) from another framework's… (+4 more)

### Community 42 - "Community 42"
Cohesion: 0.24
Nodes (11): expand_cluster(), expand_labels(), load_config(), Remove 3D spatial outliers using nearest-neighbor distances. Parameters…, Perform 1D distance-based filtering to select the closest dense cluster.…, Iteratively expand a cluster using fixed-radius KD-tree queries. Parameters…, Cluster candidate points using DBSCAN and return one cluster. Parameters…, register_step() (+3 more)

### Community 43 - "Community 43"
Cohesion: 0.36
Nodes (7): f16(), f17(), f18(), k16(), r(), run(), score.sh script

### Community 44 - "Community 44"
Cohesion: 0.18
Nodes (11): yolo11l-seg training args (intensity_filtered), yolo11m-seg training args (intensity_filtered), yolo11n-seg training args (intensity_filtered), yolo11s-seg training args (intensity_filtered), yolo11x-seg training args (intensity_filtered), yolo26l-seg training args (intensity_filtered), yolo26m-seg training args (intensity_filtered), yolo26n-seg training args (intensity_filtered) (+3 more)

### Community 45 - "Community 45"
Cohesion: 0.24
Nodes (11): class_counts(), describe_tags(), _deviation_delta(), Counter, Render one label's class counts as "light_pole x2; fence_pole x1"., Log every label whose image was not found, together with its tags. A bare count…, Return the number of instances of each class in one YOLO label file., Increase in normalized squared deviation after adding a sample. (+3 more)

### Community 46 - "Community 46"
Cohesion: 0.22
Nodes (6): Stride-2 P2 prototype head on yolo26m-seg (p2_seg26.Proto26P2), README "YOLO26…, Model screen: larger YOLO26 models at the best recipe (README "Model screen";…, Experiment 18: Mask DINO R50 on the unchanged dataset (RESULTS.md "Mask DINO";…, maskdino(), Shared helpers for the experiment job lists in this folder (used by…, One Mask DINO R50 run (fusion/maskdino/train.py) in the separate .venv-maskdino…

### Community 47 - "Community 47"
Cohesion: 0.24
Nodes (10): Scoring figure: YOLO26m-seg range, Ultralytics grid vs native 1024x128 mask mAP50-95, Mask mAP50-95 metric, Native 1024x128 scoring, Ultralytics grid (imgsz/4) scoring, Mask AP gain over range-only by IoU threshold, Early IRG fusion, Intensity-only (I only) baseline, loses up to -3.7 at low IoU, Late WBF I+R fusion (+2 more)

### Community 48 - "Community 48"
Cohesion: 0.33
Nodes (9): fold_recall(), main(), Path, The same on the released test split, per route, for RF-DETR-Seg 1248² seed 0…, Where the route shift comes from: per-route input statistics and per-fold…, Recall per class of box detections (``<split>_boxes.json``) against COCO ground…, recall(), released_recall() (+1 more)

### Community 49 - "Community 49"
Cohesion: 0.29
Nodes (9): crop_points_by_distance(), PoleDetectionTask, ndarray, Generate range image poses around poles detected along a trajectory. This…, Run pole detection along a vehicle trajectory. The trajectory is sampled into…, Process one :class:`PoleDetectionTask` in a worker process. Pipeline: 1. Crop…, Immutable description of one pole-detection task for a local area. Each task…, run_pole_detection() (+1 more)

### Community 50 - "Community 50"
Cohesion: 0.20
Nodes (10): copy_sample(), needs_rgb_conversion(), polygonize_boxes(), True if this image is not already an 8-bit, 3-channel file., Write source as an 8-bit RGB PNG, pixel-for-pixel as the trainer loads it.…, Copy one matched image/label pair to its generated split., Rewrite every box-style line in a label as its four-corner polygon., Report how many instances are written as rectangles rather than polygons.… (+2 more)

### Community 51 - "Community 51"
Cohesion: 0.39
Nodes (8): gflops(), latency(), main(), Module, Tensor, Cost of the main pipelines: parameters, GFLOPs per frame, latency, training…, rfdetr_rows(), yolo_rows()

### Community 52 - "Community 52"
Cohesion: 0.25
Nodes (9): Complementarity figure: which test objects two single models find, I+I control pair: 27% both, 63% neither, I+R pair: 26% both, 6% I only, 11% R only, 57% neither, R+R control pair: 32% both, 58% neither, Recall by native mask area figure (IoU>=0.5, conf>=0.25), early IRG fusion, late WBF I+R fusion, mid I+R fusion (best on smallest objects, 19% recall) (+1 more)

### Community 53 - "Community 53"
Cohesion: 0.25
Nodes (5): Second-stage mask refiner on detector boxes (README "Mask refiner"; ROADMAP…, Route-grouped cross-validation of the best non-YOLO pipeline: RF-DETR-Seg…, Model-paper P2 GPU work, part 1: the second seed of the RF-DETR route CV, and…, One second-stage mask refiner (fusion/train_refiner.py) ->…, refiner()

### Community 54 - "Community 54"
Cohesion: 0.36
Nodes (7): disagreements(), fold_frames(), main(), ndarray, Label audit aid: where confident detections and the labels disagree, per route…, One record per held-out frame of fold k: labels (xywh, class) and confident…, render()

### Community 55 - "Community 55"
Cohesion: 0.46
Nodes (7): dataset_view(), evaluate(), main(), model_class(), Path, Train an RF-DETR-Seg model on the packed PoleSight frames and score it with the…, RF-DETR's COCO layout over the existing packed images and COCO ground truth (no…

### Community 56 - "Community 56"
Cohesion: 0.25
Nodes (8): parse_label_file(), _polygon_centroid(), Pick sample images that together cover as many classes as possible, preferring…, Signed polygon area (normalized units) via the shoelace formula., Area centroid of a polygon; falls back to the vertex mean when degenerate., Parse one YOLO label file into instances plus any per-row issues found. An even…, _select_sample_images(), _shoelace()

### Community 57 - "Community 57"
Cohesion: 0.29
Nodes (8): download_from_roboflow(), download_roboflow_export(), load_env(), load_roboflow_config(), Parse a simple KEY=VALUE environment file without another dependency., Roboflow export coordinates, read from .env with sane fallbacks., Download or reuse the raw YOLO export for one version., Resolve the Roboflow version for this run and download its export.

### Community 58 - "Community 58"
Cohesion: 0.32
Nodes (7): clean_log(), main(), Path, Assemble a publishable results tree from a train.py sweep directory. A sweep…, Absolute sweep paths -> repository-relative published paths., Collapse progress bars to their finished frame. Ultralytics redraws each bar…, rewrite()

### Community 59 - "Community 59"
Cohesion: 0.29
Nodes (7): Mask mAP50-95 under two scoring grids (seed mean), Default imgsz/4 scoring grid (higher mAP, ~9.6-11.4), Full letterbox resolution scoring (lower mAP, ~4-6), Ladder variants III, RRR, IRI, IRG, MIDIR, MIDRR, Training curves: validation mask mAP50-95 per epoch, Stage 1 (100 epochs): III plateaus ~7.5, IRG best ~11.5, Stage 2 fine-tune (50 epochs): MIDIR vs MIDRR, noisy ~10-11.5

### Community 60 - "Community 60"
Cohesion: 0.40
Nodes (5): main(), paper_mask(), Path, The IVCNZ 2026 baselines re-scored at the native frame (experiment 20). The…, Test mask mAP50-95 from an IVCNZ evaluation record (YOLO26: the one-to-one…

### Community 61 - "Community 61"
Cohesion: 0.47
Nodes (5): encode_mask(), generate_coco_annotation(), get_bbox_from_mask(), Encode binary mask using COCO RLE., Compute bounding box [x,y,w,h] from binary mask.

### Community 62 - "Community 62"
Cohesion: 0.33
Nodes (3): Instance, One annotated object, with geometry derived from its polygon extent., Polygon area / bounding-box area — how tightly the mask fits its box.

### Community 64 - "Community 64"
Cohesion: 0.50
Nodes (4): main(), python(), Run an experiment's training jobs on the available GPUs, one job per GPU at a…, The interpreter the fusion scripts run with (fusion/env.sh logic: the repo…

### Community 65 - "Community 65"
Cohesion: 0.50
Nodes (3): MODEL, env.sh script, WANDB_MODE

### Community 66 - "Community 66"
Cohesion: 0.50
Nodes (3): evaluate(), Path, Score an MMDetection checkpoint on the PoleSight test split with the shared…

### Community 67 - "Community 67"
Cohesion: 0.50
Nodes (3): pycocotools (optional), ultralytics 8.4.19, wandb (optional)

### Community 68 - "Community 68"
Cohesion: 0.67
Nodes (3): train_default.yaml stock-defaults sweep, No-hyperparameters stock-defaults design, train_range_filtered.yaml sweep

### Community 72 - "Community 72"
Cohesion: 0.67
Nodes (3): intensity_filtered modality, range_filtered modality, Modality comparison: intensity_filtered vs range_filtered

## Knowledge Gaps
- **112 isolated node(s):** `env.sh script`, `WANDB_MODE`, `MODEL`, `RangeGen`, `train_range_filtered.yaml sweep` (+107 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 546 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **28 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `pipelines()` connect `Metrics Eval` to `Resolution Grid Experiments`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._
- **Why does `fused()` connect `Resolution Grid Experiments` to `Community 40`, `Community 46`, `Community 53`, `Baselines & Scale Experiments`, `Metrics Eval`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Why does `Mask refiner on detector boxes` connect `Box Fusion & Refiner` to `Route-Grouped CV`?**
  _High betweenness centrality (0.014) - this node is a cross-community bridge._
- **Are the 16 inferred relationships involving `Mask refiner on detector boxes` (e.g. with `Class-gated refiner` and `eval_3d.md`) actually correct?**
  _`Mask refiner on detector boxes` has 16 INFERRED edges - model-reasoned connections that need verification._
- **What connects `env.sh script`, `WANDB_MODE`, `MODEL` to the rest of the system?**
  _112 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Box Fusion & Refiner` be split into smaller, more focused modules?**
  _Cohesion score 0.05359831376091539 - nodes in this community are weakly interconnected._
- **Should `Mask Oracles & Scoring` be split into smaller, more focused modules?**
  _Cohesion score 0.059562841530054644 - nodes in this community are weakly interconnected._