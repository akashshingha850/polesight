# Documentation index

Background, plans and early analyses behind the fusion and mask-head work. Results and status are one level up: [../README.md](../README.md) (status, how to run), [../RESULTS.md](../RESULTS.md) (every experiment), [../ROADMAP.md](../ROADMAP.md) (open work).

Everything here is written before or alongside the experiments. Where a later result contradicts a claim, [../RESULTS.md](../RESULTS.md) wins.

## Reading order

1. [fusion.md](fusion.md): **start here for fusion.** A guide to intensity–range fusion: concepts with primary references, where each level is in the code, what was measured, and a reading path (rewritten 5 Dec 2026; the original brief of 4 Oct is in the git history).
2. [fusion_sota.md](fusion_sota.md): critique of that plan and a ranked list of methods, with implementation notes for Ultralytics 8.4.19.
3. [literature_review.md](literature_review.md): evidence-ranked review: fix the resolution first, then stack channels early. Its last section (Dec 2026) checks each recommendation against experiments 01–27 and adds later work (2025–26), including prior work on P2 prototype heads and newer refiners.
4. [analysis_640.md](analysis_640.md): second-pass analysis of the 640-px yolo11 ladder (why fusion helped, where the poles are missed). **Superseded for numbers** by native-resolution results in RESULTS.md, but its diagnostics (recall by size, route confound) still explain the data.
5. [mask_head/](mask_head/): the pivot from fusion to the mask head.
6. [paper_outline.md](paper_outline.md): outline of the model paper, each section mapped to its evidence, with what a short and a long version keep.
7. [ppt.md](ppt.md): Marp slides of the status for project meetings (numbers as of experiment 22: best 27.66; RESULTS.md has the current ones).
8. [improvement_ladder.md](improvement_ladder.md): how the gain over the IVCNZ baseline decomposes, one controlled change per row, and what Figure 1 may claim.
9. [paper_readiness.md](paper_readiness.md): readiness review of 2 Nov 2026 (contributions and novelty, architecture changes, venues, timeline, open items); source material for slides.
10. [cross_dataset_candidates.md](cross_dataset_candidates.md): literature search for a second LiDAR dataset with pole labels (sensor, classes, instance labels, what is unverified).

## Fusion literature notes ([research_notes/](research_notes/))

| Note | Topic |
|---|---|
| [fusion_architectures.md](research_notes/fusion_architectures.md) | Early, mid and late fusion designs |
| [fusion_training_strategies.md](research_notes/fusion_training_strategies.md) | Modality dropout, imbalance, distillation |
| [range_view_channel_ablations.md](research_notes/range_view_channel_ablations.md) | Which range-view channels help in LiDAR networks |
| [lidar_as_camera_2d.md](research_notes/lidar_as_camera_2d.md) | Treating LiDAR renderings as camera images |
| [laser_scanning_raster_fusion.md](research_notes/laser_scanning_raster_fusion.md) | Laser scanning and raster fusion |
| [thin_small_objects.md](research_notes/thin_small_objects.md) | Detection and segmentation of thin, small objects |

## Mask-head literature ([mask_head/](mask_head/))

Two reports, each backed by notes. They motivated the stride-2 head, the box-cropped loss and the refiner.

| Report | Question | Notes |
|---|---|---|
| [advanced_methods_report.md](mask_head/advanced_methods_report.md) | Fix the mask head before fusing harder | [advanced_methods_notes/](mask_head/advanced_methods_notes/): cross-modal fusion modules, foundation models, pole-specific and 3D methods, range-view architectures, thin-object instance segmentation |
| [bottleneck_solutions_report.md](mask_head/bottleneck_solutions_report.md) | Rebuild the mask path before switching frameworks | [bottleneck_solutions_notes/](mask_head/bottleneck_solutions_notes/): alternative segmenters, second-stage refiners, thin-structure losses and metrics, YOLO mask head and resolution |

## Which claims turned out right

| Prediction in the docs | Outcome | Where |
|---|---|---|
| Resolution matters more than the fusion operator | Confirmed: +10 from native width and finer mask grid | RESULTS.md, "Mask scoring at native resolution" |
| Early fusion is the safe default; mid fusion is risky | Confirmed at 1024 px; mid fusion needs bf16 and still trails early fusion | RESULTS.md, Rounds 3–4 |
| Stride-2 prototypes and full-resolution mask loss | Confirmed: +2.5 to +2.9 | RESULTS.md, experiments 06–09 |
| A trained crop refiner | Confirmed: +4.7 on YOLO boxes (zero-shot SAM did not work) | RESULTS.md, experiment 15 |
| Intensity would add a large gain | Not at the best recipe; only `fence_pole` | RESULTS.md, experiments 09–11 |
