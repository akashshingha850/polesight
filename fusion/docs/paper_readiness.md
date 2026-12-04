# Paper readiness review (2 Nov 2026)

Source material for slides on where the model paper stands. Written from [../ROADMAP.md](../ROADMAP.md), [../RESULTS.md](../RESULTS.md), [paper_outline.md](paper_outline.md), the git history, a simulated reviewer pass (academic-paper-reviewer, quick mode, not calibrated) and a web search of venues and prior work. Venue deadlines marked "est." are from aggregators or last year's dates; confirm them on the official sites. Numbers are as of experiment 22; [../RESULTS.md](../RESULTS.md) wins where they differ.

## Verdict

- The evidence is complete enough for an **applied journal or a long conference paper**. All 22 experiments are run, scored with 3–5 seeds and paired bootstrap, and documented. Writing has not started.
- Three items block any version: agree the IVCNZ framing with co-authors, review the vt7 label sheets, pick the venue.
- **Lead the paper with the evaluation finding and the oracle diagnosis**, the parts most likely to be new. Present the head and the refiner as the fixes they point to.

## The numbers (test, 109 frames, mask mAP50-95, pycocotools at the native frame)

| Pipeline | Mask |
|---|---:|
| IVCNZ recipe, YOLO26m, 640 px (the IVCNZ paper reports 9.30 on the Ultralytics grid) | 3.80 |
| YOLO26m best recipe (`IRI`, 1024 px, stride-2 P2 head, box-cropped loss; 5 seeds) | 18.94 |
| + crop refiner | 23.62 |
| RF-DETR-Seg Medium 1248² | 24.17 |
| + mask-input refiner | 26.46 |
| Box fusion of six RF-DETR models + mask-input refiner (one refiner seed) | **27.66** |
| Reference: ground truth moved by 1 px | 27.3 |
| Unseen routes, RF-DETR + class-gated refiner (route CV, seeds 0 / 1) | 16.87 / 16.73 |

## Contributions and how new they are

| # | Contribution | Evidence | Novelty |
|---|---|---|---|
| 1 | **Native-frame scoring.** Ultralytics scores masks on an imgsz/4 grid, which overstates thin-object mask mAP 2.1–4.5× and mis-ranks settings; the 15 IVCNZ baselines drop from 6–11 to 1.7–3.9, and the YOLO26 gap on the grid disappears | exp 02, 20; pycocotools check; TTPLA (−7.8 grid vs −0.7 native) | Likely new: no peer-reviewed measurement found, only GitHub issues |
| 2 | **Oracle decomposition.** Perfect masks on the same boxes ≈ 59; through a stride-4 grid ≈ 15; stride-2 grid ≈ 47 | Step 1 diagnostics, `figures/oracles` | Likely new; gives the method its rationale |
| 3 | **Stride-2 P2 prototype head + box-cropped full-resolution loss.** +2.2 / +2.7 over stock (5 seeds); RTMDet-Ins 4.5 → 12.5 | exp 06–09, 12, 22 | Incremental (YOLACT notes the resolution effect); not evaluated on thin objects before |
| 4 | **Crop refiner (1.9 M) with the detector mask as input.** +4.7 YOLO, +2.3 RF-DETR; no class gate needed | exp 15, 19, 21–22 | Incremental: close to BPR (CVPR 2021), CascadePSP (CVPR 2020), SegRefiner (NeurIPS 2023) |
| 5 | **Benchmark at one scorer:** PointRend, RTMDet-Ins, Mask2Former, Mask DINO, RF-DETR-Seg, with cost | exp 12–14, 17–18, 20 | Valuable |
| 6 | **Generalisation and metrics:** route-grouped CV (≈ 9-point drop, ranking holds), 1-px label-noise ceiling, 3D point AP 35.1, pole localisation median 6–7 cm | exp 10–11, 19–21 | Rigour, valued by journals |
| 7 | **Intensity–range fusion:** early `IRI` best; overall gain n.s. after the head fix; fence poles +1.6 to +3.9; the refiner needs intensity (−3.8 without) | exp 01, 03–05, 09–11, 19 | Secondary |
| 8 | **Negatives:** no transfer to TTPLA (−0.7); fence oversampling hurts; larger models do not help | exp 13, 17, 22 | Limits section |

## Architecture changes

**Inside the YOLO-seg head**
- Native 1024-px width instead of 640; packed 3-channel `[I, R, I]` early fusion.
- Stride-2 prototype stage with a lateral from the stride-4 backbone features (P2), 128 channels, 32 prototypes (`p2_seg.py`, `p2_seg26.py`). Stride 1 adds nothing, no P2 lateral −0.5, 16 / 64 prototypes no gain.
- Full-resolution targets with BCE sampled in each box on a 48×48 RoIAlign grid (`mask_loss.py`); on YOLO26 a memory device, not an accuracy gain.
- Ported to RTMDet-Ins (`mmdet/s2_head.py`).

**Second stage and ensembling**
- U-Net on 96×96 box crops, pasted back at the native frame (`refiner.py`); input = image channels + the detector's mask, trained on out-of-fold RF-DETR masks.
- Top 100 boxes per frame refined (≈ 18 ms).
- WBF box fusion across six RF-DETR models (1248², 1008²) with fused masks into the refiner.
- Cheapest strong pipeline: RF-DETR + YOLO26m + refiner, 26.0 at ≈ 63 ms per frame.

## Likely reviewer response

| Format | Likely outcome now | Still needs |
|---|---|---|
| Short conference (4–6 p.) | Accept / weak accept | P1 items only |
| Long conference (ICPR, BMVC, WACV applications) | Borderline | Refiner baseline (BPR / CascadePSP), Boundary IoU |
| Applied journal (JSTARS, T-ITS, Remote Sensing, Sensors) | Minor–major revision | Release upload, vt7 audit, refiner seeds |
| ISPRS JPRS / TGRS | Major revision / reject-resubmit | A second LiDAR dataset with a positive result |

Objections to expect:
1. One dataset, 109 test frames; differences under 0.5 are not resolved. Route CV over all 1,088 frames answers part of it.
2. Low absolute mAP: answered by the label-noise ceiling, tolerant / loose AP and the 3D metrics.
3. Incremental method: lead with the diagnosis; compare the refiner with BPR / CascadePSP / SegRefiner.
4. 27.66 is fragile: one refiner seed, 0.34 above the 27.3 ceiling, no route CV. Write "at the level of the label-noise ceiling".
5. IVCNZ framing and TTPLA: show grid and native numbers side by side as a protocol finding; TTPLA is aerial RGB and the box-crop-grid explanation is untested.

## Venues

Journals (rolling submission), in order of preference:

| # | Journal | Length | Domain fit | Ready with the current work? | What moves it up |
|---|---|---|---|---|---|
| 1 | **IEEE JSTARS** | No page limit on the current author page; abstract 150–250 words. Flat APC US $1800 (fully open access) | High: applied remote sensing, LiDAR and mobile mapping, method plus benchmark papers | Yes; expect minor–major revision | Refiner seeds, vt7 audit, release upload |
| 2 | **IEEE T-ITS** | Regular paper 10 pages; up to 6 extra pages at US $175 each, charged after acceptance | Medium: scope is transportation operations; infrastructure papers must show an operational impact | Yes, if framed around pole-based localisation and roadside asset inventory (localisation median 6–7 cm, 3D point AP) | A localisation or map-update experiment; cite Dong et al. (RAS 2023) prominently |
| 3 | **ISPRS JPRS** | No limit found for research papers (only Perspective articles: 4,000 words); confirm in the Guide for Authors | High: photogrammetry, laser scanning, 3D mapping | No; likely major revision or reject-resubmit | A second LiDAR dataset with a positive result, and a stronger 3D and mapping story |

Conferences with a paper deadline from 1 Jan 2027, in deadline order (checked 4 Dec 2026):

| Paper deadline | Venue | Length | Fit |
|---|---|---|---|
| 10–11 Jan | IGARSS 2027, Reykjavík, 11–16 Jul | 4 p. + refs | Short version: scoring + head |
| 1 Mar (est.) | IEEE ITSC 2027, Boston, 21–24 Sep | 6+2 p. | Good |
| 1 Mar | IROS 2027, Florence, 26 Sep – 1 Oct | 6+2 p. | Needs the localisation angle |
| ~Mar (est.) | CVPR 2027 workshops | 8 p. | Driving / 3D workshops |
| ~15 Apr (est.; call opened 1 Dec 2026) | ISPRS Geospatial Week 2027 | 8 p. Annals | Strong domain fit |
| ~May (est.) | BMVC 2027 | 9 p. | If evaluation and method lead |
| not announced (2026 was 4 Feb) | ICIP 2027, Singapore, 29 Nov – 3 Dec | 4+1 p. | Compact version |

Recommendation: the long version for IEEE JSTARS, with T-ITS as the fallback after a localisation reframing; keep JPRS for when a second dataset is in. For a conference first, a 4-page version around claims 1–3 for IGARSS or ICIP, or an 8-page version for ISPRS Geospatial Week.

## Timeline

**7 Sep – 17 Oct**
- 7 Sep: dataset in the repo (1,088 frames, 6,121 instances, metadata, analysis report); RangeGen code under `rangegen/`.
- 9–10 Sep: second rendering `range_filtered`; the 15 YOLO baselines retrained on it.
- 4 Oct: modality comparison: range beats intensity in 14 of 15 models (mask +1.28, box +3.60, p < 0.001).
- 5 Oct: literature notes on fusion, range-view channels, LiDAR as a 2D camera, thin objects.
- 6 Oct: fusion code and the 640-px yolo11 ladder (exp 01): early, late and mid fusion with controls.
- 16 Oct: second-pass analysis (`analysis_640.md`): the Ultralytics grid is too coarse for poles; fix the measurement first.
- 17 Oct: YOLO26 ladder, native-resolution scoring, resolution × mask_ratio grid (exp 02): 3.9 → 14.7; first oracles; Dice (exp 03).

**20 Oct – 1 Nov**
- 20–21 Oct: mask-head literature; diagnostics; stride-2 P2 head and box-cropped loss (exp 06–08); job lists and runner.
- 22 Oct: five seeds and the fusion check (exp 09); pycocotools check; roadmap; meeting deck.
- 23–24 Oct: route-grouped CV, two seeds (exp 10–11).
- 25–26 Oct: MMDetection baselines and head ablations (12); model screen, RF-DETR-Seg (13–14); refiner (15); box fusion (16).
- 27 Oct: RF-DETR scale (17); Mask DINO (18); bottleneck-solutions report.
- 28 Oct – 1 Nov: RF-DETR route CV and class gate (19); IVCNZ re-scoring, metrics, cost, label-audit aid (20); route CV seed 1, gates, 3D evaluation (21); head ablations 2, RTMDet-Ins head, fence oversampling, 1488², mask-input refiner → 27.66, TTPLA (22); outline, figures, model card, checkpoint sync.

**From 2 Nov**
- The yolo11 640-px ladder (exp 01) and all 15 IVCNZ baselines (exp 20) retrained on the RTX 6000 Ada, so every number comes from one GPU type. The ladder matched within seed noise; the IVCNZ table now has all 15 models (grid overstatement 2.1–4.5×, range beats intensity in 15 of 15).
- Experiment 23: `RIR` against `IRI` (channel order) at the best YOLO26m recipe.

## To do before submitting

Needed for any version:
- Agree the IVCNZ framing with co-authors.
- Review the 26 vt7 sheets; a label fix becomes a dataset version agreed with the co-author.
- Pick the venue; restyle the figures for its template.
- Make the numbers consistent (below).

Cheap runs for the long version:
- Two more seeds of the mask-input refiner.
- Route CV of the mask-input refiner.
- BPR or CascadePSP as a refiner baseline; Boundary IoU.
- TTPLA with the stride-2 head and the stock loss.
- 3D evaluation of the 27.66 pipeline.
- A targeted arXiv / Xplore search for 2025–26 "P2 prototype" work.

Inconsistencies to settle in the text:
- Oracle values: outline 58 / 14 / 45 (YOLO26 column) vs ROADMAP and RESULTS 59 / 15 / 47 (YOLO11 column).
- IVCNZ overstatement: now 2.1–4.5× over all 15 models ("2–4.5×" in ROADMAP, RESULTS and the outline); `ppt.md` still says "about 2×".
- Head gain: +2.2 to +2.9, +2.16 / +2.74, +2.5 to +2.9 (scorers and seed counts mixed).
- Refiner gain on RF-DETR +2.9 (1008²) vs +1.6 (1248²); out-of-fold headline 16.35 (ungated) vs 16.87 / 16.73 (class gate).
- The outline's claim says "beyond the 27.3" and "holds on unseen routes", but the 27.7 pipeline has one seed and no route CV.
- ROADMAP says a short paper can stop after claim 3, but its venue table says a short paper needs all of P1.

## Prior work to cite or compare

- Bolya et al., YOLACT, ICCV 2019 — prototype resolution and small objects.
- Tang et al., Look Closer to Segment Better (BPR), CVPR 2021 — closest refiner.
- Cheng et al., CascadePSP, CVPR 2020; Wang et al., SegRefiner, NeurIPS 2023; Ke et al., Mask Transfiner, CVPR 2022; Zhang et al., RefineMask, CVPR 2021; Kirillov et al., PointRend, CVPR 2020.
- Dong et al., Online Pole Segmentation on Range Images for Long-term LiDAR Localization, RAS 2023 (semantic, not instance) — closest domain work.
- Cheng et al., Boundary IoU, CVPR 2021 — metric critique.
- Milioto et al., RangeNet++, IROS 2019.
