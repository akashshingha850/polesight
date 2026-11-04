# Audit of the grid mask scorer (experiment 27)

Test split. See `fusion/scorer_audit.py`.

## Every test pole moved 1 px (611 instances)

| Class | n | Mean IoU, native | Mean IoU, grid | IoU ≥ 0.75, native | IoU ≥ 0.75, grid |
|---|---:|---:|---:|---:|---:|
| all | 611 | 0.607 | 0.711 | 17.2% | 57.0% |
| fence_pole | 95 | 0.514 | 0.626 | 3.2% | 49.5% |
| gantry_sign_pole | 78 | 0.792 | 0.861 | 64.1% | 85.9% |
| light_pole | 314 | 0.563 | 0.694 | 5.7% | 51.3% |
| traffic_pole | 124 | 0.671 | 0.725 | 27.4% | 58.9% |

## A perfect mask on each grid (mask mAP50-95)

| Grid | Bilinear | Area | Touch |
|---|---:|---:|---:|
| 6.4 px (160×20, the paper's) | 27.17 | 10.34 | 5.59 |
| 4 px (256×32) | 27.92 | 61.64 | 13.93 |
| 2 px (512×64) | 26.66 | 98.99 | 70.18 |

## Ultralytics' validator, one checkpoint, three ground-truth paths (mask mAP50-95, seeds 0-2)

| Cell | Cell size | `eval.json` | `mask_ratio` 4 | Training `mask_ratio` | Drawn on own grid |
|---|---:|---:|---:|---:|---:|
| RRR@640 | 6.4 px | 9.03 ± 0.38 | 9.03 ± 0.38 | 9.03 ± 0.38 | 9.03 ± 0.38 |
| RRR@1024 | 4.0 px | 13.03 ± 0.31 | 13.03 ± 0.31 | 13.03 ± 0.31 | 13.03 ± 0.31 |
| RRR-mr2@1024 | 4.0 px | 11.67 ± 0.56 | 11.67 ± 0.56 | 6.99 ± 0.42 | 11.67 ± 0.56 |
| IRI-mr2@1024 | 4.0 px | 10.93 ± 0.33 | 10.93 ± 0.33 | 6.85 ± 0.27 | 10.93 ± 0.33 |
| IRI-mr2-p2@1024 | 2.0 px | 8.41 ± 0.18 | 8.41 ± 0.18 | 17.82 ± 0.30 | 17.82 ± 0.30 |
| IRI-mr1-p2-bc@1024 | 2.0 px | 6.61 ± 0.26 | 6.61 ± 0.26 | 12.31 ± 0.32 | 14.80 ± 0.87 |
