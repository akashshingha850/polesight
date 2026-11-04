# The ladder under the IVCNZ mask scorer: yolo26m-seg

Test split, seeds 0-2, mask mAP50-95 (mean ± std). `paper grid` is the 160x20 grid for every run; `logit` and `touch` are the two ways to bring a finer prediction onto it. See `fusion/grid_ladder_eval.py`.

| Cell | Native | Validator (`eval.json`) | Paper grid, logit | Paper grid, touch |
|---|---:|---:|---:|---:|
| RRR@640 | 4.53 ± 0.32 | 9.03 ± 0.38 | 9.03 ± 0.38 | 9.03 ± 0.38 |
| RRR@1024 | 12.47 ± 0.67 | 13.03 ± 0.31 | 5.20 ± 0.22 | 2.84 ± 0.14 |
| RRR-mr2@1024 | 15.60 ± 0.64 | 11.67 ± 0.56 | 7.01 ± 0.44 | 2.54 ± 0.25 |
| IRI-mr2@1024 | 16.60 ± 0.43 | 10.93 ± 0.33 | 6.64 ± 0.24 | 2.58 ± 0.20 |
| IRI-mr2-p2@1024 | 18.24 ± 0.19 | 8.41 ± 0.18 | 6.70 ± 0.65 | 2.63 ± 0.23 |
| IRI-mr1-p2-bc@1024 | 19.46 ± 0.23 | 6.61 ± 0.26 | 4.66 ± 0.43 | 3.03 ± 0.14 |
