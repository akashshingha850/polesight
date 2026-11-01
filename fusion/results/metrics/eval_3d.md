# 3D evaluation: point-level masks and pole localisation (test split)

Each pixel with a return is one LiDAR point (slant range from `range_filtered`, azimuth from the column). Point mask AP: pycocotools with masks restricted to returns. Localisation: pole position = median of its points in the horizontal plane (slant range, so distances are conservative), same-class greedy matching within d. Seed means. See `fusion/eval_3d.py`.

| Pipeline | Seeds | Point mask mAP50-95 | Point mask mAP50 | Loc. AP @0.5 m | Loc. AP @1 m | F1 @0.5 m | F1 @1 m | Median error (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px | 3 | 9.53 | 30.55 | 44.91 | 53.27 | 0.452 | 0.515 | 0.17 |
| YOLO26m-seg best recipe (IRI, 1024, P2 head, box-cropped loss) | 5 | 25.67 | 58.28 | 57.24 | 63.95 | 0.574 | 0.603 | 0.07 |
| + refiner | 5 | 30.05 | 60.06 | 58.84 | 65.79 | 0.579 | 0.611 | 0.06 |
| RF-DETR-Seg Medium 1248² | 3 | 31.89 | 63.44 | 62.16 | 67.12 | 0.679 | 0.710 | 0.06 |
| + class-gated refiner | 3 | 33.81 | 65.05 | 61.96 | 66.94 | 0.681 | 0.709 | 0.06 |
| Box fusion RF-DETR 1248² + 1008², refiner | 1 | 34.33 | 67.95 | 65.62 | 71.89 | 0.703 | 0.735 | 0.06 |
| Box fusion, class-gated refiner inside the fusion | 1 | 35.08 | 67.92 | 66.46 | 70.78 | 0.705 | 0.731 | 0.06 |

0 ground-truth poles have no return inside their mask and are left out of the 3D scores.
