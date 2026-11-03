# IVCNZ baselines at the native frame

All 15 models retrained with the IVCNZ recipe (seed 0, 640 px, batch 16; the paper used 8 or 4 for 7 of them); test mask mAP50-95 in points. *Paper* is the IVCNZ evaluation record; *grid* is the retrained checkpoint on the same Ultralytics grid; *native* and *pycocotools* score the same detections at the 1024×128 frame. YOLO26: one-to-one head. See `fusion/ivcnz_rescore.py`.

| Rendering | Model | Paper (grid) | Retrained (grid) | Native | pycocotools | Grid / native | Box mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| intensity | yolov8n-seg | 8.09 | 9.23 | 2.05 | 2.04 | 4.51× | 19.39 |
| intensity | yolov8s-seg | 9.16 | 9.92 | 2.25 | 2.17 | 4.40× | 20.68 |
| intensity | yolov8m-seg | 10.08 | 9.67 | 3.00 | 2.85 | 3.22× | 22.91 |
| intensity | yolov8l-seg | 10.43 | 9.41 | 2.77 | 2.55 | 3.40× | 23.32 |
| intensity | yolov8x-seg | 10.30 | 9.79 | 2.87 | 2.68 | 3.41× | 23.03 |
| intensity | yolo11n-seg | 8.54 | 8.09 | 2.18 | 2.12 | 3.71× | 20.65 |
| intensity | yolo11s-seg | 8.79 | 10.17 | 2.68 | 2.61 | 3.80× | 22.22 |
| intensity | yolo11m-seg | 9.31 | 9.07 | 2.74 | 2.57 | 3.31× | 23.02 |
| intensity | yolo11l-seg | 9.75 | 9.95 | 3.10 | 2.97 | 3.21× | 23.73 |
| intensity | yolo11x-seg | 8.63 | 10.09 | 3.12 | 2.98 | 3.23× | 22.41 |
| intensity | yolo26n-seg | 7.82 | 6.21 | 1.76 | 1.72 | 3.52× | 17.76 |
| intensity | yolo26s-seg | 8.37 | 7.39 | 2.98 | 2.88 | 2.48× | 23.89 |
| intensity | yolo26m-seg | 8.16 | 8.49 | 3.61 | 3.44 | 2.35× | 26.06 |
| intensity | yolo26l-seg | 7.93 | 8.52 | 3.37 | 3.17 | 2.53× | 25.11 |
| intensity | yolo26x-seg | 8.08 | 7.57 | 1.96 | 1.95 | 3.85× | 20.65 |
| range | yolov8n-seg | 10.26 | 11.34 | 3.66 | 3.58 | 3.10× | 24.83 |
| range | yolov8s-seg | 10.10 | 11.34 | 3.34 | 3.18 | 3.39× | 25.11 |
| range | yolov8m-seg | 10.55 | 11.23 | 4.04 | 3.85 | 2.78× | 26.88 |
| range | yolov8l-seg | 10.79 | 10.50 | 3.80 | 3.61 | 2.76× | 26.51 |
| range | yolov8x-seg | 10.65 | 10.87 | 3.89 | 3.64 | 2.79× | 26.67 |
| range | yolo11n-seg | 11.16 | 11.08 | 3.34 | 3.30 | 3.32× | 23.27 |
| range | yolo11s-seg | 11.11 | 11.42 | 3.88 | 3.78 | 2.94× | 26.26 |
| range | yolo11m-seg | 10.70 | 11.48 | 3.89 | 3.65 | 2.95× | 27.51 |
| range | yolo11l-seg | 11.93 | 11.41 | 3.64 | 3.43 | 3.13× | 27.45 |
| range | yolo11x-seg | 10.97 | 10.62 | 3.52 | 3.38 | 3.02× | 25.80 |
| range | yolo26n-seg | 8.62 | 8.44 | 3.44 | 3.40 | 2.45× | 24.56 |
| range | yolo26s-seg | 9.49 | 9.90 | 4.01 | 3.87 | 2.47× | 27.60 |
| range | yolo26m-seg | 9.30 | 8.66 | 4.05 | 3.80 | 2.14× | 29.06 |
| range | yolo26l-seg | 9.10 | 8.64 | 3.89 | 3.72 | 2.22× | 29.34 |
| range | yolo26x-seg | 7.96 | 8.70 | 2.83 | 2.70 | 3.07× | 22.61 |
