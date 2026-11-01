# IVCNZ baselines at the native frame

m variants retrained with the IVCNZ recipe (seed 0, 640 px); test mask mAP50-95 in points. *Paper* is the IVCNZ evaluation record; *grid* is the retrained checkpoint on the same Ultralytics grid; *native* and *pycocotools* score the same detections at the 1024×128 frame. YOLO26: one-to-one head. See `fusion/ivcnz_rescore.py`.

| Rendering | Model | Paper (grid) | Retrained (grid) | Native | pycocotools | Grid / native | Box mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|
| intensity | yolov8m-seg | 10.08 | 9.67 | 3.00 | 2.85 | 3.22× | 22.91 |
| intensity | yolo11m-seg | 9.31 | 9.07 | 2.74 | 2.57 | 3.31× | 23.02 |
| intensity | yolo26m-seg | 8.16 | 8.49 | 3.61 | 3.44 | 2.35× | 26.06 |
| range | yolov8m-seg | 10.55 | 11.23 | 4.04 | 3.85 | 2.78× | 26.88 |
| range | yolo11m-seg | 10.70 | 11.48 | 3.89 | 3.65 | 2.95× | 27.51 |
| range | yolo26m-seg | 9.30 | 8.66 | 4.05 | 3.80 | 2.14× | 29.06 |
