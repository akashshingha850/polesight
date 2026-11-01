# Cost of the main pipelines

Parameters, GFLOPs per forward pass at the prediction input size (convolutions, matmuls and attention; `grid_sample` not counted), batch-1 end-to-end latency (fp32), and training wall-clock on one RTX 6000 Ada (memory: reserved GPU memory as Ultralytics logs it). See `fusion/cost_eval.py`.

| Component | Input | Params (M) | GFLOPs | ms / frame | Training (h) | Training memory (GB) |
|---|---|---:|---:|---:|---:|---:|
| YOLO26m-seg stock, range, 640 px (IVCNZ recipe) | 640×96 | 23.5 | 18.2 | — | 0.31 | 10.8 |
| YOLO26m-seg stock head, IRI, 1024 px, mask_ratio 2 | 1024×128 | 23.5 | 38.8 | 6.2 | 1.02 | 34.3 |
| YOLO26m-seg best recipe (P2 head, box-cropped loss) | 1024×128 | 23.9 | 51.8 | 6.5 | 2.46 | 35.9 |
| Crop refiner (per 100 boxes) | 100 × 96×96 | 1.9 | 261.4 | 19.0 (100 boxes per frame) | 0.07 | — |
| RF-DETR-Seg Medium 1008² | 1008×1008 | 37.6 | 866.9 | 39.8 | 2.69 | — |
| RF-DETR-Seg Medium 1248² | 1248×1248 | 39.0 | 1654.1 | 80.1 | 4.13 | — |
