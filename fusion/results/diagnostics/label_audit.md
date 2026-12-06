# Label audit aid: confident detections that disagree with the labels

Route-CV RF-DETR-Seg 1248² (seed 0) on its held-out routes; detections of score ≥ 0.5. *Unlabeled*: overlaps no label (box IoU < 0.1). *Partial*: matched (same class, IoU ≥ 0.3) but more than 1.5× the label's height. Either can be a model error or a label error; the review sheets decide. See `fusion/label_audit.py`.

| Route | Frames | Instances | Unlabeled per 100 frames | Partial per 100 frames |
|---|---:|---:|---:|---:|
| Hava_E18 | 300 | 862 | 16.0 | 5.0 |
| Knuutilanranta | 59 | 202 | 18.6 | 3.4 |
| alakylantie/University-tuira-isko | 217 | 1881 | 61.8 | 28.6 |
| alakylantie/isko-university | 41 | 311 | 102.4 | 22.0 |
| vt22 | 132 | 543 | 39.4 | 12.1 |
| vt7 | 207 | 1313 | 39.6 | 8.2 |
| x200go | 132 | 1007 | 109.1 | 28.0 |

Review sheets for vt7: `results/diagnostics/label_audit_vt7/sheet_NN.png` (not in git: `fusion/release/sync.py pull fusion/results/diagnostics/label_audit_vt7`, or regenerate with `label_audit.py`), 8 frames each, most disagreements first (70 of 207 frames flagged). Green: label outline; blue: matched detection; orange: partial (detection box); red: unlabeled (detection box). Intensity channel, rows doubled.
