"""Experiment 23: channel order of the early-fusion input, RIR against IRI (RESULTS.md "Channel order: IRI or RIR").
IRI ([I, R, I]) fills the third slot of the COCO-pretrained 3-channel stem with intensity, so range, the stronger
single modality (range beats intensity in all 15 IVCNZ baselines of experiment 20), gets only one slot. RIR
([R, I, R]) is the control: same encoding, same information, range in two slots. Both layouts read the same in BGR and RGB, so
the order cannot be flipped by the loader. Best yolo26m-seg recipe (1024 px, mask_ratio 1, p2 head, box-cropped
loss), seeds 0-2, paired with the IRI and RRR runs of experiment 09. Data: build_fusion_data.py writes fusion/data/RIR.
Seed 1 collapsed under fp16 AMP (NaN from epoch 19 on; the run is kept in logs/failed/fp16_collapsed_*) and is rerun in bf16
(``-bf16``), as the collapsed runs of experiments 10-12 and 22b.
Score: score.sh 23.
"""
from jobs import SEEDS, fused

JOBS = [fused("yolo26m-seg", "RIR", s, imgsz=1024, mask_ratio=1, proto="p2", box_crop=True) for s in (0, 2)]
JOBS += [fused("yolo26m-seg", "RIR", 1, imgsz=1024, mask_ratio=1, proto="p2", box_crop=True, bf16=True)]
