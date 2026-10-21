"""Box-cropped loss with full-resolution targets on the yolo11m-seg p2 head (README "Box-cropped loss ...").
mask_ratio 1 (main) and mask_ratio 2 (control: isolates the loss change). Score: score.sh (--tag boxcrop).
"""
from jobs import SEEDS, fused

JOBS = [fused("yolo11m-seg", "IRI", s, 1024, mr, proto="p2", box_crop=True) for s in SEEDS for mr in (1, 2)]
