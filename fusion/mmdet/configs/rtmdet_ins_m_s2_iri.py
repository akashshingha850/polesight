# RTMDet-Ins-m with the YOLO mask fix (s2_head.py): stride-2 prototypes fed from the backbone's stride-4 stage, and a
# box-cropped full-resolution mask loss (48x48 points per positive, as YOLO's). Everything else is rtmdet_ins_m_iri.py.
_base_ = ['./rtmdet_ins_m_iri.py']
custom_imports = dict(imports=['s2_head'], allow_failed_imports=False)  # fusion/mmdet is on sys.path (train.py, eval_native.py)
model = dict(
    backbone=dict(out_indices=(1, 2, 3, 4)),  # + stage 1, stride 4
    neck=dict(type='CSPNeXtPAFPNP2'),
    bbox_head=dict(type='RTMDetInsS2Head', p2_channels=96, mask_stride=2, crop_grid=48))
