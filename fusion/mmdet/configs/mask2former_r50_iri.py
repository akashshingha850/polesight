# Mask2Former R50 (Cheng et al., CVPR 2022), instance segmentation, COCO-pretrained (MMDetection's
# lsj-50e instance checkpoint). Optimiser as published: AdamW lr 1e-4 at batch 16, backbone lr x0.1,
# weight decay 0.05, gradient clipping 0.01.
#
# Changes from the COCO recipe, all forced by the data:
# - native 1024x128 frames with flip only (_base_iri.py), as the PointRend baseline: COCO's large-scale
#   jitter (resize 0.1-2.0 on a 1024x1024 canvas) shrinks 1-3 px pole shafts out of existence;
# - batches padded to 128x1024 (h, w), not 1024x1024;
# - an epoch schedule for 870 frames (100 epochs = 5,300 iterations at batch 16) in place of 368,750
#   iterations; lr x0.1 at epochs 80 and 95, as the published 89% / 96% milestones.
# 100 queries are kept so the pretrained query embeddings load. The most poles in one frame is 15 (test) and
# 21 (train), so max_per_image 100 only drops low-score detections (the YOLO validators keep 300).
_base_ = ['mmdet::mask2former/mask2former_r50_8xb2-lsj-50e_coco.py', './_base_iri.py']
train_dataloader = {{_base_.iri_train_dataloader}}
val_dataloader = {{_base_.iri_val_dataloader}}
test_dataloader = {{_base_.iri_test_dataloader}}
val_evaluator = {{_base_.iri_val_evaluator}}
test_evaluator = {{_base_.iri_test_evaluator}}

num_classes = 4
pad = (128, 1024)  # (h, w)
model = dict(
    data_preprocessor=dict(batch_augments=[dict(type='BatchFixedSizePad', size=pad, img_pad_value=0, pad_mask=True,
                                                  mask_pad_value=0, pad_seg=False)]),
    panoptic_head=dict(num_things_classes=num_classes, num_stuff_classes=0,
                       loss_cls=dict(class_weight=[1.0] * num_classes + [0.1])),
    panoptic_fusion_head=dict(num_things_classes=num_classes, num_stuff_classes=0),
    test_cfg=dict(panoptic_on=False, semantic_on=False, instance_on=True, max_per_image=100))

max_epochs = 100
train_cfg = dict(_delete_=True, type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=5)
param_scheduler = [dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=250),
                   dict(type='MultiStepLR', by_epoch=True, begin=0, end=max_epochs, milestones=[80, 95], gamma=0.1)]
default_hooks = dict(checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=5, max_keep_ckpts=1,
                                     save_best='coco/segm_mAP', _delete_=True),
                     logger=dict(type='LoggerHook', interval=50))
log_processor = dict(by_epoch=True)
load_from = ('https://download.openmmlab.com/mmdetection/v3.0/mask2former/mask2former_r50_8xb2-lsj-50e_coco/'
             'mask2former_r50_8xb2-lsj-50e_coco_20220506_191028-41b088b6.pth')
