# Mask R-CNN R50-FPN + PointRend (Kirillov et al., CVPR 2020), MMDetection's 3x schedule
# (36 epochs, SGD lr 0.02 at batch 16 as published for 8 GPUs x 2), COCO-pretrained.
# Native 1024x128 input; test settings matched to the YOLO validators (score >= 0.001, <= 300 dets).
_base_ = ['mmdet::point_rend/point-rend_r50-caffe_fpn_ms-3x_coco.py', './_base_iri.py']
train_dataloader = {{_base_.iri_train_dataloader}}
val_dataloader = {{_base_.iri_val_dataloader}}
test_dataloader = {{_base_.iri_test_dataloader}}
val_evaluator = {{_base_.iri_val_evaluator}}
test_evaluator = {{_base_.iri_test_evaluator}}

model = dict(
    roi_head=dict(bbox_head=dict(num_classes=4), mask_head=dict(num_classes=4), point_head=dict(num_classes=4)),
    test_cfg=dict(rcnn=dict(score_thr=0.001, max_per_img=300)))
train_cfg = dict(max_epochs=36, val_interval=6)
default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=6, max_keep_ckpts=1, save_best='coco/segm_mAP'),
                     logger=dict(type='LoggerHook', interval=50))
load_from = ('https://download.openmmlab.com/mmdetection/v2.0/point_rend/point_rend_r50_caffe_fpn_mstrain_3x_coco/'
             'point_rend_r50_caffe_fpn_mstrain_3x_coco-e0ebb6b7.pth')
