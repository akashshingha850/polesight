# RTMDet-Ins-m (Lyu et al., 2022), COCO-pretrained, its own augmentation recipe adapted to PoleSight:
# mosaic / mixup / random-resize-crop at a 1024 canvas (as the YOLO runs' mosaic at imgsz 1024),
# HSV jitter removed (it remixes the packed modalities; the YOLO runs use hsv=0 too), 100 epochs (as YOLO)
# with the last 10 in the no-mosaic stage. AdamW lr scaled linearly from 0.004 @ batch 256 to batch 16.
# Test: native 1024x128 (padded to a multiple of 32), score >= 0.001, <= 300 dets (as the YOLO validators).
_base_ = ['mmdet::rtmdet/rtmdet-ins_m_8xb32-300e_coco.py', './_base_iri.py']
val_evaluator = {{_base_.iri_val_evaluator}}
test_evaluator = {{_base_.iri_test_evaluator}}

max_epochs, stage2_num_epochs, base_lr, canvas = 100, 10, 0.004 * 16 / 256, (1024, 1024)
model = dict(bbox_head=dict(num_classes=4), test_cfg=dict(score_thr=0.001, max_per_img=300))

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True, poly2mask=False),  # train_poly.json: polygons
    dict(type='CachedMosaic', img_scale=canvas, pad_val=114.0),
    dict(type='RandomResize', scale=(2048, 2048), ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=canvas, recompute_bbox=True, allow_negative_crop=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=canvas, pad_val=dict(img=(114, 114, 114))),
    dict(type='CachedMixUp', img_scale=canvas, ratio_range=(1.0, 1.0), max_cached_images=20, pad_val=(114, 114, 114)),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1)),
    dict(type='PackDetInputs'),
]
train_pipeline_stage2 = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True, poly2mask=False),  # train_poly.json: polygons
    dict(type='RandomResize', scale=canvas, ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=canvas, recompute_bbox=True, allow_negative_crop=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=canvas, pad_val=dict(img=(114, 114, 114))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1)),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='Pad', size_divisor=32, pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]
# Same data as the shared iri_* dataloaders (paths and classes from _base_iri.py), with RTMDet's pipelines
# and plain batching (the mosaic canvas is square, so aspect-ratio batching does not apply).
data_root, metainfo = {{_base_.iri_data_root}}, {{_base_.iri_metainfo}}
train_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=6, persistent_workers=True, pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='coco/IRI/train_poly.json',  # polygons (export_coco.py): RTMDet's augmentation needs them
                 data_prefix=dict(img='IRI/train/images/'), filter_cfg=dict(filter_empty_gt=True, min_size=1),
                 pipeline=train_pipeline))
val_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='coco/IRI/valid.json',
                 data_prefix=dict(img='IRI/valid/images/'), test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo, ann_file='coco/IRI/test.json',
                 data_prefix=dict(img='IRI/test/images/'), test_mode=True, pipeline=test_pipeline))

train_cfg = dict(max_epochs=max_epochs, val_interval=10, dynamic_intervals=[(max_epochs - stage2_num_epochs, 1)])
# Batch 8 x 2 accumulation steps = effective batch 16 at the same lr: RTMDet-Ins's full-map mask loss
# on the 1024x1024 mosaic canvas does not fit 48 GB at batch 16 (OOM at ~45 GB).
optim_wrapper = dict(optimizer=dict(lr=base_lr), accumulative_counts=2)
param_scheduler = [
    dict(type='LinearLR', start_factor=1.0e-5, by_epoch=False, begin=0, end=1000),
    dict(type='CosineAnnealingLR', eta_min=base_lr * 0.05, begin=max_epochs // 2, end=max_epochs,
         T_max=max_epochs // 2, by_epoch=True, convert_to_iter_based=True),
]
default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=10, max_keep_ckpts=1, save_best='coco/segm_mAP'),
                     logger=dict(type='LoggerHook', interval=50))
custom_hooks = [
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002, update_buffers=True, priority=49),
    dict(type='PipelineSwitchHook', switch_epoch=max_epochs - stage2_num_epochs, switch_pipeline=train_pipeline_stage2),
]
load_from = ('https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_m_8xb32-300e_coco/'
             'rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth')
