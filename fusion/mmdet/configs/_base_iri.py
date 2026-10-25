# Shared dataset settings for the MMDetection baselines (fusion/README.md "MMDetection baselines").
# Packed early-fusion images [I, R, I] (fusion/build_fusion_data.py) with the COCO ground truth from
# fusion/mmdet/export_coco.py (native-resolution RLE masks, identical to what fuse_eval.py scores).
#
# Every key is prefixed iri_ so this file can sit next to an MMDetection model config in _base_
# (mmengine forbids duplicate keys across bases); model configs assign them, e.g.
#     train_dataloader = {{_base_.iri_train_dataloader}}
# The dataloader dicts carry _delete_=True so they replace MMDetection's COCO settings instead of
# merging into them. Paths are relative to this file, so the configs work from any directory.
iri_data_root = '{{fileDirname}}/../../data/'
iri_metainfo = dict(classes=('fence_pole', 'gantry_sign_pole', 'light_pole', 'traffic_pole'))

# Native resolution, as the 1024-px YOLO runs: images stay 1024x128 (keep_ratio, no upscaling)
iri_train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='Resize', scale=(1024, 128), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]
iri_test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 128), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

iri_train_dataloader = dict(
    _delete_=True, batch_size=16, num_workers=6, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True), batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(type='CocoDataset', data_root=iri_data_root, metainfo=iri_metainfo, ann_file='coco/IRI/train.json',
                 data_prefix=dict(img='IRI/train/images/'), filter_cfg=dict(filter_empty_gt=True, min_size=1),
                 pipeline=iri_train_pipeline))
iri_val_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=iri_data_root, metainfo=iri_metainfo, ann_file='coco/IRI/valid.json',
                 data_prefix=dict(img='IRI/valid/images/'), test_mode=True, pipeline=iri_test_pipeline))
iri_test_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=iri_data_root, metainfo=iri_metainfo, ann_file='coco/IRI/test.json',
                 data_prefix=dict(img='IRI/test/images/'), test_mode=True, pipeline=iri_test_pipeline))
# Validation selects the best checkpoint only. Reported numbers come from fusion/mmdet/eval_native.py
# (pycocotools, maxDets 300, native GT): the same scoring as the YOLO models in check_native_coco.py.
iri_val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=iri_data_root + 'coco/IRI/valid.json',
                         metric=['bbox', 'segm'], format_only=False)
iri_test_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=iri_data_root + 'coco/IRI/test.json',
                          metric=['bbox', 'segm'], format_only=False)
