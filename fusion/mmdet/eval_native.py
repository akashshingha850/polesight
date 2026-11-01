#!/usr/bin/env python3
"""Score an MMDetection checkpoint on the PoleSight test split with the shared native COCO evaluation.

Predictions (masks pasted back at the original 1024x128 frame by MMDetection, scores, labels) are
encoded as RLE and scored by ``fusion/coco_native.coco_map`` against ``coco_native.gt_dataset``: the
same ground truth and the same pycocotools settings (segm, maxDets 300) as ``fusion/check_native_coco.py``
uses for the YOLO models.

    .venv-mmdet/bin/python fusion/mmdet/eval_native.py <config> <checkpoint> <out.json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fusion"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # custom modules named in configs (s2_head.py)
import coco_native as cn  # noqa: E402


def evaluate(config: str, checkpoint, out: Path, layout: str = "IRI", device: str = "cuda:0") -> dict:
    import torch
    from mmdet.apis import inference_detector, init_detector

    model = init_detector(str(config), str(checkpoint), device=device)
    split = ROOT / "fusion" / "data" / layout / "test"
    gt = cn.gt_dataset(split)
    for im in gt["images"][:5]:  # warm-up (CUDA context, cuDNN autotuning) outside the timed loop
        inference_detector(model, str(split / "images" / im["file_name"]))
    dets, t_infer = [], 0.0
    for im in gt["images"]:
        path = str(split / "images" / im["file_name"])
        torch.cuda.synchronize()
        t0 = time.time()
        r = inference_detector(model, path).pred_instances
        torch.cuda.synchronize()
        t_infer += time.time() - t0
        masks, scores, labels = r.masks.cpu().numpy(), r.scores.cpu().numpy(), r.labels.cpu().numpy()
        boxes = r.bboxes.cpu().numpy()  # xyxy; box mAP separates detection from mask quality
        for m, b, s, c in zip(masks, boxes, scores, labels):
            dets.append({"image_id": im["id"], "category_id": int(c), "segmentation": cn.rle(m), "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    res = cn.coco_map(gt, dets)
    rec = {"config": str(config), "checkpoint": str(checkpoint), "n_images": len(gt["images"]), "n_dets": len(dets),
           "mask": res["segm"], "box": res.get("bbox"), "ms_per_image": 1000 * t_infer / len(gt["images"]),
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"{out.parent.name}: mask {res['segm']['mAP50-95'] * 100:.2f} (pycocotools, native GT)")
    return rec


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
