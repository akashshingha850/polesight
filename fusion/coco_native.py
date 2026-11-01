"""Shared COCO-format tools for scoring any framework on the native PoleSight frames.

Used by ``check_native_coco.py`` (Ultralytics models) and ``mmdet/`` (MMDetection baselines), so every
model is scored by the official COCO evaluation (``pycocotools``) against *identical* ground truth:
the label polygons rasterised at the native 1024x128 frame with ``cv2.fillPoly``, exactly as
``fuse_eval._gt_native`` does (including Ultralytics' removal of rows with a duplicate class and box),
stored as RLE so no framework re-rasterises them.

    gt_dataset(split_dir)            -> COCO ground-truth dict for <layout>/<split>/{images,labels}
    rle(mask) / coco_map(gt, dets)   -> RLE encoding / segm mAP at maxDets 300 (as the validators)
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
from yaml import safe_load as yaml_load
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES = ["fence_pole", "gantry_sign_pole", "light_pole", "traffic_pole"]


def rle(m: np.ndarray) -> dict:
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def _boxes(segs: list[np.ndarray]) -> np.ndarray:
    """xywh boxes of normalised polygons, as ``ultralytics.utils.ops.segments2boxes``."""
    out = []
    for s in segs:
        x, y = s.T
        out.append([x.min(), y.min(), x.max(), y.max()])
    b = np.array(out, dtype=np.float32)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)


def label_rows(label_file: Path) -> list[list[str]]:
    """Rows of one YOLO polygon label file, without duplicate (class, box) rows (as Ultralytics)."""
    rows = [v for v in (line.split() for line in (label_file.read_text().splitlines() if label_file.exists() else []))
            if len(v) >= 7]
    if rows:  # drop rows with a duplicate (class, box), exactly as Ultralytics' verify_image_label does
        segs = [np.array(v[1:], dtype=np.float32).reshape(-1, 2) for v in rows]
        lb = np.concatenate((np.array([v[0] for v in rows], dtype=np.float32)[:, None], _boxes(segs)), 1)
        _, keep = np.unique(lb, axis=0, return_index=True)
        rows = [rows[i] for i in sorted(keep)]
    return rows


def label_masks(label_file: Path, h: int, w: int) -> tuple[list[int], list[np.ndarray]]:
    """Classes and native-resolution binary masks of one YOLO polygon label file."""
    cls, masks = [], []
    for v in label_rows(label_file):
        pts = np.array(v[1:], dtype=np.float64).reshape(-1, 2) * [w, h]
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        cls.append(int(v[0]))
        masks.append(m.astype(bool))
    return cls, masks


def gt_dataset(split_dir: Path, polygons: bool = False) -> dict:
    """COCO ground truth for ``<split_dir>/images/*.png`` with YOLO labels in ``<split_dir>/labels``.

    Masks are native-resolution RLE (what every model is scored against). ``polygons=True`` instead
    stores the label polygons in pixel coordinates (same rows), for training pipelines whose mask
    augmentation needs polygons (RTMDet's mosaic / resize / crop are far too slow on bitmaps).
    """
    images, anns = [], []
    yaml = split_dir.parent / "data.yaml"  # class names of the dataset (PoleSight layouts and TTPLA)
    names = list(yaml_load(yaml.read_text()).get("names", CLASSES)) if yaml.exists() else CLASSES
    for i, img in enumerate(sorted((split_dir / "images").glob("*.png"))):
        h, w = cv2.imread(str(img), cv2.IMREAD_UNCHANGED).shape[:2]
        images.append({"id": i, "file_name": img.name, "height": h, "width": w})
        lf = split_dir / "labels" / f"{img.stem}.txt"
        for v, (c, m) in zip(label_rows(lf), zip(*label_masks(lf, h, w))):
            e = rle(m)
            seg = [[float(x) for x in (np.array(v[1:], dtype=np.float64).reshape(-1, 2) * [w, h]).ravel()]] if polygons else e
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "segmentation": seg,
                         "area": float(mask_utils.area(e)), "bbox": [float(x) for x in mask_utils.toBbox(e)], "iscrowd": 0})
    return {"info": {}, "licenses": [], "images": images, "annotations": anns,
            "categories": [{"id": k, "name": n} for k, n in enumerate(names)]}


def coco_map(gt: dict, dets: list[dict], iou_thrs: np.ndarray | None = None) -> dict:
    """segm (and bbox, when detections carry one) mAP at maxDets 300, all areas.

    ``COCOeval.summarize()`` hard-codes maxDets=100 for its first line, so the precision array is
    read directly at maxDets=300 (index 2), area "all" (index 0): [T iou, R recall, K class, A, M].
    ``iou_thrs`` replaces COCO's 0.50:0.95 (``mAP50-95`` is then the mean over these thresholds and
    ``mAP50`` the AP at the first one).
    """
    g = COCO()
    g.dataset = gt
    g.createIndex()
    out = {}
    has_box = bool(dets) and all("bbox" in d for d in dets)
    names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    for iou_type in ("segm", "bbox"):
        if iou_type == "bbox" and not has_box:
            continue
        # loadRes edits the detections in place (adds boxes, areas, ids): give each pass its own copy
        ev = COCOeval(g, g.loadRes(copy.deepcopy(dets)) if dets else COCO(), iou_type)
        ev.params.maxDets = [1, 10, 300]
        if iou_thrs is not None:
            ev.params.iouThrs = np.asarray(iou_thrs, float)
        ev.evaluate()
        ev.accumulate()
        prec = ev.eval["precision"][:, :, :, 0, 2]
        ap = lambda x: float(x[x > -1].mean()) if (x > -1).any() else 0.0  # noqa: E731
        out[iou_type] = {"mAP50-95": ap(prec), "mAP50": ap(prec[0]),
                         "per_class": {names[k]: ap(prec[:, :, k]) for k in range(prec.shape[2])}}
    return out
