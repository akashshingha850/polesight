#!/usr/bin/env python3
"""Check the native-resolution mask metric against pycocotools (experiment 09).

``fuse_eval.py`` scores masks at the original 1024x128 frame with Ultralytics' matching and AP code
(its ``SegmentMetrics``). This script records exactly the binary masks that native scoring
compares (predictions after upsampling, box crop and rescaling; ground truth rasterised from the
label polygons), encodes them as RLE, and runs the official COCO evaluation (``COCOeval``, segm)
on them, with ``maxDets = 300`` as in the validator. The two should agree up to the known
differences between the implementations (COCO matches each class's detections greedily in score
order at each threshold; Ultralytics matches by IoU), so a small gap is expected and a large one
would point to a scoring bug.

Writes ``fusion/results/native_coco_check.{md,json}``.

    python fusion/check_native_coco.py                                     # the headline cells
    python fusion/check_native_coco.py --runs yolo11m-seg_IRI-mr2_1024_s0  # specific runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fuse_eval as fe  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "fusion" / "runs"
OUT = ROOT / "fusion" / "results"
DEFAULT_RUNS = [f"{m}_{arm}_1024_s0" for m in ("yolo11m-seg", "yolo26m-seg") for arm in ("RRR-mr2", "IRI-mr2", "IRI-mr1-p2-bc")]


class RecordingValidator(fe.FusedValidator):
    """Native scoring as usual, plus a copy of the compared masks for pycocotools."""

    records: list = []

    def _process_batch(self, preds, batch):
        tp = super()._process_batch(preds, batch)
        h0, w0 = (int(x) for x in batch["ori_shape"])
        n = preds["cls"].shape[0]
        pm = (ops.scale_masks(preds["masks"][None].float(), (h0, w0), ratio_pad=batch["ratio_pad"])[0] > 0.5
              if n else np.zeros((0, h0, w0), bool))
        self.records.append({
            "file": Path(batch["im_file"]).name, "hw": (h0, w0),
            "gt_cls": batch["cls"].cpu().numpy().astype(int), "gt": batch["native_masks"].cpu().numpy().astype(bool),
            "cls": preds["cls"].cpu().numpy().astype(int), "conf": preds["conf"].cpu().numpy(),
            "masks": pm.cpu().numpy() if n else pm,
        })
        return tp


def rle(m: np.ndarray) -> dict:
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def coco_map(records: list, nc: int) -> dict:
    images, anns, dets = [], [], []
    for i, r in enumerate(records):
        images.append({"id": i, "file_name": r["file"], "height": r["hw"][0], "width": r["hw"][1]})
        for c, m in zip(r["gt_cls"], r["gt"]):
            e = rle(m)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(c), "segmentation": e,
                         "area": float(mask_utils.area(e)), "bbox": list(mask_utils.toBbox(e)), "iscrowd": 0})
        for c, s, m in zip(r["cls"], r["conf"], r["masks"]):
            dets.append({"image_id": i, "category_id": int(c), "segmentation": rle(m), "score": float(s)})
    gt = COCO()
    gt.dataset = {"info": {}, "licenses": [], "images": images, "annotations": anns, "categories": [{"id": k} for k in range(nc)]}
    gt.createIndex()
    ev = COCOeval(gt, gt.loadRes(dets) if dets else COCO(), "segm")
    ev.params.maxDets = [1, 10, 300]
    ev.evaluate()
    ev.accumulate()
    # COCOeval.summarize() hard-codes maxDets=100 for its first line, so read the precision array
    # directly at maxDets=300 (index 2), area "all" (index 0): [T iou, R recall, K class, A, M]
    prec = ev.eval["precision"][:, :, :, 0, 2]
    ap = lambda x: float(x[x > -1].mean()) if (x > -1).any() else 0.0  # noqa: E731
    return {"mAP50-95": ap(prec), "mAP50": ap(prec[0])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    a = ap.parse_args()
    rows = []
    for name in a.runs:
        rec = json.loads((RUNS / name / "eval.json").read_text())
        data = fe.DATA / rec["layout"] / "data.yaml"
        RecordingValidator.records = []
        _, s = fe.evaluate([(RUNS / name / "train" / "weights" / "best.pt", None)], data, rec["imgsz"], native=True,
                           validator_cls=RecordingValidator)
        c = coco_map(RecordingValidator.records, nc=4)
        rows.append({"run": name, "native_mAP50-95": s["mask_map"], "native_mAP50": s["mask_map50"],
                     "coco_mAP50-95": c["mAP50-95"], "coco_mAP50": c["mAP50"]})
        print(f"{name}: native {s['mask_map'] * 100:.2f} / pycocotools {c['mAP50-95'] * 100:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "native_coco_check.json").write_text(json.dumps(rows, indent=2) + "\n")
    L = ["# Native mask metric vs pycocotools", "",
         "Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) "
         "and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.", "",
         "| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['run']} | {r['native_mAP50-95'] * 100:.2f} | {r['coco_mAP50-95'] * 100:.2f} | "
                 f"{(r['coco_mAP50-95'] - r['native_mAP50-95']) * 100:+.2f} | {r['native_mAP50'] * 100:.2f} | {r['coco_mAP50'] * 100:.2f} |")
    (OUT / "native_coco_check.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT}/native_coco_check.{{md,json}}")


if __name__ == "__main__":
    main()
