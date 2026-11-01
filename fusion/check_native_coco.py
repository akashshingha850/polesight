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

A run can also be a named ensemble, ``<name>=<run>+<run>+...``: its members' predictions are merged by
``fuse_eval``'s weighted box fusion with mask averaging (the late-fusion path) before scoring. Name it like
a run (e.g. ``yolo26m-seg_IRI-mr1-p2-bc-ens5_1024_s0``) so ``compare_baselines.py`` files it as a cell.
A member ``<run>@flip`` sees the horizontally flipped frames (flip test-time augmentation), e.g.
``yolo26m-seg_IRI-mr1-p2-bc-tta_1024_s0=<run>+<run>@flip``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coco_native as cn  # noqa: E402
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
            # boxes in the original frame (xyxy), for second-stage refiners (refine_eval.py)
            "boxes": (ops.scale_boxes(batch["imgsz"], preds["bboxes"].clone(), (h0, w0), ratio_pad=batch["ratio_pad"]).cpu().numpy()
                      if n else np.zeros((0, 4), np.float32)),
        })
        return tp


def coco_dets(records: list, gt: dict) -> list[dict]:
    """The recorded predictions as COCO detections, keyed to ``gt``'s image ids by file name."""
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    return [{"image_id": ids[r["file"]], "category_id": int(c), "segmentation": cn.rle(m), "score": float(s)}
            for r in records for c, s, m in zip(r["cls"], r["conf"], r["masks"])]


def check_gt(records: list, gt: dict) -> None:
    """The native ground truth the validator compared must equal the shared COCO ground truth."""
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    for r in records:
        mine = sorted(mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))["counts"] for m in r["gt"])
        theirs = sorted(a["segmentation"]["counts"].encode() for a in by_img.get(ids[r["file"]], []))
        assert mine == theirs, f"ground truth differs for {r['file']}"


def record(spec: str, split: str = "test", device: str = "0") -> tuple[str, list[str], list, dict, dict]:
    """Native scoring of a run or ensemble spec on ``split`` (a data.yaml key: train / val / test), keeping
    the compared masks and boxes.

    Returns (name, members, records, native summary, shared COCO ground truth). The recorded native
    ground truth is checked against the shared one (``coco_native.gt_dataset``) before returning.
    """
    name, _, ens = spec.partition("=")
    members = ens.split("+") if ens else [name]
    runs = [m.removesuffix("@flip") for m in members]
    rec = json.loads((RUNS / runs[0] / "eval.json").read_text())  # layout and imgsz are shared by the members
    data = fe.DATA / rec["layout"] / "data.yaml"
    RecordingValidator.records = []
    _, s = fe.evaluate([(RUNS / r / "train" / "weights" / "best.pt", None, m.endswith("@flip")) for r, m in zip(runs, members)],
                       data, rec["imgsz"], split=split, native=True, validator_cls=RecordingValidator, device=device)
    gt = cn.gt_dataset(fe.DATA / rec["layout"] / {"val": "valid"}.get(split, split))  # data.yaml key -> folder
    check_gt(RecordingValidator.records, gt)  # shared COCO GT == the native GT the scorer used
    return name, members, RecordingValidator.records, s, gt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run names, or <name>=<run>+<run>+... ensembles")
    ap.add_argument("--tag", default="mask_head/native_coco_check", help="output file stem in fusion/results/")
    ap.add_argument("--device", default="0", help="GPU index, or cpu")
    a = ap.parse_args()
    rows = []
    for spec in a.runs:
        name, members, records, s, gt = record(spec, device=a.device)
        c = cn.coco_map(gt, coco_dets(records, gt))["segm"]
        rows.append({"run": name, "members": members, "native_mAP50-95": s["mask_map"], "native_mAP50": s["mask_map50"],
                     "coco_mAP50-95": c["mAP50-95"], "coco_mAP50": c["mAP50"], "coco_per_class": c["per_class"]})
        print(f"{name}: native {s['mask_map'] * 100:.2f} / pycocotools {c['mAP50-95'] * 100:.2f}")
    (OUT / a.tag).parent.mkdir(parents=True, exist_ok=True)  # --tag may carry a subfolder, e.g. baselines/coco_yolo_scale
    (OUT / f"{a.tag}.json").write_text(json.dumps(rows, indent=2) + "\n")
    L = ["# Native mask metric vs pycocotools", "",
         "Same binary masks (native 1024×128 frame), two AP implementations: `fuse_eval.py` (Ultralytics matching and AP) "
         "and `pycocotools.COCOeval` (segm, maxDets 300). Test split, mask mAP in points. See `check_native_coco.py`.", "",
         "| Run | native mAP50-95 | pycocotools mAP50-95 | Δ | native mAP50 | pycocotools mAP50 |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['run']} | {r['native_mAP50-95'] * 100:.2f} | {r['coco_mAP50-95'] * 100:.2f} | "
                 f"{(r['coco_mAP50-95'] - r['native_mAP50-95']) * 100:+.2f} | {r['native_mAP50'] * 100:.2f} | {r['coco_mAP50'] * 100:.2f} |")
    (OUT / f"{a.tag}.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT}/{a.tag}.{{md,json}}")


if __name__ == "__main__":
    main()
