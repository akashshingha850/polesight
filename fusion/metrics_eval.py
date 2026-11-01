#!/usr/bin/env python3
"""The main pipelines under metrics beyond COCO mask mAP50-95, and what 1-px label noise costs (metric section).

Few-pixel-wide poles make COCO's 0.50:0.95 IoU thresholds a test of single-pixel boundaries: on a 2-px shaft one
pixel of disagreement is an IoU of 0.5 or less. Each pipeline's test detections are therefore scored four ways, all
by ``coco_native.coco_map`` (pycocotools, segm, maxDets 300, the shared native ground truth):

    mAP50-95   COCO's standard
    mAP50      the first threshold alone
    loose      AP over IoU 0.25:0.50 (6 thresholds): does the mask cover the right pole at all
    tol1       mAP50-95 after dilating every predicted and ground-truth mask by 1 px (3x3), a boundary-tolerant IoU
               (``fuse_eval.py``'s ``tol=1`` on pycocotools)

Pipelines (seed mean ± sd; detections as in RESULTS.md, rows 1, 5–8b and 9 of README.md's ladder):

    YOLO26m-seg stock, range, 640 px          exp 01 runs, 3 seeds (close to the IVCNZ recipe)
    YOLO26m-seg best recipe                   exp 09 runs, 5 seeds
    + refiner                                 refiner_w32_st3000_s0 on the same boxes (exp 15)
    RF-DETR-Seg Medium 1248²                  exp 17 runs, 3 seeds (their test_dets.json)
    + class-gated refiner                     classes chosen on valid (results/refiner/refiner_gate_r1248.json)
    Box fusion RF-DETR 1248² + 1008², refiner exp 17 ``q3_rf3`` (the pipeline chosen on valid)

Label-noise ceiling: the ground truth itself as predictions (score 1), with every mask moved 1 px right, or grown
by 1 px (3x3 dilation). It is what a perfect model scores against an annotator who is off by one pixel.

    python fusion/metrics_eval.py      # -> fusion/results/metrics/metrics.{md,json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_native_coco as cnc  # noqa: E402
import coco_native as cn  # noqa: E402
import fuse_eval as fe  # noqa: E402
import gate_eval as ge  # noqa: E402
import refine_eval as rfe  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RF = ROOT / "fusion" / "runs_rfdetr"
LOOSE = np.linspace(0.25, 0.50, 6)
K3 = np.ones((3, 3), np.uint8)
METRICS = ("mAP50-95", "mAP50", "loose", "tol1")


def _map_masks(items: list[dict], f) -> list[dict]:
    """Copies of COCO annotations / detections with ``f`` applied to each decoded mask."""
    out = []
    for d in items:
        m = f(mask_utils.decode(d["segmentation"]))
        out.append({**d, "segmentation": cn.rle(m), "area": float(m.sum())})
    return out


def dilate(m: np.ndarray) -> np.ndarray:
    return cv2.dilate(m, K3)


def shift(m: np.ndarray) -> np.ndarray:
    return np.pad(m, ((0, 0), (1, 0)))[:, :-1]


def scores(gt: dict, dets: list[dict]) -> dict:
    """The four metrics (points) of one set of detections."""
    std = cn.coco_map(gt, dets)["segm"]
    loose = cn.coco_map(gt, dets, LOOSE)["segm"]
    gt_t = {**gt, "annotations": _map_masks(gt["annotations"], dilate)}
    tol = cn.coco_map(gt_t, _map_masks(dets, dilate))["segm"]
    return {"mAP50-95": std["mAP50-95"] * 100, "mAP50": std["mAP50"] * 100, "loose": loose["mAP50-95"] * 100,
            "tol1": tol["mAP50-95"] * 100, "per_class": {c: v * 100 for c, v in std["per_class"].items()}}


def refiner(device) -> torch.nn.Module:
    ck = torch.load(ROOT / "fusion" / "runs_refiner" / "refiner_w32_st3000_s0" / "best.pt", map_location=device)
    m = R.RefinerUNet(ck["width"]).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m


def yolo(run: str, model=None, device=None) -> tuple[dict, list]:
    _, _, records, _, gt = cnc.record(run)
    if model is not None:
        records = rfe.refine(records, model, "IRI", "test", device)[0]
    return gt, cnc.coco_dets(records, gt)


def pipelines(device) -> dict[str, list]:
    """name -> list of zero-argument callables, one per seed, each returning (gt, dets)."""
    m = refiner(device)
    gates = {r["run"]: r["refined_classes"] for r in
             json.loads((ROOT / "fusion" / "results" / "refiner" / "refiner_gate_r1248.json").read_text())["rows"]}
    q = [f"rfdetr_seg_medium-sq-r1248_IRI_s{s}" for s in range(3)]

    def rfdetr_own(run):
        d = json.loads((RF / run / "test_dets.json").read_text())
        return cn.gt_dataset(fe.DATA / "IRI" / "test"), [x for x in d["dets"] if x["category_id"] < len(cn.CLASSES)]

    def gated(run):
        gt, own, ref = ge.variants(RF / run, "test", m, device)
        use = {cn.CLASSES.index(c) for c in gates[run]}
        return gt, [d for d in own if d["category_id"] not in use] + [d for d in ref if d["category_id"] in use]

    def fused():
        gt = cn.gt_dataset(fe.DATA / "IRI" / "test")
        src = [rfe.load_dets(str(RF / f"rfdetr_seg_medium-sq-r{r}_IRI_s{s}" / "test_boxes.json"), gt)[0]
               for r in (1248, 1008) for s in range(3)]
        refined = rfe.refine(rfe.fuse(src, gt), m, "IRI", "test", device)[0]
        return gt, cnc.coco_dets(refined, gt)

    best = [f"yolo26m-seg_IRI-mr1-p2-bc_1024_s{s}" for s in range(5)]
    return {
        "YOLO26m-seg stock, range, 640 px": [lambda s=s: yolo(f"yolo26m-seg_RRR_640_s{s}") for s in range(3)],
        "YOLO26m-seg best recipe (IRI, 1024, P2 head, box-cropped loss)": [lambda r=r: yolo(r) for r in best],
        "+ refiner": [lambda r=r: yolo(r, m, device) for r in best],
        "RF-DETR-Seg Medium 1248²": [lambda r=r: rfdetr_own(r) for r in q],
        "+ class-gated refiner": [lambda r=r: gated(r) for r in q],
        "Box fusion RF-DETR 1248² + 1008², refiner": [fused],
    }


def label_noise() -> dict[str, dict]:
    gt = cn.gt_dataset(fe.DATA / "IRI" / "test")
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "segmentation": a["segmentation"], "score": 1.0}
               for a in gt["annotations"]]
    return {"Ground truth (identity)": scores(gt, perfect),
            "Ground truth moved 1 px right": scores(gt, _map_masks(perfect, shift)),
            "Ground truth grown by 1 px": scores(gt, _map_masks(perfect, dilate))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    res = {"pipelines": {}, "label_noise": label_noise()}
    for name, seeds in pipelines(dev).items():
        rows = []
        for f in seeds:
            rows.append(scores(*f()))
            print(f"{name}: " + " ".join(f"{k} {rows[-1][k]:.2f}" for k in METRICS), flush=True)
        res["pipelines"][name] = rows
    out = ROOT / "fusion" / "results" / "metrics" / "metrics"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")

    def cell(rows, k):
        x = np.array([r[k] for r in rows])
        return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x[0]:.2f}"
    L = ["# Mask metrics beyond COCO mAP50-95, and the label-noise ceiling", "",
         "Test split (109 frames), pycocotools segm (maxDets 300) on the shared native ground truth, in points; "
         "seed mean ± sd. Loose = AP over IoU 0.25:0.50; tol1 = mAP50-95 after dilating predicted and ground-truth "
         "masks by 1 px. See `fusion/metrics_eval.py`.", "",
         "| Pipeline | Seeds | mAP50-95 | mAP50 | Loose (IoU .25:.50) | 1-px tolerant |", "|---|---:|---:|---:|---:|---:|"]
    for name, rows in res["pipelines"].items():
        L.append(f"| {name} | {len(rows)} | " + " | ".join(cell(rows, k) for k in METRICS) + " |")
    L += ["", "## Label-noise ceiling: the ground truth as predictions", "",
          "| Predictions | mAP50-95 | mAP50 | Loose | 1-px tolerant | " + " | ".join(cn.CLASSES) + " (mAP50-95) |",
          "|---|---:|---:|---:|---:|" + "---:|" * len(cn.CLASSES)]
    for name, r in res["label_noise"].items():
        L.append(f"| {name} | " + " | ".join(f"{r[k]:.2f}" for k in METRICS) + " | "
                 + " | ".join(f"{r['per_class'][c]:.2f}" for c in cn.CLASSES) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
