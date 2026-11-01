#!/usr/bin/env python3
"""Label audit aid: where confident detections and the labels disagree, per route (experiment 19 follow-up).

The route-CV RF-DETR-Seg 1248² models (``runs_rfdetr/..-cv<k>_s0/test_boxes.json``) predict every frame of their
held-out routes without having seen them. Two disagreements with the labels can point to label problems:

    unlabeled   a detection of score >= 0.5 that overlaps no labelled instance of any class (box IoU < 0.1):
                a false positive, or a pole nobody labelled
    partial     a detection matched to a labelled instance (same class, box IoU >= 0.3) whose box extends the label's
                height by more than 1.5x: a false extension, or a pole labelled along part of its height

Per route: frames, instances, and both counts per 100 frames. Then review sheets for one route (default vt7): every
frame, ranked by the number of disagreements, the intensity channel (rows doubled) with labels in green, matched
detections in blue, and the two disagreement kinds in red (unlabeled) and orange (partial: the detection's box).
The sheets are for a person to decide; this script does not change any label.

    python fusion/label_audit.py               # -> fusion/results/diagnostics/label_audit.{md,json}, label_audit_vt7/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fusion" / "data"
SCORE, FREE_IOU, MATCH_IOU, TALL = 0.5, 0.1, 0.3, 1.5
PER_SHEET = 8


def fold_frames(k: str) -> list[dict]:
    """One record per held-out frame of fold k: labels (xywh, class) and confident detections (xywh, class, score)."""
    gt = json.loads((DATA / "coco" / "cv" / f"fold{k}" / "IRI" / "test.json").read_text())
    dets = json.loads((ROOT / "fusion" / "runs_rfdetr" / f"rfdetr_seg_medium-sq-r1248_IRI-cv{k}_s0" / "test_boxes.json").read_text())
    route = {f["image"]: f["route"] for f in json.loads((ROOT / "data" / "metadata.json").read_text())["metadata"].values()}
    anns = {}
    for a in gt["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    out = []
    for im in gt["images"]:
        d = dets[im["file_name"]]
        keep = [j for j, s in enumerate(d["conf"]) if s >= SCORE and d["cls"][j] < 4]
        out.append({"fold": k, "file": im["file_name"], "route": route[im["file_name"]],
                    "gt": [(a["bbox"], a["category_id"], a["segmentation"]) for a in anns.get(im["id"], [])],
                    "det": [([b[0], b[1], b[2] - b[0], b[3] - b[1]], d["cls"][j], d["conf"][j])
                            for j, b in ((j, d["boxes"][j]) for j in keep)]})
    return out


def disagreements(f: dict) -> dict:
    gb = [g[0] for g in f["gt"]]
    out = {"unlabeled": [], "partial": [], "matched": []}
    for box, c, s in f["det"]:
        iou = mask_utils.iou([box], gb, [0] * len(gb)).ravel() if gb else np.zeros(0)
        if not len(iou) or iou.max() < FREE_IOU:
            out["unlabeled"].append((box, c, s))
            continue
        same = [i for i in range(len(gb)) if f["gt"][i][1] == c and iou[i] >= MATCH_IOU]
        if same:
            g = gb[max(same, key=lambda i: iou[i])]
            out["partial" if box[3] > TALL * g[3] else "matched"].append((box, c, s))
    return out


def render(f: dict, dis: dict) -> np.ndarray:
    im = cv2.imread(str(DATA / "cv" / f"fold{f['fold']}" / "IRI" / "test" / "images" / f["file"]), cv2.IMREAD_UNCHANGED)
    i = im[..., 0].copy()
    i[i == 255] = 0  # no return -> black
    v = cv2.cvtColor(cv2.resize(i, (1024, 256), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for _, _, seg in f["gt"]:
        m = cv2.resize(mask_utils.decode(seg), (1024, 256), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, cs, -1, (0, 255, 0), 1)
    for kind, col in (("matched", (255, 128, 0)), ("partial", (0, 165, 255)), ("unlabeled", (0, 0, 255))):
        for (x, y, w, h), c, s in dis[kind]:
            cv2.rectangle(v, (int(x), int(2 * y)), (int(x + w), int(2 * (y + h))), col, 1)
    head = np.full((18, 1024, 3), 255, np.uint8)
    cv2.putText(head, f"{f['file']}  {f['route']}  labels {len(f['gt'])}  unlabeled {len(dis['unlabeled'])}  "
                f"partial {len(dis['partial'])}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return np.vstack([head, v])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default="vt7")
    a = ap.parse_args()
    folds = json.loads((DATA / "cv" / "folds.json").read_text())
    frames = [f for k in sorted(folds, key=int) for f in fold_frames(k)]
    for f in frames:
        f["dis"] = disagreements(f)
    stats = {}
    for f in frames:
        s = stats.setdefault(f["route"], {"frames": 0, "instances": 0, "unlabeled": 0, "partial": 0})
        s["frames"] += 1
        s["instances"] += len(f["gt"])
        s["unlabeled"] += len(f["dis"]["unlabeled"])
        s["partial"] += len(f["dis"]["partial"])
    out = ROOT / "fusion" / "results" / "diagnostics"
    sheets = out / f"label_audit_{a.route.replace('/', '_')}"
    sheets.mkdir(parents=True, exist_ok=True)
    pick = sorted((f for f in frames if f["route"] == a.route),
                  key=lambda f: (-(len(f["dis"]["unlabeled"]) + len(f["dis"]["partial"])), f["file"]))
    gap = np.full((6, 1024, 3), 255, np.uint8)
    for n in range(0, len(pick), PER_SHEET):
        cv2.imwrite(str(sheets / f"sheet_{n // PER_SHEET + 1:02d}.png"),
                    np.vstack([x for f in pick[n:n + PER_SHEET] for x in (render(f, f["dis"]), gap)]))
    flagged = [{"file": f["file"], "unlabeled": len(f["dis"]["unlabeled"]), "partial": len(f["dis"]["partial"])}
               for f in pick if f["dis"]["unlabeled"] or f["dis"]["partial"]]
    (out / "label_audit.json").write_text(json.dumps({"per_route": stats, "route": a.route, "flagged": flagged,
                                                      "score": SCORE, "free_iou": FREE_IOU, "match_iou": MATCH_IOU,
                                                      "tall": TALL}, indent=2) + "\n")
    L = ["# Label audit aid: confident detections that disagree with the labels", "",
         f"Route-CV RF-DETR-Seg 1248² (seed 0) on its held-out routes; detections of score ≥ {SCORE}. *Unlabeled*: overlaps "
         f"no label (box IoU < {FREE_IOU}). *Partial*: matched (same class, IoU ≥ {MATCH_IOU}) but more than {TALL}× the "
         "label's height. Either can be a model error or a label error; the review sheets decide. See `fusion/label_audit.py`.", "",
         "| Route | Frames | Instances | Unlabeled per 100 frames | Partial per 100 frames |", "|---|---:|---:|---:|---:|"]
    for r, s in sorted(stats.items()):
        L.append(f"| {r} | {s['frames']} | {s['instances']} | {100 * s['unlabeled'] / s['frames']:.1f} | "
                 f"{100 * s['partial'] / s['frames']:.1f} |")
    L += ["", f"Review sheets for {a.route}: `{sheets.relative_to(ROOT / 'fusion')}/sheet_NN.png`, {PER_SHEET} frames each, "
          f"most disagreements first ({len(flagged)} of {len(pick)} frames flagged). Green: label outline; blue: matched "
          "detection; orange: partial (detection box); red: unlabeled (detection box). Intensity channel, rows doubled."]
    (out / "label_audit.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
