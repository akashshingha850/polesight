#!/usr/bin/env python3
"""Where the route shift comes from: per-route input statistics and per-fold detection recall (experiment 19).

Two tables, no training:

1. **Inputs per route** (packed ``IRI`` frames, ``build_fusion_data.py`` encoding; 255 = no return): share of
   no-return pixels, median encoded intensity and range of valid pixels, the same inside the ground-truth masks and
   inside fence-pole masks.
2. **Recall per fold and class** of the route-CV RF-DETR-Seg 1248² models (``runs_rfdetr/..-cv<k>_s0/test_boxes.json``)
   on their held-out routes: the share of ground-truth instances with a detection of score >= 0.3 at box IoU >= 0.5
   (any class, and the same class), and the median size and encoded range of the missed instances.

    python fusion/route_diagnostics.py      # -> fusion/results/diagnostics/route_shift.{md,json}
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coco_native as cn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fusion" / "data"
SCORE, IOU = 0.3, 0.5


def route_inputs() -> dict:
    by = defaultdict(list)
    for f in json.loads((ROOT / "data" / "metadata.json").read_text())["metadata"].values():
        by[f["route"]].append(f)
    out = {}
    for route, frames in sorted(by.items()):
        noret, vi, vr, mi, mr, fi, fr = [], [], [], [], [], [], []
        n_fence = 0
        for f in frames:
            split = DATA / "IRI" / f["split"]
            im = cv2.imread(str(split / "images" / f["image"]), cv2.IMREAD_UNCHANGED)
            i, r = im[..., 0], im[..., 1]
            v = i != 255
            noret.append(1 - v.mean())
            vi.append(i[v]); vr.append(r[v])
            for c, m in zip(*cn.label_masks(split / "labels" / f"{Path(f['image']).stem}.txt", *im.shape[:2])):
                m = m.astype(bool) & v
                mi.append(i[m]); mr.append(r[m])
                if c == 0:
                    n_fence += 1
                    fi.append(i[m]); fr.append(r[m])
        med = lambda x: float(np.median(np.concatenate(x))) if x and sum(map(len, x)) else None  # noqa: E731
        out[route] = {"frames": len(frames), "no_return": float(np.mean(noret)), "intensity": med(vi), "range": med(vr),
                      "mask_intensity": med(mi), "mask_range": med(mr), "fence_poles": n_fence,
                      "fence_intensity": med(fi), "fence_range": med(fr)}
    return out


def recall(gt: dict, dets: dict, images: Path, frames: set | None = None) -> dict:
    """Recall per class of box detections (``<split>_boxes.json``) against COCO ground truth, optionally on a subset
    of frames, with the median height, width and encoded range of the missed instances."""
    name = {im["id"]: im["file_name"] for im in gt["images"]}
    rows = {c: {"n": 0, "any": 0, "same": 0, "missed": []} for c in range(len(cn.CLASSES))}
    for a in gt["annotations"]:
        fname = name[a["image_id"]]
        if frames is not None and fname not in frames:
            continue
        d = dets[fname]
        keep = [j for j, s in enumerate(d["conf"]) if s >= SCORE and d["cls"][j] < len(cn.CLASSES)]
        pb = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in (d["boxes"][j] for j in keep)]
        hit = (mask_utils.iou(pb, [a["bbox"]], [0]).ravel() >= IOU) if pb else np.zeros(0, bool)
        row = rows[a["category_id"]]
        row["n"] += 1
        row["any"] += bool(hit.any())
        row["same"] += bool(any(h and d["cls"][keep[j]] == a["category_id"] for j, h in enumerate(hit)))
        if not hit.any():
            im = cv2.imread(str(images / fname), cv2.IMREAD_UNCHANGED)
            m = mask_utils.decode(a["segmentation"]).astype(bool) & (im[..., 0] != 255)
            row["missed"].append([a["bbox"][3], a["bbox"][2], float(np.median(im[..., 1][m])) if m.any() else np.nan])
    return {cn.CLASSES[c]: {"n": r["n"], "recall_any": r["any"] / r["n"], "recall_same": r["same"] / r["n"],
                            "missed": len(r["missed"]),
                            "missed_median_hw_range": np.nanmedian(np.array(r["missed"]), 0).tolist() if r["missed"] else None}
            for c, r in rows.items() if r["n"]}


def fold_recall() -> dict:
    folds = json.loads((DATA / "cv" / "folds.json").read_text())
    out = {}
    for k in sorted(folds, key=int):
        gt = json.loads((DATA / "coco" / "cv" / f"fold{k}" / "IRI" / "test.json").read_text())
        dets = json.loads((ROOT / "fusion" / "runs_rfdetr" / f"rfdetr_seg_medium-sq-r1248_IRI-cv{k}_s0" / "test_boxes.json").read_text())
        out[k] = {"routes": folds[k]["test_routes"],
                  "classes": recall(gt, dets, DATA / "cv" / f"fold{k}" / "IRI" / "test" / "images")}
    return out


def released_recall() -> dict:
    """The same on the released test split, per route, for RF-DETR-Seg 1248² seed 0 (trained on the released split)."""
    gt = json.loads((DATA / "coco" / "IRI" / "test.json").read_text())
    dets = json.loads((ROOT / "fusion" / "runs_rfdetr" / "rfdetr_seg_medium-sq-r1248_IRI_s0" / "test_boxes.json").read_text())
    meta = json.loads((ROOT / "data" / "metadata.json").read_text())["metadata"].values()
    routes = {}
    for f in meta:
        if f["split"] == "test":
            routes.setdefault(f["route"], set()).add(f["image"])
    imgs = DATA / "IRI" / "test" / "images"
    return {"all": recall(gt, dets, imgs), **{r: recall(gt, dets, imgs, fs) for r, fs in sorted(routes.items())}}


def main() -> None:
    res = {"inputs": route_inputs(), "recall": fold_recall(), "released_recall": released_recall(),
           "score_threshold": SCORE, "iou": IOU}
    out = ROOT / "fusion" / "results" / "diagnostics" / "route_shift"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    f = lambda x, p=0: "–" if x is None else f"{x:.{p}f}"  # noqa: E731
    L = ["# Route shift: inputs per route and detection recall per fold", "",
         "See `fusion/route_diagnostics.py`. Encoded 8-bit values (`build_fusion_data.py`; 255 = no return), medians over valid pixels.", "",
         "## Inputs per route", "",
         "| Route | Frames | No-return share | Intensity | Range | In masks: intensity | range | Fence poles | Fence: intensity | range |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r, v in res["inputs"].items():
        L.append(f"| {r} | {v['frames']} | {v['no_return']:.2f} | {f(v['intensity'])} | {f(v['range'])} | {f(v['mask_intensity'])} | "
                 f"{f(v['mask_range'])} | {v['fence_poles']} | {f(v['fence_intensity'])} | {f(v['fence_range'])} |")
    L += ["", f"## Recall of the route-CV RF-DETR-Seg 1248² models on their held-out routes (score ≥ {SCORE}, box IoU ≥ {IOU})", "",
          "| Fold: routes | Class | Instances | Recall, any class | Recall, same class | Missed | Missed: median h × w (px) | range |",
          "|---|---|---:|---:|---:|---:|---|---:|"]
    for k, v in res["recall"].items():
        for c, r in v["classes"].items():
            h = r["missed_median_hw_range"]
            L.append(f"| {k}: {', '.join(v['routes'])} | {c} | {r['n']} | {r['recall_any']:.2f} | {r['recall_same']:.2f} | {r['missed']} | "
                     + (f"{h[0]:.0f} × {h[1]:.0f} | {h[2]:.0f} |" if h else "– | – |"))
    L += ["", "## The same on the released test split: RF-DETR-Seg 1248² seed 0, per route of the test frames", "",
          "| Test frames of | Class | Instances | Recall, any class | Recall, same class | Missed | Missed: median h × w (px) | range |",
          "|---|---|---:|---:|---:|---:|---|---:|"]
    for route, v in res["released_recall"].items():
        for c, r in v.items():
            h = r["missed_median_hw_range"]
            L.append(f"| {route} | {c} | {r['n']} | {r['recall_any']:.2f} | {r['recall_same']:.2f} | {r['missed']} | "
                     + (f"{h[0]:.0f} × {h[1]:.0f} | {h[2]:.0f} |" if h else "– | – |"))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
