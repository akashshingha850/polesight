#!/usr/bin/env python3
"""3D evaluation of the main pipelines: point-level masks and per-pole localisation (experiment 22, P3).

Each pixel of a PoleSight frame with a return is one LiDAR point: azimuth from its column (360° over 1,024 columns),
slant range from the released ``range_filtered`` frame (uint16, millimetres; >= 64536 = no return). The vertical
angles of the rows differ per route and are not released, so positions use the slant range in the horizontal plane,
p = r (cos az, sin az): for two point sets on the same pole (similar elevation) this scales distances by at most
1 / cos(elevation), so the localisation errors below are conservative.

    point mask AP      mask mAP50-95 / mAP50 (pycocotools) with every predicted and ground-truth mask restricted to
                       pixels with a return: IoU over 3D points instead of pixels. Ground-truth poles without a single
                       return are dropped (counted in the table); so are predictions without one.
    pole position      median of the instance's points (horizontal plane)
    localisation AP    per class, detections in score order matched greedily to the nearest unmatched same-class
                       pole within d (0.5 m, 1 m); COCO's 101-point interpolated AP; mean over classes
    F1 at score 0.5    the same matching, detections with score >= 0.5
    median error       planar distance of the matches at 1 m, score >= 0.5

Pipelines as ``metrics_eval.py`` (test split, seed mean), plus the class-gated refiner inside box fusion
(``fusion_gate_eval.py``).

    python fusion/eval_3d.py      # -> fusion/results/metrics/eval_3d.{md,json}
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
import coco_native as cn  # noqa: E402
import fuse_eval as fe  # noqa: E402
import fusion_gate_eval as fge  # noqa: E402
import metrics_eval as me  # noqa: E402
import refine_eval as rfe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RANGE = ROOT / "data" / "test" / "range_filtered" / "images"
NO_RETURN = 64536
DISTS = (0.5, 1.0)


def geometry(gt: dict) -> dict:
    """Per test image: valid-return mask (H, W) and planar xy of every pixel (H, W, 2), metres."""
    out = {}
    for im in gt["images"]:
        r = cv2.imread(str(RANGE / im["file_name"]), cv2.IMREAD_UNCHANGED).astype(np.float64)
        h, w = r.shape
        az = 2 * np.pi * (np.arange(w) + 0.5) / w
        rm = r / 1000.0
        out[im["id"]] = (r < NO_RETURN, np.stack([rm * np.cos(az)[None], rm * np.sin(az)[None]], -1))
    return out


def to_points(items: list[dict], geo: dict, key: str = "segmentation") -> tuple[list[dict], list]:
    """Items with masks restricted to returns (empty ones dropped) and the planar position of each kept item."""
    kept, pos = [], []
    for x in items:
        valid, xy = geo[x["image_id"]]
        m = mask_utils.decode(x[key]).astype(bool) & valid
        if not m.any():
            continue
        e = cn.rle(m)
        kept.append({**x, key: e, **({"area": float(mask_utils.area(e)), "bbox": [float(v) for v in mask_utils.toBbox(e)]}
                                     if "iscrowd" in x else {})})
        pos.append(np.median(xy[m], 0))
    return kept, pos


def localisation(gt: list, gpos: list, dets: list, dpos: list, d: float) -> tuple[float, dict]:
    """Mean-over-classes AP of distance matching, and counts at score >= 0.5 (tp, fp, fn, matched distances)."""
    aps, tp5, fp5, fn5, err = [], 0, 0, 0, []
    for c in range(len(cn.CLASSES)):
        g = [(a["image_id"], p) for a, p in zip(gt, gpos) if a["category_id"] == c]
        if not g:
            continue
        ds = sorted(((x["score"], x["image_id"], p) for x, p in zip(dets, dpos) if x["category_id"] == c), key=lambda t: -t[0])
        used, hits = set(), []
        for s, im, p in ds:
            cand = [(np.linalg.norm(p - gp), j) for j, (gi, gp) in enumerate(g) if gi == im and j not in used]
            dist, j = min(cand, default=(np.inf, -1))
            ok = dist <= d
            if ok:
                used.add(j)
            hits.append((ok, s, dist))
        tp = np.cumsum([h[0] for h in hits])
        prec = tp / np.arange(1, len(hits) + 1) if hits else np.zeros(0)
        rec = tp / len(g) if hits else np.zeros(0)
        prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec  # interpolated precision
        aps.append(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0 for t in np.linspace(0, 1, 101)]))
        hi = [h for h in hits if h[1] >= 0.5]
        tp5 += sum(h[0] for h in hi)
        fp5 += sum(not h[0] for h in hi)
        fn5 += len(g) - sum(h[0] for h in hi)
        err += [h[2] for h in hi if h[0]]
    return float(np.mean(aps)), {"tp": tp5, "fp": fp5, "fn": fn5, "err": err}


def score(gt: dict, dets: list, geo: dict) -> dict:
    g_kept, g_pos = to_points(gt["annotations"], geo)
    d_kept, d_pos = to_points(dets, geo)
    pt = cn.coco_map({**gt, "annotations": g_kept}, d_kept)["segm"]
    out = {"point_mAP50-95": pt["mAP50-95"], "point_mAP50": pt["mAP50"], "gt_without_points": len(gt["annotations"]) - len(g_kept)}
    for d in DISTS:
        ap, c = localisation(g_kept, g_pos, d_kept, d_pos, d)
        f1 = 2 * c["tp"] / max(1, 2 * c["tp"] + c["fp"] + c["fn"])
        out[f"loc_AP@{d}m"], out[f"F1@{d}m"] = ap, f1
        if d == DISTS[-1]:
            out["median_error_m"] = float(np.median(c["err"])) if c["err"] else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    pipes = me.pipelines(dev)
    gate = json.loads((ROOT / "fusion" / "results" / "box_fusion" / "fusion_gate_q3_rf3.json").read_text())

    def fused_gated():
        gt = cn.gt_dataset(fe.DATA / "IRI" / "test")
        recs = fge.fused_records("test", gt, dev)
        own = rfe.coco_dets_with_boxes(recs, gt)
        ref = rfe.coco_dets_with_boxes(rfe.refine(recs, me.refiner(dev), "IRI", "test", dev)[0], gt)
        use = {cn.CLASSES.index(c) for c in gate["refined_classes"]}
        return gt, [d for d in own if d["category_id"] not in use] + [d for d in ref if d["category_id"] in use]

    pipes["Box fusion, class-gated refiner inside the fusion"] = [fused_gated]
    geo, res = None, {}
    for name, seeds in pipes.items():
        rows = []
        for fn in seeds:
            gt, dets = fn()
            geo = geo or geometry(gt)
            rows.append(score(gt, dets, geo))
        res[name] = {k: (float(np.mean([r[k] for r in rows])) if rows[0][k] is not None else None) for k in rows[0]}
        res[name]["n_seeds"] = len(rows)
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items()}, flush=True)
    out = ROOT / "fusion" / "results" / "metrics" / "eval_3d"
    out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    L = ["# 3D evaluation: point-level masks and pole localisation (test split)", "",
         "Each pixel with a return is one LiDAR point (slant range from `range_filtered`, azimuth from the column). Point mask AP: "
         "pycocotools with masks restricted to returns. Localisation: pole position = median of its points in the horizontal "
         "plane (slant range, so distances are conservative), same-class greedy matching within d. Seed means. "
         "See `fusion/eval_3d.py`.", "",
         "| Pipeline | Seeds | Point mask mAP50-95 | Point mask mAP50 | Loc. AP @0.5 m | Loc. AP @1 m | F1 @0.5 m | F1 @1 m | Median error (m) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['n_seeds']} | {r['point_mAP50-95'] * 100:.2f} | {r['point_mAP50'] * 100:.2f} | "
                 f"{r['loc_AP@0.5m'] * 100:.2f} | {r['loc_AP@1.0m'] * 100:.2f} | {r['F1@0.5m']:.3f} | {r['F1@1.0m']:.3f} | "
                 f"{r['median_error_m']:.2f} |")
    n0 = next(iter(res.values()))["gt_without_points"]
    L += ["", f"{n0:.0f} ground-truth poles have no return inside their mask and are left out of the 3D scores."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
