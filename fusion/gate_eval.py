#!/usr/bin/env python3
"""Class-gated mask refiner on RF-DETR-Seg detections, released split (experiment 19 follow-up).

The refiner (``refiner.py``) improves light and traffic poles but can lower another class's masks (on held-out
routes it lowers gantry signs by 2.1, RESULTS.md experiment 19). The gate keeps, per class, either the refined
masks or the detector's own, whichever scores higher on the **valid** split; the choice is then applied to test.
Detections (boxes, classes, scores) are identical across the three variants: only masks differ.

Inputs per run (``rfdetr/train.py --score-split valid|test``): ``<split>_dets.json`` (the detector's masks) and
``<split>_boxes.json``. Scored by ``coco_native.coco_map`` (pycocotools, segm, maxDets 300, native GT).

    python fusion/gate_eval.py      # -> fusion/results/refiner/refiner_gate_r1248.{md,json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coco_native as cn  # noqa: E402
import fuse_eval as fe  # noqa: E402
import refine_eval as rfe  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def variants(run: Path, split: str, model, device) -> tuple[dict, list, list]:
    """Ground truth, the detector's own mask detections and the refined ones (same detections) on ``split``."""
    gt = cn.gt_dataset(fe.DATA / "IRI" / split)
    own = [d for d in json.loads((run / f"{split}_dets.json").read_text())["dets"] if d["category_id"] < len(cn.CLASSES)]
    records, _ = rfe.load_dets(str(run / f"{split}_boxes.json"), gt)
    if getattr(model, "mask_input", False):  # own masks in the same order as the boxes (both files list the same detections)
        by_img = {}
        for d in own:
            by_img.setdefault(d["image_id"], []).append(d["segmentation"])
        for im, r in zip(gt["images"], records):
            segs = by_img.get(im["id"], [])
            assert len(segs) == len(r["cls"]), im["file_name"]
            r["det_masks"] = mask_utils.decode(segs).transpose(2, 0, 1) if segs else np.zeros((0, *r["hw"]), np.uint8)
    ref = [d for r in records for d in rfe.coco_dets_with_boxes(rfe.refine([r], model, "IRI", split, device)[0], gt)]
    return gt, own, ref


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[f"rfdetr_seg_medium-sq-r1248_IRI_s{s}" for s in range(3)])
    ap.add_argument("--refiner", default="fusion/runs_refiner/refiner_w32_st3000_s0")
    ap.add_argument("--tag", default="refiner/refiner_gate_r1248")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    ck = torch.load(ROOT / a.refiner / "best.pt", map_location=dev)
    model = R.RefinerUNet(ck["width"], R.IN_CH + ck.get("mask_input", False)).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    model.mask_input = ck.get("mask_input", False)
    rows = []
    for name in a.runs:
        run = ROOT / "fusion" / "runs_rfdetr" / name
        gt, own, ref = variants(run, "valid", model, dev)
        v_own, v_ref = (cn.coco_map(gt, x)["segm"]["per_class"] for x in (own, ref))
        use = [c for c, n in enumerate(cn.CLASSES) if v_ref[n] > v_own[n]]
        gt, own, ref = variants(run, "test", model, dev)
        gated = [d for d in own if d["category_id"] not in use] + [d for d in ref if d["category_id"] in use]
        t = {k: cn.coco_map(gt, x)["segm"] for k, x in (("own", own), ("refined", ref), ("gated", gated))}
        rows.append({"run": name, "refined_classes": [cn.CLASSES[c] for c in use], "valid_own": v_own, "valid_refined": v_ref,
                     **{f"test_{k}": v for k, v in t.items()}})
        print(f"{name}: refine {rows[-1]['refined_classes']} | test own {t['own']['mAP50-95'] * 100:.2f} "
              f"refined {t['refined']['mAP50-95'] * 100:.2f} gated {t['gated']['mAP50-95'] * 100:.2f}", flush=True)
    out = ROOT / "fusion" / "results" / a.tag
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"refiner": a.refiner, "rows": rows}, indent=2) + "\n")
    m = {k: np.array([r[f"test_{k}"]["mAP50-95"] for r in rows]) * 100 for k in ("own", "refined", "gated")}
    pc = lambda k, c: np.mean([r[f"test_{k}"]["per_class"][c] for r in rows]) * 100  # noqa: E731
    L = ["# Class-gated mask refiner on RF-DETR-Seg (released split)", "",
         f"Refiner `{a.refiner}`. Per run, each class keeps the refined masks only if they beat the detector's own masks "
         "on the valid split; test mask mAP50-95 (pycocotools, native GT). Same detections in every column. "
         "See `fusion/gate_eval.py`.", "",
         "| Run | Refined classes (chosen on valid) | Own masks | Refine all | Class-gated |", "|---|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['run']} | {', '.join(r['refined_classes']) or 'none'} | {r['test_own']['mAP50-95'] * 100:.2f} | "
                 f"{r['test_refined']['mAP50-95'] * 100:.2f} | {r['test_gated']['mAP50-95'] * 100:.2f} |")
    sd = lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" if len(x) > 1 else f"{x.mean():.2f}"  # noqa: E731
    L.append(f"| **Mean ± sd** | | {sd(m['own'])} | {sd(m['refined'])} | **{sd(m['gated'])}** |")
    L += ["", "| Class (seed mean) | Own masks | Refine all | Class-gated |", "|---|---:|---:|---:|"]
    L += [f"| {c} | {pc('own', c):.2f} | {pc('refined', c):.2f} | {pc('gated', c):.2f} |" for c in cn.CLASSES]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
