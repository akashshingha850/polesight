#!/usr/bin/env python3
"""Class-gated refiner inside cross-framework box fusion (experiment 22, refiner follow-up).

The best pipeline (experiment 17, 26.85) fuses the boxes of RF-DETR-Seg 1248² and 1008² (3 seeds each) and lets the
refiner draw every mask: the fused boxes had no detector masks to fall back on, so the class gate (experiment 19,
``gate_eval.py``) could not be applied. Here the members' own masks (``rfdetr/train.py --score-split``,
``<split>_dets.json``) are fused with the boxes, exactly as ``fuse_eval.wbf_fuse`` does for YOLO ensembles
(score-weighted mean of the cluster's masks, > 0.5). The clustering, and so the fused boxes, are the same as
``refine_eval.py --fuse`` (which passes dummy masks), so "refine all" reproduces experiment 17.

Each class keeps the refined masks or the fused detector masks, whichever scores higher on **valid**; the choice is
applied to test. pycocotools segm mAP50-95 (maxDets 300), native GT. With a mask-input refiner
(``--refiner fusion/runs_refiner/refiner_w32_st3000-mi_s0``) the fused detector masks are its extra input.

    python fusion/fusion_gate_eval.py      # -> fusion/results/box_fusion/fusion_gate_q3_rf3.{md,json}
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
RUNS = [f"rfdetr_seg_medium-sq-r{r}_IRI_s{s}" for r in (1248, 1008) for s in range(3)]


def fused_records(split: str, gt: dict, device) -> list:
    """Per frame: the fused boxes, classes, scores and fused member masks (native frame)."""
    dets = [json.loads((ROOT / "fusion" / "runs_rfdetr" / r / f"{split}_dets.json").read_text())["dets"] for r in RUNS]
    out = []
    for im in gt["images"]:
        h, w = im["height"], im["width"]
        members, probs = [], []
        for d in dets:
            mine = [x for x in d if x["image_id"] == im["id"] and x["category_id"] < len(cn.CLASSES)]
            b = np.array([x["bbox"] for x in mine], np.float32).reshape(-1, 4)
            b[:, 2:] += b[:, :2]  # xywh -> xyxy
            members.append({"bboxes": torch.as_tensor(b), "conf": torch.tensor([x["score"] for x in mine]),
                            "cls": torch.tensor([float(x["category_id"]) for x in mine])})
            m = mask_utils.decode([x["segmentation"] for x in mine]) if mine else np.zeros((h, w, 0), np.uint8)
            probs.append(torch.as_tensor(m, device=device).permute(2, 0, 1).float())
        f = fe.wbf_fuse(members, probs)
        out.append({"file": im["file_name"], "hw": (h, w), "boxes": f["bboxes"].cpu().numpy(),
                    "cls": f["cls"].cpu().numpy().astype(int), "conf": f["conf"].cpu().numpy(),
                    "masks": f["masks"].cpu().numpy().astype(bool)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refiner", default="fusion/runs_refiner/refiner_w32_st3000_s0")
    ap.add_argument("--tag", default="box_fusion/fusion_gate_q3_rf3")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    ck = torch.load(ROOT / a.refiner / "best.pt", map_location=dev)
    model = R.RefinerUNet(ck["width"], R.IN_CH + ck.get("mask_input", False)).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    res = {}
    for split in ("valid", "test"):
        gt = cn.gt_dataset(fe.DATA / "IRI" / split)
        recs = fused_records(split, gt, dev)
        if ck.get("mask_input"):  # a mask-input refiner (train_refiner.py --mask-input) sees the fused detector masks
            for r in recs:
                r["det_masks"] = r["masks"].astype(np.uint8)
        own = rfe.coco_dets_with_boxes(recs, gt)
        ref = rfe.coco_dets_with_boxes(rfe.refine(recs, model, "IRI", split, dev)[0], gt)
        res[split] = {"gt": gt, "own": own, "ref": ref,
                      "own_map": cn.coco_map(gt, own)["segm"], "ref_map": cn.coco_map(gt, ref)["segm"]}
    v = res["valid"]
    use = [c for c, n in enumerate(cn.CLASSES) if v["ref_map"]["per_class"][n] > v["own_map"]["per_class"][n]]
    for split in ("valid", "test"):
        r = res[split]
        r["gated_map"] = cn.coco_map(r["gt"], [d for d in r["own"] if d["category_id"] not in use]
                                     + [d for d in r["ref"] if d["category_id"] in use])["segm"]
    out = ROOT / "fusion" / "results" / a.tag
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = {s: {k: res[s][k] for k in ("own_map", "ref_map", "gated_map")} for s in res}
    out.with_suffix(".json").write_text(json.dumps({"members": RUNS, "refiner": a.refiner,
                                                    "refined_classes": [cn.CLASSES[c] for c in use], **keep}, indent=2) + "\n")
    L = ["# Class-gated refiner inside box fusion (RF-DETR-Seg 1248² + 1008², 3 seeds each)", "",
         f"Refiner `{a.refiner}`. Fused boxes as experiment 17 (`refine_eval.py --fuse q3_rf3`); the fused detector masks "
         "are the score-weighted mean of the cluster members' own masks. Refined classes, chosen on valid: "
         f"{', '.join(cn.CLASSES[c] for c in use) or 'none'}. pycocotools mask mAP50-95, native GT. See `fusion/fusion_gate_eval.py`.", "",
         "| Split | Fused detector masks | Refine all | Class-gated | " + " | ".join(f"{c} (gated)" for c in cn.CLASSES) + " |",
         "|---|---:|---:|---:|" + "---:|" * len(cn.CLASSES)]
    for s in ("valid", "test"):
        k = keep[s]
        L.append(f"| {s} | {k['own_map']['mAP50-95'] * 100:.2f} | {k['ref_map']['mAP50-95'] * 100:.2f} | "
                 f"**{k['gated_map']['mAP50-95'] * 100:.2f}** | "
                 + " | ".join(f"{k['gated_map']['per_class'][c] * 100:.2f}" for c in cn.CLASSES) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
