#!/usr/bin/env python3
"""Baselines vs YOLO, and the mask-head ablations, on one metric (experiments 12-14, 17, 18, 21, 22).

Every model is scored by the official COCO evaluation (pycocotools, segm, maxDets 300) against the same
native-resolution ground truth (``coco_native.py``):

    YOLO runs           fusion/check_native_coco.py --tag <...>  -> results/<tag>.json
    MMDetection runs    fusion/mmdet/train.py -> runs_mmdet/<config>_s<seed>/eval_native.json
    RF-DETR runs        fusion/rfdetr/train.py -> runs_rfdetr/rfdetr_seg_<size>_<layout>_s<seed>/eval_native.json
    Mask DINO runs      fusion/maskdino/train.py -> runs_maskdino/maskdino_r50_<layout>_s<seed>/eval_native.json

This script aggregates them (mean ± std over seeds, per class) and adds a cost table: parameters and
batch-1 end-to-end latency on the 109 test frames (pre-processing, network and mask post-processing,
fp32, GPU synchronised). An
ensemble's latency is the sum of its members' passes (WBF itself is not timed); its parameters count each
distinct checkpoint once. YOLO latency is measured here with ``YOLO.predict``; MMDetection latency is
measured by ``eval_native.py`` with ``inference_detector``, RF-DETR by ``rfdetr/train.py`` with ``predict``. Writes ``results/baselines_ablations.{md,json}``.

    python fusion/compare_baselines.py --yolo coco_yolo_headline coco_yolo_ablations
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fusion" / "results"
CLASSES = ["fence_pole", "gantry_sign_pole", "light_pole", "traffic_pole"]
LABELS = {  # cell -> row label, in table order
    "mmdet:pointrend_r50_iri": "Mask R-CNN R50-FPN + PointRend (MMDetection)",
    "mmdet:rtmdet_ins_m_iri": "RTMDet-Ins-m (MMDetection)",
    "mmdet:rtmdet_ins_m_s2_iri": "RTMDet-Ins-m + stride-2 P2 prototypes, box-cropped loss (mmdet/s2_head.py)",
    "mmdet:mask2former_r50_iri": "Mask2Former R50 (MMDetection)",
    "maskdino:r50_IRI": "Mask DINO R50 (official code)",
    "rfdetr:seg_medium_IRI": "RF-DETR-Seg Medium",
    "rfdetr:seg_medium-sq_IRI": "RF-DETR-Seg Medium, stock square resize",
    "rfdetr:seg_medium-sq-r1008_IRI": "RF-DETR-Seg Medium, stock square resize at 1008",
    "rfdetr:seg_xlarge-sq-r1008_IRI": "RF-DETR-Seg XLarge, stock square resize at 1008",
    "rfdetr:seg_medium-sq-r1248_IRI": "RF-DETR-Seg Medium, stock square resize at 1248",
    "rfdetr:seg_medium-sq-r1488_IRI": "RF-DETR-Seg Medium, stock square resize at 1488",
    "yolo11m-seg_IRI-mr2_1024": "YOLO11m-seg, stock head",
    "yolo26m-seg_IRI-mr2_1024": "YOLO26m-seg, stock head",
    "yolo11m-seg_IRI-mr1-p2-bc_1024": "YOLO11m-seg, best recipe",
    "yolo26m-seg_IRI-mr1-p2-bc_1024": "YOLO26m-seg, best recipe",
    "yolo26l-seg_IRI-mr1-p2-bc_1024": "YOLO26l-seg, best recipe",
    "yolo26x-seg_IRI-mr1-p2-bc_1024": "YOLO26x-seg, best recipe (batch 8)",
    "yolo26m-seg_IRI-mr1-p2-bc-ens3_1024": "Ensemble: 3 YOLO26m seeds (WBF; 2 seed subsets)",
    "yolo26m-seg_IRI-mr1-p2-bc-ens5_1024": "Ensemble: 5 YOLO26m seeds (WBF)",
    "yolo26mlx-seg_IRI-mr1-p2-bc-ens3_1024": "Ensemble: YOLO26 m + l + x (WBF; 2 m seeds)",
    "yolo26mlx-seg_IRI-mr1-p2-bc-ens7_1024": "Ensemble: 5 YOLO26m seeds + l + x (WBF)",
    "yolo26m-seg_IRI-mr1-p2-bc-tta_1024": "YOLO26m-seg best recipe + flip TTA",
    "yolo26m-seg_IRI-mr1-p2-bc-ens5tta_1024": "Ensemble: 5 YOLO26m seeds, + flip TTA",
    "yolo26mlx-seg_IRI-mr1-p2-bc-ens7tta_1024": "Ensemble: 5 YOLO26m seeds + l + x, + flip TTA",
    "yolo26m-seg_IRI-mr1-p2-w64-bc_1024": "  ablation: stride-2 stage width 64 (default 128)",
    "yolo26m-seg_IRI-mr1-p2-w256-bc_1024": "  ablation: stride-2 stage width 256",
    "yolo26m-seg_IRI-mr1-p2-bc-g24_1024": "  ablation: box-crop grid 24 (default 48)",
    "yolo26m-seg_IRI-mr1-p2-bc-g96_1024": "  ablation: box-crop grid 96",
    "yolo26m-seg_IRI-mr1-s2-bc_1024": "  ablation: no P2 lateral (stride 2 from the stride-4 path only)",
    "yolo26m-seg_IRI-mr1-p1-bc_1024": "  ablation: + a stride-1 stage (32 channels)",
    "yolo26m-seg_IRI-mr1-p2-nm16-bc_1024": "  ablation: 16 prototypes (default 32)",
    "yolo26m-seg_IRI-mr1-p2-nm64-bc_1024": "  ablation: 64 prototypes",
    "yolo26m-seg_IRI-mr1-p2_1024": "  ablation: full-resolution targets, stock loss (no box crop; batch 8)",
    "yolo26m-seg_IRI-mr1-p2-bc-fo3_1024": "  fence-pole frames repeated 3x (same optimiser steps)",
}
REF = "yolo26m-seg_IRI-mr1-p2-bc_1024"


def collect(yolo_tags: list[str]) -> dict:
    cells = defaultdict(list)  # cell -> list of {seed, mask, mask50, per_class, [box, ms, params]}
    for tag in yolo_tags:
        for r in json.loads((OUT / f"{tag}.json").read_text()):
            cell, seed = r["run"].rsplit("_s", 1)
            cell = cell.replace("-bf16", "")  # a bf16 rerun of a collapsed fp16 run belongs to the same arm
            cells[cell].append({"bf16": "-bf16" in r["run"],"seed": int(seed), "mask": r["coco_mAP50-95"] * 100, "mask50": r["coco_mAP50"] * 100,
                                "per_class": {c: v * 100 for c, v in r["coco_per_class"].items()}, "run": r["run"],
                                "members": r.get("members", [r["run"]])})
    other = [("mmdet", f, f.parent.name) for f in (ROOT / "fusion" / "runs_mmdet").glob("*_s*/eval_native.json")]
    other += [("rfdetr", f, f.parent.name.removeprefix("rfdetr_")) for f in (ROOT / "fusion" / "runs_rfdetr").glob("*_s*/eval_native.json")]
    other += [("maskdino", f, f.parent.name.removeprefix("maskdino_")) for f in (ROOT / "fusion" / "runs_maskdino").glob("*_s*/eval_native.json")]
    for fw, f, name in sorted(other):
        r = json.loads(f.read_text())
        cfg, seed = name.rsplit("_s", 1)
        if re.search(r"-(cv|oof)\d+$", cfg):  # fold models, scored on their own held-out frames, not the test split
            continue
        cells[f"{fw}:{cfg}"].append({"seed": int(seed), "mask": r["mask"]["mAP50-95"] * 100, "mask50": r["mask"]["mAP50"] * 100,
                                      "per_class": {c: v * 100 for c, v in r["mask"]["per_class"].items()},
                                      "box": r["box"]["mAP50-95"] * 100 if r.get("box") else None,
                                      "ms": r["ms_per_image"], "params_M": r["params_M"]})
    for v in cells.values():  # one entry per seed (later tags win)
        by = {x["seed"]: x for x in v}
        v[:] = [by[k] for k in sorted(by)]
    return cells


def yolo_cost(run: str, device: str = "0") -> dict:
    """Parameters and batch-1 end-to-end latency of one YOLO checkpoint on the IRI test frames."""
    import torch
    sys.path.insert(0, str(ROOT / "fusion"))
    import p2_seg  # noqa: F401  (stride-2 checkpoints unpickle from it)
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "fusion" / "runs" / run / "train" / "weights" / "best.pt"))
    imgs = sorted((ROOT / "fusion" / "data" / "IRI" / "test" / "images").glob("*.png"))
    kw = dict(imgsz=1024, half=False, conf=0.001, max_det=300, retina_masks=True, verbose=False, device=device)
    for p in imgs[:5]:
        model.predict(str(p), **kw)  # warm-up
    t = 0.0
    for p in imgs:
        torch.cuda.synchronize()
        t0 = time.time()
        model.predict(str(p), **kw)
        torch.cuda.synchronize()
        t += time.time() - t0
    return {"ms": 1000 * t / len(imgs), "params_M": sum(x.numel() for x in model.model.parameters()) / 1e6}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", nargs="+", default=[f"baselines/coco_yolo_{s}" for s in ("headline", "ablations", "scale", "ensembles", "ensembles2", "tta", "tta2", "heads2")],
                    help="check_native_coco.py result tags to read (missing ones are skipped)")
    ap.add_argument("--no-latency", action="store_true", help="skip the YOLO latency measurement")
    ap.add_argument("--keep-latency", action="store_true",
                    help="reuse the YOLO latencies recorded in results/baselines/baselines_ablations.json (idle-GPU measurements) "
                         "instead of re-timing, so adding a row does not move the existing numbers")
    a = ap.parse_args()
    cells = collect([t for t in a.yolo if (OUT / f"{t}.json").exists()])
    old = json.loads((OUT / "baselines" / "baselines_ablations.json").read_text()) if a.keep_latency else {}
    for cell, v in cells.items():
        if ":" not in cell and cell in old:
            for x in v:
                x.update(ms=old[cell]["ms"], params_M=old[cell]["params_M"])
    if not a.no_latency:
        cache = {}
        for cell, v in cells.items():
            if ":" not in cell and cell not in old:  # MMDetection / RF-DETR / Mask DINO latency comes from their eval_native.json
                # an ensemble runs its members one after another: its cost is the sum of theirs
                runs = [m.removesuffix("@flip") for m in v[0]["members"]]  # a flipped pass costs one more forward
                for m in runs:
                    if m not in cache:
                        cache[m] = yolo_cost(m)
                # latency counts every forward pass; parameters count each distinct checkpoint once
                cost = {"ms": sum(cache[m]["ms"] for m in runs), "params_M": sum(cache[m]["params_M"] for m in set(runs))}
                for x in v:
                    x.update(cost)
    ms = lambda xs: (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)  # noqa: E731
    table = {}
    for cell in [c for c in LABELS if c in cells] + [c for c in cells if c not in LABELS]:
        v = cells[cell]
        table[cell] = {"label": LABELS.get(cell, cell), "n_seeds": len(v), "mask": ms([x["mask"] for x in v]),
                       "mask50": ms([x["mask50"] for x in v]), "per_class": {c: ms([x["per_class"][c] for x in v]) for c in CLASSES},
                       "ms": v[0].get("ms"), "params_M": v[0].get("params_M"), "per_seed": [x["mask"] for x in v],
                       "bf16_seeds": [x["seed"] for x in v if x.get("bf16")]}
    ref = table.get(REF, {}).get("mask", (None,))[0]
    (OUT / "baselines" / "baselines_ablations.json").write_text(json.dumps(table, indent=2) + "\n")
    f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}"  # noqa: E731
    L = ["# Baselines and mask-head ablations (pycocotools, native ground truth)", "",
         "Test split (109 frames), packed early-fusion `IRI` input, native 1024×128. Mask mAP in points, mean ± std over seeds, "
         "scored by pycocotools (segm, maxDets 300) against the same native ground truth for every framework "
         "(`fusion/coco_native.py`; pycocotools is ≈ 0.5 below `fuse_eval.py`'s native score, `results/mask_head/native_coco_check.md`). "
         "Δ is against YOLO26m-seg best recipe (unpaired seed means). Latency: batch 1, end to end, fp32. See `fusion/compare_baselines.py`.", "",
         "| Model | Seeds | Mask mAP50-95 | Δ vs YOLO26 best | Mask mAP50 | " + " | ".join(CLASSES) + " | Params (M) | ms / image |",
         "|---|---:|---:|---:|---:|" + "---:|" * len(CLASSES) + "---:|---:|"]
    for cell, t in table.items():
        d = "—" if cell == REF or ref is None else f"{t['mask'][0] - ref:+.2f}"
        label = t["label"] + (f" (seed {', '.join(map(str, t['bf16_seeds']))} bf16 rerun)" if t["bf16_seeds"] else "")
        L.append(f"| {label} | {t['n_seeds']} | {f(t['mask'])} | {d} | {t['mask50'][0]:.2f} | "
                 + " | ".join(f"{t['per_class'][c][0]:.2f}" for c in CLASSES) + " | "
                 + (f"{t['params_M']:.1f}" if t["params_M"] else "—") + " | " + (f"{t['ms']:.1f}" if t["ms"] else "—") + " |")
    (OUT / "baselines" / "baselines_ablations.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT}/baselines/baselines_ablations.{{md,json}}")


if __name__ == "__main__":
    main()
