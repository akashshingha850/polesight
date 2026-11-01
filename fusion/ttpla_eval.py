#!/usr/bin/env python3
"""TTPLA, the second thin-instance dataset: stock YOLO26 head vs the PoleSight recipe (experiment 22, P3).

Runs (``experiments/22_heads_transfer_and_fence.py``): yolo26m-seg at 1024 px on ``build_ttpla.py``'s 1024x576
frames, 3 seeds per arm, stock head with mask_ratio 2 (the stronger stock setting on PoleSight) and the best recipe
(stride-2 P2 head, mask_ratio 1, box-cropped loss). Each run is scored three ways on the test split:

    grid         Ultralytics' own mask mAP50-95 (``eval.json``: masks and ground truth on the imgsz/ratio grid)
    pycocotools  native 1024x576 masks against native ground truth (``check_native_coco.record``, as PoleSight)
    + mAP50, loose IoU 0.25:0.50 and 1-px-tolerant mAP50-95 (``metrics_eval.scores``)

and per class (pycocotools). Paired difference best − stock over seeds.

    python fusion/ttpla_eval.py      # -> fusion/results/ttpla/ttpla.{md,json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_native_coco as cnc  # noqa: E402
import metrics_eval as me  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"stock head, mask_ratio 2": "yolo26m-seg_TTPLA-mr2_1024_s{}",
        "stride-2 P2 head, mask_ratio 1, box-cropped loss": "yolo26m-seg_TTPLA-mr1-p2-bc_1024_s{}"}
SEEDS = (0, 1, 2)


def main() -> None:
    res = {}
    for arm, pattern in ARMS.items():
        rows = []
        for s in SEEDS:
            run = pattern.format(s)
            ev = json.loads((cnc.RUNS / run / "eval.json").read_text())
            _, _, records, _, gt = cnc.record(run)
            dets = cnc.coco_dets(records, gt)
            sc = me.scores(gt, dets)
            pc = {c: v * 100 for c, v in me.cn.coco_map(gt, dets)["segm"]["per_class"].items()}
            rows.append({"run": run, "grid": ev["mask"]["mAP50-95"] * 100, "box_grid": ev["box"]["mAP50-95"] * 100, **sc,
                         "per_class": pc})  # all in points (metrics_eval.scores returns points)
            print(run, {k: round(v, 2) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
        res[arm] = rows
    keys = ["grid", "mAP50-95", "mAP50", "loose", "tol1", "box_grid"]
    out = ROOT / "fusion" / "results" / "ttpla" / "ttpla"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    ms = lambda rows, k: (lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}")(np.array([r[k] for r in rows]))  # noqa: E731
    L = ["# TTPLA: stock YOLO26 head vs the PoleSight recipe", "",
         "yolo26m-seg at 1024 px on TTPLA (1024×576 RGB, `build_ttpla.py`), test split (220 images), 3 seeds. "
         "Grid: Ultralytics' own mask score; the other mask columns are pycocotools on native 1024×576 masks "
         "(loose: IoU 0.25:0.50; tol1: masks dilated 1 px). See `fusion/ttpla_eval.py`.", "",
         "| Arm | Grid mask | Mask mAP50-95 | mAP50 | Loose | 1-px tolerant | Box (grid) |", "|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {arm} | " + " | ".join(ms(rows, k) for k in keys) + " |" for arm, rows in res.items()]
    a, b = (res[k] for k in ARMS)
    L += ["", "| Paired difference (best − stock) | " + " | ".join(
        (lambda d: f"{d.mean():+.2f} [{d.min():+.2f}, {d.max():+.2f}]")(np.array([y[k] - x[k] for x, y in zip(a, b)]))
        for k in keys) + " |", "", "(range over the 3 seed pairs in brackets)", "",
        "| Class (pycocotools mask mAP50-95) | " + " | ".join(ARMS) + " |", "|---|" + "---:|" * len(ARMS)]
    for c in a[0]["per_class"]:
        L.append(f"| {c} | " + " | ".join(ms([{"v": r["per_class"][c]} for r in rows], "v") for rows in res.values()) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
