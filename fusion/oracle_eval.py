#!/usr/bin/env python3
"""Mask-head diagnostics and resolution comparisons, scored at the native frame size.

For each cell ``<arm>@<imgsz>`` (e.g. ``RRR@640``, ``RRR-mr2@1024``, ``MIDIR@640``) and seed,
the checkpoint is scored through ``fuse_eval.evaluate`` in four modes:

    coarse   Ultralytics' own scoring: masks on the imgsz/4 grid (what eval.json reports)
    native   masks upsampled to the original 1024x128 frame, polygons rasterised there
    gt       native, each prediction whose box matches a ground truth (IoU >= 0.5, same
             class) gets that ground truth's mask: the ceiling for a perfect mask head
             on the current detections
    box      native, each mask replaced by its filled box: what a mask head that adds
             nothing over the box would score

Writes ``fusion/results/oracle_<model>.{md,json}`` with mean ± std over seeds per cell and
mode, and, for every cell against ``--ref``, the seed-mean Δ in native mask and box
mAP50-95 with a paired bootstrap over test frames (as ``analyze.py``).

    python fusion/oracle_eval.py --model yolo26m-seg --cells RRR@640 IRI@640 MIDIR@640
    python fusion/oracle_eval.py --model yolo11m-seg --cells RRR@640 RRR-mr2@640 RRR@1024 RRR-mr2@1024 \
        --ref RRR@640 --tag resolution
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import fuse_eval as fe  # noqa: E402

MODES = {"coarse": {}, "native": {"native": True}, "gt": {"native": True, "oracle": "gt"},
         "box": {"native": True, "oracle": "box"},
         # mask-head diagnostics (fuse_eval.py docstring); all native
         "pad1": {"native": True, "pad": 1}, "pad2": {"native": True, "pad": 2}, "pad4": {"native": True, "pad": 4},
         "gt_crop": {"native": True, "oracle": "gt_crop"}, "gt_crop_pad2": {"native": True, "oracle": "gt_crop", "pad": 2},
         "grid4": {"native": True, "oracle": "grid4"}, "grid2": {"native": True, "oracle": "grid2"},
         "proto": {"native": True, "oracle": "proto", "pad": 2}, "rowline": {"native": True, "oracle": "rowline"},
         "tol1": {"native": True, "tol": 1}, "gt_tol1": {"native": True, "oracle": "gt", "tol": 1},
         "low": {"native": True, "iou_thrs": (0.25, 0.5, 6)}, "gt_low": {"native": True, "oracle": "gt", "iou_thrs": (0.25, 0.5, 6)},
         "sam": {"native": True, "oracle": "sam"}}


def dataset(arm: str) -> str:
    base = arm.split("-")[0]
    return an.DATASET_OF.get(base, base)


def run_cell(model: str, arm: str, imgsz: int, seed: int, mode: str):
    w = an.best_pt(model, arm, imgsz, seed)
    data = an.DATA / dataset(arm) / "data.yaml"
    key = f"{model}_{arm}_{imgsz}_s{seed}" + ("" if mode == "coarse" else f"_{mode}")
    return an.cached(key, lambda: fe.evaluate([(w, None)], data, imgsz, **MODES[mode]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cells", nargs="+", required=True, help="<arm>@<imgsz>")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--ref", help="cell the native paired deltas are taken against (default: first cell)")
    ap.add_argument("--tag", default="oracle")
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--swap", nargs="+", default=[], metavar="ARM@SZ:SEED=ARM2",
                    help="score seed SEED of cell ARM@SZ from run ARM2 instead (e.g. a bf16 rerun of a collapsed seed)")
    a = ap.parse_args()
    cells = [(c.split("@")[0], int(c.split("@")[1])) for c in a.cells]
    ref = a.ref or a.cells[0]
    swap = {(k.split(":")[0], int(k.split(":")[1])): v for k, v in (x.split("=") for x in a.swap)}
    run_arm = lambda arm, sz, s: swap.get((f"{arm}@{sz}", s), arm)

    res, stats = {}, {}
    for arm, sz in cells:
        cell = f"{arm}@{sz}"
        missing = [s for s in a.seeds if not an.best_pt(a.model, run_arm(arm, sz, s), sz, s).exists()]
        if missing:
            print(f"[skip] {cell}: no checkpoint for seeds {missing}")
            continue
        res[cell] = {}
        for mode in a.modes:
            runs = [run_cell(a.model, run_arm(arm, sz, s), sz, s, mode) for s in a.seeds]
            if mode == "native":
                stats[cell] = runs
            res[cell][mode] = {
                "mask_mAP50-95": an.ms([r[1]["mask_map"] * 100 for r in runs]),
                "mask_mAP50": an.ms([r[1]["mask_map50"] * 100 for r in runs]),
                "box_mAP50-95": an.ms([r[1]["box_map"] * 100 for r in runs]),
                "per_seed_mask": [r[1]["mask_map"] * 100 for r in runs],
                "per_class_mask": {c: an.ms([r[1]["mask_per_class"][i] * 100 for r in runs])
                                   for i, c in enumerate(an.CLASSES)},
            }
            print(f"{cell:>16} {mode:>6}: mask {res[cell][mode]['mask_mAP50-95'][0]:.2f} "
                  f"box {res[cell][mode]['box_mAP50-95'][0]:.2f}")

    comps = []
    if "native" in a.modes and ref in stats:
        files = stats[ref][0][1]["files"]
        assert all(r[1]["files"] == files for v in stats.values() for r in v), "frame order differs"
        idxs = an.boot_idx(len(files), a.draws)
        point = {k: np.array([[r[1]["mask_map"], *r[1]["mask_per_class"], r[1]["box_map"]] for r in v])
                 for k, v in stats.items()}
        boot = {k: an.boot_scores(v, idxs) for k, v in stats.items()}
        for cell in stats:
            if cell != ref:
                comps.append({"a": cell, "b": ref, **an.delta_ci(boot[cell], boot[ref], 0, point[cell], point[ref]),
                              "box": an.delta_ci(boot[cell], boot[ref], 5, point[cell], point[ref])})

    out = {"model": a.model, "seeds": a.seeds, "swaps": a.swap, "ref": ref, "cells": res, "native_comparisons": comps,
           "bootstrap_draws": a.draws}
    stem = an.OUT / f"{a.tag}_{a.model}"  # --tag may carry a subfolder, e.g. mask_head/p2head
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    write_md(out, stem.with_suffix(".md"), a.modes)
    print(f"wrote {stem}.{{json,md}}")


def write_md(r: dict, path: Path, modes: list[str]) -> None:
    f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}"  # noqa: E731
    L = [f"# Native-resolution scoring and mask-head oracles: {r['model']}", "",
         f"Test split, seeds {r['seeds']}, mean ± std over seeds, points of mAP50-95. "
         "`coarse` is Ultralytics' imgsz/4 grid (as eval.json); `native` scores at 1024×128; "
         "`gt` gives every matched detection its ground-truth mask (perfect-mask-head ceiling); "
         "`box` fills each detection's box. See `fusion/oracle_eval.py`.", "",
         "| Cell | " + " | ".join(f"{m} mask" for m in modes) + " | native mask AP50 | box |",
         "|---|" + "---:|" * (len(modes) + 2)]
    for cell, v in r["cells"].items():
        nat = v.get("native", next(iter(v.values())))
        L.append(f"| {cell} | " + " | ".join(f(v[m]["mask_mAP50-95"]) for m in modes) + " | "
                 + f"{f(nat['mask_mAP50'])} | {f(nat['box_mAP50-95'])} |")
    if "native" in modes:
        L += ["", "## Native mask per class", "", "| Cell | " + " | ".join(an.CLASSES) + " |",
              "|---|" + "---:|" * len(an.CLASSES)]
        for cell, v in r["cells"].items():
            L.append(f"| {cell} | " + " | ".join(f(v["native"]["per_class_mask"][c]) for c in an.CLASSES) + " |")
    if r["native_comparisons"]:
        L += ["", f"## Paired deltas vs `{r['ref']}` (native mask, box; 95% bootstrap CI over test frames)", "",
              "| A − B | mask Δ | 95% CI | P(Δ>0) | box Δ | box 95% CI |", "|---|---:|---|---:|---:|---|"]
        for c in r["native_comparisons"]:
            b = c["box"]
            L.append(f"| {c['a']} − {c['b']} | {c['delta']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | "
                     f"{c['p_gt0']:.3f} | {b['delta']:+.2f} | [{b['lo']:+.2f}, {b['hi']:+.2f}] |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
