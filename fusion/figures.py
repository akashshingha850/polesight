#!/usr/bin/env python3
"""Figures for the model paper, drawn from the result files (no new numbers except the qualitative masks).

    scoring      coarse (Ultralytics imgsz/4 grid) vs native mask mAP50-95 for the resolution and mask-grid cells
                 (results/resolution_dice/resolution_yolo26m-seg.json, experiment 02): the coarse grid mis-ranks them
    oracles      where the mask points go: the model's masks vs perfect masks drawn through a stride-4 grid, the model's
                 prototypes, a stride-2 grid, the predicted box, and unrestricted (results/diagnostics/diag_yolo26m-seg.json)
    route_cv     out-of-fold mask mAP per held-out route (results/route_cv/route_cv_rfdetr.json, experiment 19)
    metrics      the main pipelines under the four metrics, with the 1-px label-noise ceiling
                 (results/metrics/metrics.json, ``metrics_eval.py``)
    qualitative  test-frame windows: labels, the YOLO26m stock range model at 640 px (close to the IVCNZ recipe), the
                 YOLO26m best recipe, and RF-DETR-Seg 1248² + class-gated refiner, seed 0, detections of score >= 0.5

    python fusion/figures.py                 # all -> fusion/figures/<name>.{pdf,png}
    python fusion/figures.py --only route_cv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "fusion" / "results"
OUT = ROOT / "fusion" / "figures"
CLASSES = ("fence_pole", "gantry_sign_pole", "light_pole", "traffic_pole")
COLORS = {0: (0.27, 0.35, 0.75), 1: (0.95, 0.65, 0.1), 2: (0.2, 0.55, 0.95), 3: (0.15, 0.7, 0.55)}  # IVCNZ Fig. 1 hues
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.{{pdf,png}}")


def scoring() -> None:
    cells = json.loads((RES / "resolution_dice" / "resolution_yolo26m-seg.json").read_text())["cells"]
    names = list(cells)
    labels = [f"{c.split('@')[1]} px\nratio {2 if 'mr2' in c else 4}" for c in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for i, (k, lab, col) in enumerate((("coarse", "Ultralytics grid (imgsz/4)", "0.65"), ("native", "Native 1024×128", "C0"))):
        m = [cells[c][k]["mask_mAP50-95"] for c in names]
        ax.bar(x + (i - 0.5) * 0.38, [v[0] for v in m], 0.38, yerr=[v[1] for v in m], label=lab, color=col, capsize=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mask mAP50-95")
    ax.set_title("YOLO26m-seg, range, 3 seeds (ratio = mask_ratio)", fontsize=8)
    ax.legend(frameon=False)
    save(fig, "scoring")


def oracles() -> None:
    c = json.loads((RES / "diagnostics" / "diag_yolo26m-seg.json").read_text())["cells"]["IRI-mr2@1024"]
    rows = [("native", "Model's masks"), ("grid4", "Perfect, stride-4 grid"), ("proto", "Perfect, model's prototypes"),
            ("grid2", "Perfect, stride-2 grid"), ("gt_crop", "Perfect, cut to predicted box"), ("gt", "Perfect masks")]
    v = [c[k]["mask_mAP50-95"] for k, _ in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [a[0] for a in v], xerr=[a[1] for a in v], color=["C3"] + ["C0"] * (len(rows) - 1), capsize=2)
    for yi, a in zip(y, v):
        ax.text(a[0] + 1.5, yi, f"{a[0]:.1f}", va="center")
    ax.set_yticks(y, [r[1] for r in rows])
    ax.set_xlabel("Native mask mAP50-95 (same detections)")
    ax.set_title("YOLO26m-seg stock head, IRI, 1024 px", fontsize=8)
    save(fig, "oracles")


def route_cv() -> None:
    d = json.loads((RES / "route_cv" / "route_cv_rfdetr.json").read_text())
    arms = [("YOLO26 IRI + refiner", "0.6"), ("RF-DETR IRI", "C0"), ("RF-DETR IRI + refiner", "C9"),
            ("RF-DETR IRI + class-gated refiner", "C2")]
    folds = sorted(d["folds"], key=int)
    names = ["\n".join(r.split("/")[-1] for r in d["folds"][k]) for k in folds] + ["All 1,088\nframes"]
    x = np.arange(len(names))
    w = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    for i, (a, col) in enumerate(arms):
        v = [d["arms"][a]["per_fold"][k] * 100 for k in folds] + [d["arms"][a]["mask"] * 100]
        ax.bar(x + (i - (len(arms) - 1) / 2) * w, v, w, label=a, color=col)
    ax.set_xticks(x, names)
    ax.set_ylabel("Out-of-fold mask mAP50-95")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "route_cv")


def metrics() -> None:
    d = json.loads((RES / "metrics" / "metrics.json").read_text())
    names = list(d["pipelines"])
    keys = [("mAP50-95", "mAP50-95"), ("tol1", "1-px tolerant"), ("mAP50", "mAP50"), ("loose", "IoU .25:.50")]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    for i, (k, lab) in enumerate(keys):
        v = np.array([[r[k] for r in d["pipelines"][n]] for n in names], dtype=object)
        ax.bar(x + (i - 1.5) * w, [np.mean(r) for r in v], w, label=lab, color=f"C{i}")
    shifted = d["label_noise"]["Ground truth moved 1 px right"]["mAP50-95"]
    ax.axhline(shifted, color="k", ls="--", lw=0.8)
    ax.text(-0.45, shifted + 1.5, f"perfect masks moved 1 px: {shifted:.1f} mAP50-95", ha="left",
            bbox=dict(fc="white", ec="none", pad=1))
    short = {"YOLO26m-seg stock, range, 640 px": "YOLO26m stock\nrange, 640 px",
             "YOLO26m-seg best recipe (IRI, 1024, P2 head, box-cropped loss)": "YOLO26m\nbest recipe",
             "+ refiner": "YOLO26m best\n+ refiner", "RF-DETR-Seg Medium 1248²": "RF-DETR-Seg\n1248²",
             "+ class-gated refiner": "RF-DETR 1248²\n+ gated refiner",
             "Box fusion RF-DETR 1248² + 1008², refiner": "Box fusion\n+ refiner"}
    ax.set_xticks(x, [short.get(n, n) for n in names], fontsize=7)
    ax.set_ylabel("Mask AP (test)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "metrics")


def qualitative(n: int = 3, win: int = 256) -> None:
    sys.path.insert(0, str(ROOT / "fusion"))
    import torch
    from pycocotools import mask as mask_utils

    import metrics_eval as me
    p = me.pipelines(torch.device("cuda:0"))
    show = [("YOLO26m-seg stock, range, 640 px", "YOLO26m stock, range, 640 px"),
            ("YOLO26m-seg best recipe (IRI, 1024, P2 head, box-cropped loss)", "YOLO26m best recipe"),
            ("+ class-gated refiner", "RF-DETR 1248² + gated refiner")]
    gt, _ = p[show[0][0]][0]()
    preds = {}
    for key, _ in show:
        g, dets = p[key][0]()
        assert [im["file_name"] for im in g["images"]] == [im["file_name"] for im in gt["images"]]
        preds[key] = dets
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    cand = []  # (instances in the window, image id, x0): the densest window of each frame
    for iid, anns in by_img.items():
        cx = np.array([a["bbox"][0] + a["bbox"][2] / 2 for a in anns])
        best = max(range(0, 1024 - win + 1, 32), key=lambda x0: ((cx >= x0) & (cx < x0 + win)).sum())
        cand.append((((cx >= best) & (cx < best + win)).sum(), iid, best))
    picks = sorted(cand, reverse=True)[:n]
    files = {im["id"]: im["file_name"] for im in gt["images"]}

    def panel(iid, x0, items):
        im = cv2.imread(str(ROOT / "fusion" / "data" / "IRI" / "test" / "images" / files[iid]), cv2.IMREAD_UNCHANGED)[..., 0]
        g = np.where(im == 255, 0, im)[:, x0:x0 + win].astype(float) / 255
        rgb = np.repeat(g[..., None], 3, -1) * 0.8
        for c, m in items:
            m = m[:, x0:x0 + win].astype(bool)
            rgb[m] = 0.35 * rgb[m] + 0.65 * np.array(COLORS[c])
        return np.kron(rgb, np.ones((3, 3, 1)))  # 3x nearest upscale, so 1-px shafts stay visible

    fig, axes = plt.subplots(len(show) + 1, n, figsize=(7.0, 1.12 * (len(show) + 1)))
    for j, (_, iid, x0) in enumerate(picks):
        rows = [("Labels", [(a["category_id"], mask_utils.decode(a["segmentation"])) for a in by_img[iid]])]
        rows += [(lab, [(d["category_id"], mask_utils.decode(d["segmentation"])) for d in preds[key]
                        if d["image_id"] == iid and d["score"] >= 0.5]) for key, lab in show]
        for i, (lab, items) in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(panel(iid, x0, items), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center")
            if i == 0:
                ax.set_title(f"{files[iid]}, columns {x0}–{x0 + win}", fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in range(4)]
    fig.legend(handles, CLASSES, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    save(fig, "qualitative")


FIGS = {"scoring": scoring, "oracles": oracles, "route_cv": route_cv, "metrics": metrics, "qualitative": qualitative}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(FIGS))
    for name in ap.parse_args().only or FIGS:
        FIGS[name]()


if __name__ == "__main__":
    main()
