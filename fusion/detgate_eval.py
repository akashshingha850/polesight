#!/usr/bin/env python3
"""Per-detection refiner gate on RF-DETR-Seg 1248² detections, released split (experiment 22, refiner follow-up).

The class gate (``gate_eval.py``) keeps, per class, either the refined masks or the detector's own. This asks whether
choosing per detection does better. For each detection, both masks exist (same box, class and score), so the choice
is a binary classification:

    target     refined mask IoU > own mask IoU, against the same-class ground truth with the highest box IoU
               (box IoU >= 0.5; unmatched detections are not used for fitting)
    features   class (one-hot), log box width and height, score, IoU(own, refined), log areas of both masks
    models     logistic regression (L2 1e-3, full-batch LBFGS) and gradient-boosted trees (scikit-learn
               HistGradientBoostingClassifier, defaults, seed 0), both fitted on the **valid** detections of all three
               seeds; on test a detection takes the refined mask when p > 0.5

Rows (test, pycocotools segm mAP50-95, native GT; same detections in every column): own masks, refine all, class gate
(per class chosen on valid, as ``gate_eval.py``), the two per-detection gates, and the per-detection oracle (the better of the
two masks by ground truth; unmatched detections keep the class gate's choice), an upper bound for any gate.

    python fusion/detgate_eval.py      # -> fusion/results/refiner/refiner_detgate_r1248.{md,json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coco_native as cn  # noqa: E402
import gate_eval as ge  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NC = len(cn.CLASSES)


def paired(gt: dict, own: list, ref: list) -> dict:
    """Per detection (own order): features, GT IoU of both masks (nan when unmatched), and the refined twin."""
    key = lambda d: (d["image_id"], d["category_id"], round(d["score"], 6), tuple(round(v, 2) for v in d["bbox"]))  # noqa: E731
    twin = {key(d): d for d in ref}
    ref = [twin[key(d)] for d in own]
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    n = len(own)
    feat, iou_own, iou_ref = np.zeros((n, NC + 7), np.float32), np.full(n, np.nan), np.full(n, np.nan)
    for i, (o, r) in enumerate(zip(own, ref)):
        x, y, w, h = o["bbox"]
        a_o, a_r = mask_utils.area(o["segmentation"]), mask_utils.area(r["segmentation"])
        agree = mask_utils.iou([o["segmentation"]], [r["segmentation"]], [0])[0, 0]
        feat[i, o["category_id"]] = 1
        feat[i, NC:] = [np.log1p(w), np.log1p(h), o["score"], agree, np.log1p(a_o), np.log1p(a_r), 1]
        g = [a for a in by_img.get(o["image_id"], []) if a["category_id"] == o["category_id"]]
        if g:
            bi = mask_utils.iou([o["bbox"]], [a["bbox"] for a in g], [0] * len(g))[0]
            if bi.max() >= 0.5:
                tgt = g[int(bi.argmax())]["segmentation"]
                iou_own[i] = mask_utils.iou([o["segmentation"]], [tgt], [0])[0, 0]
                iou_ref[i] = mask_utils.iou([r["segmentation"]], [tgt], [0])[0, 0]
    return {"feat": feat, "iou_own": iou_own, "iou_ref": iou_ref, "ref": ref}


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logistic regression on standardised features (the class one-hots and bias column are left as they are)."""
    mu, sd = x.mean(0), x.std(0)
    mu[:NC], sd[:NC], mu[-1], sd[-1] = 0, 1, 0, 1
    sd[sd == 0] = 1
    X, Y = torch.tensor((x - mu) / sd), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, Y) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), mu, sd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[f"rfdetr_seg_medium-sq-r1248_IRI_s{s}" for s in range(3)])
    ap.add_argument("--refiner", default="fusion/runs_refiner/refiner_w32_st3000_s0")
    ap.add_argument("--tag", default="refiner/refiner_detgate_r1248")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    ck = torch.load(ROOT / a.refiner / "best.pt", map_location=dev)
    model = R.RefinerUNet(ck["width"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    data = {}
    for name in a.runs:
        run = ROOT / "fusion" / "runs_rfdetr" / name
        for split in ("valid", "test"):
            gt, own, ref = ge.variants(run, split, model, dev)
            data[name, split] = (gt, own, paired(gt, own, ref))
    v = [data[n, "valid"][2] for n in a.runs]
    x = np.concatenate([p["feat"] for p in v])
    io, ir = np.concatenate([p["iou_own"] for p in v]), np.concatenate([p["iou_ref"] for p in v])
    m = ~np.isnan(io)
    w, mu, sd = fit(x[m], (ir[m] > io[m]).astype(np.float32))
    trees = HistGradientBoostingClassifier(random_state=0).fit(x[m], ir[m] > io[m])
    names = [*cn.CLASSES, "log w", "log h", "score", "IoU(own, refined)", "log area own", "log area refined", "bias"]
    rows = []
    for name in a.runs:
        gt_v, own_v, pv = data[name, "valid"]
        v_own = cn.coco_map(gt_v, own_v)["segm"]["per_class"]
        v_ref = cn.coco_map(gt_v, pv["ref"])["segm"]["per_class"]
        use = {c for c, n in enumerate(cn.CLASSES) if v_ref[n] > v_own[n]}  # the class gate, as gate_eval.py
        gt, own, p = data[name, "test"]
        pick = 1 / (1 + np.exp(-((p["feat"] - mu) / sd) @ w)) > 0.5
        pick_t = trees.predict_proba(p["feat"])[:, 1] > 0.5
        cls_gate = np.array([d["category_id"] in use for d in own])
        oracle = np.where(np.isnan(p["iou_own"]), cls_gate, p["iou_ref"] > p["iou_own"])
        choose = lambda sel: [r if s else o for o, r, s in zip(own, p["ref"], sel)]  # noqa: E731
        t = {k: cn.coco_map(gt, choose(sel))["segm"] for k, sel in (
            ("own", np.zeros(len(own), bool)), ("refined", np.ones(len(own), bool)), ("class_gate", cls_gate),
            ("det_gate", pick), ("det_gate_trees", pick_t), ("oracle", oracle))}
        matched = ~np.isnan(p["iou_own"])
        right = (p["iou_ref"] > p["iou_own"])[matched]
        rows.append({"run": name, "share_refined_det_gate": float(pick.mean()), "share_refined_trees": float(pick_t.mean()),
                     "det_gate_accuracy_matched": float((pick[matched] == right).mean()),
                     "trees_accuracy_matched": float((pick_t[matched] == right).mean()),
                     **{f"test_{k}": s for k, s in t.items()}})
        print(name, {k: round(s["mAP50-95"] * 100, 2) for k, s in t.items()}, flush=True)
    out = ROOT / "fusion" / "results" / a.tag
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"refiner": a.refiner, "weights": dict(zip(names, w.tolist())),
                                                    "valid_pairs": int(m.sum()), "rows": rows}, indent=2) + "\n")
    cols = ("own", "refined", "class_gate", "det_gate", "det_gate_trees", "oracle")
    sdv = lambda k: (lambda x: f"{x.mean():.2f} ± {x.std(ddof=1):.2f}")(np.array([r[f"test_{k}"]["mAP50-95"] for r in rows]) * 100)  # noqa: E731
    L = ["# Per-detection refiner gate on RF-DETR-Seg 1248² (released split)", "",
         f"Refiner `{a.refiner}`. Test mask mAP50-95 (pycocotools, native GT), same detections in every column; the gates are "
         f"fitted on valid ({int(m.sum())} matched detections, three seeds pooled). See `fusion/detgate_eval.py`.", "",
         "| Run | Own masks | Refine all | Class gate | Per-detection gate, logistic | Per-detection gate, trees | Oracle (upper bound) "
         "| Refined share (logistic / trees) | Accuracy on matched (logistic / trees) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['run']} | " + " | ".join(f"{r[f'test_{k}']['mAP50-95'] * 100:.2f}" for k in cols)
                 + f" | {r['share_refined_det_gate']:.2f} / {r['share_refined_trees']:.2f} | "
                 f"{r['det_gate_accuracy_matched']:.2f} / {r['trees_accuracy_matched']:.2f} |")
    L.append("| **Mean ± sd** | " + " | ".join(sdv(k) for k in cols) + " | | |")
    L += ["", "| Class (seed mean) | " + " | ".join(("Own", "Refine all", "Class gate", "Logistic gate", "Tree gate", "Oracle")) + " |",
          "|---|" + "---:|" * len(cols)]
    L += [f"| {c} | " + " | ".join(f"{np.mean([r[f'test_{k}']['per_class'][c] for r in rows]) * 100:.2f}" for k in cols) + " |"
          for c in cn.CLASSES]
    L += ["", "Logistic gate weights (standardised features; positive = favours the refined mask): "
          + ", ".join(f"{n} {x:+.2f}" for n, x in zip(names, w))]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
