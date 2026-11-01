#!/usr/bin/env python3
"""Route-grouped cross-validation on pycocotools: RF-DETR-Seg vs YOLO26, with and without the mask refiner.

Experiment 19 (``experiments/19_route_cv_rfdetr.py``). ``cv_eval.py`` scores the YOLO folds with the
Ultralytics-style native metric; the RF-DETR and refiner results (experiments 12 onward) are on pycocotools,
so this script pools every arm on pycocotools (``coco_native.coco_map`` settings: segm, maxDets 300, native GT).

Per arm and fold k, the fold model's detections on the fold's held-out routes:

* ``rfdetr``: ``runs_rfdetr/rfdetr_seg_medium-sq-r1248_<L>-cv<k>_s<seed>`` (``test_dets.json``, ``test_boxes.json``).
* ``yolo``: ``runs/yolo26m-seg_<L>-mr1-p2-bc-cv<k>_1024_s<seed>`` (the best recipe of experiments 10-11, recorded
  natively as ``check_native_coco.py`` does; a collapsed fp16 fold is replaced by its bf16 rerun as in ``cv_eval.py``).
* ``+ refiner``: the same boxes, masks re-predicted by the fold's refiner
  (``runs_refiner/refiner_w32_st3000[_<L>]-cv<k>_s<seed>``, trained on the fold's training routes only).
* ``+ class-gated refiner``: per class, the refined or the detector's own masks, whichever scores higher on the
  fold's valid split (``rfdetr/train.py --cv-fold k --score-split valid``); the held-out routes are not used.

The five folds are pooled into one 1,088-frame test set (each frame scored once, by models that never saw its
route). Confidence intervals are a paired bootstrap over frames: COCOeval's per-frame matching is run once, and
its accumulation step is recomputed with per-frame weights (resample counts), so every arm is rescored on the
same draws. With unit weights this reproduces ``COCOeval.accumulate`` (checked on every run).

    python fusion/cv_coco_eval.py          # -> fusion/results/route_cv/route_cv_rfdetr.{md,json}
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import check_native_coco as cnc  # noqa: E402
import coco_native as cn  # noqa: E402
import cv_eval as cve  # noqa: E402
import fuse_eval as fe  # noqa: E402
import refine_eval as rfe  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fusion" / "results" / "route_cv"
FOLDS = range(5)
SEED = 0  # --seed: detectors and refiners of that seed (experiment 21 adds seed 1 for RF-DETR IRI)
# arm -> (detector, layout, refiner layout or None)
ARMS = {
    "YOLO26 IRI": ("yolo", "IRI", None),
    "YOLO26 IRI + refiner": ("yolo", "IRI", "IRI"),
    "YOLO26 RRR": ("yolo", "RRR", None),
    "YOLO26 RRR + refiner": ("yolo", "RRR", "RRR"),
    "RF-DETR IRI": ("rfdetr", "IRI", None),
    "RF-DETR IRI + refiner": ("rfdetr", "IRI", "IRI"),
    "RF-DETR IRI + class-gated refiner": ("rfdetr", "IRI", "IRI-gated"),
    "RF-DETR RRR": ("rfdetr", "RRR", None),
    "RF-DETR RRR + refiner": ("rfdetr", "RRR", "RRR"),
}
PAIRS = [("RF-DETR IRI + refiner", "YOLO26 IRI + refiner", "RF-DETR vs YOLO26, both refined"),
         ("RF-DETR IRI", "YOLO26 IRI", "RF-DETR vs YOLO26, own masks"),
         ("RF-DETR IRI + refiner", "RF-DETR IRI", "refiner on RF-DETR"),
         ("RF-DETR IRI + class-gated refiner", "RF-DETR IRI", "class-gated refiner on RF-DETR"),
         ("RF-DETR IRI + class-gated refiner", "RF-DETR IRI + refiner", "gate vs refining every class"),
         ("YOLO26 IRI + refiner", "YOLO26 IRI", "refiner on YOLO26"),
         ("RF-DETR IRI + refiner", "RF-DETR RRR + refiner", "intensity, RF-DETR + refiner"),
         ("RF-DETR IRI", "RF-DETR RRR", "intensity, RF-DETR"),
         ("YOLO26 IRI + refiner", "YOLO26 RRR + refiner", "intensity, YOLO26 + refiner")]


def rfdetr_dir(layout: str, k: int) -> Path:
    return ROOT / "fusion" / "runs_rfdetr" / f"rfdetr_seg_medium-sq-r1248_{layout}-cv{k}_s{SEED}"


def yolo_run(layout: str, k: int) -> str:
    return cve.run_of("yolo26m-seg", f"{layout}-mr1-p2-bc", k, 1024, SEED, replace_bf16=True)


def refiner_dir(layout: str, k: int) -> Path:
    return ROOT / "fusion" / "runs_refiner" / f"refiner_w32_st3000{'' if layout == 'IRI' else '_' + layout}-cv{k}_s{SEED}"


def available(arm: str) -> bool:
    det, layout, ref = ARMS[arm]
    ok = all((rfdetr_dir(layout, k) / "test_dets.json").exists() if det == "rfdetr" else
             (an.RUNS / yolo_run(layout, k) / "eval.json").exists() for k in FOLDS)
    if ref and ref.endswith("-gated"):
        ok = ok and all((rfdetr_dir(layout, k) / "valid_dets.json").exists() for k in FOLDS)
    return ok and (ref is None or all((refiner_dir(ref.removesuffix("-gated"), k) / "best.pt").exists() for k in FOLDS))


class RLERecorder(cnc.RecordingValidator):
    """``RecordingValidator`` that keeps each frame's masks as RLE (bitmaps of 300 detections x 1,088 frames do not fit)."""

    def _process_batch(self, preds, batch):
        tp = super()._process_batch(preds, batch)
        r = self.records[-1]
        r["rles"] = [cn.rle(m) for m in r.pop("masks")]
        r.pop("gt")
        return tp


def yolo_records(layout: str, k: int) -> list:
    """The fold model's native test-split detections: per frame boxes, classes, scores and RLE masks."""
    def fn():
        name = yolo_run(layout, k)
        RLERecorder.records = []
        fe.evaluate([(an.RUNS / name / "train" / "weights" / "best.pt", None, False)],
                    an.DATA / "cv" / f"fold{k}" / layout / "data.yaml", 1024, split="test", native=True, validator_cls=RLERecorder)
        return RLERecorder.records
    return an.cached(f"cvcoco_{yolo_run(layout, k)}_test", fn)


def fold_dets(arm: str, k: int, gt: dict, device) -> list[dict]:
    """COCO detections (segm + bbox) of one arm on fold k's held-out routes, keyed to ``gt``'s image ids."""
    det, layout, ref = ARMS[arm]
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    if ref and ref.endswith("-gated"):
        base, refined = (fold_dets(a, k, gt, device) for a in (f"RF-DETR {layout}", f"RF-DETR {layout} + refiner"))
        use = GATES.setdefault(k, gate(layout, k, device))
        return [d for d in base if d["category_id"] not in use] + [d for d in refined if d["category_id"] in use]
    if det == "rfdetr":
        if ref is None:
            d = json.loads((rfdetr_dir(layout, k) / "test_dets.json").read_text())
            assert [im["file_name"] for im in d["images"]] == [im["file_name"] for im in gt["images"]]
            return d["dets"]
        records, _ = rfe.load_dets(str(rfdetr_dir(layout, k) / "test_boxes.json"), gt)
    else:
        records = yolo_records(layout, k)
        if ref is None:
            return [{"image_id": ids[r["file"]], "category_id": int(c), "segmentation": m, "score": float(s),
                     "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
                    for r in records for c, s, m, b in zip(r["cls"], r["conf"], r["rles"], r["boxes"])]
        records = [{key: r[key] for key in ("file", "hw", "boxes", "cls", "conf")} for r in records]

    def refined():
        ck = torch.load(refiner_dir(ref, k) / "best.pt", map_location=device)
        model = R.RefinerUNet(ck["width"]).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        out = []
        for r in records:  # one frame at a time: refined bitmaps are converted to RLE straight away
            out += rfe.coco_dets_with_boxes(rfe.refine([r], model, f"cv/fold{k}/{ref}", "test", device)[0], gt)
        return out
    src = rfdetr_dir(layout, k).name if det == "rfdetr" else yolo_run(layout, k)
    return an.cached(f"cvcoco_{src}_test_{refiner_dir(ref, k).name}", refined)


GATES: dict = {}  # fold -> classes refined, filled by gate()


def gate(layout: str, k: int, device) -> set[int]:
    """Classes whose refined masks beat RF-DETR's own on fold k's valid split (the fold's training routes)."""
    vgt = json.loads((ROOT / "fusion" / "data" / "coco" / "cv" / f"fold{k}" / layout / "valid.json").read_text())
    own = json.loads((rfdetr_dir(layout, k) / "valid_dets.json").read_text())["dets"]

    def refined():
        ck = torch.load(refiner_dir(layout, k) / "best.pt", map_location=device)
        model = R.RefinerUNet(ck["width"]).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        records, _ = rfe.load_dets(str(rfdetr_dir(layout, k) / "valid_boxes.json"), vgt)
        return [d for r in records for d in rfe.coco_dets_with_boxes(rfe.refine([r], model, f"cv/fold{k}/{layout}", "valid", device)[0], vgt)]
    ref = an.cached(f"cvcoco_{rfdetr_dir(layout, k).name}_valid_{refiner_dir(layout, k).name}", refined)
    a = cn.coco_map(vgt, [d for d in own if d["category_id"] < len(cn.CLASSES)])["segm"]["per_class"]
    b = cn.coco_map(vgt, ref)["segm"]["per_class"]
    use = {c for c, name in enumerate(cn.CLASSES) if b[name] > a[name]}
    print(f"fold {k} gate (valid): refine {[cn.CLASSES[c] for c in use]}; own {a}; refined {b}", flush=True)
    return use


def pooled_gt() -> tuple[dict, np.ndarray]:
    """The five folds' held-out ground truth as one COCO set (image id = 10000 k + fold id) and each frame's fold."""
    images, anns = [], []
    for k in FOLDS:
        g = json.loads((ROOT / "fusion" / "data" / "coco" / "cv" / f"fold{k}" / "IRI" / "test.json").read_text())
        images += [{**im, "id": 10000 * k + im["id"]} for im in g["images"]]
        anns += [{**a, "id": len(anns) + i + 1, "image_id": 10000 * k + a["image_id"]} for i, a in enumerate(g["annotations"])]
    return ({"info": {}, "licenses": [], "images": images, "annotations": anns,
             "categories": [{"id": c, "name": n} for c, n in enumerate(cn.CLASSES)]},
            np.array([im["id"] // 10000 for im in images]))


class Weighted:
    """COCOeval's per-frame matching, run once; AP recomputed for any per-frame weights (bootstrap counts).

    Mirrors ``COCOeval.accumulate`` at area "all", maxDets 300: per class, detections of all frames sorted by
    score (stable), cumulative TP / FP among non-ignored detections, precision made monotone, read at the 101
    recall thresholds. A frame with weight c counts c times (its detections and ground truth alike).
    """

    def __init__(self, gt: dict, dets: list[dict], iou_type: str):
        g = COCO()
        g.dataset = gt
        g.createIndex()
        ev = COCOeval(g, g.loadRes(copy.deepcopy(dets)), iou_type)
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        p = ev.params
        n_img, n_area = len(p.imgIds), len(p.areaRng)
        self.rec_thrs = p.recThrs
        self.classes = []
        for ki in range(len(p.catIds)):
            es = [ev.evalImgs[ki * n_area * n_img + i] for i in range(n_img)]  # area "all" = index 0
            img = np.concatenate([np.full(len(e["dtScores"]), i) for i, e in enumerate(es) if e] or [np.zeros(0, int)])
            scores = np.concatenate([e["dtScores"] for e in es if e] or [np.zeros(0)])
            order = np.argsort(-scores, kind="mergesort")
            T = len(p.iouThrs)
            tm = np.concatenate([e["dtMatches"] for e in es if e], axis=1)[:, order] if len(scores) else np.zeros((T, 0))
            ig = np.concatenate([e["dtIgnore"] for e in es if e], axis=1)[:, order] if len(scores) else np.zeros((T, 0))
            npig = np.array([int((e["gtIgnore"] == 0).sum()) if e else 0 for e in es])
            self.classes.append({"img": img[order], "tp": (tm != 0) & (ig == 0), "fp": (tm == 0) & (ig == 0), "npig": npig})
        self.reference = ev  # for the unit-weight check

    def ap(self, w: np.ndarray) -> np.ndarray:
        """Per-class AP50-95 (NaN for a class without ground truth under ``w``)."""
        out = []
        for c in self.classes:
            npig = float((w * c["npig"]).sum())
            if npig == 0:
                out.append(np.nan)
                continue
            wd = w[c["img"]]
            tp, fp = np.cumsum(c["tp"] * wd, axis=1), np.cumsum(c["fp"] * wd, axis=1)
            rc = tp / npig
            pr = np.maximum.accumulate((tp / (tp + fp + np.spacing(1)))[:, ::-1], axis=1)[:, ::-1]
            q = np.zeros((len(rc), len(self.rec_thrs)))
            for t in range(len(rc)):
                inds = np.searchsorted(rc[t], self.rec_thrs, side="left")
                ok = inds < len(rc[t])
                q[t, ok] = pr[t][inds[ok]]
            out.append(q.mean())
        return np.array(out)

    def check(self) -> None:
        """Unit weights must reproduce ``COCOeval.accumulate``."""
        ev = self.reference
        ev.accumulate()
        prec = ev.eval["precision"][:, :, :, 0, 2]
        ref = np.array([prec[:, :, k].mean() if (prec[:, :, k] > -1).any() else np.nan for k in range(prec.shape[2])])
        mine = self.ap(np.ones(len(self.classes[0]["npig"])))
        assert np.allclose(np.nan_to_num(ref, nan=-1), np.nan_to_num(mine, nan=-1), atol=1e-9), (ref, mine)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="route_cv_rfdetr", help="output name; _s<seed> is appended for seeds other than 0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global SEED
    SEED = a.seed
    a.tag += f"_s{a.seed}" if a.seed else ""
    dev = torch.device(f"cuda:{a.device}")
    gt, fold_of = pooled_gt()
    arms = [arm for arm in ARMS if available(arm)]
    skipped = [arm for arm in ARMS if arm not in arms]
    print("arms:", arms, "| missing runs:", skipped, flush=True)
    seg, box = {}, {}
    for arm in arms:
        dets = []
        for k in FOLDS:
            g = json.loads((ROOT / "fusion" / "data" / "coco" / "cv" / f"fold{k}" / "IRI" / "test.json").read_text())
            dets += [{**d, "image_id": 10000 * k + d["image_id"]} for d in fold_dets(arm, k, g, dev)
                     if d["category_id"] < len(cn.CLASSES)]  # RF-DETR emits a class 4 no category has
        seg[arm], box[arm] = Weighted(gt, dets, "segm"), Weighted(gt, dets, "bbox")
        seg[arm].check()
        print(f"{arm}: mask {np.nanmean(seg[arm].ap(np.ones(len(fold_of)))) * 100:.2f}", flush=True)

    ones = np.ones(len(fold_of))
    res = {"arms": {}, "pairs": [], "folds": {str(k): cve.FOLDS.get(str(k), {}).get("test_routes") for k in FOLDS},
           "n_frames": len(fold_of), "n_boot": a.n_boot, "skipped_arms": skipped}
    for arm in arms:
        pc = seg[arm].ap(ones)
        res["arms"][arm] = {"mask": float(np.nanmean(pc)), "box": float(np.nanmean(box[arm].ap(ones))),
                            "per_class": dict(zip(cn.CLASSES, map(float, pc))),
                            "per_fold": {str(k): float(np.nanmean(seg[arm].ap((fold_of == k).astype(float)))) for k in FOLDS},
                            "fence_per_fold": {str(k): float(seg[arm].ap((fold_of == k).astype(float))[0]) for k in FOLDS}}
    rng = np.random.default_rng(0)
    draws = {arm: [] for arm in arms}
    for _ in range(a.n_boot):  # paired: every arm rescored on the same resampled frames
        w = np.bincount(rng.integers(0, len(fold_of), len(fold_of)), minlength=len(fold_of)).astype(float)
        for arm in arms:
            draws[arm].append(seg[arm].ap(w))
    draws = {arm: np.array(v) for arm, v in draws.items()}  # (n_boot, classes)
    for x, y, q in PAIRS:
        if x not in draws or y not in draws:
            continue
        d_all = np.nanmean(draws[x], 1) - np.nanmean(draws[y], 1)
        d_cls = draws[x] - draws[y]
        point = res["arms"][x]["mask"] - res["arms"][y]["mask"]
        res["pairs"].append({"a": x, "b": y, "question": q, "delta": point, "ci": np.percentile(d_all, [2.5, 97.5]).tolist(),
                             "p_gt0": float((d_all > 0).mean()), "box_delta": res["arms"][x]["box"] - res["arms"][y]["box"],
                             "per_class": {c: {"delta": res["arms"][x]["per_class"][c] - res["arms"][y]["per_class"][c],
                                               "ci": np.nanpercentile(d_cls[:, i], [2.5, 97.5]).tolist()}
                                           for i, c in enumerate(cn.CLASSES)}})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=2) + "\n")

    pts = lambda v: f"{v * 100:.2f}"  # noqa: E731
    ci = lambda d, c: f"{d * 100:+.2f} [{c[0] * 100:+.2f}, {c[1] * 100:+.2f}]"  # noqa: E731
    names = {k: ", ".join(r or []) for k, r in res["folds"].items()}
    L = ["# Route-grouped cross-validation on pycocotools: RF-DETR-Seg vs YOLO26, with the mask refiner", "",
         "Out-of-fold mask / box mAP50-95 (pycocotools, segm, maxDets 300, native GT) over all "
         f"{len(fold_of)} frames: each frame is scored once, by fold models (detector and refiner) that never saw "
         f"its route (`fusion/experiments/19_route_cv_rfdetr.py`, `fusion/cv_coco_eval.py`). Seed {SEED}. RF-DETR-Seg Medium "
         "at 1248² (square); YOLO26 = yolo26m-seg best recipe (p2 + mr1 + box-crop, 1024 px, experiment 10's runs). "
         f"Deltas: paired {a.n_boot}-draw bootstrap over frames, 95% CI.", "",
         "## Pooled over all routes", "", "| Arm | Mask | Box | " + " | ".join(cn.CLASSES) + " |", "|---|---:|---:|" + "---:|" * len(cn.CLASSES)]
    for arm, r in res["arms"].items():
        L.append(f"| {arm} | {pts(r['mask'])} | {pts(r['box'])} | " + " | ".join(pts(r["per_class"][c]) for c in cn.CLASSES) + " |")
    L += ["", "## Paired comparisons (pooled frames)", "", "| A − B | Question | Mask Δ [95% CI] | P(Δ>0) | Box Δ | fence_pole Δ [95% CI] |",
          "|---|---|---|---:|---:|---|"]
    for p in res["pairs"]:
        f = p["per_class"]["fence_pole"]
        L.append(f"| {p['a']} − {p['b']} | {p['question']} | {ci(p['delta'], p['ci'])} | {p['p_gt0']:.3f} | "
                 f"{p['box_delta'] * 100:+.2f} | {ci(f['delta'], f['ci'])} |")
    L += ["", "## Per-class Δ (pooled)", "", "| A − B | " + " | ".join(cn.CLASSES) + " |", "|---|" + "---|" * len(cn.CLASSES)]
    for p in res["pairs"]:
        L.append(f"| {p['a']} − {p['b']} | " + " | ".join(ci(p["per_class"][c]["delta"], p["per_class"][c]["ci"]) for c in cn.CLASSES) + " |")
    L += ["", "## Per fold (held-out routes), mask", "", "| Arm | " + " | ".join(f"{k}: {names[str(k)]}" for k in FOLDS) + " |",
          "|---|" + "---:|" * len(FOLDS)]
    for arm, r in res["arms"].items():
        L.append(f"| {arm} | " + " | ".join(pts(r["per_fold"][str(k)]) for k in FOLDS) + " |")
    fence = [k for k in FOLDS if not np.isnan(next(iter(res["arms"].values()))["fence_per_fold"][str(k)])] if res["arms"] else []
    L += ["", "## Per fold, fence_pole mask (folds with fence poles in the test routes)", "",
          "| Arm | " + " | ".join(f"{k}: {names[str(k)]}" for k in fence) + " |", "|---|" + "---:|" * len(fence)]
    for arm, r in res["arms"].items():
        L.append(f"| {arm} | " + " | ".join(pts(r["fence_per_fold"][str(k)]) for k in fence) + " |")
    if GATES:
        L += ["", "Class-gated refiner, classes refined per fold (chosen on the fold's valid split): " +
              "; ".join(f"{k}: {', '.join(cn.CLASSES[c] for c in sorted(v)) or 'none'}" for k, v in sorted(GATES.items()))]
        res["gates"] = {str(k): sorted(cn.CLASSES[c] for c in v) for k, v in GATES.items()}
        (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if cve.REPLACED:
        L += ["", "YOLO folds where a collapsed fp16 run was replaced by its bf16 rerun: " +
              "; ".join(f"{arm} fold {k} → `{n}`" for (arm, k), n in cve.REPLACED.items())]
    if skipped:
        L += ["", "Not scored (runs missing): " + ", ".join(skipped)]
    (OUT / f"{a.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
