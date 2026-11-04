#!/usr/bin/env python3
"""Audit of the grid mask scorer (experiment 27). No training; test split; three questions.

    shift    How much error does the grid hide? Every test pole is moved 1 px right and compared with itself, at the native
             frame and on the paper's 160x20 grid. The polygon is moved before it is rasterised, so the sub-cell position of
             the pole varies as it does in real masks. A pole empty in both masks counts as a failure.
    perfect  Can a grid rank masks at all? The native ground-truth mask is the prediction, so the model has no error; it is
             carried onto each grid and scored with pycocotools against that grid's ground truth. Three ways to carry it, since
             a prediction finer than the grid has no defined path to it: ``bilinear`` (as the logit path of
             grid_ladder_eval.py), ``touch`` (a cell is inside if any pixel is) and ``area`` (inside if half of it is).
    path     What does eval.json measure? ``YOLO(best).val()`` keeps only imgsz, data, task and single_cls from the checkpoint
             (``ultralytics/engine/model.py``, ``_reset_ckpt_args``), so the post-training validation of train_fused.py ran with
             the default ``mask_ratio`` 4 whatever the run trained with. On stride-2 runs the 4-px ground truth is then resampled
             up to the 2-px grid. The same checkpoints are scored here with ``mask_ratio`` 4 (reproduces eval.json), with the
             run's training value, and with the ground truth drawn on the run's own grid.

Grid ground truth follows the Ultralytics loader: polygon in input pixels, truncated to integers, filled at input resolution,
reduced by ``mask_ratio`` with ``cv2.resize``. Instance overlap is ignored, which the loader resolves in favour of the smaller
mask; the rect padding is a whole number of cells, so it does not change the cells.

    python fusion/scorer_audit.py       # -> fusion/results/ladder_steps/scorer_audit.{md,json}
"""

from __future__ import annotations

import json
import statistics as st

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_utils
from ultralytics.data.utils import polygon2mask

import analyze as an
import coco_native as cn
import grid_ladder_eval as gl

H, W = gl.FRAME
LABELS = sorted((an.DATA / "IRI" / "test" / "labels").glob("*.txt"))
GRIDS = {"6.4 px (160×20, the paper's)": ((20, 160), 640, 4), "4 px (256×32)": ((32, 256), 1024, 4), "2 px (512×64)": ((64, 512), 1024, 2)}


def poles() -> list[tuple[int, int, np.ndarray]]:
    """(frame index, class, polygon in frame pixels) of every test instance, duplicates dropped as Ultralytics does."""
    return [(i, int(r[0]), np.array(r[1:], dtype=float).reshape(-1, 2) * [W, H]) for i, f in enumerate(LABELS) for r in cn.label_rows(f)]


def native(poly: np.ndarray, dx: int = 0) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly + [dx, 0]).astype(np.int32)], 1)
    return m


def grid_gt(poly: np.ndarray, width: int, ratio: int, dx: int = 0) -> np.ndarray:
    s = width / W
    return polygon2mask((round(H * s), width), [((poly + [dx, 0]) * s).reshape(-1)], color=1, downsample_ratio=ratio)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def shift_test(rows: list) -> dict:
    ious = {"native": [iou(native(p), native(p, 1)) for _, _, p in rows],
            "grid": [iou(grid_gt(p, 640, 4), grid_gt(p, 640, 4, 1)) for _, _, p in rows]}
    cls = np.array([c for _, c, _ in rows])
    out = {}
    for name, sel in [("all", cls >= 0), *((n, cls == k) for k, n in an.NAMES.items())]:
        out[name] = {"n": int(sel.sum())}
        for key, v in ious.items():
            v = np.array(v)[sel]
            out[name][key] = {"mean_iou": float(v.mean()), "pass_50": float((v >= 0.5).mean() * 100), "pass_75": float((v >= 0.75).mean() * 100)}
    return out


def carry(m: np.ndarray, how: str, size: tuple[int, int]) -> np.ndarray:
    t = torch.tensor(m, dtype=torch.float32)[None, None]
    if how == "bilinear":
        t = F.interpolate(t, size, mode="bilinear", align_corners=False).gt(0.5)
    elif how == "touch":
        t = F.adaptive_max_pool2d(t, size).gt(0.5)
    else:
        t = F.interpolate(t, size, mode="area").ge(0.5)
    return t[0, 0].numpy().astype(np.uint8)


def perfect_score(rows: list, size: tuple[int, int], width: int, ratio: int, how: str) -> dict:
    anns, dets = [], []
    for k, (frame, c, p) in enumerate(rows, 1):
        r = cn.rle(grid_gt(p, width, ratio))
        anns.append({"id": k, "image_id": frame, "category_id": c, "segmentation": r, "area": float(mask_utils.area(r)),
                     "bbox": mask_utils.toBbox(r).tolist(), "iscrowd": 0})
        dets.append({"image_id": frame, "category_id": c, "segmentation": cn.rle(carry(native(p), how, size)), "score": 1.0})
    gt = {"info": {}, "licenses": [], "images": [{"id": i, "height": size[0], "width": size[1]} for i in range(len(LABELS))],
          "annotations": anns, "categories": [{"id": k, "name": n} for k, n in an.NAMES.items()]}
    r = cn.coco_map(gt, dets)["segm"]
    return {"mAP50-95": r["mAP50-95"] * 100, "mAP50": r["mAP50"] * 100}


def path_test() -> dict:
    out = {}
    for arm, sz in gl.CELLS:
        mr = int(arm.split("mr")[1][0]) if "mr" in arm else 4
        out[f"{arm}@{sz}"] = {"cell_px": gl.FRAME[1] / (sz / gl.proto_stride(arm)),
                              "eval_json": [gl.eval_json_score(arm, sz, s) for s in gl.SEEDS],
                              "mask_ratio_4": [gl.validator_score(arm, sz, s, 4) for s in gl.SEEDS],
                              "training_value": [gl.validator_score(arm, sz, s, mr) for s in gl.SEEDS],
                              "own_grid": [gl.validator_score(arm, sz, s) for s in gl.SEEDS]}
        print(arm, sz, {k: round(st.mean(v), 2) for k, v in out[f"{arm}@{sz}"].items() if k != "cell_px"}, flush=True)
    return out


def main() -> None:
    rows = poles()
    res = {"shift": shift_test(rows),
           "perfect": {g: {h: perfect_score(rows, *a, h) for h in ("bilinear", "area", "touch")} for g, a in GRIDS.items()},
           "path": path_test()}
    stem = an.OUT / "ladder_steps" / "scorer_audit"
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    ms = lambda v: f"{st.mean(v):.2f} ± {st.stdev(v):.2f}"  # noqa: E731
    lines = ["# Audit of the grid mask scorer (experiment 27)", "", "Test split. See `fusion/scorer_audit.py`.", "",
             f"## Every test pole moved 1 px ({len(rows)} instances)", "",
             "| Class | n | Mean IoU, native | Mean IoU, grid | IoU ≥ 0.75, native | IoU ≥ 0.75, grid |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in res["shift"].items():
        a, b = r["native"], r["grid"]
        lines.append(f"| {name} | {r['n']} | {a['mean_iou']:.3f} | {b['mean_iou']:.3f} | {a['pass_75']:.1f}% | {b['pass_75']:.1f}% |")
    lines += ["", "## A perfect mask on each grid (mask mAP50-95)", "", "| Grid | Bilinear | Area | Touch |", "|---|---:|---:|---:|"]
    lines += [f"| {g} | " + " | ".join(f"{r[h]['mAP50-95']:.2f}" for h in ("bilinear", "area", "touch")) + " |" for g, r in res["perfect"].items()]
    lines += ["", "## Ultralytics' validator, one checkpoint, three ground-truth paths (mask mAP50-95, seeds 0-2)", "",
              "| Cell | Cell size | `eval.json` | `mask_ratio` 4 | Training `mask_ratio` | Drawn on own grid |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {c} | {r['cell_px']:.1f} px | {ms(r['eval_json'])} | {ms(r['mask_ratio_4'])} | {ms(r['training_value'])} | {ms(r['own_grid'])} |"
              for c, r in res["path"].items()]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {stem}.{{json,md}}")


if __name__ == "__main__":
    main()
