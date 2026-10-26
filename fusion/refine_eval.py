#!/usr/bin/env python3
"""Score detector boxes with the second-stage mask refiner (``refiner.py``), on pycocotools.

For each detector spec (a run, or an ensemble ``<name>=<run>+<run>@flip+...`` as in
``check_native_coco.py``) the detections are recorded on the split (native boxes, classes, scores and
the detector's own native masks), the refiner re-predicts every mask from its box, and both sets are
scored by ``coco_native.coco_map`` against the shared native ground truth. The detections, and so box
mAP, are identical; only the masks differ, so the Δ is the refiner's effect alone.

    python fusion/refine_eval.py --refiner fusion/runs_refiner/refiner_w32_s0 --split val \
        --runs yolo26m-seg_IRI-mr1-p2-bc_1024_s0            # selection on the valid split
    python fusion/refine_eval.py --refiner ... --split test --runs ... --tag refiner_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_native_coco as cnc  # noqa: E402
import coco_native as cn  # noqa: E402
import fuse_eval as fe  # noqa: E402
import refiner as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fusion" / "results"


@torch.no_grad()
def refine(records: list, model, layout: str, split_dir: str, device) -> tuple[list, float]:
    """Records with ``masks`` replaced by the refiner's masks (same detections), and the refiner's time per
    frame in ms (frame loading, crops, U-Net, pasting at the native frame; every detection, up to 300)."""
    import time
    out, t = [], 0.0
    for r in records:
        h, w = r["hw"]
        masks = np.zeros((0, h, w), bool)
        torch.cuda.synchronize()
        t0 = time.time()
        if len(r["cls"]):
            img = R.load_frame(fe.DATA / layout / split_dir / "images" / r["file"], device)
            parts = []
            for s in range(0, len(r["cls"]), 512):
                x, regions = R.make_inputs(img, r["boxes"][s:s + 512], r["cls"][s:s + 512])
                parts.append(R.paste(model(x).float(), regions, h, w))
            masks = np.concatenate(parts)
        torch.cuda.synchronize()
        t += time.time() - t0
        out.append({**r, "masks": masks})
    return out, 1000 * t / max(1, len(records))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refiner", required=True, help="fusion/runs_refiner/<run> (its best.pt)")
    ap.add_argument("--runs", nargs="*", default=[], help="run names, or <name>=<run>+<run>@flip+... ensembles")
    ap.add_argument("--dets", nargs="*", default=[], help="<name>=<test_boxes.json> from another framework (fusion/rfdetr/train.py);"
                    " box-only detections, so only the refined masks are scored (test split)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--layout", default="IRI")
    ap.add_argument("--tag", help="write fusion/results/<tag>.{md,json}")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    ck = torch.load(Path(a.refiner) / "best.pt", map_location=dev)
    model = R.RefinerUNet(ck["width"]).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    split_dir = {"val": "valid"}.get(a.split, a.split)
    rows = []
    for spec in a.dets:  # another framework's boxes: refine them; there are no detector masks to compare here
        name, _, path = spec.partition("=")
        gt = cn.gt_dataset(fe.DATA / a.layout / split_dir)
        d = json.loads(Path(path).read_text())
        records, dropped = [], 0
        for im in gt["images"]:
            r = d[im["file_name"]]
            keep = np.asarray(r["cls"], int) < len(cn.CLASSES)  # RF-DETR also emits a class id 4 that no category has
            dropped += int((~keep).sum())                       # (pycocotools ignores those detections anyway)
            records.append({"file": im["file_name"], "hw": (im["height"], im["width"]),
                            "boxes": np.asarray(r["boxes"], np.float32).reshape(-1, 4)[keep],
                            "cls": np.asarray(r["cls"], int)[keep], "conf": np.asarray(r["conf"])[keep]})
        refined, ms = refine(records, model, a.layout, split_dir, dev)
        ref = cn.coco_map(gt, cnc.coco_dets(refined, gt))["segm"]
        rows.append({"run": name, "members": [path], "split": a.split, "refiner": str(a.refiner), "detector": None,
                     "refined": ref, "refiner_ms_per_image": ms, "n_dets": int(sum(len(r["cls"]) for r in records)),
                     "dropped_unknown_class": dropped})
        print(f"{name} [{a.split}]: refined {ref['mAP50-95'] * 100:.2f}; refiner {ms:.1f} ms/frame "
              f"({dropped} detections with an unknown class dropped)", flush=True)
    for spec in a.runs:
        name, members, records, _, gt = cnc.record(spec, a.split)
        base = cn.coco_map(gt, cnc.coco_dets(records, gt))["segm"]
        refined, ms = refine(records, model, a.layout, split_dir, dev)
        ref = cn.coco_map(gt, cnc.coco_dets(refined, gt))["segm"]
        rows.append({"run": name, "members": members, "split": a.split, "refiner": str(a.refiner),
                     "detector": base, "refined": ref, "refiner_ms_per_image": ms,
                     "n_dets": int(sum(len(r["cls"]) for r in records))})
        print(f"{name} [{a.split}]: detector masks {base['mAP50-95'] * 100:.2f} -> refined {ref['mAP50-95'] * 100:.2f}"
              f"  ({(ref['mAP50-95'] - base['mAP50-95']) * 100:+.2f}); refiner {ms:.1f} ms/frame", flush=True)
    if a.tag:
        (OUT / f"{a.tag}.json").write_text(json.dumps(rows, indent=2) + "\n")
        L = [f"# Mask refiner on detector boxes ({a.split} split)", "",
             f"Refiner `{a.refiner}`. Same detections, two sets of masks: the detector's own and the refiner's. "
             "pycocotools segm mAP (maxDets 300) against the shared native ground truth, in points. See `fusion/refine_eval.py`.", "",
             "| Detector | Detector masks | Refined masks | Δ | " + " | ".join(cn.CLASSES) + " (refined) |",
             "|---|---:|---:|---:|" + "---:|" * len(cn.CLASSES)]
        for r in rows:
            f = r["refined"]["mAP50-95"] * 100
            d = r["detector"]["mAP50-95"] * 100 if r["detector"] else None  # None: boxes from another framework
            L.append(f"| {r['run']} | {'—' if d is None else f'{d:.2f}'} | {f:.2f} | {'—' if d is None else f'{f - d:+.2f}'} | "
                     + " | ".join(f"{r['refined']['per_class'][c] * 100:.2f}" for c in cn.CLASSES) + " |")
        (OUT / f"{a.tag}.md").write_text("\n".join(L) + "\n")
        print(f"wrote {OUT}/{a.tag}.{{md,json}}")


if __name__ == "__main__":
    main()
