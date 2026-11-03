#!/usr/bin/env python3
"""The IVCNZ 2026 baselines re-scored at the native frame (experiment 20).

The IVCNZ paper (Table II) scores masks with Ultralytics' validator, which compares masks on an imgsz/4 grid (160x20
for a 1024x128 frame at 640 px) with the ground-truth polygons rasterised onto that grid. Its checkpoints were not
kept, so ``fusion/experiments/20_ivcnz_rescore.py`` retrains all 15 models with the paper's wrapper and recipe
(``scripts/train.py``, ``fusion/configs/ivcnz_*.yaml``). Each checkpoint is scored on the test split
three ways, on the same detections:

    grid         Ultralytics' validator as in the paper (``fuse_eval.evaluate``, native=False)
    native       the same matching and AP at the original 1024x128 frame (``fuse_eval``, native=True)
    pycocotools  the native masks through COCOeval (segm, maxDets 300), the scorer of RESULTS.md from experiment 12 on

next to the paper's own number (``results/{intesity_filtered,results_range_filtered}/<model>/eval.json``, the IVCNZ
evaluation records) as a reproduction check. YOLO26 is scored through its default one-to-one head (the paper's
"NMS-free" column), as everywhere in ``fusion/``.

    python fusion/ivcnz_rescore.py      # -> fusion/results/ivcnz/ivcnz_native.{md,json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_native_coco as cnc  # noqa: E402
import coco_native as cn  # noqa: E402
import fuse_eval as fe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = tuple(f"{fam}{v}-seg" for fam in ("yolov8", "yolo11", "yolo26") for v in "nsmlx")
MODALITIES = {"intensity": ("data/data.yaml", "intensity_filtered", "results/intesity_filtered"),
              "range": ("data/data_range_filtered.yaml", "range_filtered", "results/results_range_filtered")}


def paper_mask(record: Path) -> float:
    """Test mask mAP50-95 from an IVCNZ evaluation record (YOLO26: the one-to-one head)."""
    test = json.loads(record.read_text())["splits"]["test"]
    return test.get("one2one", test.get("default"))["mask"]["mAP50-95"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    rows = []
    for mod, (yaml, folder, paper) in MODALITIES.items():
        gt = cn.gt_dataset(ROOT / "data" / "test" / folder)
        for model in MODELS:
            w = ROOT / "fusion" / "runs_ivcnz" / mod / model / model / "weights" / "best.pt"
            _, grid = fe.evaluate([(w, None)], ROOT / yaml, 640, "test", device=a.device)
            cnc.RecordingValidator.records = []
            _, nat = fe.evaluate([(w, None)], ROOT / yaml, 640, "test", device=a.device, native=True,
                                 validator_cls=cnc.RecordingValidator)
            cnc.check_gt(cnc.RecordingValidator.records, gt)
            coco = cn.coco_map(gt, cnc.coco_dets(cnc.RecordingValidator.records, gt))["segm"]
            rows.append({"modality": mod, "model": model, "paper_grid": paper_mask(ROOT / paper / model / "eval.json"),
                         "grid": grid["mask_map"], "native": nat["mask_map"], "pycocotools": coco["mAP50-95"],
                         "box": grid["box_map"], "native_per_class": nat["mask_per_class"],
                         "pycocotools_per_class": coco["per_class"]})
            r = rows[-1]
            print(f"{mod} {model}: paper {r['paper_grid'] * 100:.2f} grid {r['grid'] * 100:.2f} native "
                  f"{r['native'] * 100:.2f} pycocotools {r['pycocotools'] * 100:.2f}", flush=True)
    out = ROOT / "fusion" / "results" / "ivcnz" / "ivcnz_native"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    L = ["# IVCNZ baselines at the native frame", "",
         "All 15 models retrained with the IVCNZ recipe (seed 0, 640 px, batch 16; the paper used 8 or 4 for 7 of them); test mask mAP50-95 in points. *Paper* is the IVCNZ "
         "evaluation record; *grid* is the retrained checkpoint on the same Ultralytics grid; *native* and *pycocotools* "
         "score the same detections at the 1024×128 frame. YOLO26: one-to-one head. See `fusion/ivcnz_rescore.py`.", "",
         "| Rendering | Model | Paper (grid) | Retrained (grid) | Native | pycocotools | Grid / native | Box mAP50-95 |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['modality']} | {r['model']} | {r['paper_grid'] * 100:.2f} | {r['grid'] * 100:.2f} | "
                 f"{r['native'] * 100:.2f} | {r['pycocotools'] * 100:.2f} | {r['grid'] / r['native']:.2f}× | {r['box'] * 100:.2f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
