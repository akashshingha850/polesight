#!/usr/bin/env python3
"""Export a packed PoleSight layout to COCO JSON for MMDetection (fusion/mmdet).

Ground truth comes from ``fusion/coco_native.gt_dataset``: label polygons rasterised at the native
1024x128 frame with ``cv2.fillPoly`` and stored as RLE, identical to what ``fuse_eval.py`` scores
YOLO against, so the baselines train and are scored on exactly the same masks.

    fusion/data/coco/<layout>/{train,valid,test}.json   (file_name relative to fusion/data/<layout>/<split>/images)
    fusion/data/coco/<layout>/train_poly.json            (same training instances as pixel polygons, for RTMDet)

    python fusion/mmdet/export_coco.py --layout IRI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fusion"))
import coco_native as cn  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="IRI")
    a = ap.parse_args()
    out = ROOT / "fusion" / "data" / "coco" / a.layout
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        d = cn.gt_dataset(ROOT / "fusion" / "data" / a.layout / split)
        (out / f"{split}.json").write_text(json.dumps(d))
        print(f"{a.layout}/{split}: {len(d['images'])} images, {len(d['annotations'])} instances")
    # Polygon copy of the training split for RTMDet's polygon-based augmentation (same instances)
    d = cn.gt_dataset(ROOT / "fusion" / "data" / a.layout / "train", polygons=True)
    (out / "train_poly.json").write_text(json.dumps(d))
    print(f"{a.layout}/train_poly: {len(d['images'])} images, {len(d['annotations'])} instances (polygons)")


if __name__ == "__main__":
    main()
