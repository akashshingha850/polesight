#!/usr/bin/env python3
"""TTPLA (Abdelfattah et al., ACCV 2020) as a second thin-instance dataset, in the layout train_fused.py reads.

TTPLA: 1,242 aerial 3840x2160 RGB images of transmission towers and power lines with labelme polygon labels
(Apache-2.0; https://github.com/R3ab/ttpla_dataset). Power lines are the thin class: at the 1024x576 used here
most are 1-3 px wide and span the frame. Conversion:

    split      the official lists (splitting_dataset_txt: 905 / 108 / 219; images not listed are left out)
    images     resized to 1024x576 (INTER_AREA), saved as PNG
    labels     YOLO polygons; classes cable (labels "cable" and "Cable"), tower_lattice, tower_tucohy, tower_wooden;
               "void" regions dropped (as the TTPLA authors' preparation script does)
    scoring    native 1024x576 masks, coco_native.gt_dataset (class names from data.yaml)

    python fusion/build_ttpla.py --src ~/datasets/ttpla     # -> fusion/data/TTPLA/{train,valid,test}, data.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "TTPLA"
CLASSES = ["cable", "tower_lattice", "tower_tucohy", "tower_wooden"]
W, H = 1024, 576


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path.home() / "datasets" / "ttpla")
    a = ap.parse_args()
    imgs = a.src / "raw" / "data_original_size_v1" / "data_original_size"
    counts = {}
    for split, lst in (("train", "train"), ("valid", "val"), ("test", "test")):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
        n_inst = 0
        names = (a.src / "repo" / "splitting_dataset_txt" / f"{lst}.txt").read_text().split()
        for js in names:
            lab = json.loads((imgs / js).read_text())
            stem = Path(js).stem
            im = cv2.imread(str(imgs / lab["imagePath"]))
            sx, sy = W / im.shape[1], H / im.shape[0]
            cv2.imwrite(str(OUT / split / "images" / f"{stem}.png"), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
            rows = []
            for sh in lab["shapes"]:
                c = sh["label"].lower()
                if c == "void" or sh["shape_type"] != "polygon" or len(sh["points"]) < 3:
                    continue
                pts = np.clip(np.array(sh["points"], float) * [sx / W, sy / H], 0, 1)
                rows.append(f"{CLASSES.index(c)} " + " ".join(f"{v:.6f}" for v in pts.ravel()))
            (OUT / split / "labels" / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            n_inst += len(rows)
        counts[split] = (len(names), n_inst)
    (OUT / "data.yaml").write_text(
        "# TTPLA, 1024x576 (fusion/build_ttpla.py): a second thin-instance dataset for the model paper.\n"
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    print(counts)


if __name__ == "__main__":
    main()
