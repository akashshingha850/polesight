#!/usr/bin/env python3
"""Out-of-fold folds over the released *training* frames, for detector predictions on frames it did not train on.

The refiner that takes the detector's mask as an extra input (experiment 22) must learn from detector masks of the
quality it will see at test time; predictions of the released model on its own training frames are far too good.
The 870 released training frames are split at random (seed 0) into 5 folds; for fold k:

    train   the other 4 folds (~696 frames)      valid   the released valid split (selects the checkpoint)
    test    fold k (~174 frames)                 the released test split is not used at all

so every training frame gets one out-of-fold prediction, and no model involved ever sees a test frame.

    fusion/data/oof/fold<k>/IRI/{train,valid,test}/{images,labels}/ + data.yaml (symlinks into fusion/data/IRI)

    python fusion/build_oof_splits.py
    .venv-mmdet/bin/python fusion/mmdet/export_coco.py --layout oof/fold<k>/IRI      # COCO files, k = 0..4
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from build_cv_splits import PACKED, link

OUT = PACKED / "oof"
K = 5


def main() -> None:
    src = PACKED / "IRI"
    frames = sorted(p.name for p in (src / "train" / "images").glob("*.png"))
    fold = np.random.default_rng(0).permutation(len(frames)) % K
    for k in range(K):
        base = OUT / f"fold{k}" / "IRI"
        for split, names in (("train", [f for f, j in zip(frames, fold) if j != k]),
                             ("test", [f for f, j in zip(frames, fold) if j == k]),
                             ("valid", sorted(p.name for p in (src / "valid" / "images").glob("*.png")))):
            sp = "valid" if split == "valid" else "train"
            for f in names:
                link(src / sp / "images" / f, base / split / "images" / f)
                link(src / sp / "labels" / f"{Path(f).stem}.txt", base / split / "labels" / f"{Path(f).stem}.txt")
        cfg = yaml.safe_load((src / "data.yaml").read_text())
        cfg.update({"path": str(base), "train": "train/images", "val": "valid/images", "test": "test/images"})
        (base / "data.yaml").write_text(f"# Out-of-fold fold {k} of the released training frames (fusion/build_oof_splits.py)\n"
                                        + yaml.safe_dump(cfg, sort_keys=False))
        print(f"fold {k}: train {int((fold != k).sum())}, test {int((fold == k).sum())}")
    (OUT / "folds.json").write_text(json.dumps({f: int(j) for f, j in zip(frames, fold)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
