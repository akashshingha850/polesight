#!/usr/bin/env python3
"""Route-grouped cross-validation folds over all 1,088 PoleSight frames (ROADMAP step 2).

The released split mixes every survey route into train, valid and test. docs/analysis_640.md §3.5
found the test set's ``fence_pole`` instances concentrated on one route (vt7), so a class
effect could not be told from a route effect. Here every route is held out as a whole: each
fold's test set is all frames (whatever their released split) of the fold's routes, and the
model never sees those routes in training.

    fold  test routes                                  frames   fence_pole instances
    0     Hava_E18                                       300    221
    1     vt7                                            207    695
    2     alakylantie/University-tuira-isko              217      0
    3     x200go + alakylantie/isko-university           173      0
    4     vt22 + Knuutilanranta                          191     45

For fold k, the frames of the other routes keep a fixed role: released train and test frames
train the model, and released valid frames are its validation set (used only to select
``best.pt``). The folds are disjoint and cover every frame once, so out-of-fold predictions
score all 1,088 frames (``cv_eval.py``).

Each fold is a complete Ultralytics dataset of symlinks into the packed data
(``build_fusion_data.py``), one per layout:

    fusion/data/cv/fold<k>/<layout>/{train,valid,test}/{images,labels}/   + data.yaml

The packed encoding constants (``fusion/data/encoding.json``, percentiles of the released train
split) are reused unchanged. They are global intensity/range clipping points, not learned
weights; the released train split contains frames of every route.

    python fusion/build_cv_splits.py
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKED = ROOT / "fusion" / "data"
OUT = PACKED / "cv"
LAYOUTS = ["III", "RRR", "IRI", "IRG"]
FOLDS = {
    0: ["Hava_E18"],
    1: ["vt7"],
    2: ["alakylantie/University-tuira-isko"],
    3: ["x200go", "alakylantie/isko-university"],
    4: ["vt22", "Knuutilanranta"],
}


def frames() -> list[dict]:
    md = json.loads((ROOT / "data" / "metadata.json").read_text())["metadata"]
    return sorted(md.values(), key=lambda v: (v["split"], v["image"]))


def role(frame: dict, test_routes: list[str]) -> str:
    if frame["route"] in test_routes:
        return "test"
    return "valid" if frame["split"] == "valid" else "train"


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> None:
    fr = frames()
    routes = {f["route"] for f in fr}
    assigned = [r for rs in FOLDS.values() for r in rs]
    assert sorted(assigned) == sorted(routes) and len(assigned) == len(set(assigned)), "folds must partition the routes"
    summary = {}
    for k, test_routes in FOLDS.items():
        counts = Counter(role(f, test_routes) for f in fr)
        for layout in LAYOUTS:
            base = OUT / f"fold{k}" / layout
            for f in fr:
                r = role(f, test_routes)
                stem = Path(f["image"]).stem
                link(PACKED / layout / f["split"] / "images" / f["image"], base / r / "images" / f["image"])
                link(PACKED / layout / f["split"] / "labels" / f"{stem}.txt", base / r / "labels" / f"{stem}.txt")
            src = yaml.safe_load((PACKED / layout / "data.yaml").read_text())
            src.update({"path": str(base), "train": "train/images", "val": "valid/images", "test": "test/images"})
            (base / "data.yaml").write_text(
                f"# Route-grouped CV fold {k} (fusion/build_cv_splits.py); test routes: {', '.join(test_routes)}\n"
                + yaml.safe_dump(src, sort_keys=False))
        summary[k] = {"test_routes": test_routes, **counts}
        print(f"fold {k}: test {counts['test']:4d}  train {counts['train']:4d}  valid {counts['valid']:3d}  ({', '.join(test_routes)})")
    assert sum(s["test"] for s in summary.values()) == len(fr), "every frame must be tested exactly once"
    (OUT / "folds.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
