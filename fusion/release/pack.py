#!/usr/bin/env python3
"""Collect the released checkpoints, the model card and the results folder into one directory with SHA-256 sums.

Nothing is uploaded: the output is a local folder (and a .tar of results/) to attach to an archive record, e.g. Zenodo.

    python fusion/release/pack.py      # -> fusion/release/out/
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
from pathlib import Path

F = Path(__file__).resolve().parents[1]
OUT = F / "release" / "out"
FILES = {
    "yolo26m-seg_p2_boxcrop_IRI_1024.pt": F / "runs/yolo26m-seg_IRI-mr1-p2-bc_1024_s0/train/weights/best.pt",
    **{f"rfdetr-seg-medium_{r}_IRI_s{s}.pth": F / f"runs_rfdetr/rfdetr_seg_medium-sq-r{r}_IRI_s{s}/checkpoint_best_total.pth"
       for r in (1248, 1008) for s in range(3)},
    "refiner_w32_IRI.pt": F / "runs_refiner/refiner_w32_st3000_s0/best.pt",
    "refiner_w32_mask-input_IRI.pt": F / "runs_refiner/refiner_w32_st3000-mi_s0/best.pt",
    "encoding.json": F / "data/encoding.json",
    "MODEL_CARD.md": F / "release/MODEL_CARD.md",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, src in FILES.items():
        shutil.copyfile(src, OUT / name)
    with tarfile.open(OUT / "results.tar.gz", "w:gz") as t:
        t.add(F / "results", arcname="results")
    sums = [f"{hashlib.sha256((OUT / n).read_bytes()).hexdigest()}  {n}" for n in sorted(p.name for p in OUT.iterdir() if p.name != "SHA256SUMS")]
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main()
