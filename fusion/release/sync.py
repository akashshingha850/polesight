#!/usr/bin/env python3
"""Sync the trained checkpoints and other large untracked artifacts through zips on a GitHub release.

Git tracks code, data and results; the weights behind every results table live as zip assets on the release
``artifacts`` of this repository. Each zip holds files at their repository paths, so ``pull`` puts them back where the
scoring scripts expect them (``score.sh`` then runs without retraining, and training scripts skip finished runs because
their ``eval.json`` comes back too). Zips are split below GitHub's 2 GiB asset limit.

    python fusion/release/sync.py list                   # groups, file counts and sizes on this machine
    python fusion/release/sync.py pack [group ...]       # build zips + SHA256SUMS in fusion/release/zips/
    python fusion/release/sync.py push [group ...]       # pack, then upload (needs `gh auth login`)
    python fusion/release/sync.py pull [group ...]       # download, verify, unzip into the repository

With no group, all groups. ``weights`` alone (about 1 GB) is enough for the best pipeline and the main tables.
``pack.py`` is separate: it builds the renamed public archive for Zenodo.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import time
import zipfile
from pathlib import Path

from pack import FILES

ROOT = Path(__file__).resolve().parents[2]
ZIPS = ROOT / "fusion/release/zips"
TAG = "artifacts"
PART = 1_900_000_000  # bytes per zip, below GitHub's 2 GiB asset limit
META = ("eval*.json", "args.yaml", "results.csv", "metrics.csv", "training_config.json", "train.json")

WEIGHTS = sorted(p.relative_to(ROOT).as_posix() for p in FILES.values() if "/runs" in p.as_posix())
GROUPS = {  # name -> glob patterns relative to the repository root; files already in "weights" are left out of the rest
    "weights": WEIGHTS,
    "yolo": ["fusion/runs/*/train/weights/best.pt", *(f"fusion/runs/*/{m}" for m in META),
             *(f"fusion/runs/*/train/{m}" for m in META)],
    "rfdetr": ["fusion/runs_rfdetr/*/checkpoint_best_total.pth", *(f"fusion/runs_rfdetr/*/{m}" for m in META)],
    "mmdet": ["fusion/runs_mmdet/*/best_coco_segm_mAP_epoch_*.pth", "fusion/runs_mmdet/*/*.py",
              *(f"fusion/runs_mmdet/*/{m}" for m in META)],
    "maskdino": ["fusion/runs_maskdino/*/model_best.pth", *(f"fusion/runs_maskdino/*/{m}" for m in META)],
    "refiner": ["fusion/runs_refiner/*/best.pt", *(f"fusion/runs_refiner/*/{m}" for m in META)],
    "ivcnz": ["fusion/runs_ivcnz/*/*/*/weights/best.pt", "fusion/runs_ivcnz/*/*/eval.json"],
    "audit": ["fusion/results/diagnostics/label_audit_vt7/*.png"],
}


def files(group: str) -> list[Path]:
    found = {p for pat in GROUPS[group] for p in ROOT.glob(pat) if p.is_file()}
    if group != "weights":
        found -= {ROOT / w for w in WEIGHTS}
    return sorted(found)


def parts(group: str) -> list[list[Path]]:
    out, size = [[]], 0
    for p in files(group):
        if out[-1] and size + p.stat().st_size > PART:
            out, size = out + [[]], 0
        out[-1].append(p)
        size += p.stat().st_size
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def gh(*args: str) -> None:
    subprocess.run(["gh", *args], cwd=ROOT, check=True)


def pack(groups: list[str]) -> list[Path]:
    ZIPS.mkdir(parents=True, exist_ok=True)
    built = []
    for g in groups:
        for old in ZIPS.glob(f"{g}-*.zip"):
            old.unlink()
        for i, chunk in enumerate(parts(g), 1):
            z = ZIPS / f"{g}-{i}.zip"
            with zipfile.ZipFile(z, "w") as zf:
                for p in chunk:  # checkpoints barely compress; store them, deflate the text
                    kind = zipfile.ZIP_STORED if p.suffix in {".pt", ".pth", ".png"} else zipfile.ZIP_DEFLATED
                    zf.write(p, p.relative_to(ROOT).as_posix(), compress_type=kind)
            print(f"{z.name}: {len(chunk)} files, {z.stat().st_size / 1e9:.2f} GB")
            built.append(z)
    sums = ZIPS / "SHA256SUMS"
    lines = dict(line.split("  ")[::-1] for line in sums.read_text().splitlines()) if sums.exists() else {}
    lines = {n: s for n, s in lines.items() if (ZIPS / n).exists()} | {z.name: sha256(z) for z in built}
    sums.write_text("".join(f"{s}  {n}\n" for n, s in sorted(lines.items())))
    return built


def push(groups: list[str]) -> None:
    built = pack(groups)
    if subprocess.run(["gh", "release", "view", TAG], cwd=ROOT, capture_output=True).returncode:
        gh("release", "create", TAG, "--prerelease", "--title", "Checkpoints and large artifacts",
           "--notes", "Zips of untracked checkpoints at their repository paths. Restore with "
                      "`python fusion/release/sync.py pull`.")
    up = subprocess.run(["gh", "release", "view", TAG, "--json", "assets", "-q", '.assets[] | "\\(.name) \\(.size)"'],
                        cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    up = dict(zip(up[::2], map(int, up[1::2])))
    for z in [*built, ZIPS / "SHA256SUMS"]:  # one at a time with retries: parallel uploads of 2 GB files time out (HTTP 408)
        if z.name != "SHA256SUMS" and up.get(z.name) == z.stat().st_size:
            print(f"{z.name}: already uploaded")  # same name and size; zips are rebuilt byte-identically from unchanged files
            continue
        for attempt in range(5):
            if not subprocess.run(["gh", "release", "upload", TAG, "--clobber", str(z)], cwd=ROOT).returncode:
                print(f"{z.name}: uploaded")
                break
        else:
            raise SystemExit(f"{z.name}: upload failed 5 times; run push again to resume")


def pull(groups: list[str]) -> None:
    ZIPS.mkdir(parents=True, exist_ok=True)
    gh("release", "download", TAG, "--dir", str(ZIPS), "--clobber", "--pattern", "SHA256SUMS",
       *(a for g in groups for a in ("--pattern", f"{g}-*.zip")))
    sums = dict(line.split("  ")[::-1] for line in (ZIPS / "SHA256SUMS").read_text().splitlines())
    for g in groups:
        for z in sorted(ZIPS.glob(f"{g}-*.zip")):
            if sha256(z) != sums.get(z.name):
                raise SystemExit(f"{z.name}: checksum mismatch, download again")
            with zipfile.ZipFile(z) as zf:
                for info in zf.infolist():  # keep the original mtimes: cost_eval.py times runs from them
                    zf.extract(info, ROOT)
                    t = time.mktime((*info.date_time, 0, 0, -1))
                    os.utime(ROOT / info.filename, (t, t))
            print(f"{z.name}: restored")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "pack", "push", "pull"])
    ap.add_argument("groups", nargs="*", choices=[[], *GROUPS], metavar="group", help=f"any of {', '.join(GROUPS)}")
    a = ap.parse_args()
    groups = a.groups or list(GROUPS)
    if a.cmd == "list":
        for g in groups:
            fs, ps = files(g), parts(g)
            print(f"{g:9s} {len(fs):5d} files {sum(p.stat().st_size for p in fs) / 1e9:6.2f} GB  {len(ps)} zip(s)")
    else:
        {"pack": pack, "push": push, "pull": pull}[a.cmd](groups)


if __name__ == "__main__":
    main()
