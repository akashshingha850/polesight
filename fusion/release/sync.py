#!/usr/bin/env python3
"""Keep every run folder on the GitHub release ``artifacts``, uploading only what the release lacks.

    python fusion/release/sync.py [push]       # find the run folders, upload the ones that are new or changed
    python fusion/release/sync.py push -n      # only list what would be uploaded
    python fusion/release/sync.py status       # per set: files here? on the release? checksums match?
    python fusion/release/sync.py pull SET...  # or pull --all: download, unzip in place, verify the checksums
    python fusion/release/sync.py push SET...  # upload these folders whatever their state
    python fusion/release/sync.py verify       # local files against the committed checksums, no network

A set is one run folder (``RUNS`` below) and is one zip asset (split above 1.9 GB) holding the folder's git-ignored
files at their repository paths. The upload itself, and status, pull and verify, are done by
``scripts/gh-release-sync.sh`` (gist ce5ec2659de8594d2a229c2cc2103896); this script decides what to push:

* new: a folder with files here and no asset on the release. It is also appended to ``artifacts/sets.txt``, the list
  that ``status`` and ``pull --all`` read, so a fresh clone can find it. Entries are never removed from that list.
* changed: a folder on the release whose files here differ (added, or different sha256) from the checksums written
  at its last upload, ``artifacts/<set>.sha256``. A folder that lacks some of those files here is left alone, so a
  partial checkout never shrinks the release copy; push it by name to do that.
* skipped: a folder with a file written in the last ``QUIET_MIN`` minutes, which is assumed to be still training.

Resume states (``last.pt``) and RF-DETR's EMA duplicate are never uploaded: every table uses ``best.pt`` or
``checkpoint_best_total.pth``. After a push, commit ``artifacts/``. Needs the GitHub CLI (``gh auth login`` once).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts/gh-release-sync.sh"
SETS = ROOT / "artifacts/sets.txt"
TAG = "artifacts"
RUNS = ["fusion/runs/*", "fusion/runs_rfdetr/*", "fusion/runs_mmdet/*", "fusion/runs_maskdino/*",
        "fusion/runs_refiner/*", "fusion/runs_ivcnz/*/*", "fusion/results/diagnostics/label_audit_vt7"]
EXCLUDE = r"/last\.pt$|/checkpoint_best_ema\.pth$"
QUIET_MIN = 30
os.environ.setdefault("SYNC_EXCLUDE", EXCLUDE)


def run(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def asset(s: str) -> str:
    return s.replace("/", "__")  # the tool's asset and checksum name: fusion/runs/x -> fusion__runs__x


def local_files() -> dict[str, list[str]]:
    """Set -> its git-ignored files, the same list the tool zips."""
    ex = re.compile(os.environ["SYNC_EXCLUDE"]) if os.environ["SYNC_EXCLUDE"] else None
    sets = sorted({p.relative_to(ROOT).as_posix() for g in RUNS for p in ROOT.glob(g) if p.is_dir()}, key=len)
    out: dict[str, list[str]] = {}
    for f in run("git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", "fusion").split("\0"):
        if not f or (ex and ex.search(f)):
            continue
        s = next((s for s in reversed(sets) if f.startswith(s + "/")), None)  # longest match: runs_ivcnz/a/b
        if s:
            out.setdefault(s, []).append(f)
    return out


def sha256(f: str) -> str:
    h = hashlib.sha256()
    with open(ROOT / f, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def changed(s: str, files: list[str]) -> str | None:
    """Why the release copy of s is out of date, or None."""
    sums = ROOT / "artifacts" / f"{asset(s)}.sha256"
    if not sums.exists():
        return "no checksums committed"
    old = dict(line.split("  ", 1)[::-1] for line in sums.read_text().splitlines() if line)
    if missing := set(old) - set(files):
        print(f"  {s}: {len(missing)} uploaded file(s) are not here; left alone (push it by name to replace)")
        return None
    if added := set(files) - set(old):
        return f"{len(added)} new file(s)"
    if diff := [f for f in files if sha256(f) != old[f]]:
        return f"{len(diff)} file(s) changed"
    return None


def push(dry: bool) -> None:
    names = set(run("gh", "release", "view", TAG, "--json", "assets", "-q", ".assets[].name").split())
    listed = [l.strip().rstrip("/") for l in SETS.read_text().splitlines() if l.strip() and not l.startswith("#")]
    quiet = time.time() - QUIET_MIN * 60
    todo, new = [], []
    for s, files in sorted(local_files().items()):
        on_release = any(re.fullmatch(re.escape(asset(s)) + r"\.zip(\.[a-z]+)?", n) for n in names)
        why = changed(s, files) if on_release else "not on the release"
        if not why:
            continue
        if max((ROOT / f).stat().st_mtime for f in files) > quiet:
            print(f"  {s}: written in the last {QUIET_MIN} min, skipped as still running")
            continue
        print(f"  {s}: {why}")
        todo.append(s)
        new += [s] if s not in listed else []
    if not todo:
        print("[sync] the release has everything here")
        return
    if dry:
        print(f"[sync] would upload {len(todo)} set(s)")
        return
    if new:
        with open(SETS, "a") as fh:
            fh.write("".join(f"{s}\n" for s in new))
    subprocess.run([str(TOOL), "push", *todo], cwd=ROOT, check=True)
    print("[sync] done; commit the checksums: git add artifacts && git commit -m 'Sync run folders'")


def main() -> None:
    args = sys.argv[1:]
    if args in ([], ["push"], ["push", "-n"]):
        push(dry="-n" in args)
    elif args[0] in ("-h", "--help"):
        print(__doc__)
    else:  # status, pull, verify, push SET...: straight to the tool
        os.execv(str(TOOL), [str(TOOL), *args])


if __name__ == "__main__":
    main()
