#!/usr/bin/env python3
"""Run an experiment's training jobs on the available GPUs, one job per GPU at a time.

An experiment is a Python file in ``fusion/experiments/`` that defines ``JOBS``, a list of
``Job(name, args, deps=())`` (``fusion/experiments/jobs.py``, which also has the helpers that
build the training command lines):

    name   short label, also the log file name (fusion/logs/<experiment>/<name>.log)
    args   the command after the interpreter, e.g. ["fusion/train_fused.py", "--model", ...];
           ``--device <gpu>`` is appended by this runner
    deps   files that must exist before the job starts (e.g. the Stage 1 checkpoints a
           two-stream run warm-starts from); jobs wait for them, in list order

The training scripts skip runs whose ``eval.json`` already exists, so re-running an experiment
after an interruption only does the missing work. One job per GPU because the 1024-px runs
need 27-40 GB. ``PYTORCH_ALLOC_CONF=expandable_segments:True`` reduces fragmentation (it does not
change results).

    python fusion/run_queue.py fusion/experiments/08_yolo26_p2_head.py            # GPUs 0 and 1
    python fusion/run_queue.py fusion/experiments/08_yolo26_p2_head.py --gpus 0   # one GPU
    python fusion/run_queue.py fusion/experiments/08_yolo26_p2_head.py --list     # print the jobs
"""

from __future__ import annotations

import argparse
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion" / "experiments"))
from jobs import Job  # noqa: E402,F401  (experiment files import it the same way)


def python() -> str:
    """The interpreter the fusion scripts run with (fusion/env.sh logic: the repo .venv if it works)."""
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="fusion/experiments/<name>.py defining JOBS")
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    a = ap.parse_args()
    exp = Path(a.experiment)
    jobs = list(runpy.run_path(str(exp))["JOBS"])
    if a.list:
        for j in jobs:
            print(f"{j.name:40s} {' '.join(j.args)}" + (f"   [after {', '.join(map(str, j.deps))}]" if j.deps else ""))
        return
    log_dir = ROOT / "fusion" / "logs" / exp.stem
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "WANDB_MODE": "disabled", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    running: dict[str, tuple[subprocess.Popen, str]] = {}
    while jobs or running:
        for g in a.gpus:
            if g in running and running[g][0].poll() is not None:
                p, name = running.pop(g)
                print(time.strftime("%H:%M"), "exit", p.returncode, name, flush=True)
            if g not in running:
                ready = next((j for j in jobs if j.ready()), None)
                if ready:
                    jobs.remove(ready)
                    f = open(log_dir / f"{ready.name.replace(' ', '_')}.log", "a")
                    exe = str(ROOT / ready.interpreter) if ready.interpreter else python()
                    p = subprocess.Popen([exe, *ready.args, "--device", g], cwd=ROOT, stdout=f,
                                         stderr=subprocess.STDOUT, env=env)
                    running[g] = (p, ready.name)
                    print(time.strftime("%H:%M"), "start", ready.name, "gpu", g, flush=True)
                    time.sleep(20)  # stagger dataset caching
        if jobs and not running and not any(j.ready() for j in jobs):
            sys.exit(f"stuck: dependencies missing for {[j.name for j in jobs]}")
        time.sleep(30)
    print(time.strftime("%H:%M"), "ALL DONE", flush=True)


if __name__ == "__main__":
    main()
