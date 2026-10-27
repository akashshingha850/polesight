#!/usr/bin/env python3
"""Score route-grouped cross-validation runs out of fold (ROADMAP step 2).

Each fold's run (``train_fused.py --cv-fold k``) is scored on the fold's held-out routes, at
native resolution (``fuse_eval.py``). The five folds' per-image statistics are concatenated, so
every one of the 1,088 frames is scored exactly once by a model that never saw its route. Per arm
this gives one pooled score and five per-fold scores; for each pair of arms, a paired bootstrap
over all 1,088 frames (as ``analyze.py``: resample frames, recompute mAP for both arms).

Arms are given without the fold suffix, e.g. ``IRI-mr1-p2-bc``; run k is
``runs/<model>_<arm>-cv<k>_<imgsz>_s<seed>``. With ``--replace-bf16`` a fold's bf16 rerun
(``..-cv<k>-bf16``) is used instead where it exists: two fp16 runs collapsed silently (README).
Every fold model's count of zero-validation epochs is reported, so a collapse cannot pass unnoticed.
Writes ``fusion/results/route_cv_<model>[_<tag>].{md,json}``.

    python fusion/cv_eval.py --model yolo26m-seg --arms IRI-mr2 RRR-mr2 IRI-mr1-p2-bc RRR-mr1-p2-bc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as an  # noqa: E402
import fuse_eval as fe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLDS = json.loads((ROOT / "fusion" / "data" / "cv" / "folds.json").read_text()) if (
    ROOT / "fusion" / "data" / "cv" / "folds.json").exists() else {}
# Paired comparisons of the 2x2 design (mask head x modality); skipped when an arm is missing
PAIRS = [("IRI-mr1-p2-bc", "IRI-mr2", "mask head, IRI"), ("RRR-mr1-p2-bc", "RRR-mr2", "mask head, RRR"),
         ("IRI-mr1-p2-bc", "RRR-mr1-p2-bc", "intensity, best recipe"), ("IRI-mr2", "RRR-mr2", "intensity, stock head")]


REPLACED: dict = {}  # (arm, fold) -> run name, filled by fold_run when a bf16 rerun is used


def zero_val(name: str) -> int:
    rows = [r.split(",") for r in (an.RUNS / name / "train" / "results.csv").read_text().splitlines()]
    col = [c.strip() for c in rows[0]].index("metrics/mAP50-95(M)")
    return sum(float(r[col]) == 0.0 for r in rows[1:] if len(r) > col)


def run_of(model: str, arm: str, k: int, imgsz: int, seed: int, replace_bf16: bool) -> str:
    name = f"{model}_{arm}-cv{k}_{imgsz}_s{seed}"
    alt = f"{model}_{arm}-cv{k}-bf16_{imgsz}_s{seed}"
    if replace_bf16 and (an.RUNS / alt / "eval.json").exists():
        REPLACED[(arm, f"s{seed} {k}")] = alt
        return alt
    return name


def fold_run(model: str, arm: str, k: int, imgsz: int, seed: int, replace_bf16: bool = False):
    name = run_of(model, arm, k, imgsz, seed, replace_bf16)
    layout = arm.split("-")[0]
    w = an.RUNS / name / "train" / "weights" / "best.pt"
    data = an.DATA / "cv" / f"fold{k}" / layout / "data.yaml"
    return an.cached(f"{name}_native", lambda: fe.evaluate([(w, None)], data, imgsz, native=True))


def pooled(runs: list) -> tuple[dict, dict]:
    """Concatenate per-image statistics of the folds and score them as one test set."""
    stats = {key: [x for st, _ in runs for x in st[key]] for key in runs[0][0]}
    summary = fe.score(stats, an.NAMES)
    summary["files"] = [f for _, s in runs for f in s["files"]]
    return stats, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26m-seg")
    ap.add_argument("--arms", nargs="+", default=["IRI-mr2", "RRR-mr2", "IRI-mr1-p2-bc", "RRR-mr1-p2-bc"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0],
                    help="training seeds; each seed's folds are pooled, comparisons are seed-mean deltas")
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--replace-bf16", action="store_true", help="use a fold's bf16 rerun where one exists")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    a = ap.parse_args()

    runs, pool = {}, {}  # arm -> seed -> [fold runs]; arm -> [pooled (stats, summary) per seed]
    for arm in a.arms:
        missing = [(s, k) for s in a.seeds for k in a.folds
                   if not (an.RUNS / run_of(a.model, arm, k, a.imgsz, s, a.replace_bf16) / "eval.json").exists()]
        if missing:
            print(f"[skip] {arm}: (seed, fold) {missing} not trained")
            continue
        runs[arm] = {s: [fold_run(a.model, arm, k, a.imgsz, s, a.replace_bf16) for k in a.folds] for s in a.seeds}
        pool[arm] = [pooled(runs[arm][s]) for s in a.seeds]
    if not pool:
        raise SystemExit("no complete arm")
    files = pool[next(iter(pool))][0][1]["files"]
    assert all(p[1]["files"] == files for v in pool.values() for p in v), "frame order differs between arms or seeds"

    # Paired bootstrap: one draw resamples the frames once and rescores every seed of both arms (as analyze.py)
    idxs = an.boot_idx(len(files), a.draws)
    point = {k: np.array([[s["mask_map"], *s["mask_per_class"], s["box_map"]] for _, s in v]) for k, v in pool.items()}
    boot = {k: an.boot_scores(pool[k], idxs) for k in pool}
    comps = []
    for x, y, what in PAIRS:
        if x in pool and y in pool:
            comps.append({"a": x, "b": y, "what": what, **an.delta_ci(boot[x], boot[y], 0, point[x], point[y]),
                          "box": an.delta_ci(boot[x], boot[y], 5, point[x], point[y]),
                          "per_seed": [float((point[x][i, 0] - point[y][i, 0]) * 100) for i in range(len(a.seeds))],
                          "per_class": {c: an.delta_ci(boot[x], boot[y], i + 1, point[x], point[y])
                                        for i, c in enumerate(an.CLASSES)}})

    pc = lambda s: dict(zip(an.CLASSES, [x * 100 for x in s["mask_per_class"]]))  # noqa: E731
    res = {"model": a.model, "imgsz": a.imgsz, "seeds": a.seeds, "folds": {k: FOLDS.get(str(k), {}) for k in a.folds},
           "n_frames": len(files), "bootstrap_draws": a.draws,
           "pooled": {arm: {"mask": float(point[arm][:, 0].mean() * 100), "box": float(point[arm][:, 5].mean() * 100),
                            "mask_per_seed": [float(x * 100) for x in point[arm][:, 0]],
                            "per_class": dict(zip(an.CLASSES, [float(x * 100) for x in point[arm][:, 1:5].mean(0)]))}
                      for arm in pool},
           "per_fold": {arm: [{"fold": k,
                               "mask": float(np.mean([runs[arm][s][i][1]["mask_map"] for s in a.seeds]) * 100),
                               "mask_per_seed": [runs[arm][s][i][1]["mask_map"] * 100 for s in a.seeds],
                               "box": float(np.mean([runs[arm][s][i][1]["box_map"] for s in a.seeds]) * 100),
                               "per_class": {c: float(np.mean([pc(runs[arm][s][i][1])[c] for s in a.seeds])) for c in an.CLASSES}}
                              for i, k in enumerate(a.folds)] for arm in runs},
           "comparisons": comps,
           "replaced_by_bf16": {f"{arm} fold {k}": n for (arm, k), n in REPLACED.items()},
           "zero_val_epochs": {arm: {f"s{s} fold {k}": zero_val(run_of(a.model, arm, k, a.imgsz, s, a.replace_bf16))
                                     for s in a.seeds for k in a.folds} for arm in runs}}
    for arm, z in res["zero_val_epochs"].items():
        bad = {k: n for k, n in z.items() if n}
        if bad:
            print(f"WARNING {arm}: zero-validation epochs {bad} (collapsed fp16 training?)")
    out = an.OUT / "route_cv" / (f"route_cv_{a.model}" + (f"_{a.tag}" if a.tag else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    write_md(res, out.with_suffix(".md"))
    print(f"wrote {out}.{{md,json}}")


def write_md(r: dict, path: Path) -> None:
    folds = list(r["folds"])
    route = lambda k: ", ".join(r["folds"][k].get("test_routes", [])) or f"fold {k}"  # noqa: E731
    L = [f"# Route-grouped cross-validation: {r['model']} @ {r['imgsz']} px", "",
         f"Out-of-fold native mask / box mAP50-95 over all {r['n_frames']} frames: each frame is scored once, by the "
         f"fold model that never saw its route (`fusion/build_cv_splits.py`, `fusion/cv_eval.py`). Seeds {r['seeds']}: "
         "each seed's folds are pooled; values are seed means, deltas are seed-mean deltas with paired 95% bootstrap CIs "
         "over the frames (one draw rescoring every seed of both arms).", "",
         "## Pooled over all routes", "", "| Arm | Mask | Mask per seed | Box | " + " | ".join(an.CLASSES) + " |",
         "|---|---:|---|---:|" + "---:|" * len(an.CLASSES)]
    for arm, v in r["pooled"].items():
        L.append(f"| {arm} | {v['mask']:.2f} | " + ", ".join(f"{x:.2f}" for x in v["mask_per_seed"]) + f" | {v['box']:.2f} | "
                 + " | ".join(f"{v['per_class'][c]:.2f}" for c in an.CLASSES) + " |")
    L += ["", "## Paired comparisons (pooled frames)", "",
          "| A − B | Question | Mask Δ [95% CI] | Δ per seed | P(Δ>0) | Box Δ [95% CI] | fence_pole Δ [95% CI] |",
          "|---|---|---|---|---:|---|---|"]
    f = lambda c: f"{c['delta']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"  # noqa: E731
    for c in r["comparisons"]:
        L.append(f"| {c['a']} − {c['b']} | {c['what']} | {f(c)} | " + ", ".join(f"{x:+.2f}" for x in c["per_seed"])
                 + f" | {c['p_gt0']:.3f} | {f(c['box'])} | {f(c['per_class']['fence_pole'])} |")
    L += ["", "## Per-class Δ (pooled)", "", "| A − B | " + " | ".join(an.CLASSES) + " |", "|---|" + "---|" * len(an.CLASSES)]
    for c in r["comparisons"]:
        L.append(f"| {c['a']} − {c['b']} | " + " | ".join(f(c["per_class"][k]) for k in an.CLASSES) + " |")
    L += ["", "## Per fold (held-out routes), native mask, seed mean", "",
          "| Arm | " + " | ".join(f"{k}: {route(k)}" for k in folds) + " |", "|---|" + "---:|" * len(folds)]
    for arm, rows in r["per_fold"].items():
        L.append(f"| {arm} | " + " | ".join(f"{x['mask']:.2f}" for x in rows) + " |")
    L += ["", "## Per fold, fence_pole mask (only folds with fence poles in the test routes)", "",
          "| Arm | " + " | ".join(f"{k}: {route(k)}" for k in folds if r["folds"][k].get("test_routes") and
                                   any(t in ("Hava_E18", "vt7", "Knuutilanranta") for t in r["folds"][k]["test_routes"])) + " |"]
    fk = [k for k in folds if any(t in ("Hava_E18", "vt7", "Knuutilanranta") for t in r["folds"][k].get("test_routes", []))]
    L.append("|---|" + "---:|" * len(fk))
    for arm, rows in r["per_fold"].items():
        by = {x["fold"]: x for x in rows}
        L.append(f"| {arm} | " + " | ".join(f"{by[int(k)]['per_class']['fence_pole']:.2f}" for k in fk) + " |")
    if r.get("replaced_by_bf16"):
        L += ["", "Folds where a collapsed fp16 run was replaced by its bf16 rerun: "
              + "; ".join(f"{k} → `{v}`" for k, v in r["replaced_by_bf16"].items())]
    zs = {arm: {k: n for k, n in z.items() if n} for arm, z in r.get("zero_val_epochs", {}).items()}
    zs = {arm: z for arm, z in zs.items() if z}
    L += ["", "Zero-validation epochs in the fold models used: " + ("none" if not zs else
          "; ".join(f"{arm} {z}" for arm, z in zs.items()))]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
