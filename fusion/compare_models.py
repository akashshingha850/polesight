#!/usr/bin/env python3
"""Side-by-side comparison of the fusion ladder across model families.

Reads ``fusion/results/results_<model>_<imgsz>.json`` (written by ``analyze.py``) for each
model and writes ``fusion/results/compare_<imgsz>.{md,json}``:

    arms          mask / box mAP50-95, mean ± std over seeds, per model, and the
                  seed-mean difference of each model against the first (reference) model
    fusion gains  each model's own paired comparisons (fused arm − its control), with the
                  paired-bootstrap interval over test frames from analyze.py

The cross-model Δ in the arm table is a plain difference of seed means. It is not paired
per image, because the reference model's per-image stats need its checkpoints. Read it
against the seed std. The fusion-gain table is paired within each model, which answers the
question this comparison is for: does fusion help each family by the same amount?

    python fusion/compare_models.py --models yolo11m-seg yolo26m-seg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "ladder_640"
CLASSES = ["fence_pole", "gantry_sign_pole", "light_pole", "traffic_pole"]
GAINS = [("IRI", "RRR"), ("IRG", "RRR"), ("MIDIR", "RRR"), ("MIDIR", "MIDRR"), ("MIDRR", "RRR"),
         ("late-wbf I+R", "RRR"), ("late-wbf I+R", "late-wbf R+R (ctrl)"), ("late-nms I+R", "RRR"),
         ("RRR", "III")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["yolo11m-seg", "yolo26m-seg"], help="first is the reference")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    res = {m: json.loads((OUT / f"results_{m}_{a.imgsz}.json").read_text()) for m in a.models}
    ref = a.models[0]
    arms = [k for k in res[ref]["arms"] if all(k in r["arms"] for r in res.values())]

    f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}"  # noqa: E731
    L = [f"# Fusion ladder across models @ {a.imgsz} px", "",
         f"Models: {', '.join(f'`{m}` (seeds {res[m]['seeds']})' for m in a.models)}. Test split, "
         f"{res[ref]['n_test_images']} frames, mask and box mAP50-95 in points, mean ± std over seeds. "
         f"Same recipe, data encoding and evaluator (`fuse_eval.py`) for every model.", "",
         f"Δ is the seed-mean difference against `{ref}`. It is unpaired, so read it against the seed std.", ""]
    for metric, key in (("Mask", "mask_mAP50-95"), ("Box", "box_mAP50-95")):
        L += [f"## {metric} mAP50-95 per arm", "",
              "| Arm | " + " | ".join(f"`{m}`" for m in a.models) + " | "
              + " | ".join(f"Δ {m}" for m in a.models[1:]) + " |",
              "|---|" + "---:|" * (2 * len(a.models) - 1)]
        for arm in arms:
            vals = [res[m]["arms"][arm][key] for m in a.models]
            L.append(f"| {arm} | " + " | ".join(f(v) for v in vals) + " | "
                     + " | ".join(f"{v[0] - vals[0][0]:+.2f}" for v in vals[1:]) + " |")
        L.append("")

    L += ["## Per class, mask mAP50-95 (seed mean)", "",
          "| Arm | class | " + " | ".join(f"`{m}`" for m in a.models) + " |",
          "|---|---|" + "---:|" * len(a.models)]
    for arm in [x for x in ("RRR", "III", "IRG", "MIDIR", "late-wbf I+R") if x in arms]:
        for c in CLASSES:
            L.append(f"| {arm} | {c} | " + " | ".join(f"{res[m]['arms'][arm]['per_class_mask'][c][0]:.2f}"
                                                   for m in a.models) + " |")
    L.append("")

    gains = {}
    for x, y in GAINS:
        cells = [next((c for c in res[m]["comparisons"] if c["a"] == x and c["b"] == y), None) for m in a.models]
        if all(c is not None for c in cells):
            gains[f"{x} - {y}"] = dict(zip(a.models, cells))
    ci = lambda c: f"{c['delta']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"  # noqa: E731
    for metric, pick in (("mask", lambda c: c), ("box", lambda c: c["box"])):
        L += [f"## Fusion gains, paired within each model: {metric} mAP50-95", "",
              f"Seed-mean Δ {metric} mAP50-95 with a 95% paired-bootstrap CI over test frames (from `analyze.py`).", "",
              "| A − B | " + " | ".join(f"`{m}` Δ [95% CI]" for m in a.models) + " |", "|---|" + "---|" * len(a.models)]
        for k, cells in gains.items():
            L.append(f"| {k.replace(' - ', ' − ')} | " + " | ".join(ci(pick(cells[m])) for m in a.models) + " |")
        L.append("")

    tag = f"compare_{a.imgsz}"
    (OUT / f"{tag}.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / f"{tag}.json").write_text(json.dumps({
        "models": a.models, "imgsz": a.imgsz,
        "arms": {arm: {m: {k: res[m]["arms"][arm][k] for k in ("mask_mAP50-95", "box_mAP50-95", "mask_mAP50")}
                       for m in a.models} for arm in arms},
        "fusion_gains": gains}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}/{tag}.{{md,json}}")


if __name__ == "__main__":
    main()
