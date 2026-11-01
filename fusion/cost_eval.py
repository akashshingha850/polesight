#!/usr/bin/env python3
"""Cost of the main pipelines: parameters, GFLOPs per frame, latency, training time and memory (cost table, part 2).

    GFLOPs     ``torch.utils.flop_counter.FlopCounterMode`` on one forward pass at the network input size the test frames
               are predicted at (YOLO: rect 1024x128 frame -> 640x96 at 640 px, 1024x128 at 1024 px; RF-DETR: its square
               resolution). Counted as 2 x multiply-accumulates of convolutions, matmuls and attention; element-wise ops
               and ``grid_sample`` (RF-DETR's deformable attention, the refiner's crops) are not counted
    Refiner    per 100 boxes (its 96x96 crops), the box cap chosen on valid in experiment 16
    Latency    batch-1 end to end, from ``results/baselines/baselines_ablations.json`` (``compare_baselines.py``);
               refiner from ``results/box_fusion/fusion_test_rf3_k100.json`` (top 100 boxes a frame)
    Training   wall-clock of the run as logged (YOLO: ``results.csv``; RF-DETR: first log line to the last write of ``metrics.csv``; refiner:
               ``train.json``), one RTX 6000 Ada per run; memory is the reserved GPU memory Ultralytics logs (YOLO only)

Two environments, two passes, merged into one table:

    python fusion/cost_eval.py --part yolo                      # main .venv: YOLO rows and the refiner
    .venv-rfdetr/bin/python fusion/cost_eval.py --part rfdetr   # RF-DETR rows
                                                                # -> fusion/results/baselines/cost.{md,json}
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "fusion"
OUT = F / "results" / "baselines" / "cost"
YOLO = {  # row -> (weights, input (h, w), results.csv, training log, latency cell)
    "YOLO26m-seg stock, range, 640 px (IVCNZ recipe)": (
        F / "runs_ivcnz/range/yolo26m-seg/yolo26m-seg/weights/best.pt", (96, 640),
        F / "runs_ivcnz/range/yolo26m-seg/yolo26m-seg/results.csv", F / "logs/20_ivcnz_rescore/ivcnz_yolo26m_range.log", None),
    "YOLO26m-seg stock head, IRI, 1024 px, mask_ratio 2": (
        F / "runs/yolo26m-seg_IRI-mr2_1024_s0/train/weights/best.pt", (128, 1024),
        F / "runs/yolo26m-seg_IRI-mr2_1024_s0/train/results.csv", F / "logs/r4_yolo26m-seg_IRI_s0.log", "yolo26m-seg_IRI-mr2_1024"),
    "YOLO26m-seg best recipe (P2 head, box-cropped loss)": (
        F / "runs/yolo26m-seg_IRI-mr1-p2-bc_1024_s0/train/weights/best.pt", (128, 1024),
        F / "runs/yolo26m-seg_IRI-mr1-p2-bc_1024_s0/train/results.csv",
        F / "logs/08_yolo26_p2_head/yolo26m-seg_IRI-mr1-p2-bc_1024_s0.log", "yolo26m-seg_IRI-mr1-p2-bc_1024"),
}
RFDETR = {"RF-DETR-Seg Medium 1008²": ("rfdetr_seg_medium-sq-r1008_IRI_s0", 1008, "rfdetr:seg_medium-sq-r1008_IRI"),
          "RF-DETR-Seg Medium 1248²": ("rfdetr_seg_medium-sq-r1248_IRI_s0", 1248, "rfdetr:seg_medium-sq-r1248_IRI")}


def gflops(model: torch.nn.Module, x: torch.Tensor) -> float:
    model.requires_grad_(False)  # FlopCounterMode's module hooks fail on parameters that need grad under no_grad
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


def latency(cell: str | None) -> float | None:
    if cell is None:
        return None
    return json.loads((F / "results" / "baselines" / "baselines_ablations.json").read_text())[cell].get("ms")


def yolo_rows(device) -> dict:
    sys.path.insert(0, str(F))
    import p2_seg  # noqa: F401  (stride-2 checkpoints unpickle from it)
    import refiner as R
    from ultralytics import YOLO as Y
    rows = {}
    for name, (w, hw, res, log, cell) in YOLO.items():
        m = Y(str(w)).model.float().eval().fuse(verbose=False).to(device)  # fused: inference layers only, as deployed
        hours = float(list(csv.DictReader(open(res)))[-1]["time"]) / 3600
        mem = [float(g) for g in re.findall(r"\d+/\d+\s+([\d.]+)G\s", log.read_text(errors="ignore").replace("\r", "\n"))]
        rows[name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                      "gflops": gflops(m, torch.zeros(1, 3, *hw, device=device)), "input": f"{hw[1]}×{hw[0]}",
                      "ms": latency(cell), "train_h": hours, "train_mem_GB": max(mem) if mem else None}
    ck = torch.load(F / "runs_refiner/refiner_w32_st3000_s0/best.pt", map_location=device)
    m = R.RefinerUNet(ck["width"]).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    fr = json.loads((F / "results/box_fusion/fusion_test_rf3_k100.json").read_text())[0]  # top 100 boxes a frame
    rows["Crop refiner (per 100 boxes)"] = {
        "params_M": sum(p.numel() for p in m.parameters()) / 1e6, "input": f"100 × {R.CROP}×{R.CROP}",
        "gflops": gflops(m, torch.zeros(100, R.IN_CH, R.CROP, R.CROP, device=device)),
        "ms": fr["refiner_ms_per_image"], "ms_note": f"{fr['n_dets'] / 109:.0f} boxes per frame",
        "train_h": json.loads((F / "runs_refiner/refiner_w32_st3000_s0/train.json").read_text())["minutes"] / 60,
        "train_mem_GB": None}
    return rows


def rfdetr_rows(device) -> dict:
    sys.path.insert(0, str(F / "rfdetr"))
    import train as rt
    rows = {}
    for name, (run, res, cell) in RFDETR.items():
        d = F / "runs_rfdetr" / run
        model = rt.model_class("medium")(pretrain_weights=str(d / "checkpoint_best_total.pth"), resolution=res)
        net = model.model.model.to(device).eval()
        log = next((F / "logs").glob(f"*/rfdetr_seg-{run.split('_seg_')[1].rsplit('_IRI', 1)[0]}_IRI_s0.log"))
        t0 = dt.datetime.strptime(log.read_text(errors="ignore")[1:20], "%Y-%m-%d %H:%M:%S")
        t1 = dt.datetime.fromtimestamp((d / "metrics.csv").stat().st_mtime)
        rows[name] = {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "input": f"{res}×{res}",
                      "gflops": gflops(net, torch.zeros(1, 3, res, res, device=device)), "ms": latency(cell),
                      "train_h": (t1 - t0).total_seconds() / 3600, "train_mem_GB": None}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["yolo", "rfdetr"])
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    res = json.loads(OUT.with_suffix(".json").read_text()) if OUT.with_suffix(".json").exists() else {}
    res.update(yolo_rows(dev) if a.part == "yolo" else rfdetr_rows(dev))
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n")
    f = lambda x, p=1: "—" if x is None else f"{x:.{p}f}"  # noqa: E731
    order = [*YOLO, "Crop refiner (per 100 boxes)", *RFDETR]
    L = ["# Cost of the main pipelines", "",
         "Parameters, GFLOPs per forward pass at the prediction input size (convolutions, matmuls and attention; "
         "`grid_sample` not counted), batch-1 end-to-end latency (fp32), and training wall-clock on one RTX 6000 Ada "
         "(memory: reserved GPU memory as Ultralytics logs it). See `fusion/cost_eval.py`.", "",
         "| Component | Input | Params (M) | GFLOPs | ms / frame | Training (h) | Training memory (GB) |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for n in (n for n in order if n in res):
        r = res[n]
        ms = f(r["ms"]) + (f" ({r['ms_note']})" if r.get("ms_note") else "")
        L.append(f"| {n} | {r['input']} | {f(r['params_M'])} | {f(r['gflops'])} | {ms} | {f(r['train_h'], 2)} | "
                 f"{f(r['train_mem_GB'])} |")
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
