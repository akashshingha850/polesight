#!/usr/bin/env python3
"""The YOLO26m-seg ladder under the IVCNZ paper's mask scorer (experiment 26).

The paper scores masks with Ultralytics' validator. Its mask grid is not fixed: it is the input size divided by the
prototype stride, so it is 160x20 cells for the paper's 640-px models and finer for every later step of the ladder. The
ladder is therefore scored three ways, on the same checkpoints and the test split:

    native     masks at the original 1024x128 frame (``fuse_eval.py``, the scorer of the figures; from oracle_eval.py)
    validator  Ultralytics' validator on each run's own grid, which follows its input size and head (6.4, 4 or 2 px per cell),
               ground truth drawn on that grid. Not ``eval.json``: that dropped ``mask_ratio``, see ``scorer_audit.py``
    paper grid every run on the paper's own grid: 160x20 cells (168x24 with the rect padding), ground truth rasterised by
               the 640-px loader at mask_ratio 4, Ultralytics' matching. The only column with one grid for all runs.

A model whose prototypes are not on that grid has no defined path to it, so the prediction must be resampled, which is a
choice. Two are given: ``logit`` resamples the prototype logits (bilinear) before thresholding, the closest match to what
the validator does on its own grid; ``touch`` thresholds at input resolution and fills every cell a mask touches, the way
the polygons are rasterised. The 640-px run needs no resampling and reproduces its ``eval.json`` exactly, seed by seed.
Forcing it through the resampling (``--force``) gives 8.41 against 9.03, so the path is aligned and costs about 0.6.

Seed 1 of RRR-mr2@1024 is the bf16 rerun (experiment 25) in every column.

    python fusion/grid_ladder_eval.py       # -> fusion/results/ladder_steps/grid_ladder_yolo26m-seg.{md,json}
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.models.yolo.detect import DetectionValidator  # noqa: E402
from ultralytics.nn.autobackend import AutoBackend  # noqa: E402
from ultralytics.utils import ops  # noqa: E402
from ultralytics.utils.torch_utils import select_device  # noqa: E402

import analyze as an  # noqa: E402
import fuse_eval as fe  # noqa: E402
import oracle_eval as oe  # noqa: E402

MODEL = "yolo26m-seg"
SEEDS = (0, 1, 2)
CELLS = [("RRR", 640), ("RRR", 1024), ("RRR-mr2", 1024), ("IRI-mr2", 1024), ("IRI-mr2-p2", 1024), ("IRI-mr1-p2-bc", 1024)]
SWAP = {("RRR-mr2", 1): "RRR-mr2-bf16"}
FRAME, CELL, BODY = (128, 1024), 4, (20, 160)  # frame rows and columns, grid cell at 640 px, grid without padding


class PaperGridValidator(fe.FusedValidator):
    """Scores masks on the grid of the 640-px loader; ``cur`` holds the padding of both batches and that grid's shape."""

    mode, force, cur = "logit", False, None

    def postprocess(self, preds):
        raw = preds[0]
        proto = raw[0][1] if isinstance(raw[0], tuple) else raw[1]
        out = DetectionValidator.postprocess(self, raw[0] if isinstance(raw[0], tuple) else raw)
        ih, iw = self._imgsz
        rp_model, rp_grid, (gh, gw) = self.cur
        for i, p in enumerate(out):
            coef = p.pop("extra")
            n = coef.shape[0]
            if not n:
                p["masks"] = torch.zeros((0, gh, gw), dtype=torch.uint8, device=p["bboxes"].device)
                continue
            ch, ph, pw = proto[i].shape
            m = (coef @ proto[i].float().view(ch, -1)).view(n, ph, pw)
            (ga, _), (la, ta) = rp_model[i]
            (gb, _), (lb, tb) = rp_grid[i]
            # Boxes: input pixels of this model -> frame -> input pixels of the 640 batch -> grid cells
            b = (p["bboxes"] - p["bboxes"].new_tensor([la, ta, la, ta])) / ga * gb
            b = (b + b.new_tensor([lb, tb, lb, tb])) / CELL
            if (ph, pw) != (gh, gw) or self.force:
                m = self._to_grid(m, (ih, iw), (round(ta), round(la)), ga, (gh, gw), (round(tb / CELL), round(lb / CELL)))
            p["masks"] = ops.crop_mask(m, b).gt_(0.0).byte()
        return out

    def _to_grid(self, m, size, pad, gain, grid, grid_pad):
        """Logits on the prototype grid -> the frame's cells of the 640 grid, in its padding; positive = inside."""
        n = m.shape[0]
        up = F.interpolate(m[None], size, mode="bilinear", align_corners=False)[0]
        t, l = pad
        up = up[None, :, t:t + round(FRAME[0] * gain), l:l + round(FRAME[1] * gain)]
        if self.mode == "logit":
            body = F.interpolate(up, BODY, mode="bilinear", align_corners=False)[0]
        else:  # touch: a cell is inside if any pixel of it is
            body = F.adaptive_max_pool2d((up > 0).float(), BODY)[0] - 0.5
        out = body.new_full((n, *grid), -1e3)
        out[:, grid_pad[0]:grid_pad[0] + BODY[0], grid_pad[1]:grid_pad[1] + BODY[1]] = body
        return out

    def _prepare_batch(self, si, batch):
        pb = DetectionValidator._prepare_batch(self, si, batch)
        masks = batch["masks"][si]
        nl = pb["cls"].shape[0]
        pb["masks"] = (masks == torch.arange(1, nl + 1, device=masks.device).view(nl, 1, 1)).float()
        return pb


def validator(data, imgsz: int, cls=PaperGridValidator, mask_ratio: int = 4):
    v = cls(args=dict(data=str(data), split="test", imgsz=imgsz, batch=16, half=False, plots=False, task="segment", rect=True,
                      workers=0, conf=0.001, iou=0.7, max_det=300, device="0", verbose=False, mask_ratio=mask_ratio))
    v.data = check_det_dataset(str(data))
    return v


def paper_grid_score(arm: str, imgsz: int, seed: int, mode: str, force: bool = False) -> float:
    """Mask mAP50-95 on the paper's grid. Box scores are not meaningful here: the labels come from the 640 batch."""
    data = an.DATA / oe.dataset(arm) / "data.yaml"
    model = AutoBackend(str(an.best_pt(MODEL, SWAP.get((arm, seed), arm), imgsz, seed)), device=select_device("0"), fp16=False)
    model.eval()
    v, g = validator(data, imgsz), validator(data, 640)
    v.mode, v.force, v.fuse, v.class_w, v.native, v.oracle, v.pad, v.tol = mode, force, None, None, False, None, 0.0, 0
    v.flips, v.device, v.stride, v.training, v.seen = [False], model.device, model.stride, False, 0
    v.args.half = False
    g.stride, g.device = 32, model.device
    v.dataloader = v.get_dataloader(v.data["test"], 16)
    v.init_metrics(model)
    with torch.no_grad():
        for a, b in zip(v.dataloader, g.get_dataloader(g.data["test"], 16)):
            assert a["im_file"] == b["im_file"], "frame order differs"
            a = v.preprocess(a)
            for k in ("masks", "cls", "bboxes", "batch_idx"):
                a[k] = b[k].to(v.device)
            v.cur = (a["ratio_pad"], b["ratio_pad"], tuple(a["masks"].shape[1:]))
            v.update_metrics(v.postprocess([model(a["img"])]), a)
    return fe.score({k: list(x) for k, x in v.metrics.stats.items()}, v.names)["mask_map"] * 100


def proto_stride(arm: str) -> int:
    """Prototype stride of a ladder arm: the mask grid of the validator, in input pixels."""
    return 2 if "p2" in arm else 4


def eval_json_score(arm: str, imgsz: int, seed: int) -> float:
    run = f"{MODEL}_{SWAP.get((arm, seed), arm)}_{imgsz}_s{seed}"
    return json.loads((an.RUNS / run / "eval.json").read_text())["mask"]["mAP50-95"] * 100


def validator_score(arm: str, imgsz: int, seed: int, gt_ratio: int | None = None) -> float:
    """Mask mAP50-95 on the run's own grid. ``gt_ratio`` is the loader's ``mask_ratio``; by default the ground truth is drawn on
    that grid, otherwise it is resampled onto it by ``p2_seg.StrideAwareSegValidator._prepare_batch``."""
    data = an.DATA / oe.dataset(arm) / "data.yaml"
    model = AutoBackend(str(an.best_pt(MODEL, SWAP.get((arm, seed), arm), imgsz, seed)), device=select_device("0"), fp16=False)
    model.eval()
    v = validator(data, imgsz, fe.FusedValidator, gt_ratio or proto_stride(arm))
    v.fuse, v.class_w, v.native, v.oracle, v.pad, v.tol = None, None, False, None, 0.0, 0
    v.flips, v.device, v.stride, v.training, v.seen = [False], model.device, model.stride, False, 0
    v.dataloader = v.get_dataloader(v.data["test"], 16)
    v.init_metrics(model)
    with torch.no_grad():
        for a in v.dataloader:
            a = v.preprocess(a)
            v.update_metrics(v.postprocess([model(a["img"])]), a)
    return fe.score({k: list(x) for k, x in v.metrics.stats.items()}, v.names)["mask_map"] * 100


def native_score(arm: str, imgsz: int, seed: int) -> float:
    return oe.run_cell(MODEL, SWAP.get((arm, seed), arm), imgsz, seed, "native")[1]["mask_map"] * 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="only check: the 640-px run through the resampling path")
    a = ap.parse_args()
    if a.force:
        r = [paper_grid_score("RRR", 640, s, "logit", force=True) for s in SEEDS]
        print("RRR@640 through the resampling:", [round(x, 2) for x in r], round(st.mean(r), 2))
        return
    rows = {}
    for arm, sz in CELLS:
        rows[f"{arm}@{sz}"] = {
            "native": [native_score(arm, sz, s) for s in SEEDS],
            "validator": [validator_score(arm, sz, s) for s in SEEDS],
            "paper_grid_logit": [paper_grid_score(arm, sz, s, "logit") for s in SEEDS],
            "paper_grid_touch": [paper_grid_score(arm, sz, s, "touch") for s in SEEDS],
        }
        print(arm, sz, {k: round(st.mean(v), 2) for k, v in rows[f"{arm}@{sz}"].items()}, flush=True)
    stem = an.OUT / "ladder_steps" / f"grid_ladder_{MODEL}"
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [f"# The ladder under the IVCNZ mask scorer: {MODEL}", "",
             "Test split, seeds 0-2, mask mAP50-95 (mean ± std). `paper grid` is the 160x20 grid for every run; `logit` and "
             "`touch` are the two ways to bring a finer prediction onto it. See `fusion/grid_ladder_eval.py`.", "",
             "| Cell | Native | Validator, own grid | Paper grid, logit | Paper grid, touch |", "|---|---:|---:|---:|---:|"]
    for cell, r in rows.items():
        vals = [f"{st.mean(r[k]):.2f} ± {st.stdev(r[k]):.2f}" for k in ("native", "validator", "paper_grid_logit", "paper_grid_touch")]
        lines.append(f"| {cell} | " + " | ".join(vals) + " |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {stem}.{{json,md}}")


if __name__ == "__main__":
    main()
