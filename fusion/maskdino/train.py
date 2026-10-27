#!/usr/bin/env python3
"""Train Mask DINO (Li et al., CVPR 2023) on the packed PoleSight frames and score it with the shared native COCO evaluation.

Runs in its own environment (``.venv-maskdino``: detectron2 and the official IDEA-Research/MaskDINO code at a
pinned commit under ``fusion/third_party/MaskDINO``, on the main environment's torch 2.10 + CUDA 12.8; see
fusion/README.md "Reproduce"). The model is MaskDINO R50 (``maskdino_R50_bs16_50ep_3s.yaml``, 300 queries),
fine-tuned from its COCO instance checkpoint (46.1 mask AP): the same backbone class as the Mask2Former R50
baseline, so the two compare directly.

Kept as published: the architecture, losses, matcher, denoising queries, AdamW lr 1e-4 at batch 16, backbone
lr x0.1, weight decay 0.05, full-model gradient clipping 0.01, fp16 AMP.
Changed for the data, exactly as the Mask2Former baseline (fusion/mmdet/configs/mask2former_r50_iri.py):
- native 1024x128 frames with horizontal flip only. COCO's large-scale jitter (resize 0.1-2.0, 1024^2 crop)
  would erase 1-3 px pole shafts. Training masks are the native RLE ground truth that every model is scored
  against (``fusion/data/coco/<layout>/train.json``), so nothing is re-rasterised from polygons;
- an epoch schedule for 870 frames: 100 epochs at batch 16, lr x0.1 at epochs 80 and 95 (the published
  89% / 96% milestones, as Mask2Former), frames without poles skipped as in the COCO recipe;
- the best checkpoint is chosen every 5 epochs by mask mAP on the valid split with ``coco_native.coco_map``.
The test split is then scored by the same function (pycocotools, segm, maxDets 300, native GT) with up to
300 detections a frame -> ``eval_native.json``, and the frame boxes -> ``test_boxes.json`` for the refiner.

    .venv-maskdino/bin/python fusion/maskdino/train.py --seed 0 --device 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "fusion" / "third_party" / "MaskDINO"
sys.path[:0] = [str(ROOT / "fusion"), str(SRC)]
CONFIG = SRC / "configs" / "coco" / "instance-segmentation" / "maskdino_R50_bs16_50ep_3s.yaml"
WEIGHTS = ROOT / "fusion" / "third_party" / "weights" / "maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth"
EPOCHS, BATCH, EVAL_EVERY = 100, 16, 5


def dataset_dicts(layout: str, split: str, skip_empty: bool) -> list[dict]:
    """detectron2 records over the shared COCO ground truth (native RLE masks, fusion/mmdet/export_coco.py)."""
    from detectron2.structures import BoxMode

    gt = json.loads((ROOT / "fusion" / "data" / "coco" / layout / f"{split}.json").read_text())
    anns: dict[int, list] = {}
    for a in gt["annotations"]:
        anns.setdefault(a["image_id"], []).append({"bbox": a["bbox"], "bbox_mode": BoxMode.XYWH_ABS, "category_id": a["category_id"],
                                                   "segmentation": a["segmentation"], "iscrowd": 0})
    recs = [{"file_name": str(ROOT / "fusion" / "data" / layout / split / "images" / im["file_name"]), "image_id": im["id"],
             "height": im["height"], "width": im["width"], "annotations": anns.get(im["id"], [])} for im in gt["images"]]
    return [r for r in recs if r["annotations"]] if skip_empty else recs


class FlipMapper:
    """Native frame, horizontal flip with p = 0.5, bitmask targets from the RLE ground truth."""

    def __call__(self, d: dict) -> dict:
        import numpy as np
        import torch
        from detectron2.data import detection_utils as utils
        from detectron2.structures import BitMasks, Instances
        from pycocotools import mask as mask_utils

        img = utils.read_image(d["file_name"], format="RGB")
        masks = np.stack([mask_utils.decode(a["segmentation"]) for a in d["annotations"]]).astype(bool)
        if np.random.rand() < 0.5:
            img, masks = img[:, ::-1], masks[:, :, ::-1]
        inst = Instances(img.shape[:2])
        inst.gt_classes = torch.tensor([a["category_id"] for a in d["annotations"]], dtype=torch.int64)
        bm = BitMasks(torch.from_numpy(np.ascontiguousarray(masks)))
        inst.gt_boxes, inst.gt_masks = bm.get_bounding_boxes(), bm.tensor
        return {"image": torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1))), "instances": inst,
                "height": img.shape[0], "width": img.shape[1]}


def predict(model, layout: str, split: str, timed: bool = False) -> tuple[dict, list, dict, float]:
    """Native-frame detections of one split: (ground truth, COCO detections, frame boxes, ms per frame)."""
    import numpy as np
    import torch
    from detectron2.data import detection_utils as utils

    import coco_native as cn

    gt = cn.gt_dataset(ROOT / "fusion" / "data" / layout / split)
    split_dir = ROOT / "fusion" / "data" / layout / split / "images"
    inp = lambda im: {"image": torch.as_tensor(np.ascontiguousarray(  # noqa: E731
        utils.read_image(str(split_dir / im["file_name"]), format="RGB").transpose(2, 0, 1))), "height": im["height"], "width": im["width"]}
    model.eval()
    dets, boxes, t = [], {}, 0.0
    with torch.no_grad():
        if timed:
            for im in gt["images"][:5]:  # warm-up outside the timed loop
                model([inp(im)])
        for im in gt["images"]:
            x = inp(im)
            torch.cuda.synchronize()
            t0 = time.time()
            r = model([x])[0]["instances"].to("cpu")
            torch.cuda.synchronize()
            t += time.time() - t0
            b, s, c = r.pred_boxes.tensor.numpy(), r.scores.numpy(), r.pred_classes.numpy()
            boxes[im["file_name"]] = {"boxes": b.tolist(), "cls": c.tolist(), "conf": s.tolist()}
            for m, bb, ss, cc in zip(r.pred_masks.numpy() > 0.5, b, s, c):
                dets.append({"image_id": im["id"], "category_id": int(cc), "segmentation": cn.rle(m), "score": float(ss),
                             "bbox": [float(bb[0]), float(bb[1]), float(bb[2] - bb[0]), float(bb[3] - bb[1])]})
    model.train()
    return gt, dets, boxes, 1000 * t / len(gt["images"])


def score(model, layout: str, split: str, out: Path, checkpoint: Path) -> dict:
    import coco_native as cn

    gt, dets, boxes, ms = predict(model, layout, split, timed=True)
    res = cn.coco_map(gt, dets)
    rec = {"split": split, "checkpoint": str(checkpoint), "n_images": len(gt["images"]), "n_dets": len(dets),
           "mask": res["segm"], "box": res.get("bbox"), "ms_per_image": ms,
           "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    out.write_text(json.dumps(rec, indent=2) + "\n")
    (out.parent / f"{split}_boxes.json").write_text(json.dumps(boxes) + "\n")
    print(f"{out.parent.name} [{split}]: mask {res['segm']['mAP50-95'] * 100:.2f} box {res['bbox']['mAP50-95'] * 100:.2f} "
          f"(pycocotools, native GT), {ms:.1f} ms/frame")
    return rec


def build_cfg(layout: str, seed: int, work: Path, iters_per_epoch: int, smoke: bool):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from maskdino import add_maskdino_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file(str(CONFIG))
    epochs = 1 if smoke else EPOCHS
    cfg.merge_from_list([
        "MODEL.WEIGHTS", str(WEIGHTS), "MODEL.SEM_SEG_HEAD.NUM_CLASSES", 4, "TEST.DETECTIONS_PER_IMAGE", 300,
        "DATASETS.TRAIN", (f"pole_{layout}_train",), "DATASETS.TEST", (), "SOLVER.IMS_PER_BATCH", BATCH,
        "SOLVER.MAX_ITER", epochs * iters_per_epoch,
        "SOLVER.STEPS", (80 * iters_per_epoch, 95 * iters_per_epoch) if not smoke else (10 ** 9,),
        "SOLVER.CHECKPOINT_PERIOD", 10 ** 9, "TEST.EVAL_PERIOD", (1 if smoke else EVAL_EVERY) * iters_per_epoch,
        "DATALOADER.NUM_WORKERS", 6, "SEED", seed, "OUTPUT_DIR", str(work)])
    cfg.freeze()
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="IRI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--score-split", choices=["valid", "test"], help="only score the trained run on this split")
    ap.add_argument("--smoke", action="store_true", help="1 epoch into fusion/runs_maskdino/smoke (pipeline check only)")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.device)

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_train_loader
    from detectron2.engine import default_setup, hooks
    from detectron2.utils.logger import setup_logger
    import coco_native as cn
    from train_net import Trainer  # MaskDINO's trainer: its optimizer (backbone multiplier, full-model clipping) and scheduler

    name = "smoke" if a.smoke else f"maskdino_r50_{a.layout}_s{a.seed}"
    work = ROOT / "fusion" / "runs_maskdino" / name
    best = work / "model_best.pth"
    train = dataset_dicts(a.layout, "train", skip_empty=True)
    DatasetCatalog.register(f"pole_{a.layout}_train", lambda: train)
    MetadataCatalog.get(f"pole_{a.layout}_train").set(thing_classes=cn.CLASSES)
    cfg = build_cfg(a.layout, a.seed, work, math.ceil(len(train) / BATCH), a.smoke)

    if a.score_split:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model).load(str(best))
        score(model, a.layout, a.score_split, work / f"eval_native_{a.score_split}.json", best)
        return
    if (work / "eval_native.json").exists():
        print(f"[skip] {name}: already done")
        return
    work.mkdir(parents=True, exist_ok=True)
    default_setup(cfg, argparse.Namespace(config_file=str(CONFIG), eval_only=False, resume=False, opts=[]))
    setup_logger(output=str(work), name="maskdino")

    class PoleTrainer(Trainer):
        @classmethod
        def build_train_loader(cls, cfg):
            return build_detection_train_loader(cfg, mapper=FlipMapper())

        def build_hooks(self):
            # replace the COCO EvalHook with model selection on valid by the shared native scorer
            state = {"best": -1.0, "log": []}

            def select():
                gt, dets, _, _ = predict(self.model, a.layout, "valid")
                m = cn.coco_map(gt, dets)["segm"]["mAP50-95"]
                state["log"].append({"iter": self.iter + 1, "valid_mask": m})
                if m > state["best"]:
                    state["best"] = m
                    torch.save({"model": self.model.state_dict(), "iteration": self.iter + 1}, best)
                (work / "valid_log.json").write_text(json.dumps(state["log"], indent=2) + "\n")
                print(f"[valid] iter {self.iter + 1}: mask {m * 100:.2f} (best {state['best'] * 100:.2f})", flush=True)
                return {}

            return [h if not isinstance(h, hooks.EvalHook) else hooks.EvalHook(cfg.TEST.EVAL_PERIOD, select)
                    for h in super().build_hooks()]

    import torch
    if not best.exists() or a.smoke:
        trainer = PoleTrainer(cfg)
        trainer.resume_or_load(resume=False)
        trainer.train()
    model = PoleTrainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(best))
    score(model, a.layout, "test", work / "eval_native.json", best)


if __name__ == "__main__":
    main()
