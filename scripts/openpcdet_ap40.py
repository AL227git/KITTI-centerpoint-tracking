"""Report and select checkpoints using the native OpenPCDet KITTI AP_R40 evaluator.

No AP implementation is defined here. Reports use the upstream metric dictionary
or the strict-threshold AP_R40 blocks printed by upstream tools/test.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFFICULTIES = ("easy", "moderate", "hard")
METRICS = ("3d", "bev", "image", "aos")
IOU = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
NUM = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
HEADER = re.compile(
    rf"\b(Car|Pedestrian|Cyclist)\s+AP(_R40)?@\s*({NUM}),\s*({NUM}),\s*({NUM}):"
)
ROW = re.compile(rf"\b(bbox|bev|3d|aos)\s+AP:\s*({NUM}),\s*({NUM}),\s*({NUM})", re.I)


def parse_log(text: str) -> dict:
    """Take the strict-IoU AP_R40 block only; ignore AP11 and relaxed IoU blocks."""
    active = None
    metrics = {}
    for line in text.splitlines():
        header = HEADER.search(line)
        if header:
            name, r40, *thresholds = header.groups()
            active = name if r40 and all(abs(float(x) - IOU[name]) < 1e-8 for x in thresholds) else None
            continue
        row = ROW.search(line)
        if active is None or not row:
            continue
        kind, *values = row.groups()
        kind = "image" if kind.lower() == "bbox" else kind.lower()
        for difficulty, value in zip(DIFFICULTIES, values):
            metrics[f"{active}_{kind}/{difficulty}_R40"] = float(value)
    return metrics


def summarize(native: dict) -> dict:
    """Upstream AP values already are percentages. Do NOT scale by 100."""
    rows = {}
    averages = {}
    for metric in METRICS:
        values = {}
        for cls in CLASSES:
            prefix = f"{cls}_{metric}/"
            class_rows = {}
            for diff in DIFFICULTIES:
                key = prefix + diff + "_R40"
                if key not in native:
                    if metric == "aos":  # AOS may be unavailable with no valid alpha
                        continue
                    raise ValueError(f"Missing upstream KITTI metric: {key}")
                value = float(native[key])
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError(f"Invalid official metric {key}: {value}")
                class_rows[diff] = value
            if class_rows:
                values[cls] = {"iou": IOU[cls], **class_rows}
        if values:
            if any(cls not in values or any(d not in values[cls] for d in DIFFICULTIES) for cls in CLASSES):
                if metric == "aos":
                    continue
                raise ValueError(f"Incomplete {metric} AP_R40")
            rows[metric] = values
            averages[metric] = {
                diff: statistics.mean(values[cls][diff] for cls in CLASSES)
                for diff in DIFFICULTIES
            }
    return {
        "protocol": "OpenPCDet KITTI official AP_R40, strict overlap thresholds",
        "unit": "percent",
        "split": "project fixed labeled validation (not KITTI test leaderboard)",
        "per_class": rows,
        "macro_average": averages,
        "selection_metric": "macro_average.3d.moderate",
        "selection_score": averages["3d"]["moderate"],
    }


def write_report(native: dict, destination: Path, **metadata) -> dict:
    report = {**summarize(native), **metadata}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics_ap40.json").write_text(json.dumps(report, indent=2) + "\n")
    with (destination / "metrics_ap40.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "class", "iou", *DIFFICULTIES])
        for metric, values in report["per_class"].items():
            for cls in CLASSES:
                v = values[cls]
                writer.writerow([metric, cls, v["iou"], *(v[d] for d in DIFFICULTIES)])
            writer.writerow([metric, "macro_average", "", *(report["macro_average"][metric][d] for d in DIFFICULTIES)])
    print("\nKITTI 3D AP_R40 (%) — strict IoU")
    print(f"{'Class':<12} {'IoU':>5} {'Easy':>10} {'Moderate':>10} {'Hard':>10}")
    for cls in CLASSES:
        v = report["per_class"]["3d"][cls]
        print(f"{cls:<12} {v['iou']:>5.2f} " + " ".join(f"{v[d]:>10.4f}" for d in DIFFICULTIES))
    v = report["macro_average"]["3d"]
    print(f"{'Mean':<12} {'-':>5} " + " ".join(f"{v[d]:>10.4f}" for d in DIFFICULTIES))
    print(f"Official AP_R40 reports: {destination}")
    return report


def write_from_log(log: Path, destination: Path, **metadata) -> dict:
    return write_report(parse_log(log.read_text(errors="replace")), destination, **metadata)


def best_report(reports: list[dict]) -> dict:
    if not reports:
        raise ValueError("No evaluated checkpoints.")
    # Ties keep the earlier epoch, avoiding gratuitous preference for late training.
    return max(reports, key=lambda r: (r["selection_score"], -r["epoch"]))


def sweep(args):
    # This subprocess starts in OpenPCDet/tools. Reuse upstream evaluation,
    # loader and model across checkpoints rather than relaunching test.py N times.
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    from eval_utils import eval_utils

    cfg_from_yaml_file(str(args.config), cfg)
    cfg.LOCAL_RANK = 0
    cfg.DATA_CONFIG.DATA_SPLIT.test = "val"
    cfg.DATA_CONFIG.INFO_PATH.test = ["kitti_infos_val.pkl"]
    cfg.MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH = args.score_threshold
    args.output.mkdir(parents=True, exist_ok=True)
    logger = common_utils.create_logger(args.output / "selection.log", rank=0)
    dataset, loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=args.batch_size,
        dist=False, workers=args.workers, logger=logger, training=False)
    if len(dataset) != args.expected_frames:
        raise ValueError(f"Validation size mismatch: {len(dataset)} vs {args.expected_frames}")
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.cuda()
    eval_args = argparse.Namespace(save_to_file=False, infer_time=False, local_rank=0)
    reports = []
    for ckpt in args.checkpoints:
        epoch = int(re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", ckpt.name).group(1))
        dest = args.output / f"epoch_{epoch}"
        dest.mkdir(exist_ok=False)
        start = time.perf_counter()
        model.load_params_from_file(filename=str(ckpt), logger=logger, to_cpu=True)
        with torch.no_grad():
            native = eval_utils.eval_one_epoch(
                cfg, eval_args, model, loader, epoch, logger, dist_test=False, result_dir=dest)
        reports.append(write_report(native, dest, epoch=epoch, checkpoint=str(ckpt),
                                    score_threshold=args.score_threshold,
                                    elapsed_seconds=time.perf_counter() - start))
        # Save progress after each candidate so an interrupted sweep does not lose results.
        (args.output / "checkpoint_scores.json").write_text(json.dumps(reports, indent=2) + "\n")
    best = best_report(reports)
    with (args.output / "checkpoint_scores.csv").open("w", newline="") as f:
        cols = ["epoch", "Car_3d_moderate_R40", "Pedestrian_3d_moderate_R40",
                "Cyclist_3d_moderate_R40", "mean_3d_moderate_R40", "elapsed_seconds", "checkpoint"]
        writer = csv.writer(f)
        writer.writerow(cols)
        for r in reports:
            writer.writerow([r["epoch"], *(r["per_class"]["3d"][c]["moderate"] for c in CLASSES),
                             r["selection_score"], r["elapsed_seconds"], r["checkpoint"]])
    (args.output / "best_checkpoint.json").write_text(json.dumps(best, indent=2) + "\n")
    (args.output / "best_checkpoint.txt").write_text(best["checkpoint"] + "\n")
    print(f"Best validation checkpoint: epoch {best['epoch']} "
          f"(3-class mean moderate 3D AP_R40: {best['selection_score']:.4f}%)")
    print(f"Best checkpoint: {best['checkpoint']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--score-threshold", type=float, required=True)
    p.add_argument("--expected-frames", type=int, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    sweep(p.parse_args())


if __name__ == "__main__":
    main()
