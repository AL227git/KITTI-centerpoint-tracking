from pathlib import Path
import csv
import subprocess
import sys

import torch

from datasets.kitti_dataset import KittiDataset
from scripts.visualize import (
    load_predictions,
    load_ground_truth,
    apply_nms,
    match_detections,
    CLASSES,
)

ROOT = Path("data/kitti")
PRED_DIR = Path("results")
OUT_DIR = Path("figures/lidar_visualizations")
SPLIT_FILE = Path("results/baseline/validation_indices.pt")

SCORE_THRESHOLD = 0.20
NMS_IOU = 0.20

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load and verify the existing validation split. Never regenerate it.
saved = torch.load(
    SPLIT_FILE,
    map_location="cpu",
    weights_only=True,
)

dataset = KittiDataset(
    ROOT,
    split="training",
    load_labels=True,
    require_images=False,
)

if saved["sample_ids"] != dataset.sample_ids:
    raise RuntimeError(
        "Dataset ordering differs from the saved validation split. "
        "Stopping to protect the evaluation."
    )

indices = [int(i) for i in saved["indices"]]
print(f"Evaluating {len(indices)} validation samples...")

records = []

for count, index in enumerate(indices, 1):
    sample = dataset[index]
    sample_id = str(sample["sample_id"])

    pred_path = PRED_DIR / f"{sample_id}.txt"
    if not pred_path.exists():
        print(f"Missing prediction file: {pred_path}")
        continue

    predictions = load_predictions(pred_path, SCORE_THRESHOLD)
    predictions = apply_nms(predictions)
    ground_truth = load_ground_truth(sample)

    matched_preds, matched_gt = match_detections(
        predictions, ground_truth
    )

    row = {
        "sample_id": sample_id,
        "index": index,
        "gt": len(ground_truth),
        "pred": len(predictions),
        "matched": len(matched_gt),
        "fp": len(predictions) - len(matched_preds),
        "fn": len(ground_truth) - len(matched_gt),
    }

    for class_name, class_id in CLASSES.items():
        gt_ids = {
            i for i, g in enumerate(ground_truth)
            if g["class_id"] == class_id
        }
        pred_ids = {
            i for i, p in enumerate(predictions)
            if p["class_id"] == class_id
        }
        matched_gt_class = gt_ids & matched_gt
        matched_pred_class = pred_ids & matched_preds

        row[f"{class_name}_gt"] = len(gt_ids)
        row[f"{class_name}_pred"] = len(pred_ids)
        row[f"{class_name}_matched"] = len(matched_gt_class)
        row[f"{class_name}_fp"] = len(pred_ids - matched_pred_class)
        row[f"{class_name}_fn"] = len(gt_ids - matched_gt_class)

    records.append(row)

    if count % 200 == 0:
        print(f"Processed {count}/{len(indices)}")

if not records:
    raise RuntimeError("No validation prediction files were evaluated.")

# Select scenes using actual GT/prediction matching results.
selected = {}

def choose(reason, candidates, key):
    candidates = [r for r in candidates if r["sample_id"] not in selected]
    if candidates:
        best = max(candidates, key=key)
        selected[best["sample_id"]] = (reason, best)

# Representative scene for each class: prefer scenes with several
# ground-truth objects and successful matches.
for name in CLASSES:
    choose(
        f"{name.lower()}_example",
        [r for r in records if r[f"{name}_gt"] > 0],
        lambda r, n=name: (
            r[f"{n}_matched"],
            r[f"{n}_gt"],
            -r[f"{n}_fp"],
        ),
    )

# Difficult scenes: missed objects and false positives.
choose(
    "most_missed_objects",
    [r for r in records if r["fn"] > 0],
    lambda r: (r["fn"], r["gt"], -r["matched"]),
)

choose(
    "most_false_positives",
    [r for r in records if r["fp"] > 0],
    lambda r: (r["fp"], r["pred"], -r["matched"]),
)

# A scene containing the largest variety of GT classes.
choose(
    "multi_class_scene",
    [r for r in records if r["gt"] > 0],
    lambda r: (
        sum(r[f"{n}_gt"] > 0 for n in CLASSES),
        r["gt"],
        r["matched"],
    ),
)

csv_path = OUT_DIR / "selected_samples.csv"
fields = [
    "reason", "sample_id", "index", "gt", "pred",
    "matched", "fp", "fn",
]
for name in CLASSES:
    fields += [
        f"{name}_gt", f"{name}_pred",
        f"{name}_matched", f"{name}_fp", f"{name}_fn",
    ]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for reason, row in selected.values():
        writer.writerow({"reason": reason, **row})

print("\nSelected samples:")
for reason, row in selected.values():
    print(
        f"{reason:22s} {row['sample_id']} "
        f"GT={row['gt']} Pred={row['pred']} "
        f"Matched={row['matched']} FP={row['fp']} FN={row['fn']}"
    )

print("\nGenerating LiDAR visualizations...")

for reason, row in selected.values():
    sample_id = row["sample_id"]
    output = OUT_DIR / f"{reason}_{sample_id}.png"

    command = [
        sys.executable,
        "scripts/visualize.py",
        "--root", str(ROOT),
        "--split", "training",
        "--index", str(row["index"]),
        "--predictions", str(PRED_DIR / f"{sample_id}.txt"),
        "--output", str(output),
        "--score-threshold", str(SCORE_THRESHOLD),
        "--nms-iou", str(NMS_IOU),
    ]

    subprocess.run(command, check=True)

print(f"\nSelection table: {csv_path}")
print(f"Figures saved in: {OUT_DIR}")
