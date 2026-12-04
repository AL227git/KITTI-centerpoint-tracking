import csv
import json
from pathlib import Path

import torch

from datasets.kitti_dataset import KittiDataset
from evaluation.split import get_validation_split
from evaluation.kitti_eval import load_predictions
from evaluation.stratified_eval import evaluate_strata
from evaluation.heading_metrics import evaluate_heading

ROOT = Path("data/kitti")
PRED_DIR = Path("results")
SPLIT_FILE = "results/baseline/validation_indices.pt"

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# Load the original dataset and fixed validation subset.
dataset = KittiDataset(
    ROOT,
    split="training",
    load_labels=True,
    require_images=False,
)

val_dataset = get_validation_split(
    dataset,
    split_file=SPLIT_FILE,
    seed=42,
)

sample_ids = [dataset.sample_ids[i] for i in val_dataset.indices]

predictions = load_predictions(PRED_DIR, sample_ids)

if len(predictions) != len(sample_ids):
    raise RuntimeError("Prediction loading did not return all validation samples.")

missing = [sid for sid in sample_ids if not (PRED_DIR / f"{sid}.txt").exists()]
if missing:
    raise RuntimeError(f"Missing prediction files: {len(missing)}; examples: {missing[:10]}")

print(f"Loaded {len(predictions)} validation prediction files.")

# Stratified AP, precision and recall.
strata = evaluate_strata(val_dataset, predictions)

strata_path = Path("results/stratified_metrics.csv")
with strata_path.open("w", newline="") as f:
    fields = [
        "class", "dimension", "bin", "AP", "precision",
        "recall", "true_positives", "false_positives", "ground_truth",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for key, values in strata.items():
        class_name, dimension, bin_name = key.split("/", 2)
        writer.writerow({
            "class": class_name,
            "dimension": dimension,
            "bin": bin_name,
            "AP": values.get("ap"),
            "precision": values.get("precision"),
            "recall": values.get("recall"),
            "true_positives": values.get("true_positives"),
            "false_positives": values.get("false_positives"),
            "ground_truth": values.get("ground_truth"),
        })

# Requested separate recall CSVs.
for dimension in ("points", "distance", "occlusion"):
    out = Path(f"results/recall_by_{dimension}.csv")
    with out.open("w", newline="") as f:
        fields = [
            "class", "bin", "recall", "precision",
            "true_positives", "false_positives", "ground_truth",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for key, values in strata.items():
            class_name, dim, bin_name = key.split("/", 2)
            if dim != dimension:
                continue
            writer.writerow({
                "class": class_name,
                "bin": bin_name,
                "recall": values.get("recall"),
                "precision": values.get("precision"),
                "true_positives": values.get("true_positives"),
                "false_positives": values.get("false_positives"),
                "ground_truth": values.get("ground_truth"),
            })

# Heading errors for matched predictions.
heading = evaluate_heading(val_dataset, predictions)

Path("results/heading_metrics.json").write_text(
    json.dumps(heading, indent=2)
)

with Path("results/heading_metrics.csv").open("w", newline="") as f:
    fields = [
        "class", "count", "mean_error_degrees",
        "median_error_degrees", "within_5_degrees",
        "within_10_degrees", "within_20_degrees",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for name, values in [("Overall", heading["overall"]), *heading["classes"].items()]:
        writer.writerow({"class": name, **values})

print("\nAnalysis exports complete:")
print("  results/stratified_metrics.csv")
print("  results/recall_by_points.csv")
print("  results/recall_by_distance.csv")
print("  results/recall_by_occlusion.csv")
print("  results/heading_metrics.csv")
print("  results/heading_metrics.json")
print("\nHeading summary:")
print(json.dumps(heading, indent=2))
