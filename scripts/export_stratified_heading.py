import csv
from pathlib import Path

import matplotlib.pyplot as plt

from datasets.kitti_dataset import KittiDataset
from evaluation.split import get_validation_split
from evaluation.kitti_eval import load_predictions
from evaluation.stratified_eval import evaluate_strata
from evaluation.heading_metrics import evaluate_heading


ROOT = Path("data/kitti")
SPLIT_FILE = Path("results/baseline/validation_indices.pt")
PREDICTIONS_DIR = Path("results")
OUT = Path("results")
FIG = Path("figures")


def write_csv(path, rows):
    if not rows:
        print(f"No rows available for {path}")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Fixed validation split not found: {SPLIT_FILE}. "
            "Refusing to create a new split."
        )

    if not PREDICTIONS_DIR.exists():
        raise FileNotFoundError(
            f"Prediction directory not found: {PREDICTIONS_DIR}. "
            "Run scripts.evaluate first."
        )

    base_dataset = KittiDataset(
        root=str(ROOT),
        split="training",
        load_labels=True,
        require_images=False,
    )

    val_dataset = get_validation_split(
        base_dataset,
        split_file=str(SPLIT_FILE),
        seed=42,
    )

    val_indices = list(val_dataset.indices)
    sample_ids = [base_dataset.sample_ids[i] for i in val_indices]

    predictions = load_predictions(
        str(PREDICTIONS_DIR),
        sample_ids,
    )

    print(f"Validation frames: {len(val_dataset)}")
    print(f"Frames with predictions: {len(predictions)}")

    # Stratified recall/AP analysis
    strata = evaluate_strata(val_dataset, predictions)

    dimension_map = {
        "points": "recall_by_points.csv",
        "distance": "recall_by_distance.csv",
        "occlusion": "recall_by_occlusion.csv",
    }

    for dimension, filename in dimension_map.items():
        rows = []
        for key, result in strata.items():
            parts = key.split("/")
            if len(parts) != 3 or parts[1] != dimension:
                continue

            class_name, _, bin_name = parts
            rows.append({
                "class": class_name,
                "bin": bin_name,
                "ap_custom": result.get("ap"),
                "precision": result.get("precision"),
                "recall": result.get("recall"),
                "true_positives": result.get("true_positives"),
                "false_positives": result.get("false_positives"),
                "false_negatives": result.get("false_negatives"),
                "ground_truth": result.get("ground_truth"),
                "iou_threshold": result.get("iou_threshold"),
            })

        write_csv(OUT / filename, rows)

        # Plot recall, with a separate line for each class.
        plt.figure(figsize=(9, 5))
        for class_name in ("Car", "Pedestrian", "Cyclist"):
            selected = [r for r in rows if r["class"] == class_name]
            if selected:
                plt.plot(
                    [r["bin"] for r in selected],
                    [r["recall"] for r in selected],
                    marker="o",
                    label=class_name,
                )

        plt.xlabel(dimension.replace("_", " ").title() + " bin")
        plt.ylabel("Recall")
        plt.ylim(0, 1)
        plt.title(f"Validation Recall by {dimension.title()}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / f"recall_by_{dimension}.png", dpi=200)
        plt.close()

    # Heading evaluation
    heading = evaluate_heading(val_dataset, predictions)
    heading_rows = []

    for class_name, values in heading.get("classes", {}).items():
        row = {"class": class_name, "scope": "class"}
        row.update(values)
        heading_rows.append(row)

    overall = {"class": "All", "scope": "overall"}
    overall.update(heading.get("overall", {}))
    heading_rows.append(overall)

    write_csv(OUT / "heading_metrics.csv", heading_rows)

    print("Saved stratified recall CSVs and figures.")
    print("Saved results/heading_metrics.csv")
    print("Note: stratified AP is custom AP, not official KITTI AP.")


if __name__ == "__main__":
    main()
