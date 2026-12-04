from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D

from datasets.kitti_dataset import KittiDataset
from training.targets import _box_to_lidar
from evaluation.metrics import box_iou_3d


CLASSES = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
}

CLASS_NAMES = {v: k for k, v in CLASSES.items()}

# Custom diagnostic matching thresholds using 3D IoU.
MATCH_THRESHOLDS = {
    0: 0.70,
    1: 0.50,
    2: 0.50,
}

NMS_THRESHOLDS = {
    0: 0.20,
    1: 0.20,
    2: 0.20,
}


def draw_box(ax, box, color, label=None, linewidth=1.6):
    """Draw an oriented bounding box in BEV."""

    x, y, z, length, width, height, yaw = box[:7]

    corners = np.array([
        [-length / 2, -width / 2],
        [ length / 2, -width / 2],
        [ length / 2,  width / 2],
        [-length / 2,  width / 2],
    ], dtype=np.float32)

    c = np.cos(yaw)
    s = np.sin(yaw)

    rotation = np.array([
        [c, -s],
        [s,  c],
    ])

    corners = corners @ rotation.T
    corners += np.array([x, y])
    corners = np.vstack([corners, corners[0]])

    ax.plot(
        corners[:, 0],
        corners[:, 1],
        color=color,
        linewidth=linewidth,
    )

    ax.scatter(x, y, color=color, s=15, zorder=5)

    # Heading indicator.
    heading_x = x + (length / 2) * np.cos(yaw)
    heading_y = y + (length / 2) * np.sin(yaw)

    ax.plot(
        [x, heading_x],
        [y, heading_y],
        color=color,
        linewidth=1.0,
    )

    if label:
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(5, 5),
            textcoords="offset points",
            color=color,
            fontsize=7,
            fontweight="bold",
            bbox=dict(
                facecolor="black",
                alpha=0.75,
                edgecolor="none",
                pad=1.5,
            ),
        )


def load_predictions(path, score_threshold):
    """Load predictions and apply confidence filtering."""

    predictions = []

    if path is None:
        return predictions

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file does not exist: {path}"
        )

    for line in path.read_text().splitlines():
        fields = line.split()

        if len(fields) != 9:
            continue

        class_name = fields[0]

        if class_name not in CLASSES:
            continue

        score = float(fields[1])

        if score < score_threshold:
            continue

        box = [float(v) for v in fields[2:9]]

        predictions.append({
            "class_id": CLASSES[class_name],
            "class_name": class_name,
            "score": score,
            "box": box,
        })

    return predictions


def apply_nms(predictions):
    """Apply class-wise 3D NMS to loaded predictions."""

    kept = []

    for class_id in sorted(CLASS_NAMES):
        class_predictions = [
            p for p in predictions
            if p["class_id"] == class_id
        ]

        class_predictions.sort(
            key=lambda p: p["score"],
            reverse=True,
        )

        threshold = NMS_THRESHOLDS[class_id]

        while class_predictions:
            best = class_predictions.pop(0)
            kept.append(best)

            remaining = []

            for candidate in class_predictions:
                iou = box_iou_3d(
                    best["box"],
                    candidate["box"],
                )

                if iou <= threshold:
                    remaining.append(candidate)

            class_predictions = remaining

    return sorted(
        kept,
        key=lambda p: p["score"],
        reverse=True,
    )


def load_ground_truth(sample):
    """Convert KITTI labels into LiDAR-coordinate boxes."""

    ground_truth = []

    for obj in sample["objects"]:

        # Excludes DontCare and classes outside this project.
        if obj.name not in CLASSES:
            continue

        center, dimensions, yaw = _box_to_lidar(
            obj,
            sample["calibration"],
        )

        box = [
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(dimensions[0]),
            float(dimensions[1]),
            float(dimensions[2]),
            float(yaw),
        ]

        ground_truth.append({
            "class_id": CLASSES[obj.name],
            "class_name": obj.name,
            "box": box,
            "occlusion": obj.occlusion,
            "truncation": obj.truncation,
        })

    return ground_truth


def match_detections(predictions, ground_truth):
    """
    Greedy score-ordered matching using class-specific 3D IoU.

    Returns matched prediction indices and matched GT indices.
    """

    matched_gt = set()
    matched_predictions = set()

    ordered = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i]["score"],
        reverse=True,
    )

    for pred_index in ordered:
        pred = predictions[pred_index]

        best_iou = 0.0
        best_gt_index = None

        threshold = MATCH_THRESHOLDS[pred["class_id"]]

        for gt_index, gt in enumerate(ground_truth):

            if gt_index in matched_gt:
                continue

            if pred["class_id"] != gt["class_id"]:
                continue

            iou = box_iou_3d(
                pred["box"],
                gt["box"],
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= threshold:
            matched_gt.add(best_gt_index)
            matched_predictions.add(pred_index)

    return matched_predictions, matched_gt


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/kitti"),
    )

    parser.add_argument(
        "--split",
        default="training",
    )

    parser.add_argument(
        "--index",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--no-nms",
        action="store_true",
    )

    parser.add_argument(
        "--point-size",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    if not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be between 0 and 1")

    if not 0 <= args.nms_iou <= 1:
        parser.error("--nms-iou must be between 0 and 1")

    # Apply the requested NMS threshold to all classes.
    for class_id in NMS_THRESHOLDS:
        NMS_THRESHOLDS[class_id] = args.nms_iou

    has_labels = args.split == "training"

    dataset = KittiDataset(
        args.root,
        split=args.split,
        load_labels=has_labels,
        require_images=False,
    )

    if not 0 <= args.index < len(dataset):
        raise IndexError(
            f"Index {args.index} is outside dataset length {len(dataset)}"
        )

    sample = dataset[args.index]
    points = sample["points"]

    raw_predictions = load_predictions(
        args.predictions,
        args.score_threshold,
    )

    if args.no_nms:
        predictions = raw_predictions
    else:
        predictions = apply_nms(raw_predictions)

    ground_truth = (
        load_ground_truth(sample)
        if has_labels
        else []
    )

    matched_predictions = set()
    matched_gt = set()

    if has_labels:
        matched_predictions, matched_gt = match_detections(
            predictions,
            ground_truth,
        )

    false_positives = (
        len(predictions) - len(matched_predictions)
    )

    false_negatives = (
        len(ground_truth) - len(matched_gt)
    )

    # Plot.
    fig, ax = plt.subplots(figsize=(14, 11))

    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        c=points[:, 3],
        s=args.point_size,
        cmap="viridis",
        alpha=0.70,
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="LiDAR intensity",
    )

    # Ground truth: green.
    for gt in ground_truth:
        draw_box(
            ax,
            gt["box"],
            color="lime",
            label=f'GT {gt["class_name"]}',
        )

    # Predictions: blue if matched, red if unmatched.
    for i, pred in enumerate(predictions):

        is_matched = i in matched_predictions

        color = "deepskyblue" if is_matched else "red"

        status = "TP" if is_matched else "FP"

        label = (
            f'{status} {pred["class_name"]} '
            f'{pred["score"]:.2f}'
        )

        draw_box(
            ax,
            pred["box"],
            color=color,
            label=label,
        )

    # Summary.
    gt_counts = {
        name: sum(
            gt["class_name"] == name
            for gt in ground_truth
        )
        for name in CLASSES
    }

    pred_counts = {
        name: sum(
            pred["class_name"] == name
            for pred in predictions
        )
        for name in CLASSES
    }

    summary = (
        f"GT: {len(ground_truth)} | "
        f"Predictions: {len(predictions)} | "
        f"Matched: {len(matched_predictions)} | "
        f"FP: {false_positives} | "
        f"FN: {false_negatives}"
    )

    ax.set_title(
        f"CenterPoint KITTI Detection - {sample['sample_id']}\n"
        f"{summary}\n"
        f"Score threshold: {args.score_threshold:.2f} | "
        f"NMS IoU: "
        f'{"OFF" if args.no_nms else f"{args.nms_iou:.2f}"}',
        fontsize=11,
    )

    ax.set_xlabel("LiDAR X (m)")
    ax.set_ylabel("LiDAR Y (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

    ax.set_xlim(-5, 75)
    ax.set_ylim(-40, 40)

    legend_items = [
        Line2D([0], [0], color="lime", lw=2, label="Ground truth"),
        Line2D([0], [0], color="deepskyblue", lw=2, label="Matched prediction"),
        Line2D([0], [0], color="red", lw=2, label="Unmatched prediction"),
    ]

    ax.legend(handles=legend_items, loc="upper right")

    fig.tight_layout()

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            args.output,
            dpi=250,
            bbox_inches="tight",
        )

        print(f"\nSaved visualization: {args.output}")

    else:
        plt.show()

    print("\n========== DETECTION SUMMARY ==========")
    print("Sample:", sample["sample_id"])
    print("Ground-truth counts:", gt_counts)
    print("Prediction counts after filtering/NMS:", pred_counts)
    print("Raw predictions after score filtering:", len(raw_predictions))
    print("Final predictions:", len(predictions))
    print("Matched:", len(matched_predictions))
    print("False positives:", false_positives)
    print("False negatives:", false_negatives)
    print("Score threshold:", args.score_threshold)
    print("NMS enabled:", not args.no_nms)
    print("Matching thresholds (3D IoU):", MATCH_THRESHOLDS)
    print("=======================================\n")

    plt.close(fig)


if __name__ == "__main__":
    main()
