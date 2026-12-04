from collections import defaultdict

import numpy as np

from evaluation.kitti_eval import KittiEvaluator, CLASSES
from evaluation.metrics import box_iou_3d


IOU = {
    "Car": 0.7,
    "Pedestrian": 0.5,
    "Cyclist": 0.5,
}

BINS = {
    "distance": [
        (0, 20), (20, 40), (40, 60), (60, float("inf"))
    ],
    "points": [
        (0, 5), (6, 15), (16, 50), (51, float("inf"))
    ],
    "occlusion": [
        (0, 0), (1, 1), (2, 2), (3, 3)
    ],
}


def points_in_box(points, box):
    """Count LiDAR points inside [x,y,z,l,w,h,yaw]."""
    x, y, z, length, width, height, yaw = box[:7]

    dx = points[:, 0] - x
    dy = points[:, 1] - y

    c, s = np.cos(yaw), np.sin(yaw)

    local_x = c * dx + s * dy
    local_y = -s * dx + c * dy

    inside = (
        (np.abs(local_x) <= length / 2)
        & (np.abs(local_y) <= width / 2)
        & (np.abs(points[:, 2] - z) <= height / 2)
    )

    return int(inside.sum())


def _ap(tp, fp, n_gt):
    if n_gt == 0:
        return None

    if len(tp) == 0:
        return 0.0

    tp = np.cumsum(np.asarray(tp, dtype=float))
    fp = np.cumsum(np.asarray(fp, dtype=float))

    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    samples = np.linspace(0, 1, 101)

    return float(np.mean([
        precision[recall >= r].max()
        if np.any(recall >= r) else 0.0
        for r in samples
    ]))


def _in_bin(value, low, high):
    if low == high:
        return value == low
    return low <= value < high


def evaluate_strata(dataset, predictions):
    """
    Evaluate custom 3D AP and detection counts by GT-defined strata.

    Distance is planar LiDAR distance from the sensor.
    Point count is the number of LiDAR points inside each GT box.
    """
    evaluator = KittiEvaluator(dataset)
    gt_by_frame = evaluator.ground_truth()

    metadata = defaultdict(dict)

    for sample in dataset:
        sid = str(sample["sample_id"])
        points = sample["points"]

        for obj in sample.get("objects", []):
            if obj.name not in CLASSES:
                continue

            box = evaluator._ground_truth_box(
                obj, sample["calibration"]
            )

            if box is None:
                continue

            metadata[sid][tuple(box)] = {
                "distance": float(np.hypot(box[0], box[1])),
                "points": points_in_box(points, box),
                "occlusion": int(obj.occlusion),
            }

    report = {}

    for class_id, class_name in enumerate(CLASSES):
        threshold = IOU[class_name]

        for dimension, ranges in BINS.items():
            for low, high in ranges:
                bin_name = (
                    str(low) if low == high
                    else f"{low}-{high}"
                )
                key = f"{class_name}/{dimension}/{bin_name}"

                selected_by_frame = {}
                n_gt = 0

                for sid, boxes in gt_by_frame.items():
                    selected_indices = set()

                    for index, box in enumerate(boxes):
                        if int(box[7]) != class_id:
                            continue

                        info = metadata[sid].get(tuple(box[:7]))
                        if info is None:
                            continue

                        if _in_bin(info[dimension], low, high):
                            selected_indices.add(index)

                    selected_by_frame[sid] = selected_indices
                    n_gt += len(selected_indices)

                if n_gt == 0:
                    report[key] = {
                        "ap": None,
                        "precision": None,
                        "recall": None,
                        "true_positives": 0,
                        "false_positives": 0,
                        "false_negatives": 0,
                        "ground_truth": 0,
                        "iou_threshold": threshold,
                    }
                    continue

                records = []

                for sid, preds in predictions.items():
                    all_gt = [
                        box for box in gt_by_frame.get(sid, [])
                        if int(box[7]) == class_id
                    ]

                    selected_indices = selected_by_frame.get(
                        sid, set()
                    )
                    matched_selected = set()

                    ordered_preds = sorted(
                        preds,
                        key=lambda p: float(p[7]),
                        reverse=True,
                    )

                    for pred in ordered_preds:
                        if int(pred[8]) != class_id:
                            continue

                        overlaps = [
                            box_iou_3d(pred[:7], gt[:7])
                            for gt in all_gt
                        ]

                        best_idx = (
                            int(np.argmax(overlaps))
                            if overlaps else -1
                        )
                        best_iou = (
                            overlaps[best_idx]
                            if best_idx >= 0 else 0.0
                        )

                        score = float(pred[7])

                        if best_iou < threshold or best_idx < 0:
                            records.append((score, 0, 1))
                            continue

                        # Ignore predictions assigned to GT outside
                        # this particular stratum.
                        if best_idx not in selected_indices:
                            continue

                        if best_idx in matched_selected:
                            records.append((score, 0, 1))
                            continue

                        matched_selected.add(best_idx)
                        records.append((score, 1, 0))

                records.sort(key=lambda r: r[0], reverse=True)

                tp = [r[1] for r in records]
                fp = [r[2] for r in records]

                true_positives = int(sum(tp))
                false_positives = int(sum(fp))
                false_negatives = max(0, n_gt - true_positives)

                ap = _ap(tp, fp, n_gt)

                precision = (
                    true_positives / (true_positives + false_positives)
                    if true_positives + false_positives else 0.0
                )
                recall = true_positives / n_gt

                report[key] = {
                    "ap": ap,
                    "precision": precision,
                    "recall": recall,
                    "true_positives": true_positives,
                    "false_positives": false_positives,
                    "false_negatives": false_negatives,
                    "ground_truth": n_gt,
                    "iou_threshold": threshold,
                }

    return report
