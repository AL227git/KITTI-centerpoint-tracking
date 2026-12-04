from collections import defaultdict
import numpy as np

from .kitti_eval import KittiEvaluator, CLASSES
from .metrics import box_iou_3d

IOU = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}
BINS = {
    "distance": [(0, 20), (20, 40), (40, 60), (60, float("inf"))],
    "points": [(0, 5), (6, 15), (16, 50), (51, float("inf"))],
    "occlusion": [(0, 0), (1, 1), (2, 2), (3, 3)],
}


def points_in_box(points, box):
    """Count LiDAR points inside [x,y,z,l,w,h,yaw]."""
    x, y, z, length, width, height, yaw = box[:7]
    dx, dy = points[:, 0] - x, points[:, 1] - y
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
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    return float(np.mean([
        precision[recall >= r].max() if np.any(recall >= r) else 0
        for r in np.linspace(0, 1, 101)
    ]))


def evaluate_strata(dataset, predictions):
    evaluator = KittiEvaluator(dataset)
    gt_by_frame = evaluator.ground_truth()
    metadata = defaultdict(dict)

    for sample in dataset:
        sid = str(sample["sample_id"])
        points = sample["points"]
        for obj in sample.get("objects", []):
            if obj.name not in CLASSES:
                continue
            box = evaluator._ground_truth_box(obj, sample["calibration"])
            if box is None:
                continue
            distance = float(np.hypot(box[0], box[1]))
            metadata[sid][tuple(box)] = {
                "distance": distance,
                "points": points_in_box(points, box),
                "occlusion": int(obj.occlusion),
            }

    report = {}
    for class_id, class_name in enumerate(CLASSES):
        threshold = IOU[class_name]
        for dimension, ranges in BINS.items():
            for low, high in ranges:
                key = f"{class_name}/{dimension}/{low}-{high}"
                target = {}
                n_gt = 0

                for sid, boxes in gt_by_frame.items():
                    selected = []
                    for box in boxes:
                        if int(box[7]) != class_id:
                            continue
                        info = metadata[sid].get(tuple(box[:7]))
                        if info is None:
                            continue
                        value = info[dimension]
                        if (value == low if low == high else low <= value < high):
                            selected.append(box)
                    target[sid] = selected
                    n_gt += len(selected)

                if n_gt == 0:
                    report[key] = {
                        "ap": None,
                        "precision": None,
                        "recall": None,
                        "true_positives": 0,
                        "false_positives": 0,
                        "ground_truth": 0,
                    }
                    continue

                records = []
                for sid, preds in predictions.items():
                    all_gt = [
                        b for b in gt_by_frame.get(sid, [])
                        if int(b[7]) == class_id
                    ]
                    selected_gt = target.get(sid, [])
                    matched = set()

                    for pred in sorted(
                        preds,
                        key=lambda p: float(p[7]),
                        reverse=True,
                    ):
                        if int(pred[8]) != class_id:
                            continue
                        overlaps = [
                            box_iou_3d(pred[:7], box[:7])
                            for box in all_gt
                        ]
                        best = int(np.argmax(overlaps)) if overlaps else -1
                        best_iou = overlaps[best] if best >= 0 else 0

                        if best_iou < threshold:
                            records.append((float(pred[7]), 0, 1))
                        elif all_gt[best] not in selected_gt:
                            # Match to an object outside this stratum: ignore.
                            continue
                        elif best in matched:
                            records.append((float(pred[7]), 0, 1))
                        else:
                            matched.add(best)
                            records.append((float(pred[7]), 1, 0))

                records.sort(key=lambda x: x[0], reverse=True)
                ap = _ap(
                    [r[1] for r in records],
                    [r[2] for r in records],
                    n_gt,
                )
                tp_count = sum(r[1] for r in records)
                fp_count = sum(r[2] for r in records)
                precision = (
                    tp_count / (tp_count + fp_count)
                    if tp_count + fp_count else 0.0
                )
                recall = tp_count / n_gt

                report[key] = {
                    "ap": ap,
                    "precision": float(precision),
                    "recall": float(recall),
                    "true_positives": int(tp_count),
                    "false_positives": int(fp_count),
                    "ground_truth": int(n_gt),
                }

    return report
