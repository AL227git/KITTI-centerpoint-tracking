import numpy as np


def _corners(box):
    """Rotated BEV rectangle corners."""
    x, y, _, length, width, _, yaw = map(float, box[:7])
    c, s = np.cos(yaw), np.sin(yaw)

    local = np.array([
        [-length / 2, -width / 2],
        [ length / 2, -width / 2],
        [ length / 2,  width / 2],
        [-length / 2,  width / 2],
    ])

    rotation = np.array([[c, -s], [s, c]])
    return local @ rotation.T + [x, y]


def _area(poly):
    if len(poly) < 3:
        return 0.0

    p = np.asarray(poly)
    return abs(
        np.dot(p[:, 0], np.roll(p[:, 1], -1))
        - np.dot(p[:, 1], np.roll(p[:, 0], -1))
    ) * 0.5


def _intersection(subject, clip):
    """Sutherland-Hodgman convex polygon clipping."""
    output = [np.asarray(p, dtype=float) for p in subject]

    for i in range(len(clip)):
        a = np.asarray(clip[i])
        b = np.asarray(clip[(i + 1) % len(clip)])
        source, output = output, []

        if not source:
            break

        def inside(p):
            edge = b - a
            point = p - a
            return edge[0] * point[1] - edge[1] * point[0] >= -1e-9

        def intersect(p1, p2):
            d1 = p2 - p1
            d2 = b - a
            denom = d1[0] * d2[1] - d1[1] * d2[0]

            if abs(denom) < 1e-12:
                return p2

            delta = a - p1
            t = (delta[0] * d2[1] - delta[1] * d2[0]) / denom
            return p1 + t * d1

        previous = source[-1]

        for current in source:
            if inside(current):
                if not inside(previous):
                    output.append(intersect(previous, current))
                output.append(current)
            elif inside(previous):
                output.append(intersect(previous, current))

            previous = current

    return output


def box_iou_3d(box_a, box_b):
    """3D IoU for [x,y,z,l,w,h,yaw], with geometric-centre z."""
    a = np.asarray(box_a, dtype=float)
    b = np.asarray(box_b, dtype=float)

    if min(a[3:6]) <= 0 or min(b[3:6]) <= 0:
        return 0.0

    pa, pb = _corners(a), _corners(b)
    inter_area = _area(_intersection(pa, pb))

    za1, za2 = a[2] - a[5] / 2, a[2] + a[5] / 2
    zb1, zb2 = b[2] - b[5] / 2, b[2] + b[5] / 2

    inter_h = max(0.0, min(za2, zb2) - max(za1, zb1))
    inter = inter_area * inter_h

    volume_a = float(a[3] * a[4] * a[5])
    volume_b = float(b[3] * b[4] * b[5])
    union = volume_a + volume_b - inter

    return inter / union if union > 0 else 0.0


def average_precision(tp, fp, num_gt):
    """101-point interpolated AP; custom diagnostic metric."""
    if num_gt <= 0:
        return 0.0, np.zeros(0), np.zeros(0)

    if len(tp) == 0:
        return 0.0, np.zeros(0), np.zeros(0)

    tp = np.cumsum(np.asarray(tp, dtype=float))
    fp = np.cumsum(np.asarray(fp, dtype=float))

    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1e-12)

    samples = np.linspace(0, 1, 101)

    interpolated = [
        precision[recall >= r].max()
        if np.any(recall >= r) else 0.0
        for r in samples
    ]

    return float(np.mean(interpolated)), precision, recall


def evaluate_detections(
    predictions,
    ground_truth,
    class_names=("Car", "Pedestrian", "Cyclist"),
    iou_thresholds=None,
):
    """
    Box format:
      Predictions: [x,y,z,l,w,h,yaw,score,class_id]
      Ground truth: [x,y,z,l,w,h,yaw,class_id]

    Returns custom 3D AP, precision, recall, TP, FP and FN.
    """
    if iou_thresholds is None:
        iou_thresholds = {
            "Car": 0.7,
            "Pedestrian": 0.5,
            "Cyclist": 0.5,
        }

    report = {}
    aps = []

    for class_id, name in enumerate(class_names):
        threshold = iou_thresholds.get(name, 0.5)

        gt_by_frame = {}
        num_gt = 0
        detections = []

        for sample_id, boxes in ground_truth.items():
            gt = [b for b in boxes if int(b[7]) == class_id]
            gt_by_frame[sample_id] = gt
            num_gt += len(gt)

        for sample_id, boxes in predictions.items():
            for box in boxes:
                if int(box[8]) == class_id:
                    detections.append((float(box[7]), sample_id, box))

        detections.sort(key=lambda item: item[0], reverse=True)

        matched = {
            sample_id: np.zeros(len(boxes), dtype=bool)
            for sample_id, boxes in gt_by_frame.items()
        }

        tp, fp = [], []

        for score, sample_id, pred in detections:
            gt = gt_by_frame.get(sample_id, [])
            best_iou, best_idx = 0.0, -1

            for i, target in enumerate(gt):
                if matched[sample_id][i]:
                    continue

                iou = box_iou_3d(pred, target)

                if iou > best_iou:
                    best_iou, best_idx = iou, i

            if best_iou >= threshold and best_idx >= 0:
                matched[sample_id][best_idx] = True
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)

        ap, precision, recall = average_precision(tp, fp, num_gt)

        true_positives = int(sum(tp))
        false_positives = int(sum(fp))
        false_negatives = max(0, num_gt - true_positives)

        final_recall = (
            float(recall[-1]) if len(recall) else 0.0
        )
        final_precision = (
            float(precision[-1]) if len(precision) else 0.0
        )

        report[name] = {
            "ap": ap,
            "precision": final_precision,
            "recall": final_recall,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "ground_truth": num_gt,
            "detections": len(detections),
            "iou_threshold": threshold,
        }

        if num_gt > 0:
            aps.append(ap)

    report["mAP"] = float(np.mean(aps)) if aps else 0.0

    return report
