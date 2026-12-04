import numpy as np

from .metrics import _corners, _area, _intersection, average_precision


def box_iou_bev(box_a, box_b):
    """Rotated BEV IoU for [x,y,z,l,w,h,yaw,...] LiDAR boxes."""
    a = np.asarray(box_a, dtype=float)
    b = np.asarray(box_b, dtype=float)

    if min(a[3], a[4], b[3], b[4]) <= 0:
        return 0.0

    poly_a = _corners(a)
    poly_b = _corners(b)

    intersection_area = _area(_intersection(poly_a, poly_b))
    area_a = float(a[3] * a[4])
    area_b = float(b[3] * b[4])
    union = area_a + area_b - intersection_area

    return intersection_area / union if union > 0 else 0.0


def evaluate_bev_detections(
    predictions,
    ground_truth,
    class_names=("Car", "Pedestrian", "Cyclist"),
    iou_thresholds=None,
):
    """Calculate custom 101-point BEV AP using the existing matching protocol."""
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

                iou = box_iou_bev(pred, target)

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

        report[name] = {
            "ap": ap,
            "precision": float(precision[-1]) if len(precision) else 0.0,
            "recall": float(recall[-1]) if len(recall) else 0.0,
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
    report["metric"] = "custom BEV AP (101-point interpolation)"

    return report
