import numpy as np

from .kitti_eval import KittiEvaluator, CLASSES
from .metrics import box_iou_3d


IOU_THRESHOLDS = {
    "Car": 0.7,
    "Pedestrian": 0.5,
    "Cyclist": 0.5,
}


def wrap_angle(angle):
    """Wrap angles into [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def heading_errors(predicted_yaws, target_yaws):
    predicted_yaws = np.asarray(predicted_yaws, dtype=np.float64)
    target_yaws = np.asarray(target_yaws, dtype=np.float64)

    if predicted_yaws.shape != target_yaws.shape:
        raise ValueError("Yaw arrays must have matching shapes")

    if not np.isfinite(predicted_yaws).all():
        raise ValueError("Predicted yaw contains non-finite values")

    if not np.isfinite(target_yaws).all():
        raise ValueError("Target yaw contains non-finite values")

    if predicted_yaws.size == 0:
        return np.array([], dtype=np.float64)

    return np.abs(wrap_angle(predicted_yaws - target_yaws))


def summarize_heading_errors(errors):
    errors = np.asarray(errors, dtype=np.float64)

    if errors.size == 0:
        return {
            "count": 0,
            "mean_error_degrees": None,
            "median_error_degrees": None,
            "within_5_degrees": None,
            "within_10_degrees": None,
            "within_20_degrees": None,
        }

    degrees = np.degrees(errors)

    return {
        "count": int(len(degrees)),
        "mean_error_degrees": float(np.mean(degrees)),
        "median_error_degrees": float(np.median(degrees)),
        "within_5_degrees": float(np.mean(degrees <= 5)),
        "within_10_degrees": float(np.mean(degrees <= 10)),
        "within_20_degrees": float(np.mean(degrees <= 20)),
    }


def evaluate_heading(dataset, predictions):
    """
    Match detections to GT using class-specific 3D IoU.

    Heading error uses directed yaw in radians, wrapped over 2*pi.
    Only matched detections contribute to heading statistics.
    """
    evaluator = KittiEvaluator(dataset)
    gt_by_frame = evaluator.ground_truth()

    predicted_yaws = []
    target_yaws = []

    class_results = {}

    for class_id, class_name in enumerate(CLASSES):
        class_pred_yaws = []
        class_gt_yaws = []

        threshold = IOU_THRESHOLDS[class_name]

        for sid, preds in predictions.items():
            gt = [
                box for box in gt_by_frame.get(sid, [])
                if int(box[7]) == class_id
            ]

            matched = set()

            ordered = sorted(
                [
                    pred for pred in preds
                    if int(pred[8]) == class_id
                ],
                key=lambda p: float(p[7]),
                reverse=True,
            )

            for pred in ordered:
                best_iou = 0.0
                best_idx = -1

                for index, target in enumerate(gt):
                    if index in matched:
                        continue

                    iou = box_iou_3d(pred[:7], target[:7])

                    if iou > best_iou:
                        best_iou = iou
                        best_idx = index

                if best_idx >= 0 and best_iou >= threshold:
                    matched.add(best_idx)

                    class_pred_yaws.append(float(pred[6]))
                    class_gt_yaws.append(float(gt[best_idx][6]))

        predicted_yaws.extend(class_pred_yaws)
        target_yaws.extend(class_gt_yaws)

        class_errors = heading_errors(
            class_pred_yaws, class_gt_yaws
        )
        class_results[class_name] = summarize_heading_errors(
            class_errors
        )

    overall_errors = heading_errors(
        predicted_yaws, target_yaws
    )

    return {
        "overall": summarize_heading_errors(overall_errors),
        "classes": class_results,
    }
