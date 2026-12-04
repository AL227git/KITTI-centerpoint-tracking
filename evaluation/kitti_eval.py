import json
from pathlib import Path

import numpy as np

from .metrics import evaluate_detections


CLASSES = ["Car", "Pedestrian", "Cyclist"]
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}


def load_predictions(directory, sample_ids=None):
    """Read custom prediction files written by scripts/inference.py."""
    directory = Path(directory)
    files = (
        [directory / f"{sid}.txt" for sid in sample_ids]
        if sample_ids is not None
        else sorted(directory.glob("*.txt"))
    )
    predictions = {}

    for path in files:
        boxes = []
        if path.exists():
            for line in path.read_text().splitlines():
                fields = line.split()
                if len(fields) != 9 or fields[0] not in CLASS_IDS:
                    continue
                name = fields[0]
                score, x, y, z, length, width, height, yaw = map(
                    float, fields[1:]
                )
                boxes.append([
                    x, y, z, length, width, height, yaw,
                    score, CLASS_IDS[name],
                ])
        predictions[path.stem] = boxes

    return predictions


class KittiEvaluator:
    def __init__(self, dataset, iou_thresholds=None):
        self.dataset = dataset
        self.iou_thresholds = iou_thresholds or {
            "Car": 0.7,
            "Pedestrian": 0.5,
            "Cyclist": 0.5,
        }

    @staticmethod
    def _ground_truth_box(obj, calibration):
        """Convert KITTI camera box to LiDAR geometric-centre box."""
        h, w, length = obj.height, obj.width, obj.length
        if min(h, w, length) <= 0:
            return None

        bottom = np.asarray(obj.location_camera, dtype=np.float32)
        center = bottom.copy()
        center[1] -= h / 2

        yaw = obj.rotation_y
        direction = np.asarray(
            [np.cos(yaw), 0.0, -np.sin(yaw)], dtype=np.float32
        )

        points = calibration.camera_to_lidar(
            np.stack([center, center + direction])
        )
        center_lidar = points[0]
        heading = points[1] - points[0]
        lidar_yaw = float(np.arctan2(heading[1], heading[0]))

        return [
            float(center_lidar[0]),
            float(center_lidar[1]),
            float(center_lidar[2]),
            float(length), float(w), float(h), lidar_yaw,
        ]

    def ground_truth(self):
        result = {}

        for sample in self.dataset:
            sample_id = str(sample["sample_id"])
            boxes = []

            for obj in sample.get("objects", []):
                if obj.name not in CLASS_IDS:
                    continue

                box = self._ground_truth_box(
                    obj, sample["calibration"]
                )
                if box is not None:
                    box.append(CLASS_IDS[obj.name])
                    boxes.append(box)

            result[sample_id] = boxes

        return result

    def evaluate(self, predictions):
        return evaluate_detections(
            predictions,
            self.ground_truth(),
            class_names=CLASSES,
            iou_thresholds=self.iou_thresholds,
        )


def evaluate_kitti(
    dataset,
    predictions,
    output_dir=None,
    iou_thresholds=None,
):
    """Evaluate {sample_id: [prediction boxes]} against KITTI labels."""
    evaluator = KittiEvaluator(dataset, iou_thresholds)
    report = evaluator.evaluate(predictions)

    for name in CLASSES:
        values = report[name]
        print(
            f"{name:12s} AP={values['ap']:.4f} "
            f"P={values['precision']:.4f} "
            f"R={values['recall']:.4f} "
            f"GT={values['ground_truth']}"
        )

    print(f"mAP: {report['mAP']:.4f}")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "metrics.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"Metrics saved: {path}")

    return report
