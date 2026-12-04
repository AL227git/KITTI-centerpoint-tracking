from pathlib import Path
import csv
import json
import time

import numpy as np
import torch

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer
from scripts.inference import decode_predictions, CLASSES
from evaluation.kitti_eval import KittiEvaluator
from evaluation.split import get_validation_split


ROOT = Path("data/kitti")
CHECKPOINT = Path("checkpoints/voxel60000/best.pth")
OUTPUT = Path("results")

MAX_VOXELS = 60000
TOPK = 100

EXPERIMENTS = [
    (0.20, 0.20),
    (0.10, 0.20),
    (0.05, 0.20),
    (0.30, 0.20),
    (0.20, 0.10),
    (0.20, 0.30),
    (0.10, 0.30),
    (0.05, 0.30),
]


def load_model(device):
    model = CenterPoint(num_classes=3).to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def get_metric(report, class_name, *keys, default=0):
    class_report = report.get(class_name, {})

    for key in keys:
        if key in class_report:
            value = class_report[key]
            return value

    return default


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load labeled training dataset and the existing fixed split.
    dataset = KittiDataset(
        ROOT,
        split="training",
        load_labels=True,
        require_images=False,
    )

    validation_dataset = get_validation_split(
        dataset,
        split_file="outputs/evaluation/validation_indices.pt",
        seed=42,
    )

    print(f"Validation samples: {len(validation_dataset)}")

    model = load_model(device)
    voxelizer = Voxelizer(max_voxels=MAX_VOXELS)

    # The evaluator uses this same validation subset for every experiment.
    evaluator = KittiEvaluator(validation_dataset)

    # Save raw model outputs after one forward pass per frame.
    cached_outputs = []

    start_time = time.time()

    for index in range(len(validation_dataset)):
        sample = validation_dataset[index]

        voxels, coordinates, counts = voxelizer(sample["points"])

        coordinates = np.column_stack([
            np.zeros(len(coordinates), dtype=np.int64),
            coordinates,
        ])

        voxels_tensor = torch.from_numpy(voxels).float().to(device)
        coordinates_tensor = torch.from_numpy(coordinates).long().to(device)
        counts_tensor = torch.from_numpy(counts).long().to(device)

        with torch.inference_mode():
            output = model(
                voxels_tensor,
                coordinates_tensor,
                counts_tensor,
                batch_size=1,
            )

        cached_outputs.append({
            "sample_id": str(sample["sample_id"]),
            "output": {
                key: value.detach().cpu()
                for key, value in output.items()
            },
        })

        if (index + 1) % 100 == 0 or index + 1 == len(validation_dataset):
            print(
                f"Inference: {index + 1}/{len(validation_dataset)}"
            )

    inference_seconds = time.time() - start_time

    print(f"Model forward time: {inference_seconds:.2f} seconds")

    all_rows = []
    all_results = {}

    # Evaluate all parameter combinations on identical model outputs.
    for confidence, nms_iou in EXPERIMENTS:
        print(
            f"\nTesting confidence={confidence:.2f}, "
            f"NMS IoU={nms_iou:.2f}"
        )

        predictions = {}
        total_detections = 0
        confidence_values = []

        nms_thresholds = {
            0: nms_iou,
            1: nms_iou,
            2: nms_iou,
        }

        for item in cached_outputs:
            output = {
                key: value.to(device)
                for key, value in item["output"].items()
            }

            boxes = decode_predictions(
                output,
                threshold=confidence,
                topk=TOPK,
                nms_iou_thresholds=nms_thresholds,
            )[0]

            predictions[item["sample_id"]] = boxes

            total_detections += len(boxes)
            confidence_values.extend(
                float(box[7]) for box in boxes
            )

        report = evaluator.evaluate(predictions)

        mean_confidence = (
            float(np.mean(confidence_values))
            if confidence_values else 0.0
        )

        experiment_name = (
            f"conf_{confidence:.2f}_nms_{nms_iou:.2f}"
        )

        all_results[experiment_name] = {
            "confidence_threshold": confidence,
            "nms_iou": nms_iou,
            "validation_samples": len(validation_dataset),
            "total_detections": total_detections,
            "mean_confidence": mean_confidence,
            "metrics": report,
        }

        print(f"Total detections: {total_detections}")
        print(f"Mean confidence: {mean_confidence:.4f}")

        for class_name in CLASSES:
            ap = get_metric(report, class_name, "AP", "ap")
            precision = get_metric(report, class_name, "precision")
            recall = get_metric(report, class_name, "recall")
            tp = get_metric(report, class_name, "TP", "true_positives")
            fp = get_metric(report, class_name, "FP", "false_positives")
            gt = get_metric(report, class_name, "GT", "ground_truth")

            print(
                f"{class_name:12s} "
                f"AP={ap if ap is not None else 0:.4f} "
                f"P={precision if precision is not None else 0:.4f} "
                f"R={recall if recall is not None else 0:.4f} "
                f"TP={tp} FP={fp} GT={gt}"
            )

            all_rows.append({
                "experiment": experiment_name,
                "confidence_threshold": confidence,
                "nms_iou": nms_iou,
                "class": class_name,
                "AP": ap,
                "precision": precision,
                "recall": recall,
                "TP": tp,
                "FP": fp,
                "GT": gt,
                "total_detections": total_detections,
                "mean_confidence": mean_confidence,
                "validation_samples": len(validation_dataset),
            })

    csv_path = OUTPUT / "threshold_nms_experiment.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = OUTPUT / "threshold_nms_experiment.json"

    with json_path.open("w") as file:
        json.dump(all_results, file, indent=2, default=str)

    print("\nExperiment completed.")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
