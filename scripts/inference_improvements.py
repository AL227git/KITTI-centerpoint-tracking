from pathlib import Path
import csv
import json
import math
import time

import numpy as np
import torch

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer

from evaluation.kitti_eval import KittiEvaluator, CLASSES
from evaluation.metrics import box_iou_3d
from evaluation.split import get_validation_split

from scripts.inference import decode_predictions, classwise_nms


ROOT = Path("data/kitti")
CHECKPOINT = Path("checkpoints/voxel60000/best.pth")
SPLIT_FILE = Path("results/baseline/validation_indices.pt")
OUTPUT_DIR = Path("results")

MAX_VOXELS = 60000
WBF_IOU = 0.55

BASE_NMS = {0: 0.20, 1: 0.20, 2: 0.20}

# All experiments use the same checkpoint and validation samples.
EXPERIMENTS = [
    {
        "name": "baseline",
        "confidence": 0.20,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "confidence_005",
        "confidence": 0.05,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "confidence_010",
        "confidence": 0.10,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "confidence_030",
        "confidence": 0.30,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "topk_200",
        "confidence": 0.20,
        "topk": 200,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "topk_300",
        "confidence": 0.20,
        "topk": 300,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "topk_500",
        "confidence": 0.20,
        "topk": 500,
        "nms": BASE_NMS,
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "nms_010",
        "confidence": 0.20,
        "topk": 100,
        "nms": {0: 0.10, 1: 0.10, 2: 0.10},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "nms_030",
        "confidence": 0.20,
        "topk": 100,
        "nms": {0: 0.30, 1: 0.30, 2: 0.30},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "nms_040",
        "confidence": 0.20,
        "topk": 100,
        "nms": {0: 0.40, 1: 0.40, 2: 0.40},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "classwise_nms_a",
        "confidence": 0.20,
        "topk": 100,
        "nms": {0: 0.30, 1: 0.20, 2: 0.30},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "classwise_nms_b",
        "confidence": 0.20,
        "topk": 100,
        "nms": {0: 0.40, 1: 0.30, 2: 0.30},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "combined_topk200",
        "confidence": 0.10,
        "topk": 200,
        "nms": {0: 0.30, 1: 0.20, 2: 0.30},
        "augmentation": "none",
        "fusion": "nms",
    },
    {
        "name": "yflip_nms",
        "confidence": 0.20,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "yflip",
        "fusion": "nms",
    },
    {
        "name": "yflip_wbf",
        "confidence": 0.20,
        "topk": 100,
        "nms": BASE_NMS,
        "augmentation": "yflip",
        "fusion": "wbf",
    },
    {
        "name": "yflip_wbf_topk200",
        "confidence": 0.10,
        "topk": 200,
        "nms": {0: 0.30, 1: 0.20, 2: 0.30},
        "augmentation": "yflip",
        "fusion": "wbf",
    },
]


def load_model(device):
    model = CenterPoint(num_classes=3).to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    state = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state)
    model.eval()
    return model


def forward_points(model, voxelizer, points, device):
    voxels, coordinates, counts = voxelizer(points)

    coordinates = np.column_stack([
        np.zeros(len(coordinates), dtype=np.int64),
        coordinates,
    ])

    voxels = torch.from_numpy(voxels).float().to(device)
    coordinates = torch.from_numpy(coordinates).long().to(device)
    counts = torch.from_numpy(counts).long().to(device)

    with torch.inference_mode():
        output = model(
            voxels,
            coordinates,
            counts,
            batch_size=1,
        )

    return output


def decode(output, config):
    return decode_predictions(
        output,
        threshold=config["confidence"],
        topk=config["topk"],
        nms_iou_thresholds=config["nms"],
    )[0]


def invert_y_reflection(boxes):
    """
    Invert reflection y -> -y in LiDAR coordinates.

    x remains unchanged.
    y changes sign.
    Dimensions remain unchanged.
    Yaw changes sign.
    """
    result = []

    for box in boxes:
        b = list(box)
        b[1] = -b[1]
        b[6] = -b[6]
        b[6] = math.atan2(math.sin(b[6]), math.cos(b[6]))
        result.append(b)

    return result


def fuse_with_nms(original, reflected, nms_thresholds):
    combined = list(original) + list(reflected)

    return classwise_nms(
        combined,
        iou_thresholds=nms_thresholds,
        max_detections=100,
    )


def weighted_boxes_fusion(
    boxes,
    iou_threshold=WBF_IOU,
    max_detections=100,
):
    """
    Greedy class-wise weighted fusion of overlapping 3D boxes.

    Box format:
    [x, y, z, length, width, height, yaw, score, class_id]
    """
    if not boxes:
        return []

    boxes = np.asarray(boxes, dtype=np.float64)
    fused = []

    for class_id in np.unique(boxes[:, 8].astype(int)):
        class_boxes = boxes[
            boxes[:, 8].astype(int) == class_id
        ]

        order = np.argsort(class_boxes[:, 7])[::-1]
        clusters = []

        for idx in order:
            box = class_boxes[idx]
            best_cluster = None
            best_iou = iou_threshold

            for cluster_idx, cluster in enumerate(clusters):
                representative = fuse_cluster(cluster)
                overlap = box_iou_3d(
                    box[:7],
                    representative[:7],
                )

                if overlap >= best_iou:
                    best_iou = overlap
                    best_cluster = cluster_idx

            if best_cluster is None:
                clusters.append([box.copy()])
            else:
                clusters[best_cluster].append(box.copy())

        for cluster in clusters:
            fused.append(fuse_cluster(cluster))

    fused.sort(key=lambda b: float(b[7]), reverse=True)

    return [b.tolist() for b in fused[:max_detections]]


def fuse_cluster(cluster):
    arr = np.asarray(cluster, dtype=np.float64)

    scores = np.maximum(arr[:, 7], 1e-6)
    weights = scores / scores.sum()

    result = np.zeros(9, dtype=np.float64)

    # Weighted center and dimensions.
    result[:6] = np.sum(
        arr[:, :6] * weights[:, None],
        axis=0,
    )

    # Circular weighted mean for yaw.
    sin_mean = np.sum(weights * np.sin(arr[:, 6]))
    cos_mean = np.sum(weights * np.cos(arr[:, 6]))
    result[6] = math.atan2(sin_mean, cos_mean)

    # Weighted average confidence.
    result[7] = float(np.sum(weights * arr[:, 7]))
    result[8] = arr[0, 8]

    return result


def metric_value(class_report, *names, default=0):
    for name in names:
        if name in class_report:
            value = class_report[name]
            return default if value is None else value
    return default


def evaluate_one(evaluator, predictions):
    report = evaluator.evaluate(predictions)

    rows = []
    aps = []

    total_tp = 0
    total_fp = 0
    total_gt = 0

    for class_name in CLASSES:
        item = report[class_name]

        ap = metric_value(item, "AP", "ap", default=None)
        precision = metric_value(item, "precision")
        recall = metric_value(item, "recall")

        tp = int(metric_value(item, "TP", "true_positives"))
        fp = int(metric_value(item, "FP", "false_positives"))
        gt = int(metric_value(item, "GT", "ground_truth"))

        fn = max(0, gt - tp)

        if ap is not None:
            aps.append(float(ap))

        total_tp += tp
        total_fp += fp
        total_gt += gt

        rows.append({
            "class": class_name,
            "AP": ap,
            "precision": precision,
            "recall": recall,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "GT": gt,
        })

    map_value = float(np.mean(aps)) if aps else 0.0

    return {
        "mAP": map_value,
        "total_TP": total_tp,
        "total_FP": total_fp,
        "total_FN": max(0, total_gt - total_tp),
        "total_GT": total_gt,
        "classes": rows,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Fixed validation split not found: {SPLIT_FILE}. "
            "Do not silently generate a new split for this comparison."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("CENTERPOINT INFERENCE-ONLY EXPERIMENTS")
    print("=" * 65)
    print("Checkpoint:", CHECKPOINT)
    print("Validation split:", SPLIT_FILE)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    dataset = KittiDataset(
        ROOT,
        split="training",
        load_labels=True,
        require_images=False,
    )

    validation_dataset = get_validation_split(
        dataset,
        split_file=SPLIT_FILE,
        seed=42,
    )

    print("Validation samples:", len(validation_dataset))

    model = load_model(device)
    voxelizer = Voxelizer(max_voxels=MAX_VOXELS)
    evaluator = KittiEvaluator(validation_dataset)

    predictions_by_experiment = {
        config["name"]: {}
        for config in EXPERIMENTS
    }

    postprocess_seconds = {
        config["name"]: 0.0
        for config in EXPERIMENTS
    }

    forward_seconds = 0.0

    needs_flip = any(
        config["augmentation"] == "yflip"
        for config in EXPERIMENTS
    )

    # One original forward pass per sample.
    # One additional reflected forward pass for TTA experiments.
    for index in range(len(validation_dataset)):
        sample = validation_dataset[index]
        sid = str(sample["sample_id"])
        points = sample["points"]

        start = time.perf_counter()
        original_output = forward_points(
            model, voxelizer, points.copy(), device
        )

        reflected_output = None

        if needs_flip:
            reflected_points = points.copy()
            reflected_points[:, 1] *= -1.0

            reflected_output = forward_points(
                model,
                voxelizer,
                reflected_points,
                device,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        forward_seconds += time.perf_counter() - start

        for config in EXPERIMENTS:
            name = config["name"]
            start = time.perf_counter()

            original_boxes = decode(original_output, config)

            if config["augmentation"] == "yflip":
                reflected_boxes = decode(
                    reflected_output,
                    config,
                )

                reflected_boxes = invert_y_reflection(
                    reflected_boxes
                )

                if config["fusion"] == "wbf":
                    final_boxes = weighted_boxes_fusion(
                        original_boxes + reflected_boxes,
                        iou_threshold=WBF_IOU,
                    )
                else:
                    final_boxes = fuse_with_nms(
                        original_boxes,
                        reflected_boxes,
                        config["nms"],
                    )
            else:
                final_boxes = original_boxes

            predictions_by_experiment[name][sid] = final_boxes

            postprocess_seconds[name] += (
                time.perf_counter() - start
            )

        if (index + 1) % 100 == 0 or index + 1 == len(validation_dataset):
            print(
                f"Processed {index + 1}/{len(validation_dataset)} "
                f"validation samples"
            )

    print("\nEvaluating experiments...")

    detailed_rows = []
    summary_rows = []
    json_results = {}

    for config in EXPERIMENTS:
        name = config["name"]
        predictions = predictions_by_experiment[name]

        metrics = evaluate_one(evaluator, predictions)

        total_detections = sum(
            len(boxes) for boxes in predictions.values()
        )

        confidence_values = [
            float(box[7])
            for boxes in predictions.values()
            for box in boxes
        ]

        mean_confidence = (
            float(np.mean(confidence_values))
            if confidence_values else 0.0
        )

        print(
            f"\n{name}: mAP={metrics['mAP']:.4f}, "
            f"detections={total_detections}"
        )

        summary_rows.append({
            "experiment": name,
            "confidence_threshold": config["confidence"],
            "topk": config["topk"],
            "nms_car": config["nms"][0],
            "nms_pedestrian": config["nms"][1],
            "nms_cyclist": config["nms"][2],
            "augmentation": config["augmentation"],
            "fusion": config["fusion"],
            "mAP": metrics["mAP"],
            "total_detections": total_detections,
            "mean_confidence": mean_confidence,
            "total_TP": metrics["total_TP"],
            "total_FP": metrics["total_FP"],
            "total_FN": metrics["total_FN"],
            "total_GT": metrics["total_GT"],
            "model_forward_seconds_shared": forward_seconds,
            "postprocess_seconds": postprocess_seconds[name],
            "validation_samples": len(validation_dataset),
        })

        for class_metrics in metrics["classes"]:
            detailed_rows.append({
                "experiment": name,
                "confidence_threshold": config["confidence"],
                "topk": config["topk"],
                "nms_car": config["nms"][0],
                "nms_pedestrian": config["nms"][1],
                "nms_cyclist": config["nms"][2],
                "augmentation": config["augmentation"],
                "fusion": config["fusion"],
                **class_metrics,
                "total_detections": total_detections,
                "validation_samples": len(validation_dataset),
            })

        json_results[name] = {
            "configuration": {
                **config,
                "nms": {
                    str(k): v for k, v in config["nms"].items()
                },
            },
            "metrics": metrics,
            "total_detections": total_detections,
            "mean_confidence": mean_confidence,
            "model_forward_seconds_shared": forward_seconds,
            "postprocess_seconds": postprocess_seconds[name],
            "validation_samples": len(validation_dataset),
        }

    # Write detailed per-class CSV.
    detailed_path = OUTPUT_DIR / "inference_improvements.csv"

    with detailed_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(detailed_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(detailed_rows)

    # Write one row per experiment.
    summary_path = (
        OUTPUT_DIR / "inference_improvements_summary.csv"
    )

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Sort experiments by custom mAP for convenient inspection.
    json_results["_ranking_by_custom_mAP"] = sorted(
        [
            {
                "experiment": row["experiment"],
                "mAP": row["mAP"],
            }
            for row in summary_rows
        ],
        key=lambda item: item["mAP"],
        reverse=True,
    )

    json_path = OUTPUT_DIR / "inference_improvements.json"

    with json_path.open("w") as f:
        json.dump(json_results, f, indent=2)

    print("\n" + "=" * 65)
    print("EXPERIMENTS COMPLETE")
    print("=" * 65)
    print("Detailed CSV:", detailed_path)
    print("Summary CSV:", summary_path)
    print("JSON:", json_path)

    print("\nTop configurations by custom mAP:")
    for item in json_results["_ranking_by_custom_mAP"]:
        print(
            f"{item['experiment']:25s} "
            f"mAP={item['mAP']:.4f}"
        )


if __name__ == "__main__":
    main()
