from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluation.split import get_validation_split
from evaluation.kitti_eval import evaluate_kitti
from datasets.kitti_dataset import KittiDataset
from models.centerpoint_car_v3 import CenterPoint
from models.voxelization import Voxelizer
from scripts.inference import classwise_nms, CLASSES


def decode_predictions_car_v3(
    predictions,
    point_cloud_range=(-1, -40, -3, 70.4, 40, 1),
    voxel_size=(0.05, 0.05, 0.1),
    downsample=2,
    threshold=0.2,
    topk=100,
):
    """Decode original Car V3 shared-regression outputs."""

    heatmap = predictions["heatmap"].sigmoid()
    batch, classes, height, width = heatmap.shape
    results = []

    for b in range(batch):
        boxes = []

        for class_id in range(classes):
            scores, positions = torch.topk(
                heatmap[b, class_id].reshape(-1),
                min(int(topk), height * width),
            )

            for score, position in zip(scores, positions):
                score_value = float(score.item())

                if score_value < threshold:
                    continue

                y, x = divmod(int(position.item()), width)

                # Car V3 uses shared regression heads.
                offset = predictions["reg"][b, :, y, x]
                z = predictions["height"][b, 0, y, x]
                dims = torch.exp(predictions["dim"][b, :, y, x])
                rotation = predictions["rot"][b, :, y, x]

                center_x = point_cloud_range[0] + (
                    x + float(offset[0].item())
                ) * voxel_size[0] * downsample

                center_y = point_cloud_range[1] + (
                    y + float(offset[1].item())
                ) * voxel_size[1] * downsample

                yaw = torch.atan2(
                    rotation[0], rotation[1]
                ).item()

                boxes.append([
                    center_x,
                    center_y,
                    float(z.item()),
                    *dims.detach().cpu().tolist(),
                    yaw,
                    score_value,
                    class_id,
                ])

        results.append(
            classwise_nms(
                boxes,
                max_detections=300,
            )
        )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/predictions/car_v3"),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-voxels", type=int, default=60000)
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    dataset = KittiDataset(
        args.root,
        split="training",
        load_labels=True,
        require_images=False,
    )

    val_dataset = get_validation_split(
        dataset,
        split_file="results/baseline/validation_indices.pt",
        seed=42,
    )

    print("Validation samples:", len(val_dataset))

    voxelizer = Voxelizer(max_voxels=args.max_voxels)

    model = CenterPoint(num_classes=3).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Strict checkpoint loading successful.")
    if isinstance(checkpoint, dict):
        print("Checkpoint epoch:", checkpoint.get("epoch"))

    args.output.mkdir(parents=True, exist_ok=True)

    total_detections = 0
    all_scores = []
    all_predictions = {}

    with torch.no_grad():
        for start in range(0, len(val_dataset), args.batch_size):
            samples = [
                val_dataset[i]
                for i in range(start, min(
                    start + args.batch_size, len(val_dataset)
                ))
            ]

            voxels, coordinates, counts = [], [], []

            for batch_idx, sample in enumerate(samples):
                v, c, n = voxelizer(sample["points"])

                if len(v):
                    voxels.append(v)
                    coordinates.append(
                        np.column_stack([
                            np.full(len(c), batch_idx, dtype=np.int32),
                            c,
                        ])
                    )
                    counts.append(n)

            if voxels:
                v = torch.from_numpy(np.concatenate(voxels)).to(device)
                c = torch.from_numpy(
                    np.concatenate(coordinates)
                ).long().to(device)
                n = torch.from_numpy(
                    np.concatenate(counts)
                ).long().to(device)
            else:
                v = torch.zeros(
                    (0, voxelizer.max_points, 4), device=device
                )
                c = torch.zeros(
                    (0, 4), dtype=torch.long, device=device
                )
                n = torch.zeros((0,), dtype=torch.long, device=device)

            predictions = model(
                v, c, n, batch_size=len(samples)
            )

            for i, sample in enumerate(samples):
                single = {
                    key: value[i:i + 1]
                    for key, value in predictions.items()
                }

                boxes = decode_predictions_car_v3(
                    single,
                    threshold=args.threshold,
                    topk=args.topk,
                )[0]

                sample_id = str(sample["sample_id"])

                all_predictions[sample_id] = boxes

                prediction_path = args.output / f"{sample_id}.txt"

                with prediction_path.open("w") as f:
                    for box in boxes:
                        x, y, z, length, width, height, yaw, score, cls = box

                        f.write(
                            f"{CLASSES[int(cls)]} {score:.4f} "
                            f"{x:.3f} {y:.3f} {z:.3f} "
                            f"{length:.3f} {width:.3f} "
                            f"{height:.3f} {yaw:.3f}\n"
                        )

                total_detections += len(boxes)
                all_scores.extend(box[7] for box in boxes)

                print(f"{sample_id}: {len(boxes)} detections")

    print("\nCar V3 evaluation summary")
    print("-------------------------")
    print("Checkpoint:", args.checkpoint)
    print("Validation samples:", len(val_dataset))
    print("Total detections:", total_detections)
    print(
        "Mean confidence:",
        f"{np.mean(all_scores):.4f}" if all_scores else "N/A",
    )
    print("Predictions:", args.output)

    print("\nCalculating validation AP and mAP...")

    evaluate_kitti(
        dataset=val_dataset,
        predictions=all_predictions,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
