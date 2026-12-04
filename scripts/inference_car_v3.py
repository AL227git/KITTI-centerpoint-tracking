from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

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
    """Decode Car V3 predictions using shared regression heads."""

    heatmap = predictions["heatmap"].sigmoid()
    batch, num_classes, height, width = heatmap.shape
    results = []

    for b in range(batch):
        boxes = []

        for class_id in range(num_classes):
            scores, positions = torch.topk(
                heatmap[b, class_id].reshape(-1),
                min(int(topk), height * width),
            )

            for score, position in zip(scores, positions):
                score_value = float(score.item())

                if score_value < threshold:
                    continue

                y, x = divmod(int(position.item()), width)

                # Shared regression outputs: no class dimension.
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
    parser = argparse.ArgumentParser(
        description="Car V3 KITTI inference"
    )
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--split", default="testing")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/car_v3/centerpoint_best.pth"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/predictions/car_v3"),
    )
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
        split=args.split,
        load_labels=False,
        require_images=False,
    )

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

    args.output.mkdir(parents=True, exist_ok=True)

    print("Car V3 checkpoint loaded strictly.")
    if isinstance(checkpoint, dict):
        print("Checkpoint epoch:", checkpoint.get("epoch"))

    print("Dataset split:", args.split)
    print("Samples:", len(dataset))
    print("Output:", args.output)

    total_detections = 0

    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]

            voxels, coordinates, counts = voxelizer(
                sample["points"]
            )

            if len(voxels):
                coordinates = np.column_stack([
                    np.zeros(len(coordinates), dtype=np.int64),
                    coordinates,
                ])

                v = torch.from_numpy(voxels).to(device)
                c = torch.from_numpy(coordinates).long().to(device)
                n = torch.from_numpy(counts).long().to(device)

                predictions = model(
                    v, c, n, batch_size=1
                )

                boxes = decode_predictions_car_v3(
                    predictions,
                    threshold=args.threshold,
                    topk=args.topk,
                )[0]
            else:
                boxes = []

            sample_id = str(sample["sample_id"])
            output_path = args.output / f"{sample_id}.txt"

            with output_path.open("w") as f:
                for box in boxes:
                    x, y, z, length, width, height, yaw, score, cls = box

                    f.write(
                        f"{CLASSES[int(cls)]} {score:.4f} "
                        f"{x:.3f} {y:.3f} {z:.3f} "
                        f"{length:.3f} {width:.3f} "
                        f"{height:.3f} {yaw:.3f}\n"
                    )

            total_detections += len(boxes)

            print(
                f"[{index + 1}/{len(dataset)}] "
                f"{sample_id}: {len(boxes)} detections"
            )

    print("\nCar V3 inference complete.")
    print("Samples processed:", len(dataset))
    print("Total detections:", total_detections)
    print("Prediction directory:", args.output)


if __name__ == "__main__":
    main()
