from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluation.metrics import box_iou_3d
from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer

CLASSES = ["Car", "Pedestrian", "Cyclist"]


def classwise_nms(boxes, iou_thresholds=None, max_detections=300):
    """Class-wise 3D NMS. Box: [x,y,z,l,w,h,yaw,score,class_id]."""
    if not boxes:
        return []
    if iou_thresholds is None:
        iou_thresholds = {0: 0.20, 1: 0.20, 2: 0.20}

    boxes = np.asarray(boxes, dtype=np.float32)
    kept = []
    class_ids = boxes[:, 8].astype(np.int64)
    for class_id in np.unique(class_ids):
        class_boxes = boxes[class_ids == class_id]
        order = np.argsort(class_boxes[:, 7])[::-1]
        threshold = iou_thresholds.get(int(class_id), 0.20)
        while len(order) > 0:
            best = order[0]
            kept.append(class_boxes[best])
            remaining = order[1:]
            if len(remaining) == 0:
                break
            overlaps = np.asarray([
                box_iou_3d(class_boxes[best, :7], class_boxes[idx, :7])
                for idx in remaining
            ])
            order = remaining[overlaps <= threshold]

    kept.sort(key=lambda box: float(box[7]), reverse=True)
    return [box.tolist() for box in kept[:max_detections]]


def decode_predictions(
    predictions,
    point_cloud_range=(-1, -40, -3, 70.4, 40, 1),
    voxel_size=(0.05, 0.05, 0.1),
    downsample=2,
    threshold=0.1,
    topk=100,
    score_threshold=None,
    nms_iou_thresholds=None,
):
    """Decode class-specific regression with a separate top-k per class."""
    if score_threshold is not None:
        threshold = score_threshold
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
                position_value = int(position.item())
                y, x = divmod(position_value, width)

                offset = predictions["reg"][b, class_id, :, y, x]
                z = predictions["height"][b, class_id, 0, y, x]
                dims = torch.exp(
                    predictions["dim"][b, class_id, :, y, x]
                )
                rotation = predictions["rot"][b, class_id, :, y, x]

                center_x = point_cloud_range[0] + (
                    x + float(offset[0].item())
                ) * voxel_size[0] * downsample
                center_y = point_cloud_range[1] + (
                    y + float(offset[1].item())
                ) * voxel_size[1] * downsample
                yaw = torch.atan2(rotation[0], rotation[1]).item()

                boxes.append([
                    center_x, center_y, float(z.item()),
                    *dims.tolist(), yaw, score_value, class_id,
                ])

        results.append(classwise_nms(
            boxes,
            iou_thresholds=nms_iou_thresholds,
            max_detections=300,
        ))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--split", default="testing")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/predictions"))
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-voxels", type=int, default=60000)
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available()
        else "cpu"
    )
    dataset = KittiDataset(
        args.root, split=args.split, load_labels=False, require_images=False
    )
    sample = dataset[args.index]
    voxelizer = Voxelizer(max_voxels=args.max_voxels)
    voxels, coordinates, counts = voxelizer(sample["points"])
    coordinates = np.column_stack([
        np.zeros(len(coordinates), dtype=np.int64), coordinates
    ])

    model = CenterPoint(num_classes=3).to(device)
    state = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    with torch.no_grad():
        predictions = model(
            torch.from_numpy(voxels).to(device),
            torch.from_numpy(coordinates).long().to(device),
            torch.from_numpy(counts).long().to(device),
            batch_size=1,
        )
    boxes = decode_predictions(
        predictions, threshold=args.threshold, topk=args.topk
    )[0]

    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / f"{sample['sample_id']}.txt"
    with output_path.open("w") as f:
        for box in boxes:
            x, y, z, length, width, height, yaw, score, cls = box
            f.write(
                f"{CLASSES[int(cls)]} {score:.4f} "
                f"{x:.3f} {y:.3f} {z:.3f} "
                f"{length:.3f} {width:.3f} {height:.3f} {yaw:.3f}\n"
            )
    print(f"Sample: {sample['sample_id']}")
    print(f"Detections: {len(boxes)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
