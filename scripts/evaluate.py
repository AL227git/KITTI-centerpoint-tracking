from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from evaluation.split import get_validation_split
from evaluation.kitti_eval import KittiEvaluator, evaluate_kitti

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer
from scripts.inference import decode_predictions, CLASSES


def collate_fn(batch):
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--split", default="testing")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-voxels", type=int, default=60000)
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    # Load KITTI training data with ground-truth labels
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

    print(f"Validation samples: {len(val_dataset)}")

    voxelizer = Voxelizer(max_voxels=args.max_voxels)
    model = CenterPoint(num_classes=3).to(device)

    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=False
    )
    model.load_state_dict(
        checkpoint["model"] if "model" in checkpoint else checkpoint
    )
    model.eval()

    args.output.mkdir(parents=True, exist_ok=True)

    total_detections = 0
    all_scores = []
    all_predictions = {}

    with torch.no_grad():
        for start in range(0, len(val_dataset), args.batch_size):
            samples = [
                val_dataset[i]
                for i in range(start, min(start + args.batch_size, len(val_dataset)))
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
                c = torch.from_numpy(np.concatenate(coordinates)).long().to(device)
                n = torch.from_numpy(np.concatenate(counts)).to(device)
            else:
                v = torch.zeros(
                    (0, voxelizer.max_points, 4), device=device
                )
                c = torch.zeros((0, 4), dtype=torch.long, device=device)
                n = torch.zeros((0,), dtype=torch.long, device=device)

            predictions = model(
                v, c, n, batch_size=len(samples)
            )

            for i, sample in enumerate(samples):
                single = {
                    key: value[i:i + 1]
                    for key, value in predictions.items()
                }

                boxes = decode_predictions(
                    single,
                    threshold=args.threshold,
                    topk=args.topk,
                )[0]

                sample_id = str(sample["sample_id"])

                # Convert all prediction values to ordinary CPU floats
                boxes = [
                    [
                        float(v.detach().cpu().item()) if torch.is_tensor(v)
                        else float(v)
                        for v in box
                    ]
                    for box in boxes
                ]

                all_predictions[sample_id] = boxes

                path = args.output / f"{sample['sample_id']}.txt"

                with path.open("w") as f:
                    for box in boxes:
                        x, y, z, length, width, height, yaw, score, cls = box
                        f.write(
                            f"{CLASSES[int(cls)]} {score:.4f} "
                            f"{x:.3f} {y:.3f} {z:.3f} "
                            f"{length:.3f} {width:.3f} {height:.3f} "
                            f"{yaw:.3f}\n"
                        )

                total_detections += len(boxes)
                all_scores.extend(box[7] for box in boxes)

                print(
                    f"{sample['sample_id']}: "
                    f"{len(boxes)} detections"
                )

    print("\nEvaluation summary")
    print("------------------")
    print("Validation samples:", len(val_dataset))
    print("Total detections:", total_detections)
    print(
        "Mean confidence:",
        f"{np.mean(all_scores):.4f}" if all_scores else "N/A",
    )
    print("Results:", args.output)

    print("\nCalculating validation AP and mAP...")

    report = evaluate_kitti(
        dataset=val_dataset,
        predictions=all_predictions,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
