import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer


def load_model(path, device):
    model = CenterPoint(num_classes=3).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint.get("model", checkpoint)),
    )
    model.load_state_dict(state)
    model.eval()
    return model


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    args = parser.parse_args()
    if args.samples <= 0 or args.warmup < 0:
        parser.error("--samples must be positive and --warmup non-negative")

    device = torch.device(args.device if args.device == "cpu" or
                          torch.cuda.is_available() else "cpu")
    dataset = KittiDataset(
        args.root, split="training", load_labels=False, require_images=False
    )
    model = load_model(args.checkpoint, device)
    voxelizer = Voxelizer(max_voxels=60000)

    voxel_times, forward_times, total_times = [], [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for i in range(min(args.samples + args.warmup, len(dataset))):
            sample = dataset[i]
            start = time.perf_counter()
            voxels, coords, counts = voxelizer(sample["points"])
            voxel_done = time.perf_counter()

            v = torch.as_tensor(np.asarray(voxels), dtype=torch.float32, device=device).unsqueeze(0)
            c = torch.as_tensor(np.asarray(coords), dtype=torch.long, device=device).unsqueeze(0)
            n = torch.as_tensor(np.asarray(counts), dtype=torch.int32, device=device).unsqueeze(0)

            sync(device)
            forward_start = time.perf_counter()
            model(v, c, n, batch_size=1)
            sync(device)
            end = time.perf_counter()

            if i >= args.warmup:
                voxel_times.append(voxel_done - start)
                forward_times.append(end - forward_start)
                total_times.append(end - start)

    def stats(values):
        return {
            "mean_ms": float(np.mean(values) * 1000),
            "median_ms": float(np.median(values) * 1000),
            "p95_ms": float(np.percentile(values, 95) * 1000),
        }

    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "voxel_limit": 60000,
        "samples": len(total_times),
        "voxelization": stats(voxel_times),
        "model_forward": stats(forward_times),
        "end_to_end": stats(total_times),
        "end_to_end_fps": float(1 / np.mean(total_times)),
        "gpu_peak_allocated_mb": (
            torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda" else None
        ),
        "gpu_peak_reserved_mb": (
            torch.cuda.max_memory_reserved(device) / 1024**2
            if device.type == "cuda" else None
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
