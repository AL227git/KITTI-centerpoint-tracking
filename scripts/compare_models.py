import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from models.voxelization import Voxelizer
from evaluation.kitti_eval import evaluate_kitti
from scripts.inference import decode_predictions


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


def get_validation(root, split_file):
    full = KittiDataset(
        root, split="training", load_labels=True, require_images=False
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)

    if split_file.exists():
        saved = torch.load(split_file, map_location="cpu", weights_only=True)
        if isinstance(saved, dict):
            if saved["sample_ids"] != full.sample_ids:
                raise ValueError("Dataset sample order changed.")
            indices = saved["indices"]
        else:
            indices = saved
    else:
        order = torch.randperm(
            len(full), generator=torch.Generator().manual_seed(42)
        ).tolist()
        indices = order[int(0.8 * len(full)):]
        torch.save(
            {"indices": indices, "sample_ids": full.sample_ids},
            split_file,
        )

    return Subset(full, indices)


def predict(model, dataset, voxelizer, device):
    predictions = {}
    with torch.inference_mode():
        for sample in dataset:
            voxels, coords, counts = voxelizer(sample["points"])
            v = torch.as_tensor(np.asarray(voxels), dtype=torch.float32,
                                device=device).unsqueeze(0)
            c = torch.as_tensor(
                np.asarray(coords), dtype=torch.long, device=device
            ).unsqueeze(0)

            n = torch.as_tensor(
                np.asarray(counts), dtype=torch.long, device=device
            ).unsqueeze(0)
            output = model(v, c, n, batch_size=1)
            output = output[0] if isinstance(output, (tuple, list)) else output
            predictions[str(sample["sample_id"])] = decode_predictions(
            output, threshold=0.2, topk=100
        )[0]
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--split-file", type=Path,
                        default=Path("results/baseline/validation_indices.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/experiments/model_comparison"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or
                          torch.cuda.is_available() else "cpu")
    dataset = get_validation(args.root, args.split_file)
    voxelizer = Voxelizer(max_voxels=60000)
    args.output.mkdir(parents=True, exist_ok=True)
    comparison = {}

    for checkpoint_path in args.checkpoints:
        path = Path(checkpoint_path)
        print(f"\nEvaluating: {path}")
        model = load_model(path, device)
        predictions = predict(model, dataset, voxelizer, device)
        report = evaluate_kitti(
            dataset,
            predictions,
            output_dir=args.output / path.stem,
        )
        comparison[path.stem] = report
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_file = args.output / "comparison.json"
    output_file.write_text(json.dumps(comparison, indent=2))
    print(f"\nComparison saved to {output_file}")


if __name__ == "__main__":
    main()
