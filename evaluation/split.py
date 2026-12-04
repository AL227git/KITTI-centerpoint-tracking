from pathlib import Path

import torch
from torch.utils.data import Subset


def get_validation_split(
    dataset,
    split_file="outputs/evaluation/validation_indices.pt",
    seed=42,
):
    split_file = Path(split_file)
    split_file.parent.mkdir(parents=True, exist_ok=True)

    if split_file.exists():
        saved = torch.load(
            split_file,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(saved, dict):
            raise ValueError(
                "Old validation split format detected. "
                "Back up and regenerate validation_indices.pt."
            )

        if saved.get("sample_ids") != dataset.sample_ids:
            raise ValueError(
                "Dataset sample IDs or ordering changed. "
                "Cannot safely reuse validation split."
            )

        indices = [int(i) for i in saved["indices"]]

        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate validation indices.")

        if any(i < 0 or i >= len(dataset) for i in indices):
            raise ValueError("Validation indices outside dataset.")

        print(f"Loaded validation split: {len(indices)} samples")
        return Subset(dataset, indices)

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    indices = order[int(0.8 * len(dataset)):]

    torch.save(
        {
            "indices": indices,
            "sample_ids": dataset.sample_ids,
        },
        split_file,
    )

    print(f"Created validation split: {len(indices)} samples")
    print(f"Saved split: {split_file}")

    return Subset(dataset, indices)
