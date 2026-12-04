from __future__ import annotations

import argparse
from pathlib import Path

from datasets.kitti_dataset import KittiDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect one KITTI Object Detection sample.")
    parser.add_argument("--root", type=Path, required=True, help="KITTI root containing training/")
    parser.add_argument("--split", default="training")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    dataset = KittiDataset(args.root, split=args.split)
    sample = dataset[args.index]
    print(f"Sample: {sample['sample_id']}")
    print(f"Points: {sample['points'].shape}, dtype={sample['points'].dtype}")
    print(f"Objects: {len(sample['objects'])}")
    print(f"Image: {sample['image_path']}")
    print("Calibration transform (Velodyne -> rectified camera):")
    print(sample["calibration"].T_velo_to_cam_rect)
    if sample["objects"]:
        print("First object:", sample["objects"][0])


if __name__ == "__main__":
    main()
