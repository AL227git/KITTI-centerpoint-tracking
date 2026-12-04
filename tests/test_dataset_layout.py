from pathlib import Path

import numpy as np

from datasets.kitti_dataset import KittiDataset


def test_dataset_reads_minimal_sample(tmp_path: Path):
    split = tmp_path / "training"
    for folder in ("velodyne", "calib", "label_2", "image_2"):
        (split / folder).mkdir(parents=True)

    np.array([1, 2, 3, 0.5], dtype=np.float32).tofile(split / "velodyne/000000.bin")
    (split / "calib/000000.txt").write_text(
        "P2: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
    )
    (split / "label_2/000000.txt").write_text(
        "Car 0 0 0 0 0 1 1 1.5 1.6 4 1 2 15 0\n"
    )
    (split / "image_2/000000.png").write_bytes(b"placeholder")

    dataset = KittiDataset(tmp_path)
    sample = dataset[0]
    assert sample["sample_id"] == "000000"
    assert sample["points"].shape == (1, 4)
    assert len(sample["objects"]) == 1
