from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from .calibration import Calibration
from .kitti_labels import KittiObject, read_label_file


@dataclass(frozen=True)
class KittiFrame:
    sample_id: str
    points: np.ndarray
    calibration: Calibration
    objects: list[KittiObject]
    image_path: Path


class KittiDataset(Dataset):
    """Reader for the KITTI Object Detection directory structure.

    Expected folders under root/split:
      velodyne/, calib/, label_2/, image_2/

    `label_2` is optional for splits without labels. Point clouds are returned
    as float32 arrays with columns x, y, z, reflectance in Velodyne coordinates.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "training",
        indices: list[str] | None = None,
        load_labels: bool = True,
        require_images: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.split_dir = self.root / split
        self.load_labels = load_labels
        self.require_images = require_images

        # Only require folders needed for the requested operation.
        required = ["velodyne", "calib"]

        if self.require_images:
            required.append("image_2")

        if self.load_labels:
            required.append("label_2")

        missing = [
            name for name in required
            if not (self.split_dir / name).is_dir()
        ]

        if missing:
            raise FileNotFoundError(
                f"Missing KITTI folders under {self.split_dir}: "
                f"{', '.join(missing)}"
            )

        point_dir = self.split_dir / "velodyne"
        discovered = sorted(p.stem for p in point_dir.glob("*.bin"))

        self.sample_ids = (
            discovered
            if indices is None
            else [str(x).zfill(6) for x in indices]
        )

        if not self.sample_ids:
            raise RuntimeError(
                f"No .bin point clouds found in {point_dir}"
            )

        for sample_id in self.sample_ids:
            self._check_file("velodyne", sample_id, ".bin")
            self._check_file("calib", sample_id, ".txt")

            if self.load_labels:
                self._check_file("label_2", sample_id, ".txt")

            if self.require_images:
                image_dir = self.split_dir / "image_2"
                candidates = [
                    image_dir / f"{sample_id}.png",
                    image_dir / f"{sample_id}.jpg",
                ]

                if not any(p.is_file() for p in candidates):
                    raise FileNotFoundError(
                        f"No image found for sample {sample_id} "
                        f"in {image_dir}"
                    )

    def _check_file(self, folder: str, sample_id: str, suffix: str) -> None:
        path = self.split_dir / folder / f"{sample_id}{suffix}"
        if not path.is_file():
            raise FileNotFoundError(f"Missing KITTI file: {path}")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id = self.sample_ids[index]
        point_path = self.split_dir / "velodyne" / f"{sample_id}.bin"
        points = np.fromfile(point_path, dtype=np.float32)
        if points.size % 4 != 0:
            raise ValueError(
                f"{point_path} contains {points.size} floats; expected a multiple of 4"
            )
        points = points.reshape(-1, 4)

        calibration = Calibration.from_file(
            self.split_dir / "calib" / f"{sample_id}.txt"
        )
        objects = []
        if self.load_labels:
            objects = read_label_file(
                self.split_dir / "label_2" / f"{sample_id}.txt"
            )

        image_path = self.split_dir / "image_2" / f"{sample_id}.png"
        if not image_path.exists():
            image_path = self.split_dir / "image_2" / f"{sample_id}.jpg"

        return {
            "sample_id": sample_id,
            "points": points,
            "calibration": calibration,
            "objects": objects,
            "image_path": image_path if self.require_images else None,
        }
