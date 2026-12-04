from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _as_matrix(values: list[float], shape: tuple[int, int], key: str) -> np.ndarray:
    expected = shape[0] * shape[1]
    if len(values) != expected:
        raise ValueError(f"Calibration key {key} has {len(values)} values; expected {expected}")
    return np.asarray(values, dtype=np.float64).reshape(shape)


@dataclass(frozen=True)
class Calibration:
    """KITTI camera-2 and Velodyne calibration matrices."""

    P2: np.ndarray
    R0_rect: np.ndarray
    Tr_velo_to_cam: np.ndarray

    @classmethod
    def from_file(cls, path: str | Path) -> "Calibration":
        path = Path(path)
        entries: dict[str, list[float]] = {}
        for line in path.read_text().splitlines():
            if ":" not in line:
                continue
            key, raw = line.split(":", 1)
            try:
                entries[key.strip()] = [float(v) for v in raw.split()]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric calibration entry {key!r} in {path}") from exc

        required = ("P2", "R0_rect", "Tr_velo_to_cam")
        missing = [key for key in required if key not in entries]
        if missing:
            raise KeyError(f"Missing calibration keys in {path}: {', '.join(missing)}")

        return cls(
            P2=_as_matrix(entries["P2"], (3, 4), "P2"),
            R0_rect=_as_matrix(entries["R0_rect"], (3, 3), "R0_rect"),
            Tr_velo_to_cam=_as_matrix(entries["Tr_velo_to_cam"], (3, 4), "Tr_velo_to_cam"),
        )

    @property
    def T_velo_to_cam_rect(self) -> np.ndarray:
        """4x4 transform from Velodyne coordinates to rectified camera coordinates."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.R0_rect @ self.Tr_velo_to_cam[:, :3]
        transform[:3, 3] = self.R0_rect @ self.Tr_velo_to_cam[:, 3]
        return transform

    @property
    def T_cam_rect_to_velo(self) -> np.ndarray:
        return np.linalg.inv(self.T_velo_to_cam_rect)

    def lidar_to_camera(self, points: np.ndarray) -> np.ndarray:
        return self._transform_points(points, self.T_velo_to_cam_rect)

    def camera_to_lidar(self, points: np.ndarray) -> np.ndarray:
        return self._transform_points(points, self.T_cam_rect_to_velo)

    @staticmethod
    def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points with shape (N, 3), got {points.shape}")
        points_h = np.concatenate(
            [points.astype(np.float64, copy=False), np.ones((len(points), 1))], axis=1
        )
        return (points_h @ transform.T)[:, :3]

    def project_lidar_to_image(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project Velodyne points into image 2; returns pixels and positive-depth mask."""
        camera = self.lidar_to_camera(points)
        projected = camera @ self.P2[:, :3].T + self.P2[:, 3]
        depth = projected[:, 2]
        valid = depth > 0
        pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
        pixels[valid] = projected[valid, :2] / depth[valid, None]
        return pixels, valid
