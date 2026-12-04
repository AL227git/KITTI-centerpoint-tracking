from __future__ import annotations

import json
import numpy as np
from pathlib import Path


class Voxelizer:
    """Simple reference voxelizer for KITTI LiDAR point clouds.

    Input:
        points: float array with shape (N, 4): x, y, z, reflectance.

    Output:
        voxels:       (M, max_points, 4)
        coordinates:  (M, 3), in z, y, x order
        num_points:   (M,)
    """

    def __init__(
        self,
        voxel_size=(0.05, 0.05, 0.1),
        point_cloud_range=(-1.0, -40.0, -3.0, 70.4, 40.0, 1.0),
        max_points=5,
        max_voxels=60000,
    ):
        self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
        self.point_cloud_range = np.asarray(
            point_cloud_range, dtype=np.float32
        )
        self.max_points = int(max_points)
        self.max_voxels = int(max_voxels)

        if self.voxel_size.shape != (3,) or np.any(self.voxel_size <= 0):
            raise ValueError("voxel_size must contain three positive values")

        if self.point_cloud_range.shape != (6,):
            raise ValueError("point_cloud_range must contain six values")

        minimum = self.point_cloud_range[:3]
        maximum = self.point_cloud_range[3:]

        if np.any(maximum <= minimum):
            raise ValueError("Maximum range must be greater than minimum range")

        if self.max_points <= 0 or self.max_voxels <= 0:
            raise ValueError("max_points and max_voxels must be positive")

        self.grid_size = np.floor(
            (maximum - minimum) / self.voxel_size
        ).astype(np.int32)

    def __call__(self, points: np.ndarray):
        points = np.asarray(points, dtype=np.float32)

        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(
                f"Expected point array shape (N, 4), got {points.shape}"
            )

        if not np.isfinite(points).all():
            raise ValueError("Point cloud contains NaN or infinite values")

        minimum = self.point_cloud_range[:3]
        maximum = self.point_cloud_range[3:]

        xyz = points[:, :3]

        # Keep points inside the configured range.
        valid_mask = np.all(xyz >= minimum, axis=1)
        valid_mask &= np.all(xyz < maximum, axis=1)

        points = points[valid_mask]

        if len(points) == 0:
            return (
                np.zeros((0, self.max_points, 4), dtype=np.float32),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
            )

        # Convert metric coordinates into integer voxel coordinates (x, y, z).
        coords_xyz = np.floor(
            (points[:, :3] - minimum) / self.voxel_size
        ).astype(np.int32)

        # Find unique voxels, recording the first point that entered each voxel.
        # np.unique sorts coordinates, so we restore first-occurrence ordering
        # before applying the max_voxels limit.
        unique_coords, first_indices, inverse = np.unique(
            coords_xyz,
            axis=0,
            return_index=True,
            return_inverse=True,
        )

        voxel_order = np.argsort(first_indices, kind="stable")
        kept_old_indices = voxel_order[:self.max_voxels]
        unique_coords = unique_coords[kept_old_indices]

        # Remap original voxel indices to the retained voxel indices.
        old_to_new = np.full(len(first_indices), -1, dtype=np.int64)
        old_to_new[kept_old_indices] = np.arange(
            len(kept_old_indices), dtype=np.int64
        )

        mapped_voxel_indices = old_to_new[inverse]

        kept_voxel_count = len(kept_old_indices)

        voxels = np.zeros(
            (kept_voxel_count, self.max_points, 4),
            dtype=np.float32,
        )

        # Keep points belonging to retained voxels.
        valid = mapped_voxel_indices >= 0

        point_indices = np.flatnonzero(valid)
        voxel_indices = mapped_voxel_indices[valid]

        # Stable sorting preserves original point order within each voxel.
        order = np.argsort(voxel_indices, kind="stable")

        sorted_voxel_indices = voxel_indices[order]
        sorted_point_indices = point_indices[order]

        positions = np.arange(len(order))

        changes = np.r_[
            True,
            sorted_voxel_indices[1:] != sorted_voxel_indices[:-1]
        ]

        group_starts = np.maximum.accumulate(
            np.where(changes, positions, 0)
        )

        point_positions = positions - group_starts

        # Keep at most max_points per voxel.
        keep = point_positions < self.max_points

        selected_voxels = sorted_voxel_indices[keep]
        selected_points = sorted_point_indices[keep]
        selected_positions = point_positions[keep]

        voxels[selected_voxels, selected_positions] = points[selected_points]

        num_points = np.bincount(
            selected_voxels,
            minlength=kept_voxel_count,
        ).astype(np.int32)

        # Return coordinates in z, y, x order.
        coordinates_zyx = unique_coords[:, ::-1].copy()

        return voxels, coordinates_zyx, num_points


class CachedVoxelizer:
    def __init__(self, voxelizer, cache_dir):
        self.voxelizer = voxelizer
        self.max_points = voxelizer.max_points
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Record the voxelization settings used to create this cache.
        self.config = {
            "voxel_size": voxelizer.voxel_size.tolist(),
            "point_cloud_range": voxelizer.point_cloud_range.tolist(),
            "max_points": voxelizer.max_points,
            "max_voxels": voxelizer.max_voxels,
        }

        self.metadata_file = self.cache_dir / "voxelizer_config.json"

        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                cached_config = json.load(f)

            if cached_config != self.config:
                raise ValueError(
                    "Voxel cache settings do not match the current "
                    "voxelizer. Use a new cache directory."
                )
        else:
            existing_caches = list(self.cache_dir.glob("*.npz"))

            if existing_caches:
                raise ValueError(
                    "Cache files exist without voxelizer metadata. "
                    "Use a new, empty cache directory."
                )

            with open(self.metadata_file, "w") as f:
                json.dump(self.config, f, indent=2)

    def __call__(self, points, sample_id):
        cache_file = self.cache_dir / f"{sample_id}.npz"

        if cache_file.exists():
            with np.load(cache_file) as data:
                return (
                    data["voxels"].copy(),
                    data["coordinates"].copy(),
                    data["num_points"].copy(),
                )

        voxels, coordinates, num_points = self.voxelizer(points)

        np.savez_compressed(
            cache_file,
            voxels=voxels,
            coordinates=coordinates,
            num_points=num_points,
        )

        return voxels, coordinates, num_points
