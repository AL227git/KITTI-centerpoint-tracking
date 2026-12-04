
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from .kitti_labels import KittiObject


class Compose:
    """Apply multiple point cloud transformations sequentially."""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, sample: dict) -> dict:
        for transform in self.transforms:
            sample = transform(sample)
        return sample

    def __repr__(self) -> str:
        return f"Compose({self.transforms})"


class PointCloudTransform:
    """Base class for point cloud transformations."""

    def __call__(self, sample: dict) -> dict:
        raise NotImplementedError


class PointCloudRangeFilter(PointCloudTransform):
    """
    Remove points outside the configured LiDAR range.

    point_cloud_range:
        [x_min, y_min, z_min, x_max, y_max, z_max]
    """

    def __init__(
        self,
        point_cloud_range: Sequence[float],
    ) -> None:
        if len(point_cloud_range) != 6:
            raise ValueError(
                "point_cloud_range must contain 6 values"
            )

        self.point_cloud_range = np.asarray(
            point_cloud_range,
            dtype=np.float32,
        )

        if np.any(
            self.point_cloud_range[:3]
            >= self.point_cloud_range[3:]
        ):
            raise ValueError(
                "Minimum range values must be smaller than maximum values"
            )

    def __call__(self, sample: dict) -> dict:
        points = np.asarray(sample["points"])

        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(
                f"Expected points with shape (N, 4), got {points.shape}"
            )

        xyz = points[:, :3]

        minimum = self.point_cloud_range[:3]
        maximum = self.point_cloud_range[3:]

        mask = np.all(
            (xyz >= minimum) & (xyz < maximum),
            axis=1,
        )

        result = dict(sample)
        result["points"] = points[mask]

        return result


class PointCloudShuffle(PointCloudTransform):
    """Randomly shuffle point cloud points."""

    def __init__(
        self,
        enabled: bool = True,
        seed: int | None = None,
    ) -> None:
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: dict) -> dict:
        if not self.enabled:
            return sample

        points = np.asarray(sample["points"])

        result = dict(sample)
        result["points"] = points[
            self.rng.permutation(len(points))
        ]

        return result


class RandomFlip(PointCloudTransform):
    """
    Randomly flip point clouds around the LiDAR Y-axis plane.

    A flip across the XZ plane changes:
        y -> -y

    It also updates the corresponding 3D object centers
    and heading angles.
    """

    def __init__(
        self,
        probability: float = 0.5,
        axis: str = "y",
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                "probability must be between 0 and 1"
            )

        if axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'")

        self.probability = probability
        self.axis = axis
        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: dict) -> dict:
        if self.rng.random() >= self.probability:
            return sample

        result = dict(sample)

        points = np.asarray(sample["points"]).copy()

        objects = list(sample.get("objects", []))

        if self.axis == "y":
            points[:, 1] *= -1.0

            updated_objects = []

            for obj in objects:
                x, y, z = obj.location_camera

                # This transform is performed in LiDAR
                # coordinates. Camera-coordinate labels
                # must be converted before augmentation.
                if sample.get("boxes_coordinate", "lidar") == "lidar":
                    updated_objects.append(
                        replace(
                            obj,
                            location_camera=(x, -y, z),
                            rotation_y=-obj.rotation_y,
                        )
                    )
                else:
                    updated_objects.append(obj)

            result["objects"] = updated_objects

        else:
            points[:, 0] *= -1.0

            updated_objects = []

            for obj in objects:
                x, y, z = obj.location_camera

                if sample.get("boxes_coordinate", "lidar") == "lidar":
                    updated_objects.append(
                        replace(
                            obj,
                            location_camera=(-x, y, z),
                            rotation_y=np.pi - obj.rotation_y,
                        )
                    )
                else:
                    updated_objects.append(obj)

            result["objects"] = updated_objects

        result["points"] = points

        return result


class RandomRotation(PointCloudTransform):
    """
    Random rotation around the LiDAR Z-axis.

    The same rotation is applied to points and object centers.

    Angles are specified in radians.
    """

    def __init__(
        self,
        rotation_range: Sequence[float] = (-0.785398, 0.785398),
        seed: int | None = None,
    ) -> None:
        if len(rotation_range) != 2:
            raise ValueError(
                "rotation_range must contain 2 values"
            )

        self.rotation_range = tuple(
            float(v) for v in rotation_range
        )

        if self.rotation_range[0] > self.rotation_range[1]:
            raise ValueError(
                "Invalid rotation range"
            )

        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: dict) -> dict:
        angle = self.rng.uniform(
            self.rotation_range[0],
            self.rotation_range[1],
        )

        c = np.cos(angle)
        s = np.sin(angle)

        rotation_matrix = np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        result = dict(sample)

        points = np.asarray(sample["points"]).copy()

        points[:, :3] = (
            points[:, :3] @ rotation_matrix.T
        )

        result["points"] = points

        objects = sample.get("objects")

        if objects is not None:
            updated_objects = []

            for obj in objects:
                if sample.get("boxes_coordinate", "lidar") != "lidar":
                    updated_objects.append(obj)
                    continue

                center = np.asarray(
                    obj.location_camera,
                    dtype=np.float32,
                )

                center = rotation_matrix @ center

                updated_objects.append(
                    replace(
                        obj,
                        location_camera=tuple(
                            float(v) for v in center
                        ),
                        rotation_y=float(
                            obj.rotation_y + angle
                        ),
                    )
                )

            result["objects"] = updated_objects

        result["rotation_angle"] = (
            sample.get("rotation_angle", 0.0) + angle
        )

        return result


class RandomScaling(PointCloudTransform):
    """Apply random uniform scaling to points and 3D boxes."""

    def __init__(
        self,
        scale_range: Sequence[float] = (0.95, 1.05),
        seed: int | None = None,
    ) -> None:
        if len(scale_range) != 2:
            raise ValueError(
                "scale_range must contain 2 values"
            )

        self.scale_range = tuple(
            float(v) for v in scale_range
        )

        if (
            self.scale_range[0] <= 0
            or self.scale_range[0] > self.scale_range[1]
        ):
            raise ValueError(
                "Scale range must contain positive increasing values"
            )

        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: dict) -> dict:
        scale = float(
            self.rng.uniform(
                self.scale_range[0],
                self.scale_range[1],
            )
        )

        result = dict(sample)

        points = np.asarray(sample["points"]).copy()

        points[:, :3] *= scale

        result["points"] = points

        objects = sample.get("objects")

        if objects is not None:
            updated_objects = []

            for obj in objects:
                if sample.get("boxes_coordinate", "lidar") != "lidar":
                    updated_objects.append(obj)
                    continue

                location = tuple(
                    float(v * scale)
                    for v in obj.location_camera
                )

                updated_objects.append(
                    replace(
                        obj,
                        location_camera=location,
                        height=obj.height * scale,
                        width=obj.width * scale,
                        length=obj.length * scale,
                    )
                )

            result["objects"] = updated_objects

        result["scale_factor"] = (
            sample.get("scale_factor", 1.0) * scale
        )

        return result


class RandomTranslation(PointCloudTransform):
    """Apply random XYZ translation to the point cloud and boxes."""

    def __init__(
        self,
        translation_std: Sequence[float] = (0.2, 0.2, 0.2),
        seed: int | None = None,
    ) -> None:
        if len(translation_std) != 3:
            raise ValueError(
                "translation_std must contain 3 values"
            )

        self.translation_std = np.asarray(
            translation_std,
            dtype=np.float32,
        )

        if np.any(self.translation_std < 0):
            raise ValueError(
                "translation_std values must be non-negative"
            )

        self.rng = np.random.default_rng(seed)

    def __call__(self, sample: dict) -> dict:
        translation = self.rng.normal(
            loc=0.0,
            scale=self.translation_std,
            size=3,
        ).astype(np.float32)

        result = dict(sample)

        points = np.asarray(sample["points"]).copy()

        points[:, :3] += translation

        result["points"] = points

        objects = sample.get("objects")

        if objects is not None:
            updated_objects = []

            for obj in objects:
                if sample.get("boxes_coordinate", "lidar") != "lidar":
                    updated_objects.append(obj)
                    continue

                location = np.asarray(
                    obj.location_camera,
                    dtype=np.float32,
                )

                location += translation

                updated_objects.append(
                    replace(
                        obj,
                        location_camera=tuple(
                            float(v) for v in location
                        ),
                    )
                )

            result["objects"] = updated_objects

        result["translation"] = (
            sample.get(
                "translation",
                np.zeros(3, dtype=np.float32),
            ) + translation
        )

        return result
