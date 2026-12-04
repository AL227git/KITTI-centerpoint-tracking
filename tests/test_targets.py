import numpy as np
import torch
from types import SimpleNamespace
from training.targets import build_targets


class FakeCalibration:
    def camera_to_lidar(self, points):
        return np.asarray(points, dtype=np.float32)


class FakeModel:
    voxel_size = (1.0, 1.0, 1.0)
    point_cloud_range = (0, 0, 0, 8, 8, 4)
    downsample = 1


def test_build_targets_shapes_and_values():
    obj = SimpleNamespace(
        name="Car", height=1.5, width=1.8, length=4.0,
        location_camera=(3.0, 2.0, 2.0), rotation_y=0.0
    )
    sample = {"calibration": FakeCalibration(), "objects": [obj]}

    targets = build_targets(
        [sample], (8, 8), torch.device("cpu"), FakeModel()
    )

    assert targets["heatmap"].shape == (1, 3, 8, 8)
    assert targets["reg"].shape == (1, 2, 8, 8)
    assert targets["height"].shape == (1, 1, 8, 8)
    assert targets["dim"].shape == (1, 3, 8, 8)
    assert targets["rot"].shape == (1, 2, 8, 8)
    assert targets["mask"].sum() == 1
    assert targets["heatmap"].max() == 1


def test_build_targets_ignores_unknown_class():
    obj = SimpleNamespace(
        name="Truck", height=2, width=2, length=5,
        location_camera=(3, 2, 2), rotation_y=0
    )
    targets = build_targets(
        [{"calibration": FakeCalibration(), "objects": [obj]}],
        (8, 8), torch.device("cpu"), FakeModel()
    )
    assert targets["mask"].sum() == 0
    assert targets["heatmap"].sum() == 0


def test_build_targets_empty_sample():
    targets = build_targets(
        [{"calibration": FakeCalibration(), "objects": []}],
        (8, 8), torch.device("cpu"), FakeModel()
    )
    assert targets["mask"].sum() == 0
