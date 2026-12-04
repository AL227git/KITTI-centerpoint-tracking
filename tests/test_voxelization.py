
import numpy as np

from models.voxelization import Voxelizer


def make_voxelizer():
    return Voxelizer(
        voxel_size=(1.0, 1.0, 1.0),
        point_cloud_range=(0, 0, 0, 4, 4, 4),
        max_points=2,
        max_voxels=10,
    )


def test_points_are_grouped_into_voxels():
    voxelizer = make_voxelizer()

    points = np.array([
        [0.1, 0.1, 0.1, 0.5],
        [0.2, 0.2, 0.2, 0.6],
        [1.1, 0.1, 0.1, 0.7],
    ], dtype=np.float32)

    voxels, coords, counts = voxelizer(points)

    assert voxels.shape == (2, 2, 4)
    assert coords.shape == (2, 3)
    assert sorted(counts.tolist()) == [1, 2]


def test_points_outside_range_are_removed():
    voxelizer = make_voxelizer()

    points = np.array([
        [0.1, 0.1, 0.1, 0.5],
        [5.0, 0.1, 0.1, 0.5],
    ], dtype=np.float32)

    voxels, coords, counts = voxelizer(points)

    assert len(voxels) == 1
    assert counts.tolist() == [1]


def test_voxel_has_maximum_point_limit():
    voxelizer = make_voxelizer()

    points = np.array([
        [0.1, 0.1, 0.1, 0.1],
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3],
    ], dtype=np.float32)

    voxels, coords, counts = voxelizer(points)

    assert len(voxels) == 1
    assert counts.tolist() == [2]


def test_empty_point_cloud():
    voxelizer = make_voxelizer()

    points = np.zeros((0, 4), dtype=np.float32)

    voxels, coords, counts = voxelizer(points)

    assert voxels.shape == (0, 2, 4)
    assert coords.shape == (0, 3)
    assert counts.shape == (0,)
