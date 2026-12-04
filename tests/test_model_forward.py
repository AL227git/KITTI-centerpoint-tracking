import torch
from models.centerpoint import CenterPoint


def test_centerpoint_forward():
    model = CenterPoint(
        num_classes=3,
        voxel_size=(1, 1, 1),
        point_cloud_range=(0, 0, 0, 8, 8, 4),
        voxel_channels=16,
        bev_channels=32,
        downsample=2,
    )
    voxels = torch.randn(3, 5, 4)
    coords = torch.tensor([
        [0, 0, 1, 1], [0, 1, 2, 2], [0, 2, 3, 3]
    ])
    counts = torch.tensor([5, 4, 3])

    output = model(voxels, coords, counts, batch_size=1)
    assert output["heatmap"].shape[:2] == (1, 3)
    assert output["reg"].shape[1] == 2
    assert output["height"].shape[1] == 1
    assert output["dim"].shape[1] == 3
    assert output["rot"].shape[1] == 2
    assert all(torch.isfinite(v).all() for v in output.values())


def test_centerpoint_backward():
    model = CenterPoint(
        voxel_size=(1, 1, 1),
        point_cloud_range=(0, 0, 0, 8, 8, 4),
        voxel_channels=16,
        bev_channels=32,
        downsample=2,
    )
    output = model(
        torch.randn(2, 5, 4),
        torch.tensor([[0, 0, 1, 1], [0, 1, 2, 2]]),
        torch.tensor([5, 4]),
        batch_size=1,
    )
    sum(v.mean() for v in output.values()).backward()
    assert any(p.grad is not None for p in model.parameters())
