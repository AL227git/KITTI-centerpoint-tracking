import torch
from models.backbone import VoxelBackbone
from models.bev_backbone import BEVBackbone


def test_voxel_backbone_scatter_shape():
    model = VoxelBackbone(
        in_channels=16, out_channels=16, grid_size=(8, 6, 4)
    )
    features = torch.randn(3, 16)
    coords = torch.tensor([
        [0, 0, 1, 1], [0, 1, 2, 2], [0, 2, 3, 3]
    ])

    output = model(features, coords, batch_size=1)
    assert output.shape == (1, 16, 6, 8)
    assert torch.isfinite(output).all()


def test_bev_backbone_shape():
    model = BEVBackbone(
        in_channels=16, out_channels=32, num_blocks=2, downsample=2
    )
    output = model(torch.randn(2, 16, 32, 24))
    assert output.shape == (2, 32, 16, 12)


def test_bev_backbone_backward():
    model = BEVBackbone(in_channels=16, out_channels=32)
    x = torch.randn(1, 16, 16, 16, requires_grad=True)
    model(x).mean().backward()
    assert x.grad is not None
