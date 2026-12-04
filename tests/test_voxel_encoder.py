import torch
from models.voxel_encoder import VoxelEncoder


def test_voxel_encoder_output_shape():
    model = VoxelEncoder(out_channels=32)
    voxels = torch.randn(4, 5, 4)
    coords = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 2, 2], [2, 3, 3]])
    counts = torch.tensor([5, 3, 4, 2])

    output = model(voxels, coords, counts)
    assert output.shape == (4, 32)
    assert torch.isfinite(output).all()


def test_voxel_encoder_empty_input():
    model = VoxelEncoder(out_channels=16)
    output = model(
        torch.empty(0, 5, 4),
        torch.empty(0, 3, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
    )
    assert output.shape == (0, 16)


def test_voxel_encoder_backward():
    model = VoxelEncoder(out_channels=16)
    voxels = torch.randn(2, 5, 4, requires_grad=True)
    coords = torch.tensor([[0, 1, 1], [1, 2, 2]])
    counts = torch.tensor([5, 4])

    model(voxels, coords, counts).sum().backward()
    assert voxels.grad is not None
