from __future__ import annotations

import torch
import torch.nn as nn


class VoxelEncoder(nn.Module):
    """Encode (M, T, 4) voxels into (M, C) features."""

    def __init__(
        self,
        out_channels: int = 64,
        voxel_size=(0.05, 0.05, 0.1),
        point_cloud_range=(-1.0, -40.0, -3.0, 70.4, 40.0, 1.0),
    ):
        super().__init__()

        self.register_buffer(
            "voxel_size",
            torch.tensor(voxel_size, dtype=torch.float32),
        )
        self.register_buffer(
            "point_cloud_min",
            torch.tensor(point_cloud_range[:3], dtype=torch.float32),
        )

        self.mlp = nn.Sequential(
            nn.Linear(10, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        voxels: torch.Tensor,
        coordinates: torch.Tensor,
        num_points: torch.Tensor,
    ) -> torch.Tensor:

        if voxels.ndim != 3 or voxels.shape[-1] != 4:
            raise ValueError("voxels must have shape (M, T, 4)")

        if coordinates.shape[0] != voxels.shape[0]:
            raise ValueError("Voxel and coordinate counts do not match")

        if num_points.shape[0] != voxels.shape[0]:
            raise ValueError("num_points must have shape (M,)")

        if voxels.shape[0] == 0:
            return voxels.new_zeros((0, self.mlp[0].out_features))

        device = voxels.device
        voxel_size = self.voxel_size.to(device)
        point_min = self.point_cloud_min.to(device)

        xyz = voxels[..., :3]

        counts = num_points.to(device).clamp(min=1)
        mask = (
            torch.arange(voxels.shape[1], device=device)[None, :]
            < counts[:, None]
        )

        mean = (
            xyz * mask.unsqueeze(-1)
        ).sum(dim=1, keepdim=True) / counts[:, None, None]

        cluster_offset = xyz - mean

        # Coordinates use z, y, x ordering.
        coords_xyz = coordinates[:, -3:].to(
            device=device,
            dtype=voxels.dtype,
        )[:, [2, 1, 0]]

        voxel_center = (
            point_min
            + (coords_xyz + 0.5) * voxel_size
        )

        center_offset = xyz - voxel_center.unsqueeze(1)

        features = torch.cat(
            [
                voxels,
                cluster_offset,
                center_offset,
            ],
            dim=-1,
        )

        features = self.mlp(features)

        features = features.masked_fill(
            ~mask.unsqueeze(-1),
            -1e4,
        )

        return features.max(dim=1).values
