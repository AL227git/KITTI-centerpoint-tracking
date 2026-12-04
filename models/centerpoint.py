from __future__ import annotations

import torch
import torch.nn as nn

from .voxel_encoder import VoxelEncoder
from .backbone import VoxelBackbone
from .bev_backbone import BEVBackbone
from .centerhead import CenterHead


class CenterPoint(nn.Module):
    """CenterPoint-style KITTI detector."""

    def __init__(
        self,
        num_classes: int = 3,
        voxel_size=(0.05, 0.05, 0.1),
        point_cloud_range=(-1.0, -40.0, -3.0, 70.4, 40.0, 1.0),
        voxel_channels: int = 64,
        bev_channels: int = 128,
        downsample: int = 2,
    ):
        super().__init__()

        if num_classes < 1:
            raise ValueError("num_classes must be positive")

        if len(voxel_size) != 3 or any(v <= 0 for v in voxel_size):
            raise ValueError("voxel_size must contain three positive values")

        if len(point_cloud_range) != 6:
            raise ValueError("point_cloud_range must contain six values")

        if any(
            point_cloud_range[i + 3] <= point_cloud_range[i]
            for i in range(3)
        ):
            raise ValueError("Invalid point_cloud_range")

        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(
            float(v) for v in point_cloud_range
        )
        self.downsample = int(downsample)

        minimum = torch.tensor(self.point_cloud_range[:3])
        maximum = torch.tensor(self.point_cloud_range[3:])
        size = torch.tensor(self.voxel_size)

        grid_size = torch.floor((maximum - minimum) / size).int().tolist()

        self.grid_size = tuple(grid_size)

        self.voxel_encoder = VoxelEncoder(
            out_channels=voxel_channels,
            voxel_size=self.voxel_size,
            point_cloud_range=self.point_cloud_range,
        )

        self.backbone = VoxelBackbone(
            in_channels=voxel_channels,
            out_channels=voxel_channels,
            grid_size=self.grid_size,
        )

        self.bev_backbone = BEVBackbone(
            in_channels=voxel_channels,
            out_channels=bev_channels,
            downsample=self.downsample,
        )

        self.center_head = CenterHead(
            in_channels=bev_channels,
            num_classes=num_classes,
        )

    def forward(
        self,
        voxels: torch.Tensor,
        coordinates: torch.Tensor,
        num_points: torch.Tensor,
        batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:

        voxel_features = self.voxel_encoder(
            voxels, coordinates, num_points
        )

        bev = self.backbone(
            voxel_features, coordinates, batch_size
        )

        features = self.bev_backbone(bev)

        return self.center_head(features)
