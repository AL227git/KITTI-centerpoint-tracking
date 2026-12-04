from __future__ import annotations

import torch
import torch.nn as nn

from .voxel_encoder import VoxelEncoder
from .backbone import VoxelBackbone
from .bev_backbone import BEVBackbone
from .centerhead_car_v3 import CenterHead


class CenterPoint(nn.Module):
    """Car V3 CenterPoint with original shared regression head."""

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

        self.voxel_size = tuple(voxel_size)
        self.point_cloud_range = tuple(point_cloud_range)
        self.downsample = downsample

        minimum = torch.tensor(point_cloud_range[:3])
        maximum = torch.tensor(point_cloud_range[3:])
        size = torch.tensor(voxel_size)

        grid_size = torch.floor(
            (maximum - minimum) / size
        ).int().tolist()

        self.voxel_encoder = VoxelEncoder(
            out_channels=voxel_channels,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
        )

        self.backbone = VoxelBackbone(
            in_channels=voxel_channels,
            out_channels=voxel_channels,
            grid_size=grid_size,
        )

        self.bev_backbone = BEVBackbone(
            in_channels=voxel_channels,
            out_channels=bev_channels,
            downsample=downsample,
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
