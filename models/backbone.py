from __future__ import annotations

import torch
import torch.nn as nn


class VoxelBackbone(nn.Module):
    """Scatter voxel features into a height-aware dense BEV feature map."""

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 64,
        grid_size=(1408, 1600, 40),
    ):
        super().__init__()

        self.grid_size = tuple(int(v) for v in grid_size)
        if len(self.grid_size) != 3 or any(v <= 0 for v in self.grid_size):
            raise ValueError("grid_size must contain positive (x, y, z) values")

        self.projection = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
        )

        self.out_channels = out_channels

    def forward(
        self,
        voxel_features: torch.Tensor,
        coordinates: torch.Tensor,
        batch_size: int | None = None,
    ) -> torch.Tensor:

        if voxel_features.ndim != 2:
            raise ValueError("voxel_features must have shape (M, C)")

        if coordinates.ndim != 2 or coordinates.shape[1] not in (3, 4):
            raise ValueError("coordinates must have shape (M, 3) or (M, 4)")

        if coordinates.shape[0] != voxel_features.shape[0]:
            raise ValueError("Feature and coordinate counts do not match")

        if voxel_features.shape[1] != self.projection[0].in_features:
            raise ValueError("Unexpected voxel feature dimension")

        if coordinates.shape[1] == 3:
            coordinates = torch.cat(
                [
                    coordinates.new_zeros((len(coordinates), 1)),
                    coordinates,
                ],
                dim=1,
            )

        if batch_size is None:
            batch_size = (
                int(coordinates[:, 0].max().item()) + 1
                if len(coordinates) else 1
            )

        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        gx, gy, gz = self.grid_size
        device = voxel_features.device

        bev_size = batch_size * gy * gx

        feature_sum = voxel_features.new_zeros(
            (bev_size, self.out_channels)
        )
        height_feature_sum = voxel_features.new_zeros(
            (bev_size, self.out_channels)
        )
        counts = voxel_features.new_zeros((bev_size, 1))
        height_counts = voxel_features.new_zeros((bev_size, 1))

        if len(voxel_features) > 0:
            coords = coordinates.to(device=device, dtype=torch.long)
            b, z, y, x = coords.unbind(dim=1)

            valid = (
                (b >= 0) & (b < batch_size)
                & (z >= 0) & (z < gz)
                & (y >= 0) & (y < gy)
                & (x >= 0) & (x < gx)
            )

            if valid.any():
                features = self.projection(voxel_features[valid])

                b = b[valid]
                z = z[valid]
                y = y[valid]
                x = x[valid]

                indices = b * (gy * gx) + y * gx + x

                # Ordinary mean aggregation across all occupied heights.
                feature_sum.index_add_(0, indices, features)
                counts.index_add_(
                    0, indices, features.new_ones((len(indices), 1))
                )

                # Height-weighted aggregation retains vertical information.
                height_weight = (
                    (z.to(features.dtype) + 1.0) / float(gz)
                ).unsqueeze(1)

                height_feature_sum.index_add_(
                    0, indices, features * height_weight
                )
                height_counts.index_add_(
                    0, indices, height_weight
                )

        mean_features = feature_sum / counts.clamp_min(1.0)
        height_features = (
            height_feature_sum / height_counts.clamp_min(1e-6)
        )

        # Preserve the original channel count and BEV dimensions.
        bev = 0.5 * (mean_features + height_features)

        return bev.view(
            batch_size, gy, gx, self.out_channels
        ).permute(0, 3, 1, 2).contiguous()
