from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


class BEVBackbone(nn.Module):
    """Residual BEV backbone with multi-scale feature fusion."""

    def __init__(
        self,
        in_channels: int = 64,
        out_channels: int = 128,
        num_blocks: int = 3,
        downsample: int = 2,
    ):
        super().__init__()

        if downsample not in (1, 2, 4):
            raise ValueError("downsample must be 1, 2, or 4")
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, stride=downsample,
                padding=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.ModuleList(
            [ResidualBlock(out_channels) for _ in range(num_blocks)]
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(
                out_channels * 2, out_channels,
                kernel_size=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)

        first = None
        last = None

        for index, block in enumerate(self.blocks):
            x = block(x)

            if index == 0:
                first = x

            last = x

        return self.fusion(torch.cat((first, last), dim=1))
