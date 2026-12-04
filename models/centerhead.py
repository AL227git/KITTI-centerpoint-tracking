from __future__ import annotations

import torch
import torch.nn as nn


class CenterHead(nn.Module):
    """Center-based 3D detector with class-specific box regression."""

    def __init__(
        self,
        in_channels: int = 128,
        num_classes: int = 3,
        hidden_channels: int = 64,
    ):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.num_classes = int(num_classes)

        def make_head(out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, hidden_channels,
                    kernel_size=3, padding=1, bias=False,
                ),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
            )

        self.heatmap_head = make_head(self.num_classes)
        self.reg_head = make_head(self.num_classes * 2)
        self.height_head = make_head(self.num_classes)
        self.dim_head = make_head(self.num_classes * 3)
        self.rot_head = make_head(self.num_classes * 2)

        nn.init.constant_(self.heatmap_head[-1].bias, -2.19)
        for head in (
            self.reg_head, self.height_head, self.dim_head, self.rot_head
        ):
            nn.init.zeros_(head[-1].bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, height, width = x.shape
        raw_reg = self.reg_head(x)
        raw_height = self.height_head(x)
        raw_dim = self.dim_head(x)
        raw_rot = self.rot_head(x)

        predictions = {
            "heatmap": self.heatmap_head(x),
            "reg": raw_reg.view(
                batch, self.num_classes, 2, height, width
            ),
            "height": raw_height.view(
                batch, self.num_classes, 1, height, width
            ),
            "dim": raw_dim.view(
                batch, self.num_classes, 3, height, width
            ),
            "rot": raw_rot.view(
                batch, self.num_classes, 2, height, width
            ),
        }
        for name, value in predictions.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(
                    f"NaN/Inf detected in CenterHead output: {name}"
                )
        return predictions
