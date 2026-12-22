"""Shared clean-room PyTorch building blocks for V2.4 wildfire segmentation models.

These utilities prevent boilerplate duplication while keeping MTU-Net, Siamese U-Net,
and WST-MTUNet strictly separate, independently instantiated architectures.

Defaults (per V2.4 specification):
  - Normalization: GroupNorm (largest divisor <= 8 of channel count)
  - Activation   : ReLU (inplace=False for autograd safety across shared branches)
  - Upsampling   : Bilinear interpolation matched exactly to skip spatial size (supports odd H/W)
  - Bottleneck   : Dropout2d(0.2)
  - Base filters : 16, 24, or 32 (4 encoder stages: [B, 2B, 4B, 8B], bottleneck: 16B)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ALLOWED_BASE_FILTERS: Tuple[int, ...] = (16, 24, 32)


def validate_base_filters(base_filters: int) -> int:
    bf = int(base_filters)
    if bf not in ALLOWED_BASE_FILTERS:
        raise ValueError(f"base_filters must be one of {ALLOWED_BASE_FILTERS}, got {base_filters}.")
    return bf


def make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Choose the largest group count <= max_groups that evenly divides num_channels."""
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return nn.GroupNorm(num_groups=g, num_channels=num_channels)
    return nn.GroupNorm(num_groups=1, num_channels=num_channels)


def make_norm(norm_type: str, num_channels: int) -> nn.Module:
    nt = norm_type.lower()
    if nt == "group":
        return make_group_norm(num_channels, max_groups=8)
    if nt == "batch":
        return nn.BatchNorm2d(num_channels)
    raise ValueError(f"Unsupported norm_type={norm_type!r}. Expected 'group' or 'batch'.")


class ConvBlock(nn.Module):
    """Two-layer 3x3 convolution block: Conv -> Norm -> ReLU -> Conv -> Norm -> ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str = "group",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_norm(norm, out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_norm(norm, out_channels),
            nn.ReLU(inplace=False),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=float(dropout)))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetEncoder(nn.Module):
    """Four-stage U-Net encoder producing [B, 2B, 4B, 8B] skips and 16B bottleneck."""

    def __init__(
        self,
        in_channels: int,
        base_filters: int = 32,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        self.in_channels = int(in_channels)
        self.base_filters = bf
        self.stage_channels = (bf, bf * 2, bf * 4, bf * 8)
        self.bottleneck_channels = bf * 16

        c1, c2, c3, c4 = self.stage_channels
        self.enc1 = ConvBlock(in_channels, c1, norm=norm)
        self.enc2 = ConvBlock(c1, c2, norm=norm)
        self.enc3 = ConvBlock(c2, c3, norm=norm)
        self.enc4 = ConvBlock(c3, c4, norm=norm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(c4, self.bottleneck_channels, norm=norm, dropout=bottleneck_dropout)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input [B, {self.in_channels}, H, W], got shape {tuple(x.shape)}."
            )
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        return [e1, e2, e3, e4], b


class DecoderStage(nn.Module):
    """Bilinear upsample to exact skip spatial size, concatenate, and apply ConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm: str = "group",
    ) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels, norm=norm)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([up, skip], dim=1))


class UNetDecoder(nn.Module):
    """Four-stage U-Net decoder mirroring UNetEncoder channels back to base_filters."""

    def __init__(self, base_filters: int = 32, norm: str = "group") -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        c1, c2, c3, c4 = bf, bf * 2, bf * 4, bf * 8
        cb = bf * 16
        self.dec4 = DecoderStage(cb, c4, c4, norm=norm)
        self.dec3 = DecoderStage(c4, c3, c3, norm=norm)
        self.dec2 = DecoderStage(c3, c2, c2, norm=norm)
        self.dec1 = DecoderStage(c2, c1, c1, norm=norm)
        self.out_channels = c1

    def forward(self, bottleneck: torch.Tensor, skips: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(skips) != 4:
            raise ValueError(f"Expected 4 encoder skip tensors, got {len(skips)}.")
        e1, e2, e3, e4 = skips
        d4 = self.dec4(bottleneck, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return d1


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def assert_no_shared_parameters(*models: nn.Module) -> None:
    """Verify distinct model instances do NOT share any parameter tensors or storage."""
    seen_ids: Dict[int, int] = {}
    for mi, m in enumerate(models):
        for p in m.parameters():
            pid = id(p)
            if pid in seen_ids:
                raise AssertionError(
                    f"Parameter object unexpectedly shared between model {seen_ids[pid]} and model {mi}."
                )
            seen_ids[pid] = mi
