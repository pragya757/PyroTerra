"""Ablation A2: Siamese U-Net + Direct Multi-Scale Terrain Concatenation.

Architecture (strictly matching `wst_ablation_plan.md`):
  - Single strictly shared-weight Siamese UNetEncoder on 9-ch pre-fire & 9-ch post-fire imagery.
  - Signed-difference temporal fusion (`concat_diff`: [F_pre, F_post, F_post - F_pre]) at all 5 scales.
  - Raw 5-channel terrain tensor [elevation, slope, aspect_sin, aspect_cos, relative_elevation]
    bilinearly resized to each of the 5 feature scales (no resizing at scale 0).
  - Direct concatenation [F_temp, terrain_l] -> Conv2d(C + 5, C, 1x1) -> GroupNorm -> ReLU at each scale.
  - Standard UNetDecoder + 1-channel binary burned-area head (logits + sigmoid).

Explicitly excluded (no extra complexity):
  - NO FiLM conditioning.
  - NO watershed-context module.
  - NO separate terrain encoder.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, make_norm, validate_base_filters
from wildfire_v2.models.siamese_unet.model import TemporalFusionBlock


class TerrainConcatProjection(nn.Module):
    """Per-scale direct concatenation of temporal features and resized terrain -> 1x1 proj."""

    def __init__(self, feat_channels: int, terrain_channels: int = 5, norm: str = "group") -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(feat_channels + terrain_channels, feat_channels, kernel_size=1, bias=False),
            make_norm(norm, feat_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, f_temp: torch.Tensor, x_terrain: torch.Tensor) -> torch.Tensor:
        if x_terrain.shape[-2:] != f_temp.shape[-2:]:
            ter_l = F.interpolate(
                x_terrain, size=f_temp.shape[-2:], mode="bilinear", align_corners=False
            )
        else:
            ter_l = x_terrain
        return self.proj(torch.cat([f_temp, ter_l], dim=1))


class SiameseTerrainConcatUNet(nn.Module):
    """Ablation A2: Shared-weight Siamese U-Net + direct multi-scale terrain concatenation."""

    def __init__(
        self,
        in_channels_per_branch: int = 9,
        terrain_channels: int = 5,
        base_filters: int = 32,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
        fusion_mode: str = "concat_diff",
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        self.in_channels_per_branch = int(in_channels_per_branch)
        self.terrain_channels = int(terrain_channels)
        self.base_filters = bf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.fusion_mode = fusion_mode.lower()

        # SINGLE strictly shared-weight Siamese temporal encoder
        self.shared_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        all_ch = list(self.shared_encoder.stage_channels) + [self.shared_encoder.bottleneck_channels]
        self.temp_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode=self.fusion_mode, norm=norm) for c in all_ch
        ])
        self.terrain_concats = nn.ModuleList([
            TerrainConcatProjection(c, terrain_channels=self.terrain_channels, norm=norm) for c in all_ch
        ])

        self.decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)

    def forward(
        self,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        x_terrain: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if x_pre.shape != x_post.shape:
            raise ValueError(
                f"Expected matching x_pre/x_post shapes, got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
            )
        if x_pre.ndim != 4 or x_pre.shape[1] != self.in_channels_per_branch:
            raise ValueError(
                f"Expected x_pre/x_post [B, {self.in_channels_per_branch}, H, W], got {tuple(x_pre.shape)}."
            )
        if x_terrain.ndim != 4 or x_terrain.shape[1] != self.terrain_channels:
            raise ValueError(
                f"Expected x_terrain [B, {self.terrain_channels}, H, W], got {tuple(x_terrain.shape)}."
            )
        if x_terrain.shape[-2:] != x_pre.shape[-2:] or x_terrain.shape[0] != x_pre.shape[0]:
            raise ValueError(
                f"x_terrain {tuple(x_terrain.shape)} must align with imagery {tuple(x_pre.shape)}."
            )

        skips_pre, bot_pre = self.shared_encoder(x_pre)
        skips_post, bot_post = self.shared_encoder(x_post)

        feats_pre = list(skips_pre) + [bot_pre]
        feats_post = list(skips_post) + [bot_post]

        fused_levels = []
        for l_idx in range(5):
            f_temp = self.temp_fusions[l_idx](feats_pre[l_idx], feats_post[l_idx])
            f_cat = self.terrain_concats[l_idx](f_temp, x_terrain)
            fused_levels.append(f_cat)

        dec_out = self.decoder(fused_levels[4], fused_levels[:4])
        burn_logits = self.burn_head(dec_out)
        return {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }

    def get_config(self) -> Dict:
        return {
            "architecture": "SiameseTerrainConcatUNet",
            "ablation_id": "A2",
            "in_channels_per_branch": self.in_channels_per_branch,
            "terrain_channels": self.terrain_channels,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "fusion_mode": self.fusion_mode,
            "shared_encoder_weights": True,
            "separate_terrain_encoder": False,
            "uses_film": False,
            "uses_watershed_context": False,
            "terrain_fusion": "direct_multiscale_bilinear_concat_1x1_gn_relu",
        }
