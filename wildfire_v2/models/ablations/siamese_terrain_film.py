"""Ablation A3: Siamese U-Net + Separate Terrain Encoder + FiLM Conditioning (NO Watershed Context).

Architecture (strictly matching `wst_ablation_plan.md`):
  - Single strictly shared-weight Siamese UNetEncoder on 9-ch pre-fire & 9-ch post-fire imagery.
  - Separate 5-channel terrain UNetEncoder ([elevation, slope, aspect_sin, aspect_cos, relative_elevation]).
  - Signed-difference temporal fusion (`concat_diff`: [F_pre, F_post, F_post - F_pre]) at all 5 scales.
  - Identity-initialized TerrainFiLMBlock (gamma = 1.0, beta = 0.0) at all 5 scales, reused verbatim
    from `wildfire_v2.models.wst_mtunet.model`.
  - Passes F_film directly into the UNetDecoder + 1-channel binary burned-area head (logits + sigmoid).

Explicitly excluded:
  - NO watershed-context module (`watershed_pool` omitted).
  - NO `tri_fusions` projection.
  - NO extra task heads.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, validate_base_filters
from wildfire_v2.models.siamese_unet.model import TemporalFusionBlock
from wildfire_v2.models.wst_mtunet.model import TerrainFiLMBlock


class SiameseTerrainFiLMUNet(nn.Module):
    """Ablation A3: Shared-weight Siamese U-Net + Terrain Encoder + FiLM (no watershed)."""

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

        # 1. Shared-weight Siamese temporal encoder (9 ch pre + 9 ch post)
        self.temporal_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )
        # 2. Separate 5-channel terrain encoder
        self.terrain_encoder = UNetEncoder(
            in_channels=self.terrain_channels,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        all_ch = list(self.temporal_encoder.stage_channels) + [self.temporal_encoder.bottleneck_channels]
        # 3. Signed temporal difference fusion at all 5 levels
        self.temp_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode=self.fusion_mode, norm=norm) for c in all_ch
        ])
        # 4. Identity-initialized terrain FiLM conditioning at all 5 levels (NO watershed!)
        self.film_blocks = nn.ModuleList([TerrainFiLMBlock(c) for c in all_ch])

        # 5. Standard U-Net decoder + 1-channel burned-area head
        self.decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)

    def forward(
        self,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        x_terrain: torch.Tensor,
        return_diagnostics: bool = False,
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

        skips_pre, bot_pre = self.temporal_encoder(x_pre)
        skips_post, bot_post = self.temporal_encoder(x_post)
        skips_ter, bot_ter = self.terrain_encoder(x_terrain)

        feats_pre = list(skips_pre) + [bot_pre]
        feats_post = list(skips_post) + [bot_post]
        feats_ter = list(skips_ter) + [bot_ter]

        film_levels = []
        g_means, g_stds, b_means, b_stds = [], [], [], []
        for l_idx in range(5):
            f_temp = self.temp_fusions[l_idx](feats_pre[l_idx], feats_post[l_idx])
            f_film, gamma, beta = self.film_blocks[l_idx](f_temp, feats_ter[l_idx])
            film_levels.append(f_film)
            if return_diagnostics:
                gd = gamma.detach()
                bd = beta.detach()
                g_means.append(gd.mean())
                g_stds.append(gd.std(unbiased=False))
                b_means.append(bd.mean())
                b_stds.append(bd.std(unbiased=False))

        dec_out = self.decoder(film_levels[4], film_levels[:4])
        burn_logits = self.burn_head(dec_out)
        out: Dict[str, torch.Tensor] = {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }
        if return_diagnostics:
            out["film_gamma_means"] = torch.stack(g_means)
            out["film_gamma_stds"] = torch.stack(g_stds)
            out["film_beta_means"] = torch.stack(b_means)
            out["film_beta_stds"] = torch.stack(b_stds)
        return out

    def get_config(self) -> Dict:
        return {
            "architecture": "SiameseTerrainFiLMUNet",
            "ablation_id": "A3",
            "in_channels_per_branch": self.in_channels_per_branch,
            "terrain_channels": self.terrain_channels,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "fusion_mode": self.fusion_mode,
            "shared_encoder_weights": True,
            "separate_terrain_encoder": True,
            "uses_film": True,
            "film_identity_init": True,
            "uses_watershed_context": False,
        }
