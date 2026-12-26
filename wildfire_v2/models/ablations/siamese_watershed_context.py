"""Ablation A4: Siamese U-Net + HydroBASINS L12 Watershed Context (NO Terrain Encoder / FiLM / Concat).

Architecture (strictly matching `wst_ablation_plan.md`):
  - Single strictly shared-weight Siamese UNetEncoder on 9-ch pre-fire & 9-ch post-fire imagery.
  - Signed-difference temporal fusion (`concat_diff`: [F_pre, F_post, F_post - F_pre]) at all 5 scales.
  - Reuses WatershedContextModule verbatim from `wildfire_v2.models.wst_mtunet.model`:
      * Rejects floating-point watershed_ids (categorical int64 ONLY, never normalized).
      * Exact integer index-grid gather downsampling (never bilinearly interpolated).
      * Masked per-basin mean pooling & broadcast inside valid watershed mask.
      * Safe zero-context fallback for empty/invalid watershed regions (zero NaNs).
  - Lightweight 2-branch fusion [F_temp, F_ws_ctx] -> Conv2d(2*C, C, 1x1, bias=False) -> GroupNorm -> ReLU
    at all 5 scales (avoids unnecessary parameters; no dummy zero branch).
  - Standard UNetDecoder + 1-channel binary burned-area head (logits + sigmoid).

Explicitly excluded:
  - NO separate terrain encoder.
  - NO FiLM conditioning.
  - NO terrain feature concatenation.
  - NO extra task heads.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, make_norm, validate_base_filters
from wildfire_v2.models.siamese_unet.model import TemporalFusionBlock
from wildfire_v2.models.wst_mtunet.model import WatershedContextModule


class WatershedFusionBlock(nn.Module):
    """Lightweight 1x1 projection fusing [F_temp, F_watershed_ctx]."""

    def __init__(self, channels: int, norm: str = "group") -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            make_norm(norm, channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, f_temp: torch.Tensor, f_ws_ctx: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([f_temp, f_ws_ctx], dim=1))


class SiameseWatershedContextUNet(nn.Module):
    """Ablation A4: Shared-weight Siamese U-Net + Categorical HydroBASINS L12 Context (no terrain)."""

    def __init__(
        self,
        in_channels_per_branch: int = 9,
        base_filters: int = 32,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
        fusion_mode: str = "concat_diff",
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        self.in_channels_per_branch = int(in_channels_per_branch)
        self.base_filters = bf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.fusion_mode = fusion_mode.lower()

        # 1. Single strictly shared-weight Siamese temporal encoder (9 ch pre + 9 ch post)
        self.shared_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        all_ch = list(self.shared_encoder.stage_channels) + [self.shared_encoder.bottleneck_channels]
        # 2. Signed temporal difference fusion at all 5 levels
        self.temp_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode=self.fusion_mode, norm=norm) for c in all_ch
        ])
        # 3. Categorical masked watershed pooling & broadcast (reused verbatim from V2.4 WST-MTUNet)
        self.watershed_pool = WatershedContextModule()
        # 4. Lightweight 2-branch fusion [F_temp, F_ws_ctx] at all 5 levels
        self.ws_fusions = nn.ModuleList([WatershedFusionBlock(c, norm=norm) for c in all_ch])

        # 5. Standard U-Net decoder + 1-channel burned-area head
        self.decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)

    def forward(
        self,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        watershed_ids: torch.Tensor,
        watershed_valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if x_pre.shape != x_post.shape:
            raise ValueError(
                f"Expected matching x_pre/x_post shapes, got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
            )
        if x_pre.ndim != 4 or x_pre.shape[1] != self.in_channels_per_branch:
            raise ValueError(
                f"Expected x_pre/x_post [B, {self.in_channels_per_branch}, H, W], got {tuple(x_pre.shape)}."
            )
        if watershed_ids.is_floating_point():
            raise ValueError(
                f"watershed_ids must be categorical integer tensor, got dtype={watershed_ids.dtype}. "
                "NEVER normalize watershed IDs or cast them to float."
            )

        skips_pre, bot_pre = self.shared_encoder(x_pre)
        skips_post, bot_post = self.shared_encoder(x_post)

        feats_pre = list(skips_pre) + [bot_pre]
        feats_post = list(skips_post) + [bot_post]

        fused_levels = []
        for l_idx in range(5):
            f_temp = self.temp_fusions[l_idx](feats_pre[l_idx], feats_post[l_idx])
            f_ws = self.watershed_pool(f_temp, watershed_ids, watershed_valid_mask)
            fused_levels.append(self.ws_fusions[l_idx](f_temp, f_ws))

        dec_out = self.decoder(fused_levels[4], fused_levels[:4])
        burn_logits = self.burn_head(dec_out)
        return {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }

    def get_config(self) -> Dict:
        return {
            "architecture": "SiameseWatershedContextUNet",
            "ablation_id": "A4",
            "in_channels_per_branch": self.in_channels_per_branch,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "fusion_mode": self.fusion_mode,
            "shared_encoder_weights": True,
            "separate_terrain_encoder": False,
            "uses_film": False,
            "uses_terrain_concat": False,
            "uses_watershed_context": True,
            "watershed_pooling": "masked_mean_integer_ids_exact_gather",
            "hybas_id_normalized": False,
        }
