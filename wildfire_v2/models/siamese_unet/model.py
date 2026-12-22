"""V2.4 Model 2: Shared-Weight Siamese U-Net.

Independent temporal change-detection architecture taking separate pre-fire and
post-fire 9-channel Sentinel-2 inputs through ONE strictly shared UNetEncoder instance:
  - Primary fusion (`concat_diff`): Conv1x1 -> Norm -> ReLU on [F_pre, F_post, F_post - F_pre]
  - Ablation `concat`             : Conv1x1 -> Norm -> ReLU on [F_pre, F_post]
  - Ablation `abs_diff`           : Conv1x1 -> Norm -> ReLU on |F_post - F_pre|
  - Ablation `concat_abs_diff`    : Conv1x1 -> Norm -> ReLU on [F_pre, F_post, |F_post - F_pre|]
Outputs one-channel burned-area logits & sigmoid probabilities matching input (H, W).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, make_norm, validate_base_filters

ALLOWED_FUSION_MODES = ("concat_diff", "concat", "abs_diff", "concat_abs_diff")


class TemporalFusionBlock(nn.Module):
    """Per-scale 1x1 projection fusing Siamese pre-fire and post-fire features."""

    def __init__(self, channels: int, fusion_mode: str = "concat_diff", norm: str = "group") -> None:
        super().__init__()
        fm = fusion_mode.lower()
        if fm not in ALLOWED_FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}. Expected one of {ALLOWED_FUSION_MODES}.")
        self.fusion_mode = fm
        if fm in ("concat_diff", "concat_abs_diff"):
            in_ch = channels * 3
        elif fm == "concat":
            in_ch = channels * 2
        else:  # abs_diff
            in_ch = channels

        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=1, bias=False),
            make_norm(norm, channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, f_pre: torch.Tensor, f_post: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "concat_diff":
            fused_in = torch.cat([f_pre, f_post, f_post - f_pre], dim=1)
        elif self.fusion_mode == "concat":
            fused_in = torch.cat([f_pre, f_post], dim=1)
        elif self.fusion_mode == "abs_diff":
            fused_in = torch.abs(f_post - f_pre)
        else:  # concat_abs_diff
            fused_in = torch.cat([f_pre, f_post, torch.abs(f_post - f_pre)], dim=1)
        return self.proj(fused_in)


class SiameseUNet(nn.Module):
    """Siamese U-Net with ONE strictly shared encoder module called on pre and post inputs."""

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
        if fusion_mode.lower() not in ALLOWED_FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}. Expected one of {ALLOWED_FUSION_MODES}.")

        self.in_channels_per_branch = int(in_channels_per_branch)
        self.base_filters = bf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.fusion_mode = fusion_mode.lower()

        # SINGLE shared-weight encoder module (NEVER duplicated!)
        self.shared_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        # Temporal fusion projections at all 4 skip levels + bottleneck
        self.skip_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode=self.fusion_mode, norm=norm)
            for c in self.shared_encoder.stage_channels
        ])
        self.bottleneck_fusion = TemporalFusionBlock(
            self.shared_encoder.bottleneck_channels, fusion_mode=self.fusion_mode, norm=norm
        )

        self.decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)

    def forward(self, x_pre: torch.Tensor, x_post: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x_pre.shape != x_post.shape:
            raise ValueError(
                f"SiameseUNet requires identical x_pre and x_post shapes, got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
            )
        if x_pre.ndim != 4 or x_pre.shape[1] != self.in_channels_per_branch:
            raise ValueError(
                f"SiameseUNet expects [B, {self.in_channels_per_branch}, H, W] per branch, got {tuple(x_pre.shape)}."
            )

        # Strictly shared weights: exact same nn.Module executed on pre and post
        skips_pre, bot_pre = self.shared_encoder(x_pre)
        skips_post, bot_post = self.shared_encoder(x_post)

        fused_skips = [
            fusion(fp, fq) for fusion, fp, fq in zip(self.skip_fusions, skips_pre, skips_post)
        ]
        fused_bot = self.bottleneck_fusion(bot_pre, bot_post)

        dec_out = self.decoder(fused_bot, fused_skips)
        burn_logits = self.burn_head(dec_out)
        return {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }

    def get_config(self) -> Dict:
        return {
            "architecture": "SiameseUNet",
            "in_channels_per_branch": self.in_channels_per_branch,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "fusion_mode": self.fusion_mode,
            "shared_encoder_weights": True,
        }
