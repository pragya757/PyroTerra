"""Ablation A6: Capacity-Matched Shared-Weight Siamese U-Net (NO Terrain, NO FiLM, NO Watershed).

Isolates pure model capacity from terrain and watershed conditioning:
  - Identical mathematical structure to A1 (`SiameseUNet`):
      * ONE strictly shared-weight 4-stage + bottleneck encoder (`ConvBlock` x 5, `Dropout2d(0.2)` at bottleneck)
      * Signed-difference temporal fusion (`concat_diff`: [F_pre, F_post, F_post - F_pre]) at all 5 scales
      * 4-stage bilinear-upsampling decoder (`DecoderStage` x 4)
      * 1-channel binary burned-area head (`Conv2d(c1, 1, kernel_size=1)` -> logits + sigmoid)
  - Does NOT modify `wildfire_v2/models/common/blocks.py` (`ALLOWED_BASE_FILTERS` stays untouched).
  - Reuses `ConvBlock`, `DecoderStage`, and `TemporalFusionBlock` verbatim.
  - Default stage channels: `(40, 80, 160, 328, 656)`
      * Exact `GroupNorm(num_groups=8)` at EVERY encoder, fusion, bottleneck, and decoder layer
        (identical normalization group count to A1's `(32, 64, 128, 256, 512)`).
      * Exact trainable parameter count: `14,518,513` (~14.52M), squarely inside `[14M, 15M]`
        (vs. A1 `8,900,865`, A3 `14,316,001` [+1.41%], A5 `15,365,537` [-5.51%]).
      * Also accepts uniform `base_filters` (with `stage_channels=None`) for equivalence testing
        (`base_filters=32` -> exact `8,900,865` params & bit-exact forward parity with A1 `SiameseUNet`).

Explicitly excluded:
  - NO terrain inputs or terrain encoder.
  - NO FiLM conditioning.
  - NO watershed context module.
  - NO additional prediction heads.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from wildfire_v2.models.common.blocks import ConvBlock, DecoderStage
from wildfire_v2.models.siamese_unet.model import ALLOWED_FUSION_MODES, TemporalFusionBlock

DEFAULT_A6_STAGE_CHANNELS: Tuple[int, int, int, int, int] = (40, 80, 160, 328, 656)


class _FlexibleUNetEncoder(nn.Module):
    """Four-stage + bottleneck U-Net encoder supporting arbitrary positive channel widths.

    Structurally identical to `wildfire_v2.models.common.blocks.UNetEncoder`
    (same attribute names: `enc1..enc4`, `pool`, `bottleneck`), without restricting
    widths to `(16, 24, 32)` so `blocks.py` remains unmodified.
    """

    def __init__(
        self,
        in_channels: int,
        all_channels: Tuple[int, int, int, int, int],
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(all_channels) != 5 or any(int(c) <= 0 for c in all_channels):
            raise ValueError(f"all_channels must contain 5 positive integers, got {all_channels!r}.")
        c1, c2, c3, c4, cb = (int(c) for c in all_channels)
        self.in_channels = int(in_channels)
        self.stage_channels: Tuple[int, int, int, int] = (c1, c2, c3, c4)
        self.bottleneck_channels: int = cb

        self.enc1 = ConvBlock(self.in_channels, c1, norm=norm)
        self.enc2 = ConvBlock(c1, c2, norm=norm)
        self.enc3 = ConvBlock(c2, c3, norm=norm)
        self.enc4 = ConvBlock(c3, c4, norm=norm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(c4, cb, norm=norm, dropout=bottleneck_dropout)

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


class _FlexibleUNetDecoder(nn.Module):
    """Four-stage bilinear-upsampling decoder mirroring `_FlexibleUNetEncoder`.

    Structurally identical to `wildfire_v2.models.common.blocks.UNetDecoder`
    (same attribute names: `dec4..dec1`, `out_channels`).
    """

    def __init__(self, all_channels: Tuple[int, int, int, int, int], norm: str = "group") -> None:
        super().__init__()
        c1, c2, c3, c4, cb = (int(c) for c in all_channels)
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


def _resolve_channels(
    stage_channels: Optional[Sequence[int]],
    base_filters: Optional[int],
) -> Tuple[int, int, int, int, int]:
    if stage_channels is not None and base_filters is not None:
        raise ValueError("Specify either stage_channels or base_filters, not both.")
    if stage_channels is not None:
        chs = tuple(int(c) for c in stage_channels)
        if len(chs) != 5 or any(c <= 0 for c in chs):
            raise ValueError(f"stage_channels must contain 5 positive ints, got {stage_channels!r}.")
        return chs  # type: ignore[return-value]
    if base_filters is not None:
        bf = int(base_filters)
        if bf <= 0:
            raise ValueError(f"base_filters must be positive, got {base_filters!r}.")
        return (bf, bf * 2, bf * 4, bf * 8, bf * 16)
    return DEFAULT_A6_STAGE_CHANNELS


class SiameseCapacityMatchedUNet(nn.Module):
    """Ablation A6: Widened Shared-Weight Siamese U-Net matching A3/A5 capacity (~14.52M params)."""

    def __init__(
        self,
        in_channels_per_branch: int = 9,
        stage_channels: Optional[Sequence[int]] = DEFAULT_A6_STAGE_CHANNELS,
        base_filters: Optional[int] = None,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
        fusion_mode: str = "concat_diff",
    ) -> None:
        super().__init__()
        fm = fusion_mode.lower()
        if fm not in ALLOWED_FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}. Expected one of {ALLOWED_FUSION_MODES}.")

        all_ch = _resolve_channels(stage_channels, base_filters)
        c1 = all_ch[0]

        self.in_channels_per_branch = int(in_channels_per_branch)
        self.all_channels: Tuple[int, int, int, int, int] = all_ch
        self.base_filters: Optional[int] = (
            c1 if all_ch == (c1, c1 * 2, c1 * 4, c1 * 8, c1 * 16) else None
        )
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.fusion_mode = fm

        # 1. SINGLE strictly shared-weight encoder module (NEVER duplicated)
        self.shared_encoder = _FlexibleUNetEncoder(
            in_channels=self.in_channels_per_branch,
            all_channels=all_ch,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        # 2. Signed-difference temporal fusion projections at all 4 skip levels + bottleneck
        self.skip_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode=self.fusion_mode, norm=norm)
            for c in self.shared_encoder.stage_channels
        ])
        self.bottleneck_fusion = TemporalFusionBlock(
            self.shared_encoder.bottleneck_channels, fusion_mode=self.fusion_mode, norm=norm
        )

        # 3. Standard bilinear U-Net decoder + 1-channel binary burned-area head
        self.decoder = _FlexibleUNetDecoder(all_channels=all_ch, norm=norm)
        self.burn_head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x_pre: torch.Tensor, x_post: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x_pre.shape != x_post.shape:
            raise ValueError(
                f"SiameseCapacityMatchedUNet requires identical x_pre and x_post shapes, "
                f"got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
            )
        if x_pre.ndim != 4 or x_pre.shape[1] != self.in_channels_per_branch:
            raise ValueError(
                f"SiameseCapacityMatchedUNet expects [B, {self.in_channels_per_branch}, H, W] per branch, "
                f"got {tuple(x_pre.shape)}."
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
            "architecture": "SiameseCapacityMatchedUNet",
            "ablation_id": "A6",
            "in_channels_per_branch": self.in_channels_per_branch,
            "stage_channels": list(self.all_channels),
            "base_filters": self.base_filters,
            "norm": self.norm,
            "group_norm_groups_per_stage": [
                next(g for g in range(min(8, c), 0, -1) if c % g == 0) for c in self.all_channels
            ],
            "bottleneck_dropout": self.bottleneck_dropout,
            "fusion_mode": self.fusion_mode,
            "shared_encoder_weights": True,
            "uses_terrain": False,
            "separate_terrain_encoder": False,
            "uses_film": False,
            "uses_terrain_concat": False,
            "uses_watershed_context": False,
            "extra_prediction_heads": False,
        }
