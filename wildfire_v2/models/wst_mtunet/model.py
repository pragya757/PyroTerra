"""V2.4 Model 3: Watershed & Terrain-Conditioned Multi-Temporal U-Net (WST-MTUNet).

Combines:
  1. Strictly shared-weight Siamese temporal encoder (9 channels pre + 9 channels post).
  2. Separate 5-channel terrain encoder ([elevation, slope, aspect_sin, aspect_cos, relative_elevation]).
  3. Temporal fusion [F_pre, F_post, F_post - F_pre] -> Conv1x1 -> Norm -> ReLU at all 5 levels.
  4. Terrain-conditioned FiLM modulation initialized EXACTLY to identity (gamma=1.0, beta=0.0)
     at every corresponding encoder level + bottleneck.
  5. Watershed-aware masked regional feature pooling using categorical integer HYBAS_IDs and
     binary watershed_valid_mask (nearest-neighbor downsampling so IDs are NEVER interpolated,
     floating-point IDs strictly REJECTED, and empty-watershed inputs safely fall back to zero context
     with zero NaNs).
  6. Learnable projection fusing [F_temp, F_film, F_watershed_ctx] -> Conv1x1 -> Norm -> ReLU.
  7. U-Net decoder and one-channel burned-area sigmoid output.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, make_norm, validate_base_filters
from wildfire_v2.models.siamese_unet.model import TemporalFusionBlock


class TerrainFiLMBlock(nn.Module):
    """Feature-wise Linear Modulation conditioned on aligned terrain features.

    Initialized to exact identity: gamma = 1.0, beta = 0.0 (zero-initialized 1x1 conv).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.film_proj = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(
        self, f_temp: torch.Tensor, f_terrain: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if f_terrain.shape[-2:] != f_temp.shape[-2:]:
            f_terrain = F.interpolate(f_terrain, size=f_temp.shape[-2:], mode="bilinear", align_corners=False)
        params = self.film_proj(f_terrain)
        gamma_raw, beta = params.chunk(2, dim=1)
        gamma = 1.0 + gamma_raw
        f_film = gamma * f_temp + beta
        return f_film, gamma, beta


class WatershedContextModule(nn.Module):
    """Masked per-watershed mean pooling & broadcast using integer categorical IDs.

    Guarantees:
      - Rejects floating-point watershed_ids (never treats IDs as continuous numbers).
      - Uses nearest-neighbor downsampling to preserve exact integer watershed labels.
      - Handles empty / all-invalid watershed masks safely by outputting zeros (no NaN/Inf).
      - Uses index_add_ + torch.unique for compatibility across CPU and Apple Silicon MPS.
    """

    def forward(
        self,
        feat: torch.Tensor,
        watershed_ids: torch.Tensor,
        watershed_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if watershed_ids.is_floating_point():
            raise ValueError(
                f"watershed_ids must be an integer categorical tensor, got dtype={watershed_ids.dtype}. "
                "NEVER normalize watershed IDs or cast them to float."
            )
        if watershed_ids.ndim == 4 and watershed_ids.shape[1] == 1:
            watershed_ids = watershed_ids.squeeze(1)
        if watershed_valid_mask.ndim == 4 and watershed_valid_mask.shape[1] == 1:
            watershed_valid_mask = watershed_valid_mask.squeeze(1)

        bsz, ch, h, w = feat.shape
        if watershed_ids.shape != watershed_valid_mask.shape:
            raise ValueError(
                f"watershed_ids shape {tuple(watershed_ids.shape)} must match "
                f"watershed_valid_mask shape {tuple(watershed_valid_mask.shape)}."
            )
        if watershed_ids.shape[0] != bsz:
            raise ValueError(
                f"Batch size mismatch: feat={bsz}, watershed_ids={watershed_ids.shape[0]}."
            )

        # Exact lossless nearest-neighbor downsampling via integer index-grid gather
        # (avoids int64/uint32 limitations of F.interpolate(nearest) across CPU/MPS builds).
        sh, sw = watershed_ids.shape[-2:]
        if (sh, sw) != (h, w):
            ry = torch.linspace(0, sh - 1, steps=h, device=feat.device).round().long()
            rx = torch.linspace(0, sw - 1, steps=w, device=feat.device).round().long()
            ids_l = watershed_ids[:, ry][:, :, rx]
            vm_l = watershed_valid_mask[:, ry][:, :, rx]
        else:
            ids_l = watershed_ids
            vm_l = watershed_valid_mask

        ctx = torch.zeros_like(feat)
        valid_bool = (vm_l > 0) & (ids_l > 0)

        for b in range(bsz):
            vb = valid_bool[b]
            if not bool(vb.any().item()):
                # Safe fallback: leave ctx[b] == 0 so model relies solely on temporal + terrain features
                continue
            ids_v = ids_l[b][vb].to(torch.int64)
            # [C, N_valid]
            fb = feat[b].permute(1, 2, 0)[vb].transpose(0, 1)
            uniq_ids, inv = torch.unique(ids_v, return_inverse=True)
            k = uniq_ids.numel()

            sum_ck = torch.zeros((ch, k), dtype=feat.dtype, device=feat.device)
            sum_ck.index_add_(1, inv, fb)
            cnt_k = torch.zeros((k,), dtype=feat.dtype, device=feat.device)
            cnt_k.index_add_(0, inv, torch.ones_like(inv, dtype=feat.dtype))
            mean_ck = sum_ck / cnt_k.clamp_min(1.0).unsqueeze(0)

            # Broadcast basin means back to each valid pixel inside that basin
            out_hwc = torch.zeros((h, w, ch), dtype=feat.dtype, device=feat.device)
            out_hwc[vb] = mean_ck.transpose(0, 1)[inv]
            ctx[b] = out_hwc.permute(2, 0, 1)

        return ctx


class TriContextFusion(nn.Module):
    """Learnable 1x1 projection fusing [F_temp, F_film, F_watershed_ctx]."""

    def __init__(self, channels: int, norm: str = "group") -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            make_norm(norm, channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, f_temp: torch.Tensor, f_film: torch.Tensor, f_ws_ctx: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([f_temp, f_film, f_ws_ctx], dim=1))


class WSTMTUNet(nn.Module):
    """Watershed & Terrain-Conditioned Multi-Temporal U-Net (WST-MTUNet)."""

    def __init__(
        self,
        in_channels_per_branch: int = 9,
        terrain_channels: int = 5,
        base_filters: int = 32,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        self.in_channels_per_branch = int(in_channels_per_branch)
        self.terrain_channels = int(terrain_channels)
        self.base_filters = bf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)

        # 1. Shared-weight Siamese temporal encoder (9 ch pre + 9 ch post)
        self.temporal_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )
        # 2. Separate 5-channel terrain encoder (elev, slope, aspect_sin, aspect_cos, rel_elev)
        self.terrain_encoder = UNetEncoder(
            in_channels=self.terrain_channels,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        all_ch = list(self.temporal_encoder.stage_channels) + [self.temporal_encoder.bottleneck_channels]
        # 3. Signed temporal difference fusion at all 5 levels
        self.temp_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode="concat_diff", norm=norm) for c in all_ch
        ])
        # 4. Identity-initialized terrain FiLM conditioning at all 5 levels
        self.film_blocks = nn.ModuleList([TerrainFiLMBlock(c) for c in all_ch])
        # 5. Categorical masked watershed pooling & broadcast
        self.watershed_pool = WatershedContextModule()
        # 6. Learnable projection fusing [F_temp, F_film, F_ws_ctx] at all 5 levels
        self.tri_fusions = nn.ModuleList([TriContextFusion(c, norm=norm) for c in all_ch])

        # 7. U-Net decoder + 1-channel burned-area head
        self.decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)

    def forward(
        self,
        x_pre: torch.Tensor,
        x_post: torch.Tensor,
        x_terrain: torch.Tensor,
        watershed_ids: torch.Tensor,
        watershed_valid_mask: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if x_pre.shape != x_post.shape:
            raise ValueError(
                f"WSTMTUNet requires matching x_pre/x_post shapes, got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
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
                f"x_terrain {tuple(x_terrain.shape)} must be spatially aligned with imagery {tuple(x_pre.shape)}."
            )

        # Shared-weight temporal encoding
        skips_pre, bot_pre = self.temporal_encoder(x_pre)
        skips_post, bot_post = self.temporal_encoder(x_post)
        # Separate terrain encoding
        skips_ter, bot_ter = self.terrain_encoder(x_terrain)

        feats_pre = list(skips_pre) + [bot_pre]
        feats_post = list(skips_post) + [bot_post]
        feats_ter = list(skips_ter) + [bot_ter]

        fused_levels = []
        diag_gamma_mean = []
        diag_beta_mean = []
        for l_idx in range(5):
            f_temp = self.temp_fusions[l_idx](feats_pre[l_idx], feats_post[l_idx])
            f_film, gamma, beta = self.film_blocks[l_idx](f_temp, feats_ter[l_idx])
            f_ws = self.watershed_pool(f_film, watershed_ids, watershed_valid_mask)
            f_fused = self.tri_fusions[l_idx](f_temp, f_film, f_ws)
            fused_levels.append(f_fused)
            if return_diagnostics:
                diag_gamma_mean.append(gamma.detach().mean())
                diag_beta_mean.append(beta.detach().mean())

        dec_out = self.decoder(fused_levels[4], fused_levels[:4])
        burn_logits = self.burn_head(dec_out)
        out: Dict[str, torch.Tensor] = {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }
        if return_diagnostics:
            out["film_gamma_means"] = torch.stack(diag_gamma_mean)
            out["film_beta_means"] = torch.stack(diag_beta_mean)
        return out

    def get_config(self) -> Dict:
        return {
            "architecture": "WSTMTUNet",
            "in_channels_per_branch": self.in_channels_per_branch,
            "terrain_channels": self.terrain_channels,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "shared_temporal_encoder": True,
            "film_identity_init": True,
            "watershed_pooling": "masked_mean_integer_ids_exact_gather",
            "hybas_id_normalized": False,
        }
