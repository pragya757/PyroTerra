"""Ablation A5-Lite (A5-v2): Simplified & Bounded WST-MTUNet.

Addresses the root causes identified in the A5 Overfitting & Model-Quality Diagnostic Audit
(`A5_overfitting_diagnostic/a5_overfitting_diagnostic_report.md`):
  A. Bounded FiLM conditioning:
       gamma = 1.0 + alpha * tanh(delta_gamma)  in [1 - alpha, 1 + alpha]  (default [0.5, 1.5])
       beta  = alpha * tanh(raw_beta)           in [-alpha, +alpha]        (default [-0.5, +0.5])
     with zero-initialized 1x1 projection preserving exact identity (gamma=1, beta=0) at init.
  B. Corrected watershed pooling input:
       pools clean Siamese temporal change features `f_temp` (NOT FiLM-distorted `f_film`),
       reusing `WatershedContextModule` verbatim (categorical int64 IDs, float rejected,
       exact integer gather, masked mean pooling & broadcast, safe empty-basin zero fallback).
  C. Residual gated watershed context:
       f_fused = f_film + sigmoid(g_ws_raw) * ws_proj(f_ws)
     with `g_ws_raw` initialized to -2.2 (gate = sigmoid(-2.2) ≈ 0.0998) so temporal features
     remain the primary pathway at initialization, watershed contribution is bounded in (0, 1),
     and gradients flow immediately on step 0 through both the gate and `ws_proj` (zero-input
     safe: ws_proj(0) = 0 bit-exact via bias=False Conv + GroupNorm + ReLU).
  D. Compact terrain encoder:
       `base_filters=16` (stage channels [16, 32, 64, 128], bottleneck 256) — cuts terrain
       encoder parameters by ~75% vs. A5's `base_filters=32` while keeping the Siamese
       temporal encoder & decoder at `base_filters=32`.

Does NOT modify original A5 (`wst_mtunet/model.py`), V2.4 blocks, or any A1–A6 files.
Outputs one-channel binary burned-area logits & sigmoid probabilities only (no extra heads).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, make_norm, validate_base_filters
from wildfire_v2.models.siamese_unet.model import TemporalFusionBlock
from wildfire_v2.models.wst_mtunet.model import WatershedContextModule

DEFAULT_FILM_ALPHA: float = 0.5
DEFAULT_WS_GATE_INIT_LOGIT: float = -2.2  # sigmoid(-2.2) ≈ 0.09975


class BoundedTerrainFiLMBlock(nn.Module):
    """Identity-initialized, tanh-bounded FiLM conditioning from compact terrain features.

    With `alpha = 0.5`:
      - gamma = 1.0 + alpha * tanh(delta_gamma)  in [0.5, 1.5]
      - beta  = alpha * tanh(raw_beta)           in [-0.5, 0.5]
    """

    def __init__(
        self,
        temp_channels: int,
        terrain_channels: int,
        alpha: float = DEFAULT_FILM_ALPHA,
    ) -> None:
        super().__init__()
        if alpha <= 0.0:
            raise ValueError(f"FiLM alpha must be positive, got {alpha}.")
        self.temp_channels = int(temp_channels)
        self.terrain_channels = int(terrain_channels)
        self.alpha = float(alpha)

        self.film_proj = nn.Conv2d(self.terrain_channels, self.temp_channels * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(
        self, f_temp: torch.Tensor, f_terrain: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if f_terrain.shape[-2:] != f_temp.shape[-2:]:
            f_terrain = F.interpolate(f_terrain, size=f_temp.shape[-2:], mode="bilinear", align_corners=False)
        params = self.film_proj(f_terrain)
        delta_gamma, raw_beta = params.chunk(2, dim=1)
        gamma = 1.0 + self.alpha * torch.tanh(delta_gamma)
        beta = self.alpha * torch.tanh(raw_beta)
        f_film = gamma * f_temp + beta
        return f_film, gamma, beta


class ResidualGatedWatershedFusion(nn.Module):
    """Residual gated fusion: `f_film + sigmoid(gate_logit) * ws_proj(f_ws)`.

    - Temporal/FiLM pathway (`f_film`) stays primary (coefficient fixed at 1.0).
    - Watershed branch is weighted by learnable bounded scalar gate `sigmoid(gate_logit)` in (0, 1),
      initialized to `sigmoid(-2.2) ≈ 0.0998` so it cannot dominate early training while still
      receiving immediate nonzero gradients on step 0.
    - `ws_proj` uses bias=False Conv1x1 -> GroupNorm -> ReLU, so empty/invalid zero context `f_ws=0`
      maps bit-exactly to `0` (`f_fused = f_film`).
    """

    def __init__(
        self,
        channels: int,
        norm: str = "group",
        gate_init_logit: float = DEFAULT_WS_GATE_INIT_LOGIT,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.gate_init_logit = float(gate_init_logit)
        self.ws_proj = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False),
            make_norm(norm, self.channels),
            nn.ReLU(inplace=False),
        )
        self.ws_gate_logit = nn.Parameter(torch.tensor(self.gate_init_logit, dtype=torch.float32))

    @property
    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.ws_gate_logit)

    def forward(self, f_film: torch.Tensor, f_ws_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gate_value
        f_fused = f_film + g * self.ws_proj(f_ws_ctx)
        return f_fused, g


class WSTMTUNetV2(nn.Module):
    """Ablation A5-Lite (A5-v2): Compact, Bounded, Residual-Gated WST-MTUNet."""

    def __init__(
        self,
        in_channels_per_branch: int = 9,
        terrain_channels: int = 5,
        base_filters: int = 32,
        terrain_base_filters: int = 16,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
        film_alpha: float = DEFAULT_FILM_ALPHA,
        ws_gate_init_logit: float = DEFAULT_WS_GATE_INIT_LOGIT,
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        tbf = validate_base_filters(terrain_base_filters)
        if film_alpha <= 0.0:
            raise ValueError(f"film_alpha must be positive, got {film_alpha}.")

        self.in_channels_per_branch = int(in_channels_per_branch)
        self.terrain_channels = int(terrain_channels)
        self.base_filters = bf
        self.terrain_base_filters = tbf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.film_alpha = float(film_alpha)
        self.ws_gate_init_logit = float(ws_gate_init_logit)

        # 1. Shared-weight Siamese temporal encoder (9 ch pre + 9 ch post, base_filters=32)
        self.temporal_encoder = UNetEncoder(
            in_channels=self.in_channels_per_branch,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )
        # 2. Compact 5-channel terrain encoder (base_filters=16 -> [16, 32, 64, 128, 256])
        self.terrain_encoder = UNetEncoder(
            in_channels=self.terrain_channels,
            base_filters=tbf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        temp_ch = list(self.temporal_encoder.stage_channels) + [self.temporal_encoder.bottleneck_channels]
        ter_ch = list(self.terrain_encoder.stage_channels) + [self.terrain_encoder.bottleneck_channels]

        # 3. Signed temporal difference fusion (`concat_diff`) at all 5 levels
        self.temp_fusions = nn.ModuleList([
            TemporalFusionBlock(c, fusion_mode="concat_diff", norm=norm) for c in temp_ch
        ])
        # 4. Bounded identity-initialized FiLM conditioning at all 5 levels
        self.film_blocks = nn.ModuleList([
            BoundedTerrainFiLMBlock(tc, rc, alpha=self.film_alpha)
            for tc, rc in zip(temp_ch, ter_ch)
        ])
        # 5. Categorical masked watershed pooling (reused verbatim; called on f_temp!)
        self.watershed_pool = WatershedContextModule()
        # 6. Residual gated watershed fusion at all 5 levels
        self.ws_fusions = nn.ModuleList([
            ResidualGatedWatershedFusion(tc, norm=norm, gate_init_logit=self.ws_gate_init_logit)
            for tc in temp_ch
        ])

        # 7. Standard U-Net decoder + 1-channel binary burned-area head (no extra heads)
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
                f"WSTMTUNetV2 requires matching x_pre/x_post shapes, got {tuple(x_pre.shape)} vs {tuple(x_post.shape)}."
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
        if watershed_ids.is_floating_point():
            raise ValueError(
                f"watershed_ids must be categorical integer tensor, got dtype={watershed_ids.dtype}. "
                "NEVER normalize watershed IDs or cast them to float."
            )

        # Shared-weight temporal encoding + compact terrain encoding
        skips_pre, bot_pre = self.temporal_encoder(x_pre)
        skips_post, bot_post = self.temporal_encoder(x_post)
        skips_ter, bot_ter = self.terrain_encoder(x_terrain)

        feats_pre = list(skips_pre) + [bot_pre]
        feats_post = list(skips_post) + [bot_post]
        feats_ter = list(skips_ter) + [bot_ter]

        fused_levels = []
        g_means, g_stds, b_means, b_stds, ws_gates = [], [], [], [], []
        for l_idx in range(5):
            f_temp = self.temp_fusions[l_idx](feats_pre[l_idx], feats_post[l_idx])
            f_film, gamma, beta = self.film_blocks[l_idx](f_temp, feats_ter[l_idx])
            # Pool CLEAN temporal features `f_temp`, NOT FiLM-distorted `f_film`!
            f_ws = self.watershed_pool(f_temp, watershed_ids, watershed_valid_mask)
            f_fused, ws_gate = self.ws_fusions[l_idx](f_film, f_ws)
            fused_levels.append(f_fused)

            if return_diagnostics:
                gd, bd = gamma.detach(), beta.detach()
                g_means.append(gd.mean())
                g_stds.append(gd.std(unbiased=False))
                b_means.append(bd.mean())
                b_stds.append(bd.std(unbiased=False))
                ws_gates.append(ws_gate.detach())

        dec_out = self.decoder(fused_levels[4], fused_levels[:4])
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
            out["ws_gates"] = torch.stack(ws_gates)
        return out

    def get_config(self) -> Dict:
        return {
            "architecture": "WSTMTUNetV2",
            "ablation_id": "A5_lite",
            "in_channels_per_branch": self.in_channels_per_branch,
            "terrain_channels": self.terrain_channels,
            "base_filters": self.base_filters,
            "terrain_base_filters": self.terrain_base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "shared_temporal_encoder": True,
            "film_bounded": True,
            "film_alpha": self.film_alpha,
            "film_gamma_range": [1.0 - self.film_alpha, 1.0 + self.film_alpha],
            "film_beta_range": [-self.film_alpha, self.film_alpha],
            "film_identity_init": True,
            "watershed_pools_tensor": "f_temp",
            "watershed_fusion": "residual_gated_sigmoid",
            "ws_gate_init_logit": self.ws_gate_init_logit,
            "ws_gate_init_value": float(torch.sigmoid(torch.tensor(self.ws_gate_init_logit)).item()),
            "watershed_pooling": "masked_mean_integer_ids_exact_gather",
            "hybas_id_normalized": False,
            "extra_prediction_heads": False,
        }
