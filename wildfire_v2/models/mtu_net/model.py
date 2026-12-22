"""V2.4 Model 1: Multi-Task U-Net (MTU-Net).

Independent implementation supporting:
  - FLOGA configuration     : 18 channels (9 pre-fire + 9 post-fire), burned-area head ONLY.
  - burn2scar configuration : 9 post-fire channels, burned-area + 4-class scar-age heads.
    (Scar age is NOT burn severity; scar-age head is explicitly forbidden for FLOGA.)
  - Decoder ablations       : 'shared' decoder or 'dual' task-specific decoders (dual requires scar_age).
  - Architecture defaults   : 4-stage encoder [B, 2B, 4B, 8B], bottleneck 16B w/ Dropout2d(0.2),
                              GroupNorm, ReLU, bilinear upsampling, exact spatial size preservation.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from wildfire_v2.models.common.blocks import UNetDecoder, UNetEncoder, validate_base_filters


class MTUNet(nn.Module):
    """Multi-Task U-Net with explicit dataset-mode and decoder-mode safeguards."""

    def __init__(
        self,
        dataset_mode: str = "floga",
        base_filters: int = 32,
        norm: str = "group",
        bottleneck_dropout: float = 0.2,
        enable_scar_age: bool | None = None,
        decoder_mode: str = "shared",
        num_scar_age_classes: int = 4,
    ) -> None:
        super().__init__()
        bf = validate_base_filters(base_filters)
        dm = dataset_mode.lower()
        if dm == "floga":
            in_channels = 18
            if enable_scar_age is True:
                raise ValueError(
                    "Scar-age head MUST NOT be enabled for FLOGA (no independent scar-age labels exist)."
                )
            use_scar_age = False
        elif dm == "burn2scar":
            in_channels = 9
            use_scar_age = True if enable_scar_age is None else bool(enable_scar_age)
        else:
            raise ValueError(f"Unsupported dataset_mode={dataset_mode!r}. Expected 'floga' or 'burn2scar'.")

        dec_m = decoder_mode.lower()
        if dec_m not in ("shared", "dual"):
            raise ValueError(f"Unsupported decoder_mode={decoder_mode!r}. Expected 'shared' or 'dual'.")
        if dec_m == "dual" and not use_scar_age:
            raise ValueError(
                "decoder_mode='dual' requires enable_scar_age=True (burn2scar only). "
                "Do not instantiate dummy unused decoder branches."
            )

        self.dataset_mode = dm
        self.in_channels = in_channels
        self.base_filters = bf
        self.norm = norm
        self.bottleneck_dropout = float(bottleneck_dropout)
        self.enable_scar_age = use_scar_age
        self.decoder_mode = dec_m
        self.num_scar_age_classes = int(num_scar_age_classes)

        # Shared 4-stage encoder + bottleneck
        self.encoder = UNetEncoder(
            in_channels=in_channels,
            base_filters=bf,
            norm=norm,
            bottleneck_dropout=bottleneck_dropout,
        )

        # Decoder configuration (shared vs. dual task-specific ablation)
        self.burn_decoder = UNetDecoder(base_filters=bf, norm=norm)
        self.scar_age_decoder: UNetDecoder | None = (
            UNetDecoder(base_filters=bf, norm=norm) if (use_scar_age and dec_m == "dual") else None
        )

        # Output heads
        self.burn_head = nn.Conv2d(bf, 1, kernel_size=1)
        self.scar_age_head: nn.Conv2d | None = (
            nn.Conv2d(bf, self.num_scar_age_classes, kernel_size=1) if use_scar_age else None
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"MTUNet({self.dataset_mode}) expects [B, {self.in_channels}, H, W], got {tuple(x.shape)}."
            )
        skips, bottleneck = self.encoder(x)
        f_burn = self.burn_decoder(bottleneck, skips)
        burn_logits = self.burn_head(f_burn)
        out: Dict[str, torch.Tensor] = {
            "burn_logits": burn_logits,
            "burn_probs": torch.sigmoid(burn_logits),
        }

        if self.enable_scar_age and self.scar_age_head is not None:
            if self.decoder_mode == "dual":
                assert self.scar_age_decoder is not None
                f_age = self.scar_age_decoder(bottleneck, skips)
            else:
                f_age = f_burn
            scar_age_logits = self.scar_age_head(f_age)
            out["scar_age_logits"] = scar_age_logits
            out["scar_age_probs"] = torch.softmax(scar_age_logits, dim=1)

        return out

    def get_config(self) -> Dict:
        return {
            "architecture": "MTUNet",
            "dataset_mode": self.dataset_mode,
            "in_channels": self.in_channels,
            "base_filters": self.base_filters,
            "norm": self.norm,
            "bottleneck_dropout": self.bottleneck_dropout,
            "enable_scar_age": self.enable_scar_age,
            "decoder_mode": self.decoder_mode,
            "num_scar_age_classes": self.num_scar_age_classes if self.enable_scar_age else 0,
        }
