"""Modular Multi-Task U-Net (MTU-Net) for Wildfire Impact Assessment.

Phase 6A — Architecture design & verification ONLY (NO training performed).
Strictly scoped to MTU-Net (NO Siamese U-Net, NO WST-MTUNet).

Scientifically supported tasks in this project:
  - "burn"     : Binary burned-area segmentation ([B, 1, H, W], sigmoid).
                 Supported by BOTH burn2scar and FLOGA.
  - "scar_age" : 4-class post-fire scar-age classification ([B, 4, H, W], softmax:
                 0=non-burn, 1=fresh 0-90d, 2=old 91-365d, 3=older >365d;
                 raw burn2scar codes 1=unused, 4=cloud, 5=shadow, 6=water, 255=nodata
                 are explicitly IGNORED with ignore_index=-100).
                 Supported by burn2scar EFFIS date metadata ONLY.
                 NOTE: scar_age is a temporal date class — NOT burn severity (CBI)
                 and NOT vegetation recovery!

Unsupported tasks (NO dummy output heads created):
  - "burn_severity"        (no independent field CBI GT)
  - "vegetation_impact"    (no independent field canopy/biomass loss GT)
  - "vegetation_recovery"  (no multi-year field recovery GT)
Passing any unsupported task raises ValueError.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_TASKS: Dict[str, Dict] = {
    "burn": {"out_channels": 1, "activation": "sigmoid"},
    "scar_age": {"out_channels": 4, "activation": "softmax"},
}

UNSUPPORTED_TASKS: Dict[str, str] = {
    "burn_severity": "No independent field CBI / severity GT; dNBR thresholding would be circular.",
    "vegetation_impact": "No independent field canopy/biomass loss GT; dNDVI would be circular.",
    "vegetation_recovery": "No multi-year field recovery GT; burn2scar old/older classes are date-age only.",
}


class ConvBlock(nn.Module):
    """Two consecutive Conv2d -> Norm -> ReLU layers with optional Dropout2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        norm: str = "batch",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        use_bias = norm == "none"
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=use_bias),
            _make_norm(norm, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, bias=use_bias),
            _make_norm(norm, out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _make_norm(norm: str, channels: int) -> nn.Module:
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    if norm == "group":
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm '{norm}'. Choose 'batch', 'group', or 'none'.")


class SharedEncoder(nn.Module):
    """Four-stage shared U-Net encoder producing skip features [e1, e2, e3, e4] and pooled map."""

    def __init__(
        self,
        in_channels: int,
        filters: Sequence[int] = (32, 64, 128, 256),
        norm: str = "batch",
    ) -> None:
        super().__init__()
        if len(filters) != 4:
            raise ValueError(f"SharedEncoder expects exactly 4 stages, got {len(filters)}.")
        self.stages = nn.ModuleList()
        self.pools = nn.ModuleList()
        c_prev = in_channels
        for c_out in filters:
            self.stages.append(ConvBlock(c_prev, c_out, norm=norm))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            c_prev = c_out
        self.out_filters = tuple(filters)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        skips: List[torch.Tensor] = []
        h = x
        for stage, pool in zip(self.stages, self.pools):
            feat = stage(h)
            skips.append(feat)
            h = pool(feat)
        return skips, h


class Bottleneck(nn.Module):
    """Deepest shared semantic representation block with optional spatial dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: str = "batch",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.block = ConvBlock(in_channels, out_channels, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TaskDecoder(nn.Module):
    """Independent four-stage U-Net decoder head for a single supervised task."""

    def __init__(
        self,
        bottleneck_channels: int,
        skip_filters: Sequence[int],
        out_channels: int,
        activation: str,
        norm: str = "batch",
        upsample_mode: str = "conv_transpose",
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()

        c_in = bottleneck_channels
        for c_skip in reversed(skip_filters):
            if upsample_mode == "conv_transpose":
                self.ups.append(nn.ConvTranspose2d(c_in, c_skip, kernel_size=2, stride=2))
            elif upsample_mode == "bilinear":
                self.ups.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                        nn.Conv2d(c_in, c_skip, kernel_size=1, bias=False),
                    )
                )
            else:
                raise ValueError(f"Unsupported upsample_mode '{upsample_mode}'.")
            self.convs.append(ConvBlock(c_skip * 2, c_skip, norm=norm))
            c_in = c_skip

        self.head = nn.Conv2d(c_in, out_channels, kernel_size=1)

    def forward(self, bottleneck_feat: torch.Tensor, skips: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bottleneck_feat
        for up, conv, skip in zip(self.ups, self.convs, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = conv(h)
        logits = self.head(h)
        if self.activation_name == "sigmoid":
            probs = torch.sigmoid(logits)
        elif self.activation_name == "softmax":
            probs = torch.softmax(logits, dim=1)
        else:
            probs = logits
        return logits, probs


class MultiTaskUNet(nn.Module):
    """Shared-encoder U-Net with task-specific decoder heads (NO dummy heads)."""

    def __init__(
        self,
        in_channels: int = 9,
        base_filters: int = 32,
        active_tasks: Sequence[str] = ("burn", "scar_age"),
        norm: str = "batch",
        dropout: float = 0.2,
        upsample_mode: str = "conv_transpose",
    ) -> None:
        super().__init__()
        if not active_tasks:
            raise ValueError("active_tasks must contain at least one supported task.")
        for t in active_tasks:
            if t in UNSUPPORTED_TASKS:
                raise ValueError(f"Task '{t}' is unsupported: {UNSUPPORTED_TASKS[t]}")
            if t not in SUPPORTED_TASKS:
                raise ValueError(f"Unknown task '{t}'. Supported: {sorted(SUPPORTED_TASKS)}")

        enc_filters = (base_filters, base_filters * 2, base_filters * 4, base_filters * 8)
        bn_filters = base_filters * 16

        self.in_channels = in_channels
        self.base_filters = base_filters
        self.active_tasks = tuple(active_tasks)

        self.encoder = SharedEncoder(in_channels=in_channels, filters=enc_filters, norm=norm)
        self.bottleneck = Bottleneck(enc_filters[-1], bn_filters, norm=norm, dropout=dropout)
        self.decoders = nn.ModuleDict()
        for t in self.active_tasks:
            spec = SUPPORTED_TASKS[t]
            self.decoders[t] = TaskDecoder(
                bottleneck_channels=bn_filters,
                skip_filters=enc_filters,
                out_channels=spec["out_channels"],
                activation=spec["activation"],
                norm=norm,
                upsample_mode=upsample_mode,
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        skips, pooled = self.encoder(x)
        bn = self.bottleneck(pooled)
        outputs: Dict[str, torch.Tensor] = {}
        for t in self.active_tasks:
            logits, probs = self.decoders[t](bn, skips)
            outputs[f"{t}_logits"] = logits
            outputs[f"{t}_prob"] = probs
        return outputs


class MaskedMultiTaskLoss(nn.Module):
    """Numerically hardened masked multi-task loss (Phase 6A.2).

    Strict scientific guarantees:
      - Excludes invalid/cloud/shadow/water/unused/nodata/label==2 pixels from loss.
      - Boolean-indexes valid pixels BEFORE both BCE/Dice and Cross-Entropy so NaN
        at ignored pixels can NEVER leak NaN gradients through log_softmax.
      - Empty-valid fallback uses nan_to_num(logits) * 0.0 so NaN logits still yield 0.0.
      - Skips Soft Dice on zero-positive burn batches (returns weighted BCE only).
      - Supports train-only burn_pos_weight and scar_age_class_weights.
      - Rejects unmapped raw mask values outside [0, C-1] in scar_age_loss.
    L_total = sum_t (lambda_t * L_t) over active supported tasks only.
    """

    def __init__(
        self,
        lambda_burn: float = 1.0,
        lambda_scar_age: float = 0.5,
        burn_pos_weight: float = 1.0,
        dice_weight: float = 0.5,
        scar_age_class_weights: Optional[Sequence[float] | torch.Tensor] = None,
        ignore_index: int = -100,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if burn_pos_weight <= 0.0:
            raise ValueError(f"burn_pos_weight must be > 0, got {burn_pos_weight}.")
        if not (0.0 <= dice_weight <= 1.0):
            raise ValueError(f"dice_weight must be in [0, 1], got {dice_weight}.")
        self.lambda_burn = float(lambda_burn)
        self.lambda_scar_age = float(lambda_scar_age)
        self.burn_pos_weight = float(burn_pos_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        self.eps = float(eps)

        if scar_age_class_weights is not None:
            cw = torch.as_tensor(scar_age_class_weights, dtype=torch.float32)
            if cw.ndim != 1 or not torch.all(torch.isfinite(cw)) or torch.any(cw <= 0.0):
                raise ValueError(f"Invalid scar_age_class_weights: {cw}.")
            self.register_buffer("scar_age_class_weights", cw)
        else:
            self.register_buffer("scar_age_class_weights", None)

    @staticmethod
    def _safe_zero_loss(logits: torch.Tensor) -> torch.Tensor:
        # Attached to autograd graph AND immune to NaN/Inf inside invalid logits
        return (torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()

    @staticmethod
    def _as_vm4(valid_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        if vm.ndim == 3:
            return vm.unsqueeze(1)
        if vm.ndim == 4 and vm.shape[1] == 1:
            return vm
        raise ValueError(f"valid_mask must be [B, H, W] or [B, 1, H, W], got {tuple(vm.shape)}.")

    @staticmethod
    def _as_vm3(valid_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        vm = valid_mask.to(device=device, dtype=torch.bool)
        if vm.ndim == 3:
            return vm
        if vm.ndim == 4 and vm.shape[1] == 1:
            return vm.squeeze(1)
        raise ValueError(f"valid_mask must be [B, H, W] or [B, 1, H, W], got {tuple(vm.shape)}.")

    def burn_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # logits, target: [B, 1, H, W]; valid_mask: [B, H, W] or [B, 1, H, W]
        if logits.shape != target.shape:
            raise ValueError(f"burn_loss shape mismatch: logits={tuple(logits.shape)}, target={tuple(target.shape)}.")
        m = self._as_vm4(valid_mask, logits.device)
        if m.shape != logits.shape:
            raise ValueError(f"burn_loss mask mismatch: mask={tuple(m.shape)}, logits={tuple(logits.shape)}.")
        if not torch.any(m):
            return self._safe_zero_loss(logits)

        l_v = logits[m]
        t_v = target.to(device=logits.device, dtype=logits.dtype)[m]
        pw = torch.tensor(self.burn_pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(l_v, t_v, pos_weight=pw)

        # Skip Soft Dice on zero-positive batches to avoid spurious ~0.5 penalty on true negatives
        if t_v.sum() <= 0.0:
            return bce

        p_v = torch.sigmoid(l_v)
        inter = (p_v * t_v).sum()
        dice = (2.0 * inter + self.eps) / (p_v.sum() + t_v.sum() + self.eps)
        return (1.0 - self.dice_weight) * bce + self.dice_weight * (1.0 - dice)

    def scar_age_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # logits: [B, C, H, W], target: [B, H, W] long (0..C-1 or ignore_index), valid_mask: [B, H, W] or [B, 1, H, W]
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError(
                f"scar_age_loss expects logits [B,C,H,W] & target [B,H,W]; "
                f"got {tuple(logits.shape)} and {tuple(target.shape)}."
            )
        t_long = target.to(device=logits.device, dtype=torch.long)
        vm3 = self._as_vm3(valid_mask, logits.device)
        if vm3.shape != t_long.shape or vm3.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
            raise ValueError(
                f"scar_age_loss shape mismatch: logits={tuple(logits.shape)}, "
                f"target={tuple(t_long.shape)}, mask={tuple(vm3.shape)}."
            )

        m = vm3 & (t_long != self.ignore_index)
        if not torch.any(m):
            return self._safe_zero_loss(logits)

        # Boolean-index valid pixels BEFORE cross-entropy so NaN on invalid pixels cannot contaminate grads
        l_v = logits.permute(0, 2, 3, 1)[m]  # [N_valid, C]
        t_v = t_long[m]                      # [N_valid]
        num_classes = logits.shape[1]
        if bool((t_v < 0).any()) or bool((t_v >= num_classes).any()):
            bad_min = int(t_v.detach().min().cpu())
            bad_max = int(t_v.detach().max().cpu())
            raise ValueError(
                f"scar_age_loss received unmapped target values outside [0, {num_classes - 1}] "
                f"(observed min={bad_min}, max={bad_max}). Map raw burn2scar codes before calling loss!"
            )

        cw = None
        if self.scar_age_class_weights is not None:
            if self.scar_age_class_weights.numel() != num_classes:
                raise ValueError(
                    f"scar_age_class_weights length {self.scar_age_class_weights.numel()} "
                    f"!= num_classes {num_classes}."
                )
            cw = self.scar_age_class_weights.to(device=logits.device, dtype=logits.dtype)
        return F.cross_entropy(l_v, t_v, weight=cw)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        total: Optional[torch.Tensor] = None
        losses: Dict[str, torch.Tensor] = {}

        if "burn_logits" in outputs and "burn" in targets:
            lb = self.burn_loss(outputs["burn_logits"], targets["burn"], valid_mask)
            losses["loss_burn"] = lb
            total = self.lambda_burn * lb

        if "scar_age_logits" in outputs and "scar_age" in targets:
            la = self.scar_age_loss(outputs["scar_age_logits"], targets["scar_age"], valid_mask)
            losses["loss_scar_age"] = la
            term = self.lambda_scar_age * la
            total = term if total is None else total + term

        if total is None:
            raise ValueError(
                f"No matching output/target tasks found. outputs={sorted(outputs)}, targets={sorted(targets)}."
            )

        losses["loss_total"] = total
        return losses


def build_from_config(config: dict, mode: Optional[str] = None) -> MultiTaskUNet:
    """Instantiate MultiTaskUNet cleanly from multi_task_unet_config.json."""
    if mode == "floga":
        tasks = config["active_tasks_floga_binary_mode"]
        in_ch = config["in_channels"] * 2  # pre [0..8] + post [9..17]
        spec = config.get("dataset_specs", {}).get("floga")
        if spec is not None and spec.get("in_channels") != in_ch:
            raise ValueError(
                f"FLOGA config in_channels mismatch: spec={spec.get('in_channels')} vs computed={in_ch}."
            )
    else:
        tasks = config["active_tasks_default_burn2scar_multitask"]
        in_ch = config["in_channels"]
        spec = config.get("dataset_specs", {}).get("burn2scar")
        if spec is not None and spec.get("in_channels") != in_ch:
            raise ValueError(
                f"burn2scar config in_channels mismatch: spec={spec.get('in_channels')} vs computed={in_ch}."
            )
    return MultiTaskUNet(
        in_channels=in_ch,
        base_filters=config["base_filters"],
        active_tasks=tasks,
        norm=config["norm"],
        dropout=config["dropout"],
        upsample_mode=config["upsample_mode"],
    )
