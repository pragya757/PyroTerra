"""Phase 6A architecture verification ONLY (synthetic tensors, NO training, NO optimizer)."""

from pathlib import Path
import json
import sys
import torch

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))
from multi_task_unet import MultiTaskUNet, MaskedMultiTaskLoss, UNSUPPORTED_TASKS  # noqa: E402


def verify_mode(name: str, in_channels: int, active_tasks: tuple, device_str: str):
    torch.manual_seed(42)
    device = torch.device(device_str)
    model = MultiTaskUNet(
        in_channels=in_channels,
        base_filters=32,
        active_tasks=active_tasks,
        norm="batch",
        dropout=0.2,
        upsample_mode="conv_transpose",
    ).to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_mb_fp32 = total_params * 4 / (1024 ** 2)

    # Synthetic input + skip-connection trace
    B, H, W = 2, 256, 256
    x = torch.randn(B, in_channels, H, W, device=device)
    skips, pooled = model.encoder(x)
    bn = model.bottleneck(pooled)
    skip_shapes = [list(s.shape) for s in skips]
    pooled_shape = list(pooled.shape)
    bn_shape = list(bn.shape)

    # Full forward pass
    out = model(x)
    out_shapes = {k: list(v.shape) for k, v in out.items()}
    finite_ok = all(bool(torch.isfinite(v).all()) for v in out.values())
    prob_ranges = {}
    for k, v in out.items():
        if k.endswith("_prob"):
            prob_ranges[k] = [round(float(v.detach().min()), 6), round(float(v.detach().max()), 6)]

    # Gradient-flow test using MaskedMultiTaskLoss on synthetic masks (NO optimizer.step!)
    valid_mask = torch.rand(B, H, W, device=device) > 0.1
    targets = {}
    if "burn" in active_tasks:
        targets["burn"] = (torch.rand(B, 1, H, W, device=device) > 0.85).float()
    if "scar_age" in active_tasks:
        targets["scar_age"] = torch.randint(0, 4, (B, H, W), device=device)

    criterion = MaskedMultiTaskLoss(lambda_burn=1.0, lambda_scar_age=0.5)
    model.zero_grad(set_to_none=True)
    losses = criterion(out, targets, valid_mask)
    losses["loss_total"].backward()

    enc_has_grad = all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    bn_has_grad = all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.bottleneck.parameters())
    dec_has_grad = {
        t: all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.decoders[t].parameters())
        for t in active_tasks
    }
    # Verify NO training occurred (losses computed once, no optimizer)
    return {
        "mode": name,
        "device": device_str,
        "in_channels": in_channels,
        "active_tasks": list(active_tasks),
        "input_shape": [B, in_channels, H, W],
        "skip_shapes": skip_shapes,
        "pooled_shape": pooled_shape,
        "bottleneck_shape": bn_shape,
        "output_shapes": out_shapes,
        "outputs_finite": finite_ok,
        "prob_ranges": prob_ranges,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "param_memory_fp32_mb": round(param_mb_fp32, 3),
        "est_train_memory_b8_fp32_mb": round(param_mb_fp32 * 4 + 8 * 256 * 256 * 32 * 4 / (1024 ** 2) * 8, 1),
        "synthetic_losses": {k: round(float(v.detach().cpu()), 6) for k, v in losses.items()},
        "gradient_flow": {
            "shared_encoder_ok": enc_has_grad,
            "bottleneck_ok": bn_has_grad,
            "decoders_ok": dec_has_grad,
        },
        "trained": False,
    }


def main():
    results = {
        "torch_version": torch.__version__,
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "synthetic_only_no_training": True,
        "unsupported_task_guards": {},
        "runs": [],
    }

    # Verify unsupported task rejection guard (NO silent dummy heads!)
    for bad in UNSUPPORTED_TASKS:
        try:
            MultiTaskUNet(in_channels=9, active_tasks=("burn", bad))
            results["unsupported_task_guards"][bad] = "FAIL_ALLOWED"
        except ValueError as e:
            results["unsupported_task_guards"][bad] = f"PASS_REJECTED: {str(e)[:80]}"

    # CPU checks for both scientifically valid configurations
    results["runs"].append(verify_mode("burn2scar_2task_cpu", in_channels=9, active_tasks=("burn", "scar_age"), device_str="cpu"))
    results["runs"].append(verify_mode("floga_1task_burn_cpu", in_channels=18, active_tasks=("burn",), device_str="cpu"))

    # MPS checks if available
    if torch.backends.mps.is_available():
        results["runs"].append(verify_mode("burn2scar_2task_mps", in_channels=9, active_tasks=("burn", "scar_age"), device_str="mps"))
        results["runs"].append(verify_mode("floga_1task_burn_mps", in_channels=18, active_tasks=("burn",), device_str="mps"))

    out_p = PROJ / "results" / "phase6a_architecture" / "shape_verification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
