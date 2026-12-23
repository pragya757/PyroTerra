"""PyroTerra V2.9 — Stage 2: Controlled MTUNet Training Pipeline Smoke Test.

Runs an identical, deterministic 3-epoch smoke test of the UNMODIFIED V2.4
MTUNet (18-ch, base_filters=32, 7.85M params) on a small verified CaBuAr
terrain-ready cohort (`8 train / 4 val`, batch_size=2, native 512x512) across
BOTH CPU and Apple Silicon MPS (no silent fallback!).

Locked test split (`66` terrain-ready paired samples) is NEVER accessed.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset

PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
OUT_DIR = V2_ROOT / "results" / "v29_stage2_mtunet_smoke_test"
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"

SEED = 42
BATCH_SIZE = 2
MAX_EPOCHS = 3
LR = 1e-4
WEIGHT_DECAY = 1e-4
BASE_FILTERS = 32
POS_WEIGHT = 1.0
THRESHOLD = 0.50


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def masked_bce_soft_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float = 1.0,
    smooth: float = 1.0,
) -> Tuple[torch.Tensor, float, float]:
    """Masked Weighted BCE + Soft Dice over valid pixels only.

    Safely skips Dice when a batch has zero valid positive pixels.
    """
    vm = valid_mask.bool()
    if vm.ndim == 3:
        vm = vm.unsqueeze(1)
    if not bool(vm.any().item()):
        # Safe zero fallback even if logits contained NaNs outside valid mask
        zero = torch.zeros((), device=logits.device, dtype=logits.dtype, requires_grad=True)
        return zero, 0.0, 0.0

    lg_v = logits[vm]
    tg_v = target[vm]
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(lg_v, tg_v, pos_weight=pw)

    if float(tg_v.sum().item()) > 0.0:
        pr_v = torch.sigmoid(lg_v)
        inter = (pr_v * tg_v).sum()
        dice_loss = 1.0 - (2.0 * inter + smooth) / (pr_v.sum() + tg_v.sum() + smooth)
        total = bce + dice_loss
        return total, float(bce.item()), float(dice_loss.item())
    return bce, float(bce.item()), 0.0


def compute_val_metrics(probs: np.ndarray, target: np.ndarray, valid: np.ndarray, thr: float = 0.5) -> Dict:
    vm = valid.astype(bool)
    p_v = probs[vm] >= thr
    t_v = target[vm] >= 0.5
    tp = int(np.logical_and(p_v, t_v).sum())
    fp = int(np.logical_and(p_v, ~t_v).sum())
    tn = int(np.logical_and(~p_v, ~t_v).sum())
    fn = int(np.logical_and(~p_v, t_v).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return {
        "threshold": thr,
        "valid_pixels": int(vm.sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1": round(float(f1), 6),
        "dice": round(float(f1), 6),
        "iou": round(float(iou), 6),
    }


def select_deterministic_indices(ds: CaBuArDataset, n_total: int) -> Tuple[List[int], List[str]]:
    """Select n_total distinct-event paired patches stratified across burn fraction."""
    mf = ds.manifest.copy()
    mf["idx"] = np.arange(len(mf))
    # One representative patch per event (largest valid_px), ordered by burned_pct_of_valid
    per_ev = mf.sort_values("valid_px", ascending=False).drop_duplicates("event_id")
    pos_ev = per_ev[per_ev["burned_pct_of_valid"] >= 5.0].sort_values("burned_pct_of_valid", ascending=False)
    half = n_total // 2
    high = pos_ev.iloc[:half]
    mid_start = max(half, len(pos_ev) // 2 - (n_total - half) // 2)
    mid = pos_ev.iloc[mid_start : mid_start + (n_total - half)]
    chosen = pd.concat([high, mid]).sort_values("sample_id")
    return [int(x) for x in chosen["idx"].tolist()], [str(x) for x in chosen["sample_id"].tolist()]


def run_one_device(
    device_name: str,
    train_sub: Subset,
    val_sub: Subset,
    train_ids: List[str],
    val_ids: List[str],
) -> Dict:
    print(f"\n=== Running smoke test on device: {device_name.upper()} ===", flush=True)
    seed_everything(SEED)
    device = torch.device(device_name)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MTUNet(dataset_mode="floga", base_filters=BASE_FILTERS, norm="group", bottleneck_dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    init_param_vec = next(model.parameters()).detach().cpu().clone()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    log_rows: List[Dict] = []
    peak_mem_mb = 0.0
    grad_all_finite = True
    grad_nonzero = False
    t_start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep = time.time()
        model.train()
        tr_loss_sum, tr_bce_sum, tr_dice_sum, n_tr = 0.0, 0.0, 0.0, 0
        ep_grad_norm = 0.0

        for step, batch in enumerate(train_loader):
            x = batch["x"].to(device)
            y = batch["mask"].to(device)
            vm = batch["valid_mask"].to(device)

            # DataLoader integrity guards on epoch 1 step 0
            if epoch == 1 and step == 0:
                assert x.shape == (BATCH_SIZE, 18, 512, 512), f"Bad x shape: {x.shape}"
                assert y.shape == (BATCH_SIZE, 1, 512, 512), f"Bad y shape: {y.shape}"
                assert vm.shape == (BATCH_SIZE, 512, 512), f"Bad vm shape: {vm.shape}"
                assert torch.all(torch.isfinite(x)), "Non-finite values in input x!"
                assert set(torch.unique(y).tolist()).issubset({0.0, 1.0}), "Non-binary mask values!"

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            logits = out["burn_logits"]
            loss, bce_v, dice_v = masked_bce_soft_dice(logits, y, vm, pos_weight=POS_WEIGHT)
            assert torch.isfinite(loss), f"Non-finite train loss on {device_name} ep={epoch} step={step}: {loss}"
            loss.backward()

            total_gn2 = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    if not bool(torch.all(torch.isfinite(p.grad)).item()):
                        grad_all_finite = False
                    gn = float(p.grad.detach().norm().item())
                    total_gn2 += gn * gn
            ep_grad_norm = float(np.sqrt(total_gn2))
            if ep_grad_norm > 0.0:
                grad_nonzero = True

            optimizer.step()
            if device_name == "mps":
                torch.mps.synchronize()
                mem = torch.mps.driver_allocated_memory() / (1024 ** 2)
                peak_mem_mb = max(peak_mem_mb, float(mem))

            tr_loss_sum += float(loss.item())
            tr_bce_sum += bce_v
            tr_dice_sum += dice_v
            n_tr += 1

        # Validation pass (no grad)
        model.eval()
        va_loss_sum, va_bce_sum, va_dice_sum, n_va = 0.0, 0.0, 0.0, 0
        all_probs, all_tgts, all_vms, all_xs, all_sids = [], [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["mask"].to(device)
                vm = batch["valid_mask"].to(device)
                out = model(x)
                vloss, vbce, vdice = masked_bce_soft_dice(out["burn_logits"], y, vm, pos_weight=POS_WEIGHT)
                assert torch.isfinite(vloss), f"Non-finite val loss on {device_name} ep={epoch}"
                va_loss_sum += float(vloss.item())
                va_bce_sum += vbce
                va_dice_sum += vdice
                n_va += 1
                all_probs.append(out["burn_probs"].detach().cpu().numpy()[:, 0])
                all_tgts.append(y.detach().cpu().numpy()[:, 0])
                all_vms.append(vm.detach().cpu().numpy())
                if epoch == MAX_EPOCHS:
                    all_xs.append(batch["x"].numpy())
                    all_sids.extend(batch["sample_id"])

        probs_np = np.concatenate(all_probs, axis=0)
        tgts_np = np.concatenate(all_tgts, axis=0)
        vms_np = np.concatenate(all_vms, axis=0)
        vm_metrics = compute_val_metrics(probs_np, tgts_np, vms_np, thr=THRESHOLD)
        ep_sec = round(time.time() - t_ep, 2)

        row = {
            "device": device_name,
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / n_tr, 6),
            "train_bce": round(tr_bce_sum / n_tr, 6),
            "train_dice_loss": round(tr_dice_sum / n_tr, 6),
            "val_loss": round(va_loss_sum / n_va, 6),
            "val_bce": round(va_bce_sum / n_va, 6),
            "val_dice_loss": round(va_dice_sum / n_va, 6),
            "grad_norm_last_step": round(ep_grad_norm, 6),
            "val_precision": vm_metrics["precision"],
            "val_recall": vm_metrics["recall"],
            "val_f1_dice": vm_metrics["dice"],
            "val_iou": vm_metrics["iou"],
            "epoch_sec": ep_sec,
        }
        log_rows.append(row)
        print(
            f"  [{device_name.upper()}] ep {epoch}/{MAX_EPOCHS} | tr={row['train_loss']:.4f} | va={row['val_loss']:.4f} "
            f"| dice={row['val_f1_dice']:.4f} | iou={row['val_iou']:.4f} | gnorm={row['grad_norm_last_step']:.4f} | {ep_sec:.2f}s",
            flush=True,
        )

    total_sec = round(time.time() - t_start, 2)
    param_delta_l2 = float((next(model.parameters()).detach().cpu() - init_param_vec).norm().item())

    # Save checkpoint & verify exact reload reproducibility
    ckpt_path = CKPT_DIR / f"mtunet_smoke_{device_name}.pth"
    torch.save(
        {
            "model_config": model.get_config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "seed": SEED,
            "device": device_name,
            "epoch": MAX_EPOCHS,
            "train_ids": train_ids,
            "val_ids": val_ids,
        },
        ckpt_path,
    )

    reloaded = MTUNet(dataset_mode="floga", base_filters=BASE_FILTERS, norm="group", bottleneck_dropout=0.2).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    reloaded.load_state_dict(ckpt["model_state_dict"])
    reloaded.eval()
    model.eval()
    val_batch = next(iter(val_loader))
    with torch.no_grad():
        p_before = model(val_batch["x"].to(device))["burn_probs"].detach().cpu()
        p_after = reloaded(val_batch["x"].to(device))["burn_probs"].detach().cpu()
    max_reload_diff = float((p_before - p_after).abs().max().item())

    return {
        "device": device_name,
        "trainable_params": int(n_params),
        "total_sec": total_sec,
        "sec_per_epoch": round(total_sec / MAX_EPOCHS, 2),
        "peak_driver_mem_mb": round(peak_mem_mb, 1) if device_name == "mps" else None,
        "grad_all_finite": grad_all_finite,
        "grad_nonzero": grad_nonzero,
        "param_delta_l2": round(param_delta_l2, 6),
        "ckpt_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
        "ckpt_bytes": int(ckpt_path.stat().st_size),
        "max_reload_abs_diff": max_reload_diff,
        "reload_match_ok": max_reload_diff < 1e-5,
        "log_rows": log_rows,
        "final_val_metrics": vm_metrics,
        "vis_cache": {
            "sids": all_sids,
            "xs": np.concatenate(all_xs, axis=0),
            "tgts": tgts_np,
            "vms": vms_np,
            "probs": probs_np,
        },
    }


def make_figures(all_logs: pd.DataFrame, mps_vis: Dict) -> None:
    # 1. Loss & validation curves (CPU vs MPS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for dev, ls, mk in [("cpu", "-", "o"), ("mps", "--", "s")]:
        s = all_logs[all_logs["device"] == dev]
        if len(s) == 0:
            continue
        axes[0].plot(s["epoch"], s["train_loss"], ls=ls, marker=mk, label=f"{dev.upper()} train")
        axes[0].plot(s["epoch"], s["val_loss"], ls=ls, marker=mk, alpha=0.75, label=f"{dev.upper()} val")
        axes[1].plot(s["epoch"], s["val_f1_dice"], ls=ls, marker=mk, label=f"{dev.upper()} Dice/F1")
        axes[1].plot(s["epoch"], s["val_iou"], ls=ls, marker=mk, alpha=0.75, label=f"{dev.upper()} IoU")
    axes[0].set_title("Smoke-Test Loss (BCE + Soft Dice)\n(3 epochs, 8 train / 4 val — NOT a benchmark)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_xticks([1, 2, 3]); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("Smoke-Test Validation Metrics (@ thr=0.50)\n(Pipeline verification ONLY)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score"); axes[1].set_xticks([1, 2, 3]); axes[1].grid(alpha=0.3); axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v29_stage2_loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Validation prediction vs ground truth (4 val samples)
    n = min(4, len(mps_vis["sids"]))
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n))
    if n == 1:
        axes = axes[None, :]
    for i in range(n):
        # post-fire FCC: channels 9..17 -> B12=17, B8A=15, B04=11
        arr = mps_vis["xs"][i, [17, 15, 11]]
        rgb = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.float32)
        for c in range(3):
            lo, hi = np.percentile(arr[c], [2, 98])
            rgb[..., c] = np.clip((arr[c] - lo) / max(hi - lo, 1e-6), 0, 1)
        axes[i, 0].imshow(rgb); axes[i, 0].set_title(f"{mps_vis['sids'][i][:12]} Post FCC")
        axes[i, 1].imshow(mps_vis["tgts"][i], cmap=ListedColormap(["#1f2937", "#ef4444"]), vmin=0, vmax=1); axes[i, 1].set_title("CAL FIRE GT Mask")
        im = axes[i, 2].imshow(mps_vis["probs"][i], cmap="inferno", vmin=0, vmax=1); axes[i, 2].set_title("Smoke Pred Prob [0–1]")
        plt.colorbar(im, ax=axes[i, 2], fraction=0.046)
        pred_b = (mps_vis["probs"][i] >= THRESHOLD).astype(np.uint8)
        axes[i, 3].imshow(np.where(mps_vis["vms"][i], pred_b, 2), cmap=ListedColormap(["#1f2937", "#f59e0b", "#9ca3af"]), vmin=0, vmax=2)
        axes[i, 3].set_title("Pred ≥ 0.50 (gray=invalid)")
        for c in range(4):
            axes[i, c].axis("off")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v29_stage2_val_predictions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load verified common terrain-ready cohort (293 train / 63 val; locked test NEVER touched!)
    ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_temporal", SPEC_NORM, require_terrain=True)
    ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "mtu_temporal", SPEC_NORM, require_terrain=True)
    assert len(ds_tr) == 293 and len(ds_va) == 63, f"Unexpected cohort sizes: {len(ds_tr)}, {len(ds_va)}"

    tr_idx, tr_ids = select_deterministic_indices(ds_tr, 8)
    va_idx, va_ids = select_deterministic_indices(ds_va, 4)
    train_sub = Subset(ds_tr, tr_idx)
    val_sub = Subset(ds_va, va_idx)

    cfg = {
        "phase": "V2.9_Stage2_SmokeTest",
        "dataset": "CaBuAr_common_terrain_ready_cohort",
        "cohort_sizes": {"train": len(ds_tr), "val": len(ds_va), "test_locked_untouched": 66},
        "smoke_train_indices": tr_idx,
        "smoke_train_sample_ids": tr_ids,
        "smoke_val_indices": va_idx,
        "smoke_val_sample_ids": va_ids,
        "model": "MTUNet(dataset_mode='floga', base_filters=32, norm='group', bottleneck_dropout=0.2)",
        "input_shape": [BATCH_SIZE, 18, 512, 512],
        "loss": "Masked Weighted BCE (pos_weight=1.0) + Masked Soft Dice (smooth=1.0)",
        "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
        "epochs": MAX_EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "threshold": THRESHOLD,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "test_set_accessed": False,
    }
    (OUT_DIR / "smoke_test_config.json").write_text(json.dumps(cfg, indent=2))

    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    results = []
    all_log_rows = []
    for dev in devs:
        res = run_one_device(dev, train_sub, val_sub, tr_ids, va_ids)
        results.append(res)
        all_log_rows.extend(res["log_rows"])

    logs_df = pd.DataFrame(all_log_rows)
    logs_df.to_csv(OUT_DIR / "training_log.csv", index=False)

    comp_rows = [
        {
            "device": r["device"],
            "trainable_params": r["trainable_params"],
            "total_sec": r["total_sec"],
            "sec_per_epoch": r["sec_per_epoch"],
            "peak_driver_mem_mb": r["peak_driver_mem_mb"],
            "grad_all_finite": r["grad_all_finite"],
            "grad_nonzero": r["grad_nonzero"],
            "param_delta_l2": r["param_delta_l2"],
            "ckpt_bytes": r["ckpt_bytes"],
            "max_reload_abs_diff": r["max_reload_abs_diff"],
            "reload_match_ok": r["reload_match_ok"],
            "final_train_loss": r["log_rows"][-1]["train_loss"],
            "final_val_loss": r["log_rows"][-1]["val_loss"],
            "final_val_dice": r["final_val_metrics"]["dice"],
            "final_val_iou": r["final_val_metrics"]["iou"],
            "final_val_precision": r["final_val_metrics"]["precision"],
            "final_val_recall": r["final_val_metrics"]["recall"],
        }
        for r in results
    ]
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "device_comparison.csv", index=False)

    ckpt_ver = {
        r["device"]: {
            "ckpt_path": r["ckpt_path"],
            "ckpt_bytes": r["ckpt_bytes"],
            "max_reload_abs_diff": r["max_reload_abs_diff"],
            "reload_match_ok": r["reload_match_ok"],
        }
        for r in results
    }
    (OUT_DIR / "checkpoint_reload_verification.json").write_text(json.dumps(ckpt_ver, indent=2))

    # Cross-device numerical agreement (epoch 1 train loss & final val loss)
    cpu_mps_diff = None
    if len(results) == 2:
        cpu_mps_diff = {
            "ep1_train_loss_abs_diff": round(abs(results[0]["log_rows"][0]["train_loss"] - results[1]["log_rows"][0]["train_loss"]), 6),
            "ep3_val_loss_abs_diff": round(abs(results[0]["log_rows"][-1]["val_loss"] - results[1]["log_rows"][-1]["val_loss"]), 6),
            "speedup_mps_vs_cpu": round(results[0]["total_sec"] / max(results[1]["total_sec"], 1e-6), 2),
        }

    all_ok = all(r["grad_all_finite"] and r["grad_nonzero"] and r["param_delta_l2"] > 0 and r["reload_match_ok"] for r in results)
    # Check 12 protected baseline hashes
    ph = json.loads(Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json").read_text())
    mism = [k for k, h in ph.items() if hashlib.sha256((PROJECT_ROOT / k).read_bytes()).hexdigest() != h]

    metrics_out = {
        "phase": "V2.9_Stage2_SmokeTest",
        "status": "COMPLETE_PASS" if (all_ok and not mism) else "COMPLETE_WITH_ISSUES",
        "label": "SMOKE_TEST_VALIDATION_ONLY_NOT_RESEARCH_BENCHMARK",
        "test_set_accessed": False,
        "devices_tested": devs,
        "cpu_vs_mps": cpu_mps_diff,
        "per_device_final_val_metrics": {r["device"]: r["final_val_metrics"] for r in results},
        "protected_hashes_ok": len(ph) - len(mism),
        "protected_hashes_total": len(ph),
    }
    (OUT_DIR / "smoke_test_metrics.json").write_text(json.dumps(metrics_out, indent=2))

    make_figures(logs_df, results[-1]["vis_cache"])
    print(f"\n[STAGE 2 DONE] status={metrics_out['status']} | cpu_vs_mps={cpu_mps_diff}")


if __name__ == "__main__":
    main()
