"""Phase 6B.1 — FLOGA Multi-Task U-Net Baseline Pilot Training (5 epochs).

Strictly scoped pilot experiment:
  - Uses existing, corrected MultiTaskUNet (mode='floga', 18 ch, active_tasks=['burn']).
  - Uses existing FlogaS2Dataset (train-only normalization, pre[0..8]+post[9..17],
    invalid/padded zeroed after z-scoring, label==2 excluded).
  - Uses existing MaskedMultiTaskLoss (Weighted BCE + Soft Dice, skip Dice on zero-pos).
  - Trains on FLOGA 'train' split ONLY (9 events, 208 patches).
  - Validates on FLOGA 'val' split ONLY (5 events, 197 valid-pixel patches).
  - NEVER loads or evaluates the 'test' split!
  - NEVER modifies Phase 1-6A.2 files or datasets!
  - Saves all artifacts under results/phase6b_pilot/.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))

from multi_task_unet import MaskedMultiTaskLoss, build_from_config  # noqa: E402
from wildfire_datasets import (  # noqa: E402
    EXPECTED_S2_9,
    NORM_KEY_FLOGA,
    FlogaS2Dataset,
    compute_floga_train_weights,
)

# Fixed pilot hyperparameters (Phase 6B.1 spec)
SEED = 42
MODE = "floga_1task_burn"
INITIAL_POS_WEIGHT = 10.956330
DICE_WEIGHT = 0.5
LAMBDA_BURN = 1.0
LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 4
EPOCHS = 5
THRESHOLD = 0.5
EPS = 1e-6

OUT_DIR = PROJ / "results" / "phase6b_pilot"
DATA_ROOT = PROJ / "datasets" / "phase5_patches"
NORM_PATH = DATA_ROOT / "norm_stats.json"
CFG_PATH = PROJ / "models" / "multi_task_unet_config.json"
MANIFEST_CSV = PROJ / "results" / "phase5b_patch_manifest.csv"
VERIFY_6A2_JSON = PROJ / "results" / "phase6a2_verification.json"

APPROVED_TRAIN_EVENTS = {
    "2019/662850_102", "2021/869475_233", "2021/882005_641",
    "2017/519057_417", "2017/501230_16", "2020/786481_337",
    "2020/742837_34", "2020/744130_40", "2021/881961_635",
}
APPROVED_VAL_EVENTS = {
    "2017/499999_8", "2020/743489_37", "2021/869091_219",
    "2020/786775_345", "2020/794018_404",
}


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def exact_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact step-function Average Precision (PR-AUC), matching sklearn's formula."""
    total_pos = int(y_true.sum())
    if total_pos == 0 or y_true.size == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thr_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.int64)[thr_idx]
    fps = (thr_idx + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / float(total_pos)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def compute_binary_metrics(
    tp: int, fp: int, tn: int, fn: int, pr_auc: Optional[float]
) -> Dict:
    valid_px = tp + fp + tn + fn
    gt_pos = tp + fn
    pred_pos = tp + fp
    precision = (tp / float(pred_pos)) if pred_pos > 0 else (0.0 if gt_pos > 0 else None)
    recall = (tp / float(gt_pos)) if gt_pos > 0 else None
    dice = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    iou = (tp / float(tp + fp + fn)) if (tp + fp + fn) > 0 else None
    fp_rate = (fp / float(fp + tn)) if (fp + tn) > 0 else None
    # Note: Dice/IoU/Recall/PR-AUC are undefined (None) when gt_pos == 0 (e.g. 2020/743489_37)
    if gt_pos == 0:
        dice = None
        iou = None
        recall = None
        precision = None
        pr_auc = None
    return {
        "valid_px": int(valid_px),
        "gt_pos_px": int(gt_pos),
        "pred_pos_px": int(pred_pos),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "dice": round(dice, 6) if dice is not None else None,
        "iou": round(iou, 6) if iou is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "fp_rate": round(fp_rate, 8) if fp_rate is not None else None,
    }


def decompose_burn_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float,
    eps: float = EPS,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Detached diagnostic decomposition of Weighted BCE and Soft Dice loss."""
    with torch.no_grad():
        m = valid_mask.unsqueeze(1) if valid_mask.ndim == 3 else valid_mask
        m = m.to(device=logits.device, dtype=torch.bool)
        if not torch.any(m):
            return 0.0, None, True
        l_v = logits[m]
        t_v = target.to(device=logits.device, dtype=logits.dtype)[m]
        pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
        bce = float(F.binary_cross_entropy_with_logits(l_v, t_v, pos_weight=pw).cpu())
        if float(t_v.sum().cpu()) <= 0.0:
            return bce, None, True
        p_v = torch.sigmoid(l_v)
        inter = (p_v * t_v).sum()
        dice_score = (2.0 * inter + eps) / (p_v.sum() + t_v.sum() + eps)
        dice_loss = float((1.0 - dice_score).cpu())
        return bce, dice_loss, False


def run_pre_training_checks(
    cfg: dict, train_ds: FlogaS2Dataset, val_ds: FlogaS2Dataset
) -> Tuple[Dict, Dict[str, str]]:
    """Run all mandatory Phase 6B.1 pre-training checks; fail fast on any mismatch."""
    print("=== Running Mandatory Pre-Training Checks ===")
    v6a2 = json.loads(VERIFY_6A2_JSON.read_text())
    if not v6a2.get("all_checks_passed", False):
        raise RuntimeError("Phase 6A.2 verification did not pass — refusing to start training!")

    # Map patch_id -> event_id strictly from Phase 5B manifest (train + val ONLY; ignore test!)
    mf = pd.read_csv(MANIFEST_CSV)
    fl_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"].isin(["train", "val"]))].copy()
    pid_to_event = dict(zip(fl_mf["patch_id"].tolist(), fl_mf["event_id"].tolist()))

    train_events = sorted({pid_to_event[f.stem] for f in train_ds.files})
    val_events = sorted({pid_to_event[f.stem] for f in val_ds.files})
    if set(train_events) != APPROVED_TRAIN_EVENTS:
        raise RuntimeError(f"Train events mismatch: {train_events}")
    if set(val_events) != APPROVED_VAL_EVENTS:
        raise RuntimeError(f"Val events mismatch: {val_events}")
    if set(train_events) & set(val_events):
        raise RuntimeError("Leakage detected: overlapping events between train and val!")

    # Check normalization & band order
    if train_ds.norm_stats_key != NORM_KEY_FLOGA or val_ds.norm_stats_key != NORM_KEY_FLOGA:
        raise RuntimeError("Wrong normalization stats key!")
    if train_ds.norm_meta.get("computed_from_split") != "train_only":
        raise RuntimeError("Normalization stats are NOT train_only!")
    if tuple(train_ds.norm_meta.get("bands", ())) != EXPECTED_S2_9:
        raise RuntimeError(f"Unexpected band order: {train_ds.norm_meta.get('bands')}")
    if cfg["dataset_specs"]["floga"]["in_channels"] != 18:
        raise RuntimeError("Config FLOGA in_channels != 18!")
    if cfg["active_tasks_floga_binary_mode"] != ["burn"]:
        raise RuntimeError("Config FLOGA active_tasks != ['burn']!")

    # Verify exact train-only weights (never val/test!)
    train_weights = compute_floga_train_weights(train_ds)
    if abs(train_weights["burn_pos_weight_sqrt"] - INITIAL_POS_WEIGHT) > 1e-5:
        raise RuntimeError(
            f"pos_weight mismatch: computed sqrt={train_weights['burn_pos_weight_sqrt']} "
            f"vs configured={INITIAL_POS_WEIGHT}"
        )

    # Verify actual DataLoader tensors on ALL 208 train and ALL 197 val samples
    val_valid_px = 0
    val_pos_px = 0
    for name, ds in (("train", train_ds), ("val", val_ds)):
        for i in range(len(ds)):
            s = ds[i]
            x = s["image"]
            y = s["burn"]
            vm = s["valid_mask"]
            if tuple(x.shape) != (18, 256, 256) or tuple(y.shape) != (1, 256, 256) or tuple(vm.shape) != (256, 256):
                raise RuntimeError(f"Shape mismatch in {name} patch {s['patch_id']}")
            if not bool(torch.isfinite(x).all()):
                raise RuntimeError(f"Non-finite input in {name} patch {s['patch_id']}")
            if not bool(vm.any()):
                raise RuntimeError(f"Empty valid_mask passed drop_empty_valid in {name} {s['patch_id']}")
            if not bool(torch.all((x[:, ~vm] == 0.0))) if not bool(vm.all()) else False:
                raise RuntimeError(f"Non-zero invalid/padded pixel after norm in {name} {s['patch_id']}")
            yu = set(torch.unique(y).tolist())
            if not yu.issubset({0.0, 1.0}):
                raise RuntimeError(f"Non-binary burn label values {yu} in {name} {s['patch_id']}")
            if name == "val":
                val_valid_px += int(vm.sum().item())
                val_pos_px += int(((y[0] == 1.0) & vm).sum().item())

    # Double-check train_loader returns channels matching pre[0..8], post[9..17] contract
    s0 = train_ds[0]
    with np.load(train_ds.files[0], allow_pickle=False) as z:
        pre_raw, post_raw = z["pre"], z["post"]
        vm0 = s0["valid_mask"].numpy()
        pre_chk = (pre_raw - train_ds.mean[:, None, None]) / train_ds.std[:, None, None]
        post_chk = (post_raw - train_ds.mean[:, None, None]) / train_ds.std[:, None, None]
        if not np.allclose(s0["image"][:9].numpy()[:, vm0], pre_chk[:, vm0], atol=1e-5):
            raise RuntimeError("Channels 0..8 do not match normalized pre-fire image!")
        if not np.allclose(s0["image"][9:].numpy()[:, vm0], post_chk[:, vm0], atol=1e-5):
            raise RuntimeError("Channels 9..17 do not match normalized post-fire image!")

    checks = {
        "phase6a2_all_checks_passed": True,
        "floga_18_channels_verified": True,
        "pre_0_to_8_post_9_to_17_verified": True,
        "band_order_exact": list(EXPECTED_S2_9),
        "norm_stats_key": NORM_KEY_FLOGA,
        "norm_stats_split": "train_only",
        "binary_burn_labels_verified": True,
        "invalid_and_padded_zero_verified_all_samples": True,
        "train_events": train_events,
        "val_events": val_events,
        "test_split_loaded_or_evaluated": False,
        "train_patches": len(train_ds),
        "val_patches_valid_gt0": len(val_ds),
        "val_patches_dropped_empty": val_ds.dropped_empty_valid,
        "train_valid_pixels": train_weights["valid_pixels_total"],
        "train_pos_pixels": train_weights["burn_pos_px"],
        "train_neg_pixels": train_weights["burn_neg_px"],
        "train_label2_ignored_pixels": train_weights["label2_ignored_px"],
        "val_valid_pixels": val_valid_px,
        "val_pos_pixels": val_pos_px,
        "val_neg_pixels": val_valid_px - val_pos_px,
        "train_weights": train_weights,
    }
    print(
        f"  PASS: train={len(train_ds)} patches ({len(train_events)} events, "
        f"{train_weights['burn_pos_px']:,} pos / {train_weights['valid_pixels_total']:,} valid px) | "
        f"val={len(val_ds)} valid patches ({len(val_events)} events, "
        f"{val_pos_px:,} pos / {val_valid_px:,} valid px, {val_ds.dropped_empty_valid} empty dropped) | "
        f"test NOT touched!"
    )
    return checks, pid_to_event


def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: MaskedMultiTaskLoss,
    device: torch.device,
    pid_to_event: Dict[str, str],
) -> Tuple[Dict, Dict, Dict]:
    """Evaluate strictly on valid validation pixels (pooled + per-event)."""
    model.eval()
    loss_sum = 0.0
    loss_w_px = 0
    bce_sum = 0.0
    bce_cnt = 0
    dice_sum = 0.0
    dice_cnt = 0
    dice_skipped = 0

    ev_scores: Dict[str, List[np.ndarray]] = {ev: [] for ev in sorted(APPROVED_VAL_EVENTS)}
    ev_targets: Dict[str, List[np.ndarray]] = {ev: [] for ev in sorted(APPROVED_VAL_EVENTS)}

    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device)
            y = batch["burn"].to(device)
            vm = batch["valid_mask"].to(device)
            pids = batch["patch_id"]

            out = model(x)
            losses = criterion(out, {"burn": y}, vm)
            lval = float(losses["loss_total"].detach().cpu())
            if not np.isfinite(lval):
                raise RuntimeError(f"Non-finite validation loss detected: {lval}")
            # Weighted average by batch size (matches standard epoch mean)
            bs = int(x.shape[0])
            loss_sum += lval * bs
            loss_w_px += bs

            bce_v, dice_v, skipped = decompose_burn_loss(
                out["burn_logits"], y, vm, criterion.burn_pos_weight, criterion.eps
            )
            if bce_v is not None:
                bce_sum += bce_v * bs
                bce_cnt += bs
            if dice_v is not None:
                dice_sum += dice_v
                dice_cnt += 1
            if skipped:
                dice_skipped += 1

            probs = out["burn_prob"].detach().cpu().numpy()  # [B, 1, H, W]
            ys = y.detach().cpu().numpy()                     # [B, 1, H, W]
            vms = vm.detach().cpu().numpy()                   # [B, H, W]

            for i, pid in enumerate(pids):
                ev = pid_to_event[pid]
                m = vms[i]
                if np.any(m):
                    ev_scores[ev].append(probs[i, 0][m].astype(np.float32, copy=False))
                    ev_targets[ev].append(ys[i, 0][m].astype(np.uint8, copy=False))

    # Per-event exact metrics
    per_event = {}
    all_s_list: List[np.ndarray] = []
    all_y_list: List[np.ndarray] = []
    tot_tp = tot_fp = tot_tn = tot_fn = 0

    for ev in sorted(APPROVED_VAL_EVENTS):
        if not ev_scores[ev]:
            continue
        s = np.concatenate(ev_scores[ev])
        yt = np.concatenate(ev_targets[ev])
        yp = (s >= THRESHOLD).astype(np.uint8)
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        ap = exact_average_precision(yt, s)
        per_event[ev] = compute_binary_metrics(tp, fp, tn, fn, ap)
        all_s_list.append(s)
        all_y_list.append(yt)
        tot_tp += tp
        tot_fp += fp
        tot_tn += tn
        tot_fn += fn

    all_s = np.concatenate(all_s_list)
    all_y = np.concatenate(all_y_list)
    pooled_ap = exact_average_precision(all_y, all_s)
    pooled = compute_binary_metrics(tot_tp, tot_fp, tot_tn, tot_fn, pooled_ap)

    val_loss_info = {
        "val_loss_total": loss_sum / max(1, loss_w_px),
        "val_bce_weighted": (bce_sum / bce_cnt) if bce_cnt > 0 else None,
        "val_dice_loss_pos_batches": (dice_sum / dice_cnt) if dice_cnt > 0 else None,
        "val_batches_dice_active": dice_cnt,
        "val_batches_dice_skipped": dice_skipped,
        "val_num_batches": len(val_loader),
    }
    return val_loss_info, pooled, per_event


def plot_curves(history: List[Dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    # Panel 1: Loss curves + components
    ax = axes[0]
    ax.plot(epochs, [h["train_loss_total"] for h in history], marker="o", label="Train Total Loss", linewidth=2)
    ax.plot(epochs, [h["val_loss_total"] for h in history], marker="s", label="Val Total Loss", linewidth=2)
    ax.plot(epochs, [h["train_bce_weighted"] for h in history], marker="^", linestyle="--", label="Train Weighted BCE", alpha=0.8)
    ax.plot(epochs, [h["val_bce_weighted"] for h in history], marker="v", linestyle="--", label="Val Weighted BCE", alpha=0.8)
    tr_d = [h["train_dice_loss_pos_batches"] if h["train_dice_loss_pos_batches"] is not None else np.nan for h in history]
    va_d = [h["val_dice_loss_pos_batches"] if h["val_dice_loss_pos_batches"] is not None else np.nan for h in history]
    ax.plot(epochs, tr_d, marker="d", linestyle=":", label="Train Soft Dice Loss (pos batches)", alpha=0.8)
    ax.plot(epochs, va_d, marker="x", linestyle=":", label="Val Soft Dice Loss (pos batches)", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Phase 6B.1 Pilot — Loss Curves (FLOGA 18-ch)")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Validation Metrics (pooled valid pixels)
    ax = axes[1]
    for key, label, mk in [
        ("val_dice", "Val Dice", "o"),
        ("val_iou", "Val IoU", "s"),
        ("val_pr_auc", "Val PR-AUC", "^"),
        ("val_precision", "Val Precision", "v"),
        ("val_recall", "Val Recall", "d"),
    ]:
        vals = [h[key] if h[key] is not None else np.nan for h in history]
        ax.plot(epochs, vals, marker=mk, label=label, linewidth=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Phase 6B.1 Pilot — Val Pooled Metrics (thr=0.5)")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(SEED)
    cfg = json.loads(CFG_PATH.read_text())

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Phase 6B.1 FLOGA Pilot Training | torch={torch.__version__} | device={device} | seed={SEED} ===")

    train_ds = FlogaS2Dataset(DATA_ROOT, "train", NORM_PATH, drop_empty_valid=True)
    val_ds = FlogaS2Dataset(DATA_ROOT, "val", NORM_PATH, drop_empty_valid=True)

    checks, pid_to_event = run_pre_training_checks(cfg, train_ds, val_ds)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_from_config(cfg, mode="floga").to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = MaskedMultiTaskLoss(
        lambda_burn=LAMBDA_BURN,
        burn_pos_weight=INITIAL_POS_WEIGHT,
        dice_weight=DICE_WEIGHT,
        eps=EPS,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    history: List[Dict] = []
    epoch_val_metrics: Dict[str, Dict] = {}
    best_dice = -1.0
    best_iou = -1.0
    best_epoch = -1
    best_pooled: Dict = {}
    best_per_event: Dict = {}

    t_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()

        tr_loss_sum = 0.0
        tr_sample_cnt = 0
        tr_bce_sum = 0.0
        tr_bce_cnt = 0
        tr_dice_sum = 0.0
        tr_dice_cnt = 0
        tr_dice_skipped = 0
        tr_pred_pos = 0
        tr_gt_pos = 0
        tr_valid_px = 0
        grad_norms: List[float] = []

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device)
            y = batch["burn"].to(device)
            vm = batch["valid_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            losses = criterion(out, {"burn": y}, vm)
            loss = losses["loss_total"]
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, step={step}: {loss}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
            if not bool(torch.isfinite(grad_norm)):
                raise RuntimeError(f"Non-finite gradient norm at epoch={epoch}, step={step}: {grad_norm}")
            grad_norms.append(float(grad_norm.detach().cpu()))
            optimizer.step()

            bs = int(x.shape[0])
            tr_loss_sum += float(loss.detach().cpu()) * bs
            tr_sample_cnt += bs

            bce_v, dice_v, skipped = decompose_burn_loss(
                out["burn_logits"], y, vm, criterion.burn_pos_weight, criterion.eps
            )
            if bce_v is not None:
                tr_bce_sum += bce_v * bs
                tr_bce_cnt += bs
            if dice_v is not None:
                tr_dice_sum += dice_v
                tr_dice_cnt += 1
            if skipped:
                tr_dice_skipped += 1

            with torch.no_grad():
                m4 = vm.unsqueeze(1)
                pv = (out["burn_prob"][m4] >= THRESHOLD)
                tv = (y[m4] == 1.0)
                tr_pred_pos += int(pv.sum().cpu())
                tr_gt_pos += int(tv.sum().cpu())
                tr_valid_px += int(m4.sum().cpu())

        # Validate after every epoch (NO test evaluation!)
        val_loss_info, val_pooled, val_per_event = evaluate_validation(
            model, val_loader, criterion, device, pid_to_event
        )
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss_total": round(tr_loss_sum / max(1, tr_sample_cnt), 6),
            "train_bce_weighted": round(tr_bce_sum / max(1, tr_bce_cnt), 6),
            "train_dice_loss_pos_batches": round(tr_dice_sum / tr_dice_cnt, 6) if tr_dice_cnt > 0 else None,
            "train_batches_dice_active": tr_dice_cnt,
            "train_batches_dice_skipped": tr_dice_skipped,
            "train_mean_grad_norm": round(float(np.mean(grad_norms)), 6),
            "train_max_grad_norm": round(float(np.max(grad_norms)), 6),
            "train_pred_pos_px": tr_pred_pos,
            "train_gt_pos_px": tr_gt_pos,
            "train_valid_px": tr_valid_px,
            "val_loss_total": round(val_loss_info["val_loss_total"], 6),
            "val_bce_weighted": round(val_loss_info["val_bce_weighted"], 6) if val_loss_info["val_bce_weighted"] is not None else None,
            "val_dice_loss_pos_batches": round(val_loss_info["val_dice_loss_pos_batches"], 6) if val_loss_info["val_dice_loss_pos_batches"] is not None else None,
            "val_batches_dice_active": val_loss_info["val_batches_dice_active"],
            "val_batches_dice_skipped": val_loss_info["val_batches_dice_skipped"],
            "val_dice": val_pooled["dice"],
            "val_iou": val_pooled["iou"],
            "val_precision": val_pooled["precision"],
            "val_recall": val_pooled["recall"],
            "val_pr_auc": val_pooled["pr_auc"],
            "val_pred_pos_px": val_pooled["pred_pos_px"],
            "val_gt_pos_px": val_pooled["gt_pos_px"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(row)
        epoch_val_metrics[f"epoch_{epoch}"] = {
            "val_loss": val_loss_info,
            "pooled": val_pooled,
            "per_event": val_per_event,
        }

        cur_dice = val_pooled["dice"] if val_pooled["dice"] is not None else -1.0
        cur_iou = val_pooled["iou"] if val_pooled["iou"] is not None else -1.0
        is_best = (cur_dice > best_dice) or (cur_dice == best_dice and cur_iou > best_iou)
        if is_best:
            best_dice = cur_dice
            best_iou = cur_iou
            best_epoch = epoch
            best_pooled = val_pooled
            best_per_event = val_per_event
            torch.save(
                {
                    "phase": "6B.1_pilot",
                    "mode": MODE,
                    "epoch": epoch,
                    "seed": SEED,
                    "device": str(device),
                    "torch_version": torch.__version__,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_pooled": val_pooled,
                    "val_per_event": val_per_event,
                    "hyperparams": {
                        "in_channels": 18,
                        "pos_weight": INITIAL_POS_WEIGHT,
                        "dice_weight": DICE_WEIGHT,
                        "lr": LR,
                        "weight_decay": WEIGHT_DECAY,
                        "batch_size": BATCH_SIZE,
                        "epochs": EPOCHS,
                        "threshold": THRESHOLD,
                    },
                },
                OUT_DIR / "best_model.pth",
            )

        print(
            f"Epoch {epoch}/{EPOCHS} ({ep_sec:5.1f}s) | "
            f"tr_loss={row['train_loss_total']:.4f} (bce={row['train_bce_weighted']:.4f}, diceL={row['train_dice_loss_pos_batches']}, skip={tr_dice_skipped}/{len(train_loader)}) | "
            f"va_loss={row['val_loss_total']:.4f} | "
            f"Dice={row['val_dice']} IoU={row['val_iou']} P={row['val_precision']} R={row['val_recall']} PR-AUC={row['val_pr_auc']} | "
            f"pred_pos(tr={tr_pred_pos:,}, va={val_pooled['pred_pos_px']:,})"
            + ("  <-- BEST" if is_best else "")
        )

    total_sec = round(time.perf_counter() - t_start, 2)

    # Save final pilot checkpoint separately
    torch.save(
        {
            "phase": "6B.1_pilot",
            "mode": MODE,
            "epoch": EPOCHS,
            "seed": SEED,
            "device": str(device),
            "torch_version": torch.__version__,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_pooled": history[-1],
            "hyperparams": {
                "in_channels": 18,
                "pos_weight": INITIAL_POS_WEIGHT,
                "dice_weight": DICE_WEIGHT,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "threshold": THRESHOLD,
            },
        },
        OUT_DIR / "last_model.pth",
    )

    # Save training_history.csv
    fieldnames = list(history[0].keys())
    with open(OUT_DIR / "training_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(history)

    # Save validation_metrics.json
    val_metrics_out = {
        "phase": "6B.1_pilot",
        "selection_criterion": "highest_val_pooled_dice_tiebreak_iou",
        "threshold": THRESHOLD,
        "test_split_evaluated": False,
        "best_epoch": best_epoch,
        "best_pooled_metrics": best_pooled,
        "best_per_event_metrics": best_per_event,
        "per_epoch": epoch_val_metrics,
    }
    (OUT_DIR / "validation_metrics.json").write_text(json.dumps(val_metrics_out, indent=2))

    # Save training_config.json
    training_cfg = {
        "phase": "6B.1_pilot",
        "model_name": "MultiTaskUNet",
        "mode": MODE,
        "in_channels": 18,
        "active_tasks": ["burn"],
        "input_size": [256, 256],
        "base_filters": cfg["base_filters"],
        "total_params": total_params,
        "trainable_params": trainable_params,
        "optimizer": "AdamW",
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "loss": "MaskedMultiTaskLoss (Weighted BCE + Soft Dice; skip Dice on zero-pos)",
        "burn_pos_weight": INITIAL_POS_WEIGHT,
        "dice_weight": DICE_WEIGHT,
        "lambda_burn": LAMBDA_BURN,
        "batch_size": BATCH_SIZE,
        "epochs_completed": EPOCHS,
        "threshold": THRESHOLD,
        "seed": SEED,
        "deterministic_algorithms": "enabled_warn_only",
        "device_used": str(device),
        "torch_version": torch.__version__,
        "training_duration_seconds": total_sec,
        "num_train_batches_per_epoch": len(train_loader),
        "num_val_batches_per_epoch": len(val_loader),
        "best_epoch": best_epoch,
        "best_val_dice": best_pooled.get("dice"),
        "best_val_iou": best_pooled.get("iou"),
        "best_val_pr_auc": best_pooled.get("pr_auc"),
        "best_val_precision": best_pooled.get("precision"),
        "best_val_recall": best_pooled.get("recall"),
        "test_split_evaluated": False,
        "pre_training_checks": checks,
    }
    (OUT_DIR / "training_config.json").write_text(json.dumps(training_cfg, indent=2))

    # Plot curves
    plot_curves(history, OUT_DIR / "loss_curves.png")

    print(
        f"\nDONE Phase 6B.1 Pilot in {total_sec:.2f}s | Best epoch={best_epoch} | "
        f"Dice={best_pooled.get('dice')} IoU={best_pooled.get('iou')} PR-AUC={best_pooled.get('pr_auc')}"
    )
    print(f"Artifacts saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()
