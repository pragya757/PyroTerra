"""Phase 6B.3 Stage 3 — D4 Augmentation & 3-Seed Confirmation on S1_strat_pos1 Baseline.

Runs ONLY Stage 3 (all new outputs isolated under results/phase6b3_stage3/):
  - A1_d4_seed42   (D4 aug, pw=1.0, S1 1pos+3neg sampler, seed=42)
  - A2_d4_seed123  (D4 aug, pw=1.0, S1 1pos+3neg sampler, seed=123)
  - A3_d4_seed2024 (D4 aug, pw=1.0, S1 1pos+3neg sampler, seed=2024)

Strict guarantees:
  - D4 (8 dihedral symmetries: 0/90/180/270 deg rotations x optional flip) applied
    jointly & identically to image, burn mask & valid_mask on TRAIN ONLY.
  - Validation data is NEVER augmented.
  - Self-verifies exact D4 alignment across all 8 transforms before training.
  - Exact architecture, split (9 train / 5 val; test HARD-BLOCKED), preprocessing,
    pw=1.0, S1 sampler, AdamW, ReduceLROnPlateau & early stopping unchanged.
  - Logs train & val PR-AUC, loss, Dice, IoU, precision, recall & ALL per-event metrics
    at EVERY epoch (per-event saved to per_epoch_events.json).
  - Does NOT modify E1-E4, S1, S2 checkpoints or any Phase 1-6B.2 files.
  - Does NOT start burn2scar training or any subsequent experiment.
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
from torch.utils.data import DataLoader, Sampler

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))

from multi_task_unet import MaskedMultiTaskLoss, build_from_config  # noqa: E402
from wildfire_datasets import EXPECTED_S2_9, NORM_KEY_FLOGA, FlogaS2Dataset  # noqa: E402

DATA_ROOT = PROJ / "datasets" / "phase5_patches"
NORM_PATH = DATA_ROOT / "norm_stats.json"
CFG_PATH = PROJ / "models" / "multi_task_unet_config.json"
MANIFEST_CSV = PROJ / "results" / "phase5b_patch_manifest.csv"
S1_REF_DIR = PROJ / "results" / "phase6b3_runs" / "S1_strat_pos1"
OUT_ROOT = PROJ / "results" / "phase6b3_stage3"

EXPERIMENTS = [
    ("A1_d4_seed42", 42),
    ("A2_d4_seed123", 123),
    ("A3_d4_seed2024", 2024),
]

POS_WEIGHT = 1.0
DICE_WEIGHT = 0.5
LAMBDA_BURN = 1.0
LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 4
MAX_EPOCHS = 50
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 6
SCHED_MIN_LR = 1e-6
ES_PATIENCE = 15
ES_MIN_DELTA = 1e-4
ES_WARMUP = 10
EPS = 1e-6

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
    0.92, 0.94, 0.95, 0.96, 0.98,
]

APPROVED_TRAIN_EVENTS = {
    "2019/662850_102", "2021/869475_233", "2021/882005_641",
    "2017/519057_417", "2017/501230_16", "2020/786481_337",
    "2020/742837_34", "2020/744130_40", "2021/881961_635",
}
APPROVED_VAL_EVENTS = [
    "2017/499999_8", "2020/743489_37", "2020/786775_345",
    "2020/794018_404", "2021/869091_219",
]
VAL_BURN_PRESENT = ["2017/499999_8", "2020/786775_345", "2020/794018_404", "2021/869091_219"]
VAL_20M_EVENTS = ["2020/794018_404"]
VAL_60M_BURN_EVENTS = ["2017/499999_8", "2020/786775_345", "2021/869091_219"]
VAL_60M_ALL_EVENTS = ["2017/499999_8", "2020/743489_37", "2020/786775_345", "2021/869091_219"]
VAL_CLOUD_ONLY = "2020/743489_37"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


def apply_d4_op(t: torch.Tensor, op: int) -> torch.Tensor:
    """Apply exact dihedral group D4 element op in 0..7 on last two spatial dims (H, W).

    op = k + 4 * flip_h, where k in {0, 1, 2, 3} (90-deg CCW rotations) and flip_h in {0, 1}.
    Covers: identity, 90, 180, 270, hflip, vflip (=hflip+180), main-diag, anti-diag.
    """
    k = op % 4
    flip_h = (op // 4) == 1
    out = t
    if flip_h:
        out = torch.flip(out, dims=(-1,))
    if k > 0:
        out = torch.rot90(out, k=k, dims=(-2, -1))
    return out


def verify_d4_implementation() -> None:
    """Self-test: all 8 D4 ops are distinct, preserve valid-mask alignment & invalid zeros."""
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(18, 16, 16, generator=rng)
    y = (torch.rand(1, 16, 16, generator=rng) > 0.7).float()
    vm = torch.rand(16, 16, generator=rng) > 0.2
    x[:, ~vm] = 0.0
    seen = set()
    for op in range(8):
        xa = apply_d4_op(x, op)
        ya = apply_d4_op(y, op)
        vma = apply_d4_op(vm, op)
        assert xa.shape == x.shape and ya.shape == y.shape and vma.shape == vm.shape
        assert bool(torch.all(xa[:, ~vma] == 0.0)), f"D4 op {op} broke invalid-zero invariant!"
        assert int(ya[0][vma].sum()) == int(y[0][vm].sum()), f"D4 op {op} altered burn pixel count!"
        seen.add(tuple(vma.flatten().tolist()))
    assert len(seen) == 8, f"Expected 8 distinct D4 symmetries, got {len(seen)}"
    # Verify vertical flip is explicitly reachable: hflip + rot180 == vflip (op = 4 + 2 = 6)
    assert bool(torch.equal(apply_d4_op(x, 6), torch.flip(x, dims=(-2,))))


def augment_batch_d4(
    x: torch.Tensor, y: torch.Tensor, vm: torch.Tensor, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independently apply a random D4 transform to each sample in a training batch."""
    B = x.shape[0]
    xs, ys, vms = [], [], []
    for i in range(B):
        op = int(rng.integers(0, 8))
        xs.append(apply_d4_op(x[i], op))
        ys.append(apply_d4_op(y[i], op))
        vms.append(apply_d4_op(vm[i], op))
    return torch.stack(xs), torch.stack(ys), torch.stack(vms)


class StratifiedS1BatchSampler(Sampler[List[int]]):
    """Exact S1_strat_pos1 sampler: 1 pos + 3 neg per batch, 52 batches/ep, 0 Dice-skipped."""

    def __init__(self, pos_indices: List[int], neg_indices: List[int], seed: int) -> None:
        if len(pos_indices) * 3 != len(neg_indices):
            raise RuntimeError(f"Expected 3:1 neg:pos ratio; got {len(neg_indices)} vs {len(pos_indices)}")
        self.pos_indices = list(pos_indices)
        self.neg_indices = list(neg_indices)
        self.seed = seed
        self.epoch = 0
        self.num_batches = len(pos_indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        pos_o = [int(i) for i in rng.permutation(self.pos_indices)]
        neg_o = [int(i) for i in rng.permutation(self.neg_indices)]
        for b in range(self.num_batches):
            yield [pos_o[b], neg_o[3 * b], neg_o[3 * b + 1], neg_o[3 * b + 2]]

    def __len__(self) -> int:
        return self.num_batches


def exact_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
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


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float, precomputed_ap: Optional[float] = None) -> Dict:
    yp = (y_prob >= thr).astype(np.uint8)
    tp = int(((yp == 1) & (y_true == 1)).sum())
    fp = int(((yp == 1) & (y_true == 0)).sum())
    tn = int(((yp == 0) & (y_true == 0)).sum())
    fn = int(((yp == 0) & (y_true == 1)).sum())
    gt_pos = tp + fn
    pred_pos = tp + fp
    valid_px = tp + fp + tn + fn
    fp_rate = (fp / float(fp + tn)) if (fp + tn) > 0 else None
    if gt_pos == 0:
        prec = rec = dice = iou = ap = None
    else:
        prec = (tp / float(pred_pos)) if pred_pos > 0 else 0.0
        rec = tp / float(gt_pos)
        dice = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        iou = (tp / float(tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        ap = precomputed_ap
    return {
        "threshold": thr, "valid_px": valid_px, "gt_pos_px": gt_pos, "pred_pos_px": pred_pos,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 6) if prec is not None else None,
        "recall": round(rec, 6) if rec is not None else None,
        "dice": round(dice, 6) if dice is not None else None,
        "iou": round(iou, 6) if iou is not None else None,
        "pr_auc": round(ap, 6) if ap is not None else None,
        "fp_rate": round(fp_rate, 8) if fp_rate is not None else None,
    }


def decompose_bce_dice(
    logits: torch.Tensor, target: torch.Tensor, vm: torch.Tensor, pos_weight: float
) -> Tuple[float, Optional[float], bool]:
    with torch.no_grad():
        m = (vm.unsqueeze(1) if vm.ndim == 3 else vm).to(device=logits.device, dtype=torch.bool)
        if not torch.any(m):
            return 0.0, None, True
        lv = logits[m]
        tv = target.to(device=logits.device, dtype=logits.dtype)[m]
        pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
        bce = float(F.binary_cross_entropy_with_logits(lv, tv, pos_weight=pw).cpu())
        if float(tv.sum().cpu()) <= 0.0:
            return bce, None, True
        pv = torch.sigmoid(lv)
        inter = (pv * tv).sum()
        dice_loss = float((1.0 - (2.0 * inter + EPS) / (pv.sum() + tv.sum() + EPS)).cpu())
        return bce, dice_loss, False


def collect_val_preds(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: MaskedMultiTaskLoss,
    device: torch.device,
    pid_to_event: Dict[str, str],
) -> Tuple[Dict, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    model.eval()
    loss_sum = bce_sum = dice_sum = 0.0
    dice_cnt = dice_skip = sample_cnt = 0
    ev_p: Dict[str, List[np.ndarray]] = {ev: [] for ev in APPROVED_VAL_EVENTS}
    ev_y: Dict[str, List[np.ndarray]] = {ev: [] for ev in APPROVED_VAL_EVENTS}

    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device)
            y = batch["burn"].to(device)
            vm = batch["valid_mask"].to(device)
            pids = batch["patch_id"]
            out = model(x)
            lval = float(criterion(out, {"burn": y}, vm)["loss_total"].detach().cpu())
            if not np.isfinite(lval):
                raise RuntimeError(f"Non-finite validation loss: {lval}")
            bs = int(x.shape[0])
            loss_sum += lval * bs
            sample_cnt += bs
            bv, dv, sk = decompose_bce_dice(out["burn_logits"], y, vm, criterion.burn_pos_weight)
            bce_sum += bv * bs
            if dv is not None:
                dice_sum += dv
                dice_cnt += 1
            if sk:
                dice_skip += 1
            probs = out["burn_prob"].detach().cpu().numpy()
            ys = y.detach().cpu().numpy()
            vms = vm.detach().cpu().numpy()
            for i, pid in enumerate(pids):
                ev = pid_to_event[pid]
                m = vms[i]
                if np.any(m):
                    ev_p[ev].append(probs[i, 0][m].astype(np.float32, copy=False))
                    ev_y[ev].append(ys[i, 0][m].astype(np.uint8, copy=False))

    return (
        {
            "val_loss_total": loss_sum / max(1, sample_cnt),
            "val_bce_weighted": bce_sum / max(1, sample_cnt),
            "val_dice_loss_pos_batches": (dice_sum / dice_cnt) if dice_cnt > 0 else None,
            "val_batches_dice_active": dice_cnt,
            "val_batches_dice_skipped": dice_skip,
        },
        {ev: np.concatenate(ev_p[ev]) for ev in APPROVED_VAL_EVENTS},
        {ev: np.concatenate(ev_y[ev]) for ev in APPROVED_VAL_EVENTS},
    )


def summarize_val(p_map: Dict[str, np.ndarray], y_map: Dict[str, np.ndarray], thr: float) -> Dict:
    all_p = np.concatenate([p_map[ev] for ev in APPROVED_VAL_EVENTS])
    all_y = np.concatenate([y_map[ev] for ev in APPROVED_VAL_EVENTS])
    p_20m = np.concatenate([p_map[ev] for ev in VAL_20M_EVENTS])
    y_20m = np.concatenate([y_map[ev] for ev in VAL_20M_EVENTS])
    p_60b = np.concatenate([p_map[ev] for ev in VAL_60M_BURN_EVENTS])
    y_60b = np.concatenate([y_map[ev] for ev in VAL_60M_BURN_EVENTS])
    p_60a = np.concatenate([p_map[ev] for ev in VAL_60M_ALL_EVENTS])
    y_60a = np.concatenate([y_map[ev] for ev in VAL_60M_ALL_EVENTS])
    per_ev_ap = {ev: exact_average_precision(y_map[ev], p_map[ev]) for ev in APPROVED_VAL_EVENTS}
    macro_4 = float(np.mean([per_ev_ap[ev] for ev in VAL_BURN_PRESENT]))
    return {
        "pooled": binary_metrics(all_y, all_p, thr, exact_average_precision(all_y, all_p)),
        "macro_4event_pr_auc": round(macro_4, 6),
        "res_20m": binary_metrics(y_20m, p_20m, thr, exact_average_precision(y_20m, p_20m)),
        "res_60m_burn_present": binary_metrics(y_60b, p_60b, thr, exact_average_precision(y_60b, p_60b)),
        "res_60m_all": binary_metrics(y_60a, p_60a, thr, exact_average_precision(y_60a, p_60a)),
        "per_event": {ev: binary_metrics(y_map[ev], p_map[ev], thr, per_ev_ap[ev]) for ev in APPROVED_VAL_EVENTS},
    }


def run_sweep(p_map: Dict[str, np.ndarray], y_map: Dict[str, np.ndarray], out_csv: Path) -> Dict:
    all_p = np.concatenate([p_map[ev] for ev in APPROVED_VAL_EVENTS])
    all_y = np.concatenate([y_map[ev] for ev in APPROVED_VAL_EVENTS])
    p_60a = np.concatenate([p_map[ev] for ev in VAL_60M_ALL_EVENTS])
    y_60a = np.concatenate([y_map[ev] for ev in VAL_60M_ALL_EVENTS])
    pooled_ap = exact_average_precision(all_y, all_p)
    ap_60a = exact_average_precision(y_60a, p_60a)
    per_ev_ap = {ev: exact_average_precision(y_map[ev], p_map[ev]) for ev in APPROVED_VAL_EVENTS}
    rows, pooled_rows = [], []
    for thr in THRESHOLDS:
        pm = binary_metrics(all_y, all_p, thr, pooled_ap)
        pooled_rows.append(pm)
        rows.append({"scope": "pooled", **pm})
        rows.append({"scope": "res_60m_all", **binary_metrics(y_60a, p_60a, thr, ap_60a)})
        for ev in APPROVED_VAL_EVENTS:
            rows.append({"scope": ev, **binary_metrics(y_map[ev], p_map[ev], thr, per_ev_ap[ev])})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    best_row = max(pooled_rows, key=lambda r: (r["dice"] or -1.0, r["iou"] or -1.0))
    return {
        "best_thr": best_row["threshold"],
        "best_pooled": best_row,
        "at_best_thr": summarize_val(p_map, y_map, best_row["threshold"]),
        "at_0.50": summarize_val(p_map, y_map, 0.50),
        "prob_dist": {
            "gt_pos_median": round(float(np.median(all_p[all_y == 1])), 6),
            "gt_pos_p75": round(float(np.percentile(all_p[all_y == 1], 75)), 6),
            "gt_neg_p99": round(float(np.percentile(all_p[all_y == 0], 99)), 6),
            "gt_neg_p999": round(float(np.percentile(all_p[all_y == 0], 99.9)), 6),
        },
    }


def plot_run_curves(run_id: str, history: List[Dict], best_ep: int, best_mac_ep: int, out_path: Path) -> None:
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=140)

    ax = axes[0, 0]
    ax.plot(eps, [h["train_loss_total"] for h in history], label="Train Total", lw=1.8)
    ax.plot(eps, [h["val_loss_total"] for h in history], label="Val Total", lw=1.8)
    ax.plot(eps, [h["train_bce_weighted"] for h in history], "--", label="Train BCE", alpha=0.8)
    ax.plot(eps, [h["val_bce_weighted"] for h in history], "--", label="Val BCE", alpha=0.8)
    ax.axvline(best_ep, color="red", ls=":", lw=1.2, label=f"Best PR ({best_ep})")
    ax.set_title(f"{run_id} (D4 + S1 + pw=1.0) — Losses")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(eps, [h["train_pr_auc"] for h in history], label="Train PR-AUC (online)", lw=1.8)
    ax.plot(eps, [h["val_pooled_pr_auc"] for h in history], label="Val Pooled PR-AUC", lw=1.9)
    ax.plot(eps, [h["val_macro_4event_pr_auc"] for h in history], "--", label="Val Macro 4-ev", lw=1.5)
    ax.axvline(best_ep, color="red", ls=":", lw=1.1, label=f"Best pooled ({best_ep})")
    ax.axvline(best_mac_ep, color="green", ls="--", lw=1.0, alpha=0.7, label=f"Best macro ({best_mac_ep})")
    ax.set_title(f"{run_id} — Train vs. Val PR-AUC")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    tr_d = np.array([h["train_dice_loss_pos_batches"] for h in history], dtype=float)
    va_d = np.array([h["val_dice_loss_pos_batches"] for h in history], dtype=float)
    ax.plot(eps, tr_d, label="Train Dice Loss", lw=1.7)
    ax.plot(eps, va_d, label="Val Dice Loss", lw=1.7)
    ax.plot(eps, va_d - tr_d, ":", color="purple", lw=1.6, label="Gap (Val - Train)")
    ax.set_title(f"{run_id} — Soft Dice Loss & Generalisation Gap")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Soft Dice Loss"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(eps, [h["val_20m_pr_auc"] for h in history], label="20m (794018_404)", lw=1.8)
    ax.plot(eps, [h["val_60m_all_pr_auc"] for h in history], label="60m pooled", lw=1.8)
    ax.plot(eps, [h["val_dice_050"] for h in history], "--", label="Pooled Dice @0.50", alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(eps, [h["lr"] for h in history], ":", color="black", alpha=0.55)
    ax2.set_ylabel("LR", fontsize=8)
    ax.set_title(f"{run_id} — 20m vs. 60m PR-AUC & LR")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_stage3_vs_s1(s1_hist: pd.DataFrame, runs: List[Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=140)

    ax = axes[0, 0]
    ax.plot(s1_hist["epoch"], s1_hist["val_pooled_pr_auc"], "--", color="black", lw=2.0, label="S1_strat_pos1 (no aug)")
    for r in runs:
        h = r["history"]
        ax.plot([x["epoch"] for x in h], [x["val_pooled_pr_auc"] for x in h], lw=1.6, label=f"{r['run_id']} (best={r['best_pr_auc']:.4f})")
    ax.set_title("Val Pooled PR-AUC: D4 (3 Seeds) vs. S1 Baseline")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Pooled PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8)

    ax = axes[0, 1]
    ax.plot(s1_hist["epoch"], s1_hist["val_macro_4event_pr_auc"], "--", color="black", lw=2.0, label="S1_strat_pos1 (no aug)")
    for r in runs:
        h = r["history"]
        ax.plot([x["epoch"] for x in h], [x["val_macro_4event_pr_auc"] for x in h], lw=1.6, label=f"{r['run_id']} (best={r['best_pr_auc_macro_4']:.4f})")
    ax.set_title("Val Macro 4-Event PR-AUC: D4 vs. S1 Baseline")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8)

    ax = axes[1, 0]
    ax.plot(s1_hist["epoch"], s1_hist["train_pr_auc"], "--", color="black", lw=2.0, label="S1 train PR-AUC (no aug)")
    for r in runs:
        h = r["history"]
        ax.plot([x["epoch"] for x in h], [x["train_pr_auc"] for x in h], lw=1.6, label=f"{r['run_id']} train PR-AUC")
    ax.set_title("Train PR-AUC (Online) — Overfitting Reduction Check")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8)

    ax = axes[1, 1]
    ax.plot(
        s1_hist["epoch"],
        s1_hist["val_dice_loss_pos_batches"] - s1_hist["train_dice_loss_pos_batches"],
        "--", color="black", lw=2.0, label="S1 gap (no aug)",
    )
    for r in runs:
        h = r["history"]
        ax.plot(
            [x["epoch"] for x in h],
            [x["val_dice_loss_pos_batches"] - x["train_dice_loss_pos_batches"] for x in h],
            lw=1.6, label=f"{r['run_id']} gap",
        )
    ax.set_title("Positive-Batch Soft Dice Loss Gap (Val - Train)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val - Train Dice Loss"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7.8)

    fig.suptitle("Phase 6B.3 Stage 3 — D4 Augmentation & 3-Seed Confirmation vs. S1 Baseline", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_experiment(
    run_id: str,
    seed: int,
    cfg: dict,
    train_ds: FlogaS2Dataset,
    val_ds: FlogaS2Dataset,
    pos_indices: List[int],
    neg_indices: List[int],
    pid_to_event: Dict[str, str],
    device: torch.device,
) -> Dict:
    print(f"\n============================================================")
    print(f"START {run_id} | D4 aug | S1 sampler | pw={POS_WEIGHT} | seed={seed} | device={device}")
    print(f"============================================================")
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    batch_sampler = StratifiedS1BatchSampler(pos_indices, neg_indices, seed=seed)
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_from_config(cfg, mode="floga").to(device)
    total_params = sum(p.numel() for p in model.parameters())
    criterion = MaskedMultiTaskLoss(lambda_burn=LAMBDA_BURN, burn_pos_weight=POS_WEIGHT, dice_weight=DICE_WEIGHT, eps=EPS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=SCHED_FACTOR, patience=SCHED_PATIENCE, min_lr=SCHED_MIN_LR
    )

    best_pr_auc = -1.0
    best_ep = -1
    best_macro_pr_auc = -1.0
    best_macro_ep = -1
    es_best = -1.0
    es_bad = 0
    stop_reason = "completed_max_epochs"
    history: List[Dict] = []
    per_epoch_events: Dict[str, Dict] = {}
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.perf_counter()
        batch_sampler.set_epoch(epoch)
        aug_rng = np.random.default_rng(seed * 10007 + epoch * 97)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        model.train()

        tr_loss_sum = tr_bce_sum = tr_dice_sum = 0.0
        tr_cnt = tr_dice_cnt = tr_dice_skip = 0
        grad_norms: List[float] = []
        tr_p_list: List[np.ndarray] = []
        tr_y_list: List[np.ndarray] = []

        for step, batch in enumerate(train_loader, start=1):
            # Apply joint D4 augmentation on CPU BEFORE moving to MPS (VAL NEVER AUGMENTED!)
            x_aug, y_aug, vm_aug = augment_batch_d4(batch["image"], batch["burn"], batch["valid_mask"], aug_rng)
            x = x_aug.to(device)
            y = y_aug.to(device)
            vm = vm_aug.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, {"burn": y}, vm)["loss_total"]
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"[{run_id}] Non-finite train loss at ep={epoch}, step={step}: {loss}")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
            if not bool(torch.isfinite(gn)):
                raise RuntimeError(f"[{run_id}] Non-finite grad norm at ep={epoch}, step={step}: {gn}")
            grad_norms.append(float(gn.detach().cpu()))
            optimizer.step()

            bs = int(x.shape[0])
            tr_loss_sum += float(loss.detach().cpu()) * bs
            tr_cnt += bs
            bv, dv, sk = decompose_bce_dice(out["burn_logits"], y, vm, POS_WEIGHT)
            tr_bce_sum += bv * bs
            if dv is not None:
                tr_dice_sum += dv
                tr_dice_cnt += 1
            if sk:
                tr_dice_skip += 1

            with torch.no_grad():
                probs_np = out["burn_prob"].detach().cpu().numpy()
                ys_np = y.detach().cpu().numpy()
                vms_np = vm.detach().cpu().numpy()
                for i in range(bs):
                    m = vms_np[i]
                    if np.any(m):
                        tr_p_list.append(probs_np[i, 0][m].astype(np.float32, copy=False))
                        tr_y_list.append(ys_np[i, 0][m].astype(np.uint8, copy=False))

        tr_p_all = np.concatenate(tr_p_list)
        tr_y_all = np.concatenate(tr_y_list)
        tr_ap = float(exact_average_precision(tr_y_all, tr_p_all))
        tr_m05 = binary_metrics(tr_y_all, tr_p_all, 0.50, tr_ap)

        # Validation (UN-AUGMENTED, strictly valid pixels only)
        val_loss, p_map, y_map = collect_val_preds(model, val_loader, criterion, device, pid_to_event)
        val_sum = summarize_val(p_map, y_map, 0.50)
        cur_ap = float(val_sum["pooled"]["pr_auc"])
        cur_macro = float(val_sum["macro_4event_pr_auc"])
        ep_sec = time.perf_counter() - ep_t0
        scheduler.step(cur_ap)

        tr_dice_l = (tr_dice_sum / tr_dice_cnt) if tr_dice_cnt > 0 else None
        va_dice_l = val_loss["val_dice_loss_pos_batches"]
        dice_gap = (va_dice_l - tr_dice_l) if (tr_dice_l is not None and va_dice_l is not None) else None
        tr_bce_mean = tr_bce_sum / max(1, tr_cnt)

        row = {
            "epoch": epoch, "lr": cur_lr,
            "train_loss_total": round(tr_loss_sum / max(1, tr_cnt), 6),
            "train_bce_weighted": round(tr_bce_mean, 6),
            "train_dice_loss_pos_batches": round(tr_dice_l, 6) if tr_dice_l is not None else None,
            "train_batches_dice_skipped": tr_dice_skip,
            "train_mean_grad_norm": round(float(np.mean(grad_norms)), 6),
            "train_pr_auc": round(tr_ap, 6),
            "train_dice_050": tr_m05["dice"], "train_iou_050": tr_m05["iou"],
            "train_precision_050": tr_m05["precision"], "train_recall_050": tr_m05["recall"],
            "train_pred_pos_px_050": tr_m05["pred_pos_px"],
            "val_loss_total": round(val_loss["val_loss_total"], 6),
            "val_bce_weighted": round(val_loss["val_bce_weighted"], 6),
            "val_dice_loss_pos_batches": round(va_dice_l, 6) if va_dice_l is not None else None,
            "val_pooled_pr_auc": round(cur_ap, 6),
            "val_macro_4event_pr_auc": round(cur_macro, 6),
            "val_20m_pr_auc": val_sum["res_20m"]["pr_auc"],
            "val_60m_burn_pr_auc": val_sum["res_60m_burn_present"]["pr_auc"],
            "val_60m_all_pr_auc": val_sum["res_60m_all"]["pr_auc"],
            "val_dice_050": val_sum["pooled"]["dice"], "val_iou_050": val_sum["pooled"]["iou"],
            "val_precision_050": val_sum["pooled"]["precision"], "val_recall_050": val_sum["pooled"]["recall"],
            "val_pred_pos_px_050": val_sum["pooled"]["pred_pos_px"],
            "val_cloud_fp_050": val_sum["per_event"][VAL_CLOUD_ONLY]["fp"],
            "gap_pr_auc_tr_minus_va": round(tr_ap - cur_ap, 6),
            "gap_bce_va_minus_tr": round(val_loss["val_bce_weighted"] - tr_bce_mean, 6),
            "gap_dice_loss_va_minus_tr": round(dice_gap, 6) if dice_gap is not None else None,
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(row)
        per_epoch_events[f"epoch_{epoch}"] = val_sum["per_event"]

        flags = []
        if cur_ap > best_pr_auc:
            best_pr_auc = cur_ap
            best_ep = epoch
            torch.save(
                {
                    "phase": "6B.3_stage3", "run_id": run_id, "checkpoint_role": "best_pr_auc",
                    "epoch": epoch, "seed": seed, "augmentation": "d4", "sampler": "stratified",
                    "burn_pos_weight": POS_WEIGHT, "train_pr_auc": tr_ap,
                    "val_pooled_pr_auc": cur_ap, "val_macro_4event_pr_auc": cur_macro,
                    "model_state_dict": model.state_dict(),
                },
                run_dir / "best_pr_auc.pth",
            )
            flags.append("BEST_PR")

        if cur_macro > best_macro_pr_auc:
            best_macro_pr_auc = cur_macro
            best_macro_ep = epoch
            torch.save(
                {
                    "phase": "6B.3_stage3", "run_id": run_id, "checkpoint_role": "best_macro_pr_auc_diagnostic",
                    "epoch": epoch, "seed": seed, "augmentation": "d4", "sampler": "stratified",
                    "burn_pos_weight": POS_WEIGHT, "train_pr_auc": tr_ap,
                    "val_pooled_pr_auc": cur_ap, "val_macro_4event_pr_auc": cur_macro,
                    "model_state_dict": model.state_dict(),
                },
                run_dir / "best_macro_pr_auc.pth",
            )
            flags.append("BEST_MACRO")

        if cur_ap > es_best + ES_MIN_DELTA:
            es_best = cur_ap
            es_bad = 0
        else:
            es_bad += 1

        if epoch == 1 or epoch % 5 == 0 or flags:
            print(
                f"  [{run_id}] Ep {epoch:2d}/{MAX_EPOCHS} ({ep_sec:4.1f}s lr={cur_lr:.1e}) | "
                f"trPR={tr_ap:.4f} vaPR={cur_ap:.4f} mac={cur_macro:.4f} (20m={row['val_20m_pr_auc']:.4f} 60m={row['val_60m_all_pr_auc']:.4f}) | "
                f"dGap={row['gap_dice_loss_va_minus_tr']:+.3f} D@0.5={row['val_dice_050']:.4f} es={es_bad}/{ES_PATIENCE}"
                + (f" [{','.join(flags)}]" if flags else ""),
                flush=True,
            )

        if epoch >= ES_WARMUP and es_bad >= ES_PATIENCE:
            stop_reason = f"early_stopped_at_epoch_{epoch}"
            print(f"  [{run_id}] Early stop at epoch {epoch} (best={best_ep}, PR-AUC={best_pr_auc:.6f}).", flush=True)
            break

    total_sec = round(time.perf_counter() - t0, 2)

    torch.save(
        {
            "phase": "6B.3_stage3", "run_id": run_id, "checkpoint_role": "last_model",
            "epoch": len(history), "seed": seed, "augmentation": "d4", "sampler": "stratified",
            "burn_pos_weight": POS_WEIGHT, "train_pr_auc": history[-1]["train_pr_auc"],
            "val_pooled_pr_auc": history[-1]["val_pooled_pr_auc"],
            "val_macro_4event_pr_auc": history[-1]["val_macro_4event_pr_auc"],
            "model_state_dict": model.state_dict(),
        },
        run_dir / "last_model.pth",
    )

    ck_best = torch.load(run_dir / "best_pr_auc.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_best["model_state_dict"])
    _, p_best, y_best = collect_val_preds(model, val_loader, criterion, device, pid_to_event)
    sweep_best = run_sweep(p_best, y_best, run_dir / "threshold_calibration.csv")

    ck_mac = torch.load(run_dir / "best_macro_pr_auc.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_mac["model_state_dict"])
    _, p_mac, y_mac = collect_val_preds(model, val_loader, criterion, device, pid_to_event)
    sweep_mac = run_sweep(p_mac, y_mac, run_dir / "threshold_calibration_macro_ckpt.csv")

    with open(run_dir / "training_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    (run_dir / "per_epoch_events.json").write_text(json.dumps(per_epoch_events, indent=2))
    plot_run_curves(run_id, history, best_ep, best_macro_ep, run_dir / "loss_curves.png")

    (run_dir / "training_config.json").write_text(
        json.dumps(
            {
                "phase": "6B.3_stage3", "run_id": run_id, "baseline": "S1_strat_pos1",
                "augmentation": "D4 (8 dihedral symmetries: 0/90/180/270 deg x optional flip; train only)",
                "val_augmented": False, "sampler": "stratified_1pos_3neg_per_batch",
                "burn_pos_weight": POS_WEIGHT, "dice_weight": DICE_WEIGHT,
                "optimizer": "AdamW", "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "epochs_completed": len(history),
                "stop_reason": stop_reason, "seed": seed, "device": str(device), "torch_version": torch.__version__,
                "total_params": total_params, "duration_seconds": total_sec,
                "best_pr_auc_epoch": best_ep, "best_macro_pr_auc_epoch": best_macro_ep,
                "determinism": "enabled_warn_only (MPS index_put_with_accumulate_mps nondeterminism caveat)",
                "test_split_loaded_or_evaluated": False,
            },
            indent=2,
        )
    )
    (run_dir / "validation_metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_id, "seed": seed, "augmentation": "d4", "test_split_evaluated": False,
                "best_pr_auc_checkpoint": {"epoch": best_ep, "file": str(run_dir / "best_pr_auc.pth"), **sweep_best},
                "best_macro_pr_auc_checkpoint": {"epoch": best_macro_ep, "file": str(run_dir / "best_macro_pr_auc.pth"), **sweep_mac},
                "last_checkpoint": {
                    "epoch": len(history), "file": str(run_dir / "last_model.pth"),
                    "train_pr_auc": history[-1]["train_pr_auc"],
                    "val_pooled_pr_auc": history[-1]["val_pooled_pr_auc"],
                    "val_macro_4event_pr_auc": history[-1]["val_macro_4event_pr_auc"],
                },
            },
            indent=2,
        )
    )

    b_at = sweep_best["at_best_thr"]
    print(
        f"DONE {run_id} in {total_sec:.1f}s ({len(history)} eps, {stop_reason}) | "
        f"best_ep={best_ep} trPR={history[best_ep-1]['train_pr_auc']:.4f} vaPR={b_at['pooled']['pr_auc']:.6f} "
        f"mac={b_at['macro_4event_pr_auc']:.6f} (20m={b_at['res_20m']['pr_auc']:.4f} 60m={b_at['res_60m_all']['pr_auc']:.4f}) | "
        f"thr*={sweep_best['best_thr']:.2f} Dice={b_at['pooled']['dice']:.4f} IoU={b_at['pooled']['iou']:.4f}",
        flush=True,
    )
    return {
        "run_id": run_id, "seed": seed, "augmentation": "d4",
        "epochs_completed": len(history), "stop_reason": stop_reason, "duration_seconds": total_sec,
        "best_ep": best_ep, "best_macro_ep": best_macro_ep,
        "train_pr_auc_best_ep": history[best_ep - 1]["train_pr_auc"],
        "train_pr_auc_final": history[-1]["train_pr_auc"],
        "best_pr_auc": b_at["pooled"]["pr_auc"], "best_pr_auc_macro_4": b_at["macro_4event_pr_auc"],
        "best_pr_auc_20m": b_at["res_20m"]["pr_auc"], "best_pr_auc_60m_burn": b_at["res_60m_burn_present"]["pr_auc"],
        "best_pr_auc_60m_all": b_at["res_60m_all"]["pr_auc"],
        "best_thr": sweep_best["best_thr"],
        "dice_at_best_thr": b_at["pooled"]["dice"], "iou_at_best_thr": b_at["pooled"]["iou"],
        "prec_at_best_thr": b_at["pooled"]["precision"], "rec_at_best_thr": b_at["pooled"]["recall"],
        "dice_at_050": sweep_best["at_0.50"]["pooled"]["dice"],
        "cloud_fp_at_best_thr": b_at["per_event"][VAL_CLOUD_ONLY]["fp"],
        "dice_loss_gap_best_ep": history[best_ep - 1]["gap_dice_loss_va_minus_tr"],
        "dice_loss_gap_final": history[-1]["gap_dice_loss_va_minus_tr"],
        "macro_ckpt_pooled_pr_auc": sweep_mac["at_best_thr"]["pooled"]["pr_auc"],
        "macro_ckpt_macro_4_pr_auc": sweep_mac["at_best_thr"]["macro_4event_pr_auc"],
        "macro_ckpt_60m_all_pr_auc": sweep_mac["at_best_thr"]["res_60m_all"]["pr_auc"],
        "history": history, "per_event_at_best_thr": b_at["per_event"],
        "macro_per_event_at_best_thr": sweep_mac["at_best_thr"]["per_event"],
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    verify_d4_implementation()
    print("PASS: D4 augmentation self-test verified (all 8 dihedral symmetries distinct, aligned, invalid zeros preserved).")

    cfg = json.loads(CFG_PATH.read_text())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    mf = pd.read_csv(MANIFEST_CSV)
    fl_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"].isin(["train", "val"]))].copy()
    pid_to_event = dict(zip(fl_mf["patch_id"].tolist(), fl_mf["event_id"].tolist()))
    pid_to_ispos = dict(zip(fl_mf["patch_id"].tolist(), fl_mf["is_positive"].tolist()))

    train_ds = FlogaS2Dataset(DATA_ROOT, "train", NORM_PATH, drop_empty_valid=True)
    val_ds = FlogaS2Dataset(DATA_ROOT, "val", NORM_PATH, drop_empty_valid=True)

    tr_evs = {pid_to_event[f.stem] for f in train_ds.files}
    va_evs = {pid_to_event[f.stem] for f in val_ds.files}
    if tr_evs != APPROVED_TRAIN_EVENTS or va_evs != set(APPROVED_VAL_EVENTS) or (tr_evs & va_evs):
        raise RuntimeError("FLOGA split verification failed!")
    if tuple(train_ds.norm_meta["bands"]) != EXPECTED_S2_9 or train_ds.norm_meta["computed_from_split"] != "train_only":
        raise RuntimeError("Normalization verification failed!")

    pos_indices, neg_indices = [], []
    for idx, f in enumerate(train_ds.files):
        if int(pid_to_ispos[f.stem]) == 1:
            pos_indices.append(idx)
        else:
            neg_indices.append(idx)

    print(f"Phase 6B.3 Stage 3 | device={device} | D4 train-only | S1 sampler | pw={POS_WEIGHT} | seeds=[42,123,2024] | test BLOCKED")

    runs = []
    for run_id, seed in EXPERIMENTS:
        runs.append(run_experiment(run_id, seed, cfg, train_ds, val_ds, pos_indices, neg_indices, pid_to_event, device))

    # Read-only S1 baseline history & plot comparison
    s1_hist = pd.read_csv(S1_REF_DIR / "training_history.csv")
    plot_stage3_vs_s1(s1_hist, runs, OUT_ROOT / "stage3_vs_s1_comparison.png")

    sum_rows = [{k: v for k, v in r.items() if k not in ("history", "per_event_at_best_thr", "macro_per_event_at_best_thr")} for r in runs]
    with open(OUT_ROOT / "stage3_comparison_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    # 3-seed aggregate stats (mean ± std)
    agg = {}
    for metric in (
        "best_pr_auc", "best_pr_auc_macro_4", "best_pr_auc_20m", "best_pr_auc_60m_burn",
        "best_pr_auc_60m_all", "dice_at_best_thr", "iou_at_best_thr",
        "prec_at_best_thr", "rec_at_best_thr", "dice_at_050",
        "train_pr_auc_best_ep", "dice_loss_gap_best_ep", "dice_loss_gap_final",
    ):
        vals = [float(r[metric]) for r in runs]
        agg[metric] = {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals, ddof=1)), 6), "values": vals}

    (OUT_ROOT / "stage3_results.json").write_text(
        json.dumps(
            {
                "phase": "6B.3_stage3_completed",
                "baseline_ref": "S1_strat_pos1 (no aug, pw=1.0, seed=42)",
                "test_split_evaluated": False,
                "burn2scar_started": False,
                "three_seed_summary_mean_std": agg,
                "summary": sum_rows,
                "per_event_at_best_thr": {r["run_id"]: r["per_event_at_best_thr"] for r in runs},
                "macro_per_event_at_best_thr": {r["run_id"]: r["macro_per_event_at_best_thr"] for r in runs},
            },
            indent=2,
        )
    )
    tot_min = sum(r["duration_seconds"] for r in runs) / 60.0
    print(
        f"\nALL 3 STAGE 3 RUNS COMPLETE in {tot_min:.2f} min! "
        f"Pooled PR-AUC mean={agg['best_pr_auc']['mean']:.6f}±{agg['best_pr_auc']['std']:.6f} | "
        f"Macro4={agg['best_pr_auc_macro_4']['mean']:.6f}±{agg['best_pr_auc_macro_4']['std']:.6f} | "
        f"Dice={agg['dice_at_best_thr']['mean']:.6f}±{agg['dice_at_best_thr']['std']:.6f}"
    )


if __name__ == "__main__":
    main()
