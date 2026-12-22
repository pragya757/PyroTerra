"""Phase 6B.3 Stage 2 — Controlled FLOGA Sampling Ablation (S1 -> S2).

Runs ONLY Stage 2 (with locked pos_weight = 1.0, based on E1_pw1.0):
  - S1_strat_pos1     : 1 positive + 3 negative patches per batch (52 batches/ep, 0 Dice-skipped)
  - S2_event_bal_pos1 : 1 event-balanced positive (uniform across 9 events) + 3 negatives per batch

Strict guarantees:
  - Preserves exact architecture, split (9 train / 5 val; test HARD-BLOCKED),
    preprocessing, optimizer, scheduler, early stopping & seed (42) from E1_pw1.0.
  - Adds exact continuous train_pr_auc logging (detached online probs, ZERO effect on loss/grads).
  - Does NOT modify E1-E4 checkpoints/results, Phase 1-6B.2 files, or start Stage 3 / burn2scar.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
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
RUNS_ROOT = PROJ / "results" / "phase6b3_runs"
STAGE2_CMP_DIR = RUNS_ROOT / "stage2_comparison"

# Locked hyperparameters matching E1_pw1.0 exactly
POS_WEIGHT = 1.0
DICE_WEIGHT = 0.5
LAMBDA_BURN = 1.0
SEED = 42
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
TRAIN_20M_EVENT = "2019/662850_102"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)


class StratifiedBurnBatchSampler(Sampler[List[int]]):
    """Yields 52 batches of size 4: exactly 1 positive + 3 negative patches per batch.

    mode='stratified': each of the 52 positive patches used exactly once per epoch.
    mode='event_balanced': 52 positive slots distributed evenly across the 9 training
                           events (5-6 positive draws/event/epoch via round-robin),
                           significantly lowering 2019/662850_102 dominance.
    All 156 negative patches are used exactly once per epoch in both modes.
    """

    def __init__(
        self,
        pos_indices: List[int],
        neg_indices: List[int],
        pos_events: List[str],
        mode: str,
        seed: int = SEED,
    ) -> None:
        if mode not in ("stratified", "event_balanced"):
            raise ValueError(f"Unknown sampler mode: {mode}")
        if len(pos_indices) * 3 != len(neg_indices):
            raise RuntimeError(f"Expected 3:1 neg:pos ratio; got {len(neg_indices)} neg vs {len(pos_indices)} pos")
        self.pos_indices = list(pos_indices)
        self.neg_indices = list(neg_indices)
        self.pos_by_event: Dict[str, List[int]] = defaultdict(list)
        for idx, ev in zip(pos_indices, pos_events):
            self.pos_by_event[ev].append(idx)
        self.events = sorted(self.pos_by_event.keys())
        self.mode = mode
        self.seed = seed
        self.epoch = 0
        self.num_batches = len(pos_indices)  # 52 batches/epoch -> 208 samples/epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_pos_order(self, rng: np.random.Generator) -> List[int]:
        if self.mode == "stratified":
            return [int(i) for i in rng.permutation(self.pos_indices)]
        # Event-balanced round-robin across 9 events for exactly 52 slots (5-6 per event!)
        pools = {ev: list(rng.permutation(self.pos_by_event[ev])) for ev in self.events}
        ptrs = {ev: 0 for ev in self.events}
        ev_order = list(rng.permutation(self.events))
        chosen: List[int] = []
        while len(chosen) < self.num_batches:
            for ev in ev_order:
                if len(chosen) >= self.num_batches:
                    break
                if ptrs[ev] >= len(pools[ev]):
                    pools[ev] = list(rng.permutation(self.pos_by_event[ev]))
                    ptrs[ev] = 0
                chosen.append(int(pools[ev][ptrs[ev]]))
                ptrs[ev] += 1
        # Shuffle final batch slot order so events are evenly interleaved across batches
        return [int(i) for i in rng.permutation(chosen)]

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        pos_order = self._build_pos_order(rng)
        neg_order = [int(i) for i in rng.permutation(self.neg_indices)]
        for b in range(self.num_batches):
            yield [pos_order[b], neg_order[3 * b], neg_order[3 * b + 1], neg_order[3 * b + 2]]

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

    val_loss = {
        "val_loss_total": loss_sum / max(1, sample_cnt),
        "val_bce_weighted": bce_sum / max(1, sample_cnt),
        "val_dice_loss_pos_batches": (dice_sum / dice_cnt) if dice_cnt > 0 else None,
        "val_batches_dice_active": dice_cnt,
        "val_batches_dice_skipped": dice_skip,
    }
    return (
        val_loss,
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
    ax.set_title(f"{run_id} (pw=1.0) — Total & BCE Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(eps, [h["train_pr_auc"] for h in history], label="Train PR-AUC (online)", lw=1.8)
    ax.plot(eps, [h["val_pooled_pr_auc"] for h in history], label="Val Pooled PR-AUC", lw=1.9)
    ax.plot(eps, [h["val_macro_4event_pr_auc"] for h in history], "--", label="Val Macro 4-ev", lw=1.5)
    ax.axvline(best_ep, color="red", ls=":", lw=1.1, label=f"Best pooled ({best_ep})")
    ax.axvline(best_mac_ep, color="green", ls="--", lw=1.0, alpha=0.7, label=f"Best macro ({best_mac_ep})")
    ax.set_title(f"{run_id} — Train vs. Val PR-AUC (Overfitting Monitor)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1, 0]
    tr_d = np.array([h["train_dice_loss_pos_batches"] for h in history], dtype=float)
    va_d = np.array([h["val_dice_loss_pos_batches"] for h in history], dtype=float)
    ax.plot(eps, tr_d, label="Train Dice Loss (52 pos b)", lw=1.7)
    ax.plot(eps, va_d, label="Val Dice Loss (5 pos b)", lw=1.7)
    ax.plot(eps, va_d - tr_d, ":", color="purple", lw=1.6, label="Gap (Val - Train)")
    ax.set_title(f"{run_id} — Positive-Batch Soft Dice Loss & Gap")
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


def plot_stage2_vs_e1(e1_hist: pd.DataFrame, s1_hist: List[Dict], s2_hist: List[Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=140)

    ax = axes[0]
    ax.plot(e1_hist["epoch"], e1_hist["val_pooled_pr_auc"], label="E1_pw1.0 (uniform)", alpha=0.85, lw=1.7)
    ax.plot([h["epoch"] for h in s1_hist], [h["val_pooled_pr_auc"] for h in s1_hist], label="S1_strat_pos1", lw=1.8)
    ax.plot([h["epoch"] for h in s2_hist], [h["val_pooled_pr_auc"] for h in s2_hist], label="S2_event_bal_pos1", lw=1.8)
    ax.set_title("Val Pooled PR-AUC (pw=1.0)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(e1_hist["epoch"], e1_hist["val_macro_4event_pr_auc"], label="E1_pw1.0 (uniform)", alpha=0.85, lw=1.7)
    ax.plot([h["epoch"] for h in s1_hist], [h["val_macro_4event_pr_auc"] for h in s1_hist], label="S1_strat_pos1", lw=1.8)
    ax.plot([h["epoch"] for h in s2_hist], [h["val_macro_4event_pr_auc"] for h in s2_hist], label="S2_event_bal_pos1", lw=1.8)
    ax.set_title("Val Macro 4-Event PR-AUC (pw=1.0)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro PR-AUC"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(
        e1_hist["epoch"],
        e1_hist["val_dice_loss_pos_batches"] - e1_hist["train_dice_loss_pos_batches"],
        label="E1_pw1.0 gap", alpha=0.85, lw=1.7,
    )
    ax.plot(
        [h["epoch"] for h in s1_hist],
        [h["val_dice_loss_pos_batches"] - h["train_dice_loss_pos_batches"] for h in s1_hist],
        label="S1_strat_pos1 gap", lw=1.8,
    )
    ax.plot(
        [h["epoch"] for h in s2_hist],
        [h["val_dice_loss_pos_batches"] - h["train_dice_loss_pos_batches"] for h in s2_hist],
        label="S2_event_bal_pos1 gap", lw=1.8,
    )
    ax.set_title("Soft Dice Loss Gap (Val − Train)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val − Train Dice Loss"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    fig.suptitle("Phase 6B.3 Stage 2 vs. E1_pw1.0 Control (Single Changed Variable: Batch Sampler)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_experiment(
    run_id: str,
    sampler_mode: str,
    cfg: dict,
    train_ds: FlogaS2Dataset,
    val_ds: FlogaS2Dataset,
    pos_indices: List[int],
    neg_indices: List[int],
    pos_events: List[str],
    pid_to_event: Dict[str, str],
    device: torch.device,
) -> Dict:
    print(f"\n============================================================")
    print(f"START {run_id} | sampler={sampler_mode} | pw={POS_WEIGHT} | seed={SEED} | device={device}")
    print(f"============================================================")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    batch_sampler = StratifiedBurnBatchSampler(pos_indices, neg_indices, pos_events, mode=sampler_mode, seed=SEED)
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
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.perf_counter()
        batch_sampler.set_epoch(epoch)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        model.train()

        tr_loss_sum = tr_bce_sum = tr_dice_sum = 0.0
        tr_cnt = tr_dice_cnt = tr_dice_skip = tr_pred_pos = tr_gt_pos = tr_20m_pos_px = 0
        grad_norms: List[float] = []
        tr_probs_list: List[np.ndarray] = []
        tr_targs_list: List[np.ndarray] = []
        ev_pos_draws: Counter = Counter()

        for step, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device)
            y = batch["burn"].to(device)
            vm = batch["valid_mask"].to(device)
            pids = batch["patch_id"]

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

            # Detached online train PR-AUC collection (ZERO effect on loss/gradients!)
            with torch.no_grad():
                probs_np = out["burn_prob"].detach().cpu().numpy()
                ys_np = y.detach().cpu().numpy()
                vms_np = vm.detach().cpu().numpy()
                for i, pid in enumerate(pids):
                    m = vms_np[i]
                    if np.any(m):
                        pv_i = probs_np[i, 0][m].astype(np.float32, copy=False)
                        yv_i = ys_np[i, 0][m].astype(np.uint8, copy=False)
                        tr_probs_list.append(pv_i)
                        tr_targs_list.append(yv_i)
                        tr_pred_pos += int((pv_i >= 0.5).sum())
                        n_pos_i = int(yv_i.sum())
                        if n_pos_i > 0:
                            tr_gt_pos += n_pos_i
                            ev_i = pid_to_event[pid]
                            ev_pos_draws[ev_i] += 1
                            if ev_i == TRAIN_20M_EVENT:
                                tr_20m_pos_px += n_pos_i

        # Compute exact online training PR-AUC
        tr_all_p = np.concatenate(tr_probs_list)
        tr_all_y = np.concatenate(tr_targs_list)
        train_pr_auc = float(exact_average_precision(tr_all_y, tr_all_p))
        tr_20m_share = (tr_20m_pos_px / float(tr_gt_pos)) if tr_gt_pos > 0 else 0.0

        # Validation (strictly valid pixels only)
        val_loss, p_map, y_map = collect_val_preds(model, val_loader, criterion, device, pid_to_event)
        val_sum = summarize_val(p_map, y_map, 0.50)
        cur_ap = float(val_sum["pooled"]["pr_auc"])
        cur_macro = float(val_sum["macro_4event_pr_auc"])
        ep_sec = time.perf_counter() - ep_t0

        scheduler.step(cur_ap)

        row = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss_total": round(tr_loss_sum / max(1, tr_cnt), 6),
            "train_bce_weighted": round(tr_bce_sum / max(1, tr_cnt), 6),
            "train_dice_loss_pos_batches": round(tr_dice_sum / tr_dice_cnt, 6) if tr_dice_cnt > 0 else None,
            "train_batches_dice_skipped": tr_dice_skip,
            "train_mean_grad_norm": round(float(np.mean(grad_norms)), 6),
            "train_pr_auc": round(train_pr_auc, 6),
            "train_gt_pos_px": tr_gt_pos,
            "train_20m_burn_share": round(tr_20m_share, 4),
            "train_pred_pos_px": tr_pred_pos,
            "val_loss_total": round(val_loss["val_loss_total"], 6),
            "val_bce_weighted": round(val_loss["val_bce_weighted"], 6),
            "val_dice_loss_pos_batches": round(val_loss["val_dice_loss_pos_batches"], 6) if val_loss["val_dice_loss_pos_batches"] is not None else None,
            "val_pooled_pr_auc": round(cur_ap, 6),
            "val_macro_4event_pr_auc": round(cur_macro, 6),
            "pr_auc_gap_tr_minus_va": round(train_pr_auc - cur_ap, 6),
            "val_20m_pr_auc": val_sum["res_20m"]["pr_auc"],
            "val_60m_burn_pr_auc": val_sum["res_60m_burn_present"]["pr_auc"],
            "val_60m_all_pr_auc": val_sum["res_60m_all"]["pr_auc"],
            "val_dice_050": val_sum["pooled"]["dice"],
            "val_iou_050": val_sum["pooled"]["iou"],
            "val_precision_050": val_sum["pooled"]["precision"],
            "val_recall_050": val_sum["pooled"]["recall"],
            "val_pred_pos_px_050": val_sum["pooled"]["pred_pos_px"],
            "val_cloud_fp_050": val_sum["per_event"][VAL_CLOUD_ONLY]["fp"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(row)

        flags = []
        if cur_ap > best_pr_auc:
            best_pr_auc = cur_ap
            best_ep = epoch
            torch.save(
                {
                    "phase": "6B.3_stage2", "run_id": run_id, "checkpoint_role": "best_pr_auc",
                    "epoch": epoch, "seed": SEED, "burn_pos_weight": POS_WEIGHT, "sampler": sampler_mode,
                    "val_pooled_pr_auc": cur_ap, "val_macro_4event_pr_auc": cur_macro,
                    "train_pr_auc": train_pr_auc, "model_state_dict": model.state_dict(),
                },
                run_dir / "best_pr_auc.pth",
            )
            flags.append("BEST_PR")

        if cur_macro > best_macro_pr_auc:
            best_macro_pr_auc = cur_macro
            best_macro_ep = epoch
            torch.save(
                {
                    "phase": "6B.3_stage2", "run_id": run_id, "checkpoint_role": "best_macro_pr_auc_diagnostic",
                    "epoch": epoch, "seed": SEED, "burn_pos_weight": POS_WEIGHT, "sampler": sampler_mode,
                    "val_pooled_pr_auc": cur_ap, "val_macro_4event_pr_auc": cur_macro,
                    "train_pr_auc": train_pr_auc, "model_state_dict": model.state_dict(),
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
                f"skip={tr_dice_skip}/52 20m_sh={tr_20m_share:.2f} | "
                f"trPR={train_pr_auc:.4f} vaPR={cur_ap:.4f} mac={cur_macro:.4f} (20m={row['val_20m_pr_auc']:.4f} 60m={row['val_60m_all_pr_auc']:.4f}) | "
                f"D@0.5={row['val_dice_050']:.4f} es={es_bad}/{ES_PATIENCE}"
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
            "phase": "6B.3_stage2", "run_id": run_id, "checkpoint_role": "last_model",
            "epoch": len(history), "seed": SEED, "burn_pos_weight": POS_WEIGHT, "sampler": sampler_mode,
            "val_pooled_pr_auc": history[-1]["val_pooled_pr_auc"],
            "val_macro_4event_pr_auc": history[-1]["val_macro_4event_pr_auc"],
            "train_pr_auc": history[-1]["train_pr_auc"],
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

    plot_run_curves(run_id, history, best_ep, best_macro_ep, run_dir / "loss_curves.png")

    (run_dir / "training_config.json").write_text(
        json.dumps(
            {
                "phase": "6B.3_stage2", "run_id": run_id, "changed_variable": "batch_sampler",
                "sampler": sampler_mode, "burn_pos_weight": POS_WEIGHT, "dice_weight": DICE_WEIGHT,
                "augmentation": "none", "optimizer": "AdamW", "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
                "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "epochs_completed": len(history),
                "stop_reason": stop_reason, "seed": SEED, "device": str(device), "torch_version": torch.__version__,
                "total_params": total_params, "duration_seconds": total_sec,
                "best_pr_auc_epoch": best_ep, "best_macro_pr_auc_epoch": best_macro_ep,
                "train_pr_auc_note": "Exact continuous AP computed online from detached model.train() probs (Dropout2d active; zero effect on loss/grads).",
                "determinism": "enabled_warn_only (MPS index_put_with_accumulate_mps nondeterminism caveat)",
                "test_split_loaded_or_evaluated": False,
                "example_last_epoch_pos_draws_by_event": dict(sorted(ev_pos_draws.items())),
            },
            indent=2,
        )
    )
    (run_dir / "validation_metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_id, "sampler": sampler_mode, "burn_pos_weight": POS_WEIGHT,
                "test_split_evaluated": False,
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
        f"best_ep={best_ep} PR={b_at['pooled']['pr_auc']:.6f} macro={b_at['macro_4event_pr_auc']:.6f} "
        f"(20m={b_at['res_20m']['pr_auc']:.4f}, 60m={b_at['res_60m_all']['pr_auc']:.4f}) | "
        f"thr*={sweep_best['best_thr']:.2f} Dice={b_at['pooled']['dice']:.4f} IoU={b_at['pooled']['iou']:.4f}",
        flush=True,
    )
    return {
        "run_id": run_id, "sampler": sampler_mode, "burn_pos_weight": POS_WEIGHT,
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
        "cloud_fpr_at_best_thr": b_at["per_event"][VAL_CLOUD_ONLY]["fp_rate"],
        "macro_ckpt_pooled_pr_auc": sweep_mac["at_best_thr"]["pooled"]["pr_auc"],
        "macro_ckpt_macro_4_pr_auc": sweep_mac["at_best_thr"]["macro_4event_pr_auc"],
        "macro_ckpt_60m_all_pr_auc": sweep_mac["at_best_thr"]["res_60m_all"]["pr_auc"],
        "mean_20m_train_burn_share": round(float(np.mean([h["train_20m_burn_share"] for h in history])), 4),
        "history": history, "per_event_at_best_thr": b_at["per_event"],
        "macro_per_event_at_best_thr": sweep_mac["at_best_thr"]["per_event"],
    }


def main() -> None:
    STAGE2_CMP_DIR.mkdir(parents=True, exist_ok=True)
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

    pos_indices, neg_indices, pos_events = [], [], []
    for idx, f in enumerate(train_ds.files):
        pid = f.stem
        if int(pid_to_ispos[pid]) == 1:
            pos_indices.append(idx)
            pos_events.append(pid_to_event[pid])
        else:
            neg_indices.append(idx)
    print(
        f"Phase 6B.3 Stage 2 | device={device} | pw={POS_WEIGHT} | "
        f"train={len(train_ds)} ({len(pos_indices)} pos / {len(neg_indices)} neg) | "
        f"val={len(val_ds)} valid | test BLOCKED"
    )

    s1 = run_experiment("S1_strat_pos1", "stratified", cfg, train_ds, val_ds, pos_indices, neg_indices, pos_events, pid_to_event, device)
    s2 = run_experiment("S2_event_bal_pos1", "event_balanced", cfg, train_ds, val_ds, pos_indices, neg_indices, pos_events, pid_to_event, device)

    # Read-only load of E1_pw1.0 history for comparison plot ONLY
    e1_hist = pd.read_csv(RUNS_ROOT / "E1_pw1.0" / "training_history.csv")
    plot_stage2_vs_e1(e1_hist, s1["history"], s2["history"], STAGE2_CMP_DIR / "stage2_vs_e1_comparison.png")

    sum_rows = [{k: v for k, v in r.items() if k not in ("history", "per_event_at_best_thr", "macro_per_event_at_best_thr")} for r in (s1, s2)]
    with open(STAGE2_CMP_DIR / "stage2_comparison_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    (STAGE2_CMP_DIR / "stage2_results.json").write_text(
        json.dumps(
            {
                "phase": "6B.3_stage2_completed",
                "pos_weight_locked": POS_WEIGHT,
                "test_split_evaluated": False,
                "stage3_started": False,
                "burn2scar_started": False,
                "summary": sum_rows,
                "per_event_at_best_thr": {r["run_id"]: r["per_event_at_best_thr"] for r in (s1, s2)},
                "macro_per_event_at_best_thr": {r["run_id"]: r["macro_per_event_at_best_thr"] for r in (s1, s2)},
            },
            indent=2,
        )
    )
    print(f"\nSTAGE 2 COMPLETE in {(s1['duration_seconds']+s2['duration_seconds'])/60:.2f} min! Saved under {STAGE2_CMP_DIR}")


if __name__ == "__main__":
    main()
