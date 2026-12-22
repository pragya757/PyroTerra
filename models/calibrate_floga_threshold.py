"""Phase 6B.2 — Validation-Only Threshold Calibration for FLOGA Pilot Checkpoints.

Strictly read-only evaluation:
  - Evaluates ONLY results/phase6b_pilot/best_model.pth and last_model.pth.
  - Runs inference on FLOGA 'val' split ONLY (197 valid-pixel patches, 5 events).
  - NEVER loads or evaluates 'train' or 'test' splits!
  - NEVER trains or modifies model weights or Phase 1-6B.1 artifacts!
  - Sweeps thresholds 0.10..0.90 (step 0.05) on continuous probabilities.
  - Computes exact PR-AUC from continuous probabilities (NOT thresholded).
  - Saves CSV, JSON, PNG plot under results/phase6b_threshold_calibration/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "models"))

from multi_task_unet import build_from_config  # noqa: E402
from wildfire_datasets import FlogaS2Dataset  # noqa: E402

DATA_ROOT = PROJ / "datasets" / "phase5_patches"
NORM_PATH = DATA_ROOT / "norm_stats.json"
CFG_PATH = PROJ / "models" / "multi_task_unet_config.json"
MANIFEST_CSV = PROJ / "results" / "phase5b_patch_manifest.csv"
PILOT_DIR = PROJ / "results" / "phase6b_pilot"
OUT_DIR = PROJ / "results" / "phase6b_threshold_calibration"

APPROVED_VAL_EVENTS = [
    "2017/499999_8",
    "2020/743489_37",
    "2020/786775_345",
    "2020/794018_404",
    "2021/869091_219",
]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90 inclusive
BATCH_SIZE = 4


def exact_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact step-function PR-AUC (Average Precision) from continuous probabilities."""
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


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> Dict:
    y_pred = (y_prob >= thr).astype(np.uint8)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    gt_pos = tp + fn
    pred_pos = tp + fp
    valid_px = tp + fp + tn + fn
    fp_rate = (fp / float(fp + tn)) if (fp + tn) > 0 else None

    if gt_pos == 0:
        precision = recall = dice = f1 = iou = None
    else:
        precision = (tp / float(pred_pos)) if pred_pos > 0 else 0.0
        recall = tp / float(gt_pos)
        dice = (2.0 * tp / float(2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        # Binary F1 computed separately from precision & recall (should equal Dice!)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        iou = (tp / float(tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

    return {
        "threshold": thr,
        "valid_px": valid_px,
        "gt_pos_px": gt_pos,
        "pred_pos_px": pred_pos,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "dice": round(dice, 6) if dice is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "iou": round(iou, 6) if iou is not None else None,
        "fp_rate": round(fp_rate, 8) if fp_rate is not None else None,
    }


def collect_val_predictions(
    ckpt_path: Path,
    cfg: dict,
    val_loader: DataLoader,
    device: torch.device,
    pid_to_event: Dict[str, str],
) -> Tuple[int, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_from_config(cfg, mode="floga").to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    epoch = int(ck["epoch"])

    ev_p: Dict[str, List[np.ndarray]] = {ev: [] for ev in APPROVED_VAL_EVENTS}
    ev_y: Dict[str, List[np.ndarray]] = {ev: [] for ev in APPROVED_VAL_EVENTS}

    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device)
            y = batch["burn"].numpy()
            vm = batch["valid_mask"].numpy()
            pids = batch["patch_id"]

            out = model(x)
            probs = out["burn_prob"].detach().cpu().numpy()
            for i, pid in enumerate(pids):
                ev = pid_to_event[pid]
                m = vm[i]
                if np.any(m):
                    ev_p[ev].append(probs[i, 0][m].astype(np.float32, copy=False))
                    ev_y[ev].append(y[i, 0][m].astype(np.uint8, copy=False))

    p_map = {ev: np.concatenate(ev_p[ev]) for ev in APPROVED_VAL_EVENTS}
    y_map = {ev: np.concatenate(ev_y[ev]) for ev in APPROVED_VAL_EVENTS}
    return epoch, p_map, y_map


def evaluate_checkpoint(
    name: str,
    ckpt_path: Path,
    cfg: dict,
    val_loader: DataLoader,
    device: torch.device,
    pid_to_event: Dict[str, str],
    csv_rows: List[Dict],
) -> Dict:
    print(f"=== Evaluating {name} ({ckpt_path.name}) on FLOGA val ONLY ===")
    epoch, p_map, y_map = collect_val_predictions(ckpt_path, cfg, val_loader, device, pid_to_event)

    all_p = np.concatenate([p_map[ev] for ev in APPROVED_VAL_EVENTS])
    all_y = np.concatenate([y_map[ev] for ev in APPROVED_VAL_EVENTS])

    # Continuous-probability PR-AUC (NOT thresholded!)
    pooled_pr_auc = exact_average_precision(all_y, all_p)
    per_event_pr_auc = {ev: exact_average_precision(y_map[ev], p_map[ev]) for ev in APPROVED_VAL_EVENTS}

    # Probability distribution diagnostic
    pos_p = all_p[all_y == 1]
    neg_p = all_p[all_y == 0]
    prob_summary = {
        "gt_pos": {
            "count": int(pos_p.size),
            "min": round(float(pos_p.min()), 6),
            "p25": round(float(np.percentile(pos_p, 25)), 6),
            "median": round(float(np.median(pos_p)), 6),
            "p75": round(float(np.percentile(pos_p, 75)), 6),
            "max": round(float(pos_p.max()), 6),
        },
        "gt_neg": {
            "count": int(neg_p.size),
            "min": round(float(neg_p.min()), 6),
            "p95": round(float(np.percentile(neg_p, 95)), 6),
            "p99": round(float(np.percentile(neg_p, 99)), 6),
            "p999": round(float(np.percentile(neg_p, 99.9)), 6),
            "max": round(float(neg_p.max()), 6),
        },
    }

    pooled_sweep = []
    per_event_sweep: Dict[str, List[Dict]] = {ev: [] for ev in APPROVED_VAL_EVENTS}

    for thr in THRESHOLDS:
        pm = metrics_at_threshold(all_y, all_p, thr)
        pm["pr_auc_continuous"] = round(pooled_pr_auc, 6) if pooled_pr_auc is not None else None
        pooled_sweep.append(pm)
        csv_rows.append({"checkpoint": name, "epoch": epoch, "scope": "pooled", **pm})

        for ev in APPROVED_VAL_EVENTS:
            em = metrics_at_threshold(y_map[ev], p_map[ev], thr)
            em["pr_auc_continuous"] = round(per_event_pr_auc[ev], 6) if per_event_pr_auc[ev] is not None else None
            per_event_sweep[ev].append(em)
            csv_rows.append({"checkpoint": name, "epoch": epoch, "scope": ev, **em})

    best_dice_row = max(pooled_sweep, key=lambda r: (r["dice"] or -1.0, r["iou"] or -1.0))
    best_f1_row = max(pooled_sweep, key=lambda r: (r["f1"] or -1.0, r["iou"] or -1.0))
    best_thr = best_dice_row["threshold"]
    best_thr_per_event = {
        ev: next(r for r in per_event_sweep[ev] if r["threshold"] == best_thr)
        for ev in APPROVED_VAL_EVENTS
    }

    # Check exact Dice vs F1 consistency across all thresholds
    dice_f1_max_diff = max(
        abs((r["dice"] or 0.0) - (r["f1"] or 0.0)) for r in pooled_sweep
    )

    print(
        f"  epoch={epoch} | PR-AUC(cont)={pooled_pr_auc:.6f} | "
        f"best_thr(Dice)={best_thr:.2f} -> Dice={best_dice_row['dice']:.6f}, "
        f"F1={best_f1_row['f1']:.6f} (thr={best_f1_row['threshold']:.2f}), "
        f"IoU={best_dice_row['iou']:.6f}, P={best_dice_row['precision']:.6f}, "
        f"R={best_dice_row['recall']:.6f} | FP={best_dice_row['fp']:,}"
    )

    return {
        "checkpoint": name,
        "checkpoint_file": str(ckpt_path),
        "epoch": epoch,
        "pr_auc_continuous_pooled": round(pooled_pr_auc, 6) if pooled_pr_auc is not None else None,
        "pr_auc_continuous_per_event": {
            ev: (round(v, 6) if v is not None else None) for ev, v in per_event_pr_auc.items()
        },
        "probability_distribution": prob_summary,
        "best_threshold_by_dice": best_thr,
        "best_threshold_by_f1": best_f1_row["threshold"],
        "dice_f1_max_abs_diff": round(dice_f1_max_diff, 8),
        "best_pooled_at_best_dice_thr": best_dice_row,
        "best_per_event_at_best_dice_thr": best_thr_per_event,
        "pooled_sweep": pooled_sweep,
        "per_event_sweep": per_event_sweep,
    }


def plot_threshold_curves(results: Dict[str, Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    for ax, (name, res) in zip(axes, results.items()):
        sweep = res["pooled_sweep"]
        thrs = [r["threshold"] for r in sweep]
        ax.plot(thrs, [r["dice"] for r in sweep], marker="o", linewidth=2, label="Dice / F1")
        ax.plot(thrs, [r["iou"] for r in sweep], marker="s", linewidth=1.8, label="IoU")
        ax.plot(thrs, [r["precision"] for r in sweep], marker="^", linestyle="--", label="Precision")
        ax.plot(thrs, [r["recall"] for r in sweep], marker="v", linestyle="--", label="Recall")

        bt = res["best_threshold_by_dice"]
        bd = res["best_pooled_at_best_dice_thr"]["dice"]
        ax.axvline(bt, color="red", linestyle=":", linewidth=1.5, label=f"Best thr={bt:.2f} (Dice={bd:.4f})")
        ax.axvline(0.50, color="gray", linestyle="-.", linewidth=1.0, alpha=0.6, label="Default thr=0.50")

        ax.set_title(f"{name} (Epoch {res['epoch']}) | PR-AUC={res['pr_auc_continuous_pooled']:.4f}")
        ax.set_xlabel("Probability Threshold")
        ax.set_ylabel("Validation Score (pooled valid px)")
        ax.set_xlim(0.08, 0.92)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("Phase 6B.2 — FLOGA Validation Threshold Calibration (No Test Split Used)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = json.loads(CFG_PATH.read_text())

    # Map ONLY validation patch_ids -> event_id (never read train or test!)
    mf = pd.read_csv(MANIFEST_CSV)
    va_mf = mf[(mf["dataset"] == "floga_s2") & (mf["split"] == "val")].copy()
    pid_to_event = dict(zip(va_mf["patch_id"].tolist(), va_mf["event_id"].tolist()))

    val_ds = FlogaS2Dataset(DATA_ROOT, "val", NORM_PATH, drop_empty_valid=True)
    actual_events = sorted({pid_to_event[f.stem] for f in val_ds.files})
    if actual_events != APPROVED_VAL_EVENTS:
        raise RuntimeError(f"Validation event mismatch: {actual_events}")

    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Loaded FLOGA val ONLY: {len(val_ds)} valid patches ({val_ds.dropped_empty_valid} empty dropped), device={device}")

    csv_rows: List[Dict] = []
    res_best = evaluate_checkpoint("best_model", PILOT_DIR / "best_model.pth", cfg, val_loader, device, pid_to_event, csv_rows)
    res_last = evaluate_checkpoint("last_model", PILOT_DIR / "last_model.pth", cfg, val_loader, device, pid_to_event, csv_rows)

    results = {"best_model": res_best, "last_model": res_last}

    # Pick overall preferable checkpoint by (best Dice, then continuous PR-AUC)
    pref_name = max(
        results.keys(),
        key=lambda k: (
            results[k]["best_pooled_at_best_dice_thr"]["dice"] or -1.0,
            results[k]["pr_auc_continuous_pooled"] or -1.0,
        ),
    )

    # Save CSV
    fieldnames = [
        "checkpoint", "epoch", "scope", "threshold", "valid_px", "gt_pos_px", "pred_pos_px",
        "tp", "fp", "tn", "fn", "precision", "recall", "dice", "f1", "iou", "fp_rate", "pr_auc_continuous",
    ]
    with open(OUT_DIR / "threshold_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Save JSON
    payload = {
        "phase": "6B.2_validation_threshold_calibration",
        "device_used": str(device),
        "torch_version": torch.__version__,
        "val_patches_valid_gt0": len(val_ds),
        "val_patches_dropped_empty": val_ds.dropped_empty_valid,
        "val_events": APPROVED_VAL_EVENTS,
        "thresholds_evaluated": THRESHOLDS,
        "train_split_used": False,
        "test_split_used": False,
        "model_weights_modified": False,
        "overall_preferred_checkpoint": pref_name,
        "selected_threshold_for_later_use": results[pref_name]["best_threshold_by_dice"],
        "checkpoints": results,
    }
    (OUT_DIR / "threshold_metrics.json").write_text(json.dumps(payload, indent=2))

    # Plot curves
    plot_threshold_curves(results, OUT_DIR / "threshold_curves.png")

    print(
        f"\nDONE Phase 6B.2 | Preferred checkpoint: {pref_name} (Epoch {results[pref_name]['epoch']}) | "
        f"Best val thr={results[pref_name]['best_threshold_by_dice']:.2f} | "
        f"Dice={results[pref_name]['best_pooled_at_best_dice_thr']['dice']:.6f} | "
        f"PR-AUC(cont)={results[pref_name]['pr_auc_continuous_pooled']:.6f}"
    )


if __name__ == "__main__":
    main()
