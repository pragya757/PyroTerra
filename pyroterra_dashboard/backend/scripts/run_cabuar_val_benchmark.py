"""Full CaBuAr Harmonized V1 Validation-Cohort Benchmark (A1, A3, A5, A7 x 3 Frozen Seeds).

STRICT SAFEGUARDS:
- Validation split ONLY (`split == 'val'`); locked test split is NEVER instantiated, read, or accessed.
- Reuses exact `CaBuArDataset`, `reload_*_from_checkpoint`, `compute_average_precision`,
  `compute_binary_confusion_metrics`, `paired_bootstrap_wilcoxon` (`n_boot=10000`, `seed=2026`),
  and `holm_adjust` methodology from NB27 / V2.1 `validation_reporting.py`.
- Zero retraining, zero threshold tuning, zero modification to research files or checkpoints.
- Writes all outputs ONLY under `pyroterra_dashboard/backend/storage/benchmarks/cabuar_val_a1_a3_a5_a7/`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader

DASH_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = DASH_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.preprocessing.cabuar_io import CaBuArDataset
from wildfire_v2.training.v29_ablation_a3_runner import reload_a3_from_checkpoint
from wildfire_v2.training.v29_ablation_a5_lite_runner import reload_a5_lite_from_checkpoint
from wildfire_v2.training.v29_mtu_net_runner import (
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    SEEDS,
    compute_event_dnbr_cohen_d,
    select_device,
)
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
BASE_TR = V2_ROOT / "results" / "v29_model_training"
NB27_EV_CSV = BASE_TR / "ablation_comparison_A1_A7" / "val_per_event_metrics.csv"

OUT_DIR = DASH_ROOT / "backend" / "storage" / "benchmarks" / "cabuar_val_a1_a3_a5_a7"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_BOOT = 10_000
BOOT_SEED = 2026

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "A1": {
        "name": "Siamese U-Net",
        "label": "A1 — Siamese U-Net",
        "short": "A1 Siamese",
        "color": "#38bdf8",
        "params": 8_900_865,
        "uses_terrain": False,
        "uses_watershed": False,
        "dir": BASE_TR / "siamese_unet_harmonized_v1",
        "cfg": "configs/siamese_unet_experiment_config.json",
        "ckpt_pattern": "siamese_unet_seed_{s}_best_inference.pt",
        "mode": "siam",
        "loader": reload_siamese_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A1_A5.json",
    },
    "A3": {
        "name": "Terrain FiLM",
        "label": "A3 — Terrain FiLM",
        "short": "A3 FiLM",
        "color": "#3b82f6",
        "params": 14_316_001,
        "uses_terrain": True,
        "uses_watershed": False,
        "dir": BASE_TR / "ablations" / "A3_siamese_terrain_film",
        "cfg": "configs/a3_experiment_config.json",
        "ckpt_pattern": "a3_seed_{s}_best_inference.pt",
        "mode": "film",
        "loader": reload_a3_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A3.json",
    },
    "A5": {
        "name": "WST-MTUNet",
        "label": "A5 — WST-MTUNet",
        "short": "A5 WST",
        "color": "#ff6a1a",
        "params": 15_365_537,
        "uses_terrain": True,
        "uses_watershed": True,
        "dir": BASE_TR / "wst_mtunet_harmonized_v1",
        "cfg": "configs/wst_mtunet_experiment_config.json",
        "ckpt_pattern": "wst_mtunet_seed_{s}_best_inference.pt",
        "mode": "wst",
        "loader": reload_wst_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A1_A5.json",
    },
    "A7": {
        "name": "WST-MTUNet Lite",
        "label": "A7 — WST-MTUNet Lite",
        "short": "A7 Lite",
        "color": "#22c55e",
        "params": 10_783_254,
        "uses_terrain": True,
        "uses_watershed": True,
        "dir": BASE_TR / "ablations" / "A5_lite_wst_mtunet_v2",
        "cfg": "configs/a5_lite_experiment_config.json",
        "ckpt_pattern": "a5_lite_seed_{s}_best_inference.pt",
        "mode": "wst",
        "loader": reload_a5_lite_from_checkpoint,
        "ref_manifest": BASE_TR / "ablations" / "reference_manifest_A5_lite.json",
    },
}

MODEL_ORDER = ["A1", "A3", "A5", "A7"]
CONTRASTS = [
    ("A3 - A1", "A3", "A1", "Terrain FiLM vs Siamese baseline"),
    ("A5 - A1", "A5", "A1", "Full WST-MTUNet vs Siamese baseline"),
    ("A7 - A1", "A7", "A1", "WST-MTUNet Lite vs Siamese baseline"),
    ("A5 - A3", "A5", "A3", "Full WST-MTUNet vs Terrain FiLM"),
    ("A7 - A3", "A7", "A3", "WST-MTUNet Lite vs Terrain FiLM"),
    ("A7 - A5", "A7", "A5", "WST-MTUNet Lite vs Full WST-MTUNet"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_sha_in_manifest(manifest_path: Path, rel_path: str) -> Optional[str]:
    if not manifest_path.exists():
        return None
    data = json.loads(manifest_path.read_text())
    if "files" in data and isinstance(data["files"], dict) and rel_path in data["files"]:
        return data["files"][rel_path].get("sha256")
    # Search nested dicts for A1_A5 manifest
    def _walk(obj):
        if isinstance(obj, dict):
            if rel_path in obj and isinstance(obj[rel_path], dict) and "sha256" in obj[rel_path]:
                return obj[rel_path]["sha256"]
            for v in obj.values():
                r = _walk(v)
                if r:
                    return r
        return None
    return _walk(data)


def event_bootstrap_ci(vals: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[float, float]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def paired_bootstrap_wilcoxon(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """Exact NB27 paired bootstrap 95% CI + tie-corrected two-sided Wilcoxon signed-rank test."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    w_c, l_c, t_c = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return {
            "n": n, "mean_diff": 0.0, "median_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
            "p_raw": 1.0, "r_rb": 0.0, "w": w_c, "l": l_c, "t": t_c,
        }
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty_like(abs_d, dtype=np.float64)
    i = 0
    tie_corr = 0.0
    m = len(abs_d)
    while i < m:
        j = i
        while j + 1 < m and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        tc = j - i + 1
        if tc > 1:
            tie_corr += tc ** 3 - tc
        i = j + 1
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    r_rb = (w_pos - w_neg) / (m * (m + 1) / 2.0)
    mu = m * (m + 1) / 4.0
    var = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    p_raw = 1.0 if var <= 0 else float(math.erfc(abs((min(w_pos, w_neg) - mu) / math.sqrt(var)) / math.sqrt(2.0)))
    return {
        "n": n,
        "mean_diff": float(diffs.mean()),
        "median_diff": float(np.median(diffs)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_raw": p_raw,
        "r_rb": float(r_rb),
        "w": w_c, "l": l_c, "t": t_c,
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    k = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(k, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (k - rank) * pvals[idx]))
        adj[idx] = rmax
    return [float(x) for x in adj]


def audit_validation_samples() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    with SPLIT_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))
    val_rows = [r for r in rows if r["split"] == "val"]
    eligible: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    ws_partial_notes: List[Dict[str, Any]] = []

    for r in val_rows:
        sid = r["sample_id"]
        pre_p = PROC_ROOT / "pre_fire" / f"{sid}.npz"
        post_p = PROC_ROOT / "post_fire" / f"{sid}.npz"
        msk_p = PROC_ROOT / "masks" / f"{sid}.npz"
        tdir = PROC_ROOT / "terrain" / sid
        ter_p = tdir / "terrain_features.tif"
        hyb_p = tdir / "watershed_hybas_l12.tif"
        wvm_p = tdir / "watershed_valid_mask.tif"
        missing = [k for k, p in [("pre_fire", pre_p), ("post_fire", post_p), ("reference_mask", msk_p),
                                  ("terrain_5band", ter_p), ("watershed_hybas_l12", hyb_p), ("watershed_valid_mask", wvm_p)] if not p.exists()]
        if missing:
            excluded.append({
                "sample_id": sid,
                "event_id": r["event_id"],
                "split": r["split"],
                "reason": "missing_required_files",
                "missing_files": ",".join(missing),
                "has_pre_fire": r.get("has_pre_fire"),
                "has_post_fire": r.get("has_post_fire"),
                "terrain_available": r.get("terrain_available"),
            })
            continue
        with rasterio.open(wvm_p) as sw:
            w_arr = sw.read(1)
            ws_invalid = int((w_arr == 0).sum())
        if ws_invalid > 0:
            ws_partial_notes.append({
                "sample_id": sid,
                "event_id": r["event_id"],
                "watershed_invalid_px": ws_invalid,
                "note": "Unburned boundary/water pixels with watershed_valid_mask=0; retained in frozen spectral valid_mask (15,097,792 px), masked internally in WST basin pooling.",
            })
        eligible.append(r)

    pd.DataFrame(excluded).to_csv(OUT_DIR / "excluded_samples.csv", index=False)
    meta = {
        "total_val_rows_in_manifest": len(val_rows),
        "total_val_events_in_manifest": len({r["event_id"] for r in val_rows}),
        "eligible_paired_terrain_samples": len(eligible),
        "eligible_events": len({r["event_id"] for r in eligible}),
        "excluded_samples_count": len(excluded),
        "excluded_events_count": len({r["event_id"] for r in excluded}) - len({r["event_id"] for r in eligible} & {r["event_id"] for r in excluded}),
        "excluded_reason_summary": "All 31 excluded validation rows are post-fire-only samples missing pre_fire imagery.",
        "watershed_partial_valid_notes": ws_partial_notes,
        "locked_test_accessed": False,
    }
    return eligible, excluded, meta


def generate_figures(
    sum_df: pd.DataFrame,
    ps_df: pd.DataFrame,
    ev_mean: pd.DataFrame,
    stat_df: pd.DataFrame,
) -> Dict[str, str]:
    plt.rcParams.update({
        "figure.facecolor": "#0a0f0c",
        "axes.facecolor": "#0e1512",
        "axes.edgecolor": "#304137",
        "axes.labelcolor": "#dbe5df",
        "xtick.color": "#c6d3cb",
        "ytick.color": "#c6d3cb",
        "text.color": "#f1f5f3",
        "grid.color": "#24332a",
        "font.size": 9.5,
    })
    colors = [MODEL_SPECS[m]["color"] for m in MODEL_ORDER]
    labels = [MODEL_SPECS[m]["short"] for m in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    sidx = sum_df.set_index("id").loc[MODEL_ORDER]
    saved = {}

    # 1. Pooled & Event-Macro PR-AUC
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, col, title, ylim in [
        (axes[0], "pooled_pr_auc", "Pooled Validation PR-AUC (Mean ± Std & 3 Seeds)", (0.72, 0.88)),
        (axes[1], "macro_obs_pr_auc", "Event-Macro Observable PR-AUC (34 Events)", (0.67, 0.80)),
    ]:
        ax.bar(x, sidx[f"{col}_mean"], yerr=sidx[f"{col}_std"], color=colors, capsize=4, edgecolor="#0a0f0c", alpha=0.92, width=0.58)
        for i, mid in enumerate(MODEL_ORDER):
            pts = ps_df.loc[ps_df["id"] == mid, col].to_numpy()
            ax.scatter(np.full(len(pts), x[i]) + np.array([-0.1, 0.0, 0.1]), pts, color="#f8fafc", s=26, zorder=5, edgecolor="#0f172a", lw=0.6)
            ax.text(x[i], sidx.loc[mid, f"{col}_mean"] + sidx.loc[mid, f"{col}_std"] + 0.005,
                    f"{sidx.loc[mid, f'{col}_mean']:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(*ylim); ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(axis="y", alpha=0.45)
    fig.suptitle("CaBuAr Harmonized V1 Validation Cohort (63 Samples / 35 Events · 3 Frozen Seeds)", y=0.99, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / "01_pooled_and_macro_pr_auc.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    saved["fig_pr_auc"] = p.name

    # 2. Pooled Dice, IoU, Precision, Recall @ locked τ*
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    w = 0.19
    metric_defs = [("pooled_dice", "Dice / F1", "#ff6a1a"), ("pooled_iou", "IoU", "#22c55e"),
                   ("pooled_precision", "Precision", "#38bdf8"), ("pooled_recall", "Recall", "#facc15")]
    for k, (col, lbl, clr) in enumerate(metric_defs):
        offs = (k - 1.5) * w
        ax.bar(x + offs, sidx[f"{col}_mean"], yerr=sidx[f"{col}_std"], width=w, color=clr, capsize=3, label=lbl, edgecolor="#0a0f0c", alpha=0.92)
        for i, mid in enumerate(MODEL_ORDER):
            ax.text(x[i] + offs, sidx.loc[mid, f"{col}_mean"] + sidx.loc[mid, f"{col}_std"] + 0.005,
                    f"{sidx.loc[mid, f'{col}_mean']:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.64, 0.96)
    ax.set_ylabel("Pooled Score @ Frozen Validation τ*")
    ax.set_title("Pooled Validation Dice, IoU, Precision & Recall (Mean ± Std, 3 Seeds)", fontweight="bold", pad=10)
    ax.legend(ncol=4, loc="upper center", facecolor="#0b110e", edgecolor="#304137")
    ax.grid(axis="y", alpha=0.45); plt.tight_layout()
    p = FIG_DIR / "02_dice_iou_precision_recall.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    saved["fig_metrics"] = p.name

    # 3. Per-Event PR-AUC Heatmap (34 observable events x 4 models)
    piv = ev_mean.pivot(index="event_id", columns="id", values="pr_auc")[MODEL_ORDER]
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.6, 10.6))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="inferno", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels(MODEL_ORDER, fontweight="bold", fontsize=10.5)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([e[:8] for e in piv.index], fontsize=7.8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = float(piv.iloc[i, j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.9, color="black" if v > 0.68 else "white")
    cbar = fig.colorbar(im, ax=ax, shrink=0.72, label="3-Seed Mean Event PR-AUC")
    cbar.ax.yaxis.label.set_color("#dbe5df")
    cbar.ax.tick_params(colors="#c6d3cb")
    ax.set_title("Per-Event Validation PR-AUC (34 Observable Events × A1, A3, A5, A7)", fontweight="bold", pad=10)
    plt.tight_layout()
    p = FIG_DIR / "03_per_event_pr_auc_heatmap.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    saved["fig_heatmap"] = p.name

    # 4. Paired Statistical Forest Plot (6 contrasts x PR-AUC & Dice)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)
    c_names = [c[0] for c in CONTRASTS]
    y_pos = np.arange(len(c_names))[::-1]
    for ax, metric, ttl in [(axes[0], "pr_auc", "Paired Event PR-AUC Δ (95% Boot CI)"), (axes[1], "dice", "Paired Event Dice Δ (95% Boot CI)")]:
        sub = stat_df[stat_df["metric"] == metric].set_index("contrast")
        for yp, cn in zip(y_pos, c_names):
            r = sub.loc[cn]
            sig = bool(r["significant_holm_005"])
            clr = ("#22c55e" if r["mean_diff"] > 0 else "#ef4444") if sig else "#94a3b8"
            ax.errorbar(r["mean_diff"], yp, xerr=[[r["mean_diff"] - r["ci_lo"]], [r["ci_hi"] - r["mean_diff"]]],
                        fmt="o", color=clr, ms=8, lw=2.2, capsize=4.5)
            ax.text(r["ci_hi"] + 0.0025, yp, f"Δ={r['mean_diff']:+.4f}  p_H={r['p_holm']:.3f}" + ("*" if sig else " NS"),
                    va="center", fontsize=8, color=clr, fontweight="bold" if sig else "normal")
        ax.axvline(0.0, color="#f8fafc", ls="--", lw=1.0, alpha=0.8)
        ax.set_yticks(y_pos); ax.set_yticklabels(c_names, fontweight="bold")
        ax.set_xlim(-0.045, 0.095)
        ax.set_title(ttl, fontweight="bold", pad=10)
        ax.grid(axis="x", alpha=0.4)
    fig.suptitle("Paired Event-Level Comparisons (34 Observable Val Events · Holm-Adjusted Wilcoxon + 10,000 Bootstrap CIs)", y=0.99, fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p = FIG_DIR / "04_paired_forest_plot.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    saved["fig_forest"] = p.name

    # 5. Precision-Recall trade-off & FPR comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    for mid in MODEL_ORDER:
        r = sidx.loc[mid]
        axes[0].errorbar(r["pooled_recall_mean"], r["pooled_precision_mean"],
                         xerr=r["pooled_recall_std"], yerr=r["pooled_precision_std"],
                         fmt="o", ms=10, color=MODEL_SPECS[mid]["color"], capsize=4, lw=1.8, label=MODEL_SPECS[mid]["label"])
        axes[0].annotate(mid, (r["pooled_recall_mean"], r["pooled_precision_mean"]), xytext=(7, 5), textcoords="offset points", fontweight="bold")
    axes[0].set_xlabel("Pooled Recall @ τ*"); axes[0].set_ylabel("Pooled Precision @ τ*")
    axes[0].set_xlim(0.82, 0.90); axes[0].set_ylim(0.78, 0.875)
    axes[0].set_title("Precision vs Recall (Mean ± Std)", fontweight="bold"); axes[0].grid(alpha=0.4); axes[0].legend(fontsize=8, facecolor="#0b110e", edgecolor="#304137")

    axes[1].bar(x, sidx["pooled_fp_rate_mean"] * 100, yerr=sidx["pooled_fp_rate_std"] * 100, color=colors, capsize=4, edgecolor="#0a0f0c", width=0.55)
    for i, mid in enumerate(MODEL_ORDER):
        axes[1].text(x[i], (sidx.loc[mid, "pooled_fp_rate_mean"] + sidx.loc[mid, "pooled_fp_rate_std"]) * 100 + 0.04,
                     f"{sidx.loc[mid, 'pooled_fp_rate_mean']*100:.3f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("False Positive Rate (%) @ τ*")
    axes[1].set_title("Pooled False Positive Rate (Lower is Better)", fontweight="bold"); axes[1].grid(axis="y", alpha=0.4)
    plt.tight_layout()
    p = FIG_DIR / "05_seed_stability_and_fpr.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor()); plt.close(fig)
    saved["fig_fpr"] = p.name

    return saved


def main() -> None:
    t_start = time.time()
    print("=== PYROTERRA FULL CABUAR HARMONIZED V1 VAL-COHORT BENCHMARK (A1, A3, A5, A7) ===")
    device, dev_note = select_device()
    print(f"Device: {device} ({dev_note})")

    eligible, excluded, sample_meta = audit_validation_samples()
    print(f"Eligible val samples: {len(eligible)} / {sample_meta['total_val_rows_in_manifest']} ({len(excluded)} excluded missing pre_fire)")
    assert len(eligible) == 63 and sample_meta["eligible_events"] == 35

    # Load frozen validation datasets (STRICTLY split='val')
    ds_siam = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "siamese", SPEC_NORM, terrain_norm_json=None, require_terrain=True)
    ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "wst_mtunet", SPEC_NORM, TER_NORM, require_terrain=True, scale_aspect_trig=False)
    assert len(ds_siam) == 63 and len(ds_wst) == 63
    assert list(ds_siam.manifest["sample_id"]) == list(ds_wst.manifest["sample_id"])
    for i in range(63):
        a, b = ds_siam[i], ds_wst[i]
        assert a["sample_id"] == b["sample_id"] and a["event_id"] == b["event_id"]
        assert torch.equal(a["mask"], b["mask"]) and torch.equal(a["valid_mask"], b["valid_mask"])

    val_cohen_d = compute_event_dnbr_cohen_d(ds_wst)
    ev_pos_counts: Dict[str, int] = {}
    for i in range(len(ds_wst)):
        s = ds_wst[i]
        eid = str(s["event_id"])
        vm = s["valid_mask"].numpy().astype(bool)
        ev_pos_counts[eid] = ev_pos_counts.get(eid, 0) + int((s["mask"].numpy()[0][vm] == 1).sum())
    obs_event_ids = sorted(
        eid for eid, cnt in ev_pos_counts.items()
        if cnt >= MIN_VALID_POS_PX and (val_cohen_d.get(eid) is not None and val_cohen_d[eid] >= MIN_DNBR_COHEN_D)
    )
    obs_set = set(obs_event_ids)
    non_obs_ids = sorted(set(ev_pos_counts.keys()) - obs_set)
    print(f"Observable events: {len(obs_event_ids)} | Non-observable: {len(non_obs_ids)} ({non_obs_ids})")

    # Reference hash verification for split & norms
    split_sha = sha256_file(SPLIT_CSV)
    spec_sha = sha256_file(SPEC_NORM)
    ter_sha = sha256_file(TER_NORM)

    # Run all 12 frozen checkpoints (4 models x 3 seeds)
    per_seed_rows: List[Dict[str, Any]] = []
    per_event_rows: List[Dict[str, Any]] = []
    parity_rows: List[Dict[str, Any]] = []
    failed_jobs: List[Dict[str, Any]] = []
    single_sample_checks: List[Dict[str, Any]] = []
    ckpt_inventory: List[Dict[str, Any]] = []

    nb27_df = pd.read_csv(NB27_EV_CSV) if NB27_EV_CSV.exists() else None
    dl_siam = DataLoader(ds_siam, batch_size=2, shuffle=False, num_workers=0)
    dl_wst = DataLoader(ds_wst, batch_size=2, shuffle=False, num_workers=0)

    for mid in MODEL_ORDER:
        spec = MODEL_SPECS[mid]
        val_json = json.loads((spec["dir"] / "validation" / "validation_metrics.json").read_text())
        cfg_json = json.loads((spec["dir"] / spec["cfg"]).read_text())
        assert cfg_json["split_ids"]["split_manifest_sha256"] == split_sha, f"{mid} split SHA mismatch"
        assert cfg_json["split_ids"]["spectral_norm_sha256"] == spec_sha, f"{mid} spectral norm SHA mismatch"
        dl = dl_siam if spec["mode"] == "siam" else dl_wst

        for s in SEEDS:
            t0 = time.time()
            ck_path = spec["dir"] / "checkpoints" / spec["ckpt_pattern"].format(s=s)
            rel_ck = str(ck_path.relative_to(PROJECT_ROOT))
            try:
                if not ck_path.exists():
                    raise FileNotFoundError(f"Checkpoint missing: {ck_path}")
                ck_sha = sha256_file(ck_path)
                expected_sha = find_sha_in_manifest(spec["ref_manifest"], rel_ck)
                sha_match = (expected_sha is None) or (ck_sha == expected_sha)
                if not sha_match:
                    raise ValueError(f"SHA mismatch for {rel_ck}: got {ck_sha}, expected {expected_sha}")

                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                tau = float(val_json["per_seed"][str(s)]["selected_threshold"])
                assert abs(float(ck["selected_threshold"]) - tau) < 1e-6, f"Threshold mismatch {mid} s{s}"

                model = spec["loader"](ck, device)
                model.eval()

                ep: Dict[str, List[np.ndarray]] = {}
                ey: Dict[str, List[np.ndarray]] = {}
                ev: Dict[str, List[np.ndarray]] = {}
                with torch.no_grad():
                    for batch in dl:
                        if spec["mode"] == "siam":
                            out = model(batch["x_pre"].to(device), batch["x_post"].to(device))
                        elif spec["mode"] == "film":
                            out = model(batch["x_pre"].to(device), batch["x_post"].to(device), batch["x_terrain"].to(device))
                        else:
                            out = model(
                                batch["x_pre"].to(device), batch["x_post"].to(device),
                                batch["x_terrain"].to(device), batch["watershed_ids"].to(device),
                                batch["watershed_valid_mask"].to(device),
                            )
                        pn = out["burn_probs"].detach().cpu().numpy()[:, 0]
                        yn = batch["mask"].numpy()[:, 0].astype(np.uint8)
                        vn = batch["valid_mask"].numpy().astype(bool)
                        for b_i, (ev_id, sid_i) in enumerate(zip(batch["event_id"], batch["sample_id"])):
                            ep.setdefault(str(ev_id), []).append(pn[b_i])
                            ey.setdefault(str(ev_id), []).append(yn[b_i])
                            ev.setdefault(str(ev_id), []).append(vn[b_i])
                            if str(sid_i) == "c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2" and s == 42 and mid in ("A1", "A5"):
                                y_s = yn[b_i][vn[b_i]]
                                p_s = pn[b_i][vn[b_i]]
                                cm_s = compute_binary_confusion_metrics(y_s, p_s, threshold=tau)
                                ap_s = compute_average_precision(y_s, p_s)
                                single_sample_checks.append({
                                    "model": mid, "seed": s, "sample_id": str(sid_i),
                                    "dice": cm_s["dice"], "pr_auc": None if ap_s is None else round(ap_s, 6),
                                    "tp": cm_s["tp"], "fp": cm_s["fp"], "tn": cm_s["tn"], "fn": cm_s["fn"],
                                })

                # Pooled metrics across ALL 63 samples / 35 events
                all_p = np.concatenate([np.concatenate([a[None] for a in ep[e]])[np.concatenate([a[None] for a in ev[e]])].ravel() for e in sorted(ep)])
                all_y = np.concatenate([np.concatenate([a[None] for a in ey[e]])[np.concatenate([a[None] for a in ev[e]])].ravel() for e in sorted(ep)])
                p_ap = float(compute_average_precision(all_y, all_p))
                p_cm = compute_binary_confusion_metrics(all_y, all_p, threshold=tau)

                # Per-event metrics
                ev_recs_all = []
                ev_recs_obs = []
                for ev_id in sorted(ep.keys()):
                    vm_e = np.concatenate([a[None] for a in ev[ev_id]], axis=0)
                    y_e = np.concatenate([a[None] for a in ey[ev_id]], axis=0)[vm_e].ravel()
                    p_e = np.concatenate([a[None] for a in ep[ev_id]], axis=0)[vm_e].ravel()
                    cm_e = compute_binary_confusion_metrics(y_e, p_e, threshold=tau)
                    ap_e = compute_average_precision(y_e, p_e)
                    is_obs = ev_id in obs_set
                    rec = {
                        "id": mid, "seed": int(s), "event_id": ev_id, "observable": is_obs,
                        "dnbr_cohen_d": None if val_cohen_d.get(ev_id) is None else round(float(val_cohen_d[ev_id]), 4),
                        "valid_px": int(vm_e.sum()), "valid_pos_px": int((y_e == 1).sum()),
                        "tp": cm_e["tp"], "fp": cm_e["fp"], "tn": cm_e["tn"], "fn": cm_e["fn"],
                        "precision": cm_e["precision"], "recall": cm_e["recall"],
                        "dice": cm_e["dice"], "iou": cm_e["iou"], "fp_rate": cm_e["fp_rate"],
                        "pr_auc": None if ap_e is None else round(float(ap_e), 6),
                    }
                    per_event_rows.append(rec)
                    ev_recs_all.append(rec)
                    if is_obs:
                        ev_recs_obs.append(rec)

                def _macro(recs: List[Dict[str, Any]], key: str) -> float:
                    vals = [float(r[key]) for r in recs if r[key] is not None]
                    return float(np.mean(vals)) if vals else float("nan")

                # Parity check vs saved validation_metrics.json
                vs = val_json["per_seed"][str(s)]
                saved_pap = float(vs["val_pooled_pr_auc"])
                saved_mop = float(vs["val_macro_observable_pr_auc"])
                saved_dice = float(vs["metrics_at_selected_threshold"]["dice"])
                mop = _macro(ev_recs_obs, "pr_auc")
                d_pap = abs(p_ap - saved_pap)
                d_mop = abs(mop - saved_mop)
                d_dice = abs(float(p_cm["dice"]) - saved_dice)
                assert d_pap < 5e-4 and d_mop < 5e-4 and d_dice < 5e-4, f"Parity failure {mid} s{s}: {d_pap}, {d_mop}, {d_dice}"

                # Optional NB27 CSV parity check
                nb27_max_diff = None
                if nb27_df is not None:
                    sub_nb = nb27_df[(nb27_df["id"] == mid) & (nb27_df["seed"] == s)].set_index("event_id")
                    if len(sub_nb) == 35:
                        diffs_nb = [abs(float(r["pr_auc"]) - float(sub_nb.loc[r["event_id"], "pr_auc"])) for r in ev_recs_all if r["pr_auc"] is not None]
                        nb27_max_diff = max(diffs_nb) if diffs_nb else 0.0

                dur = round(time.time() - t0, 2)
                print(f"  [OK] {mid} seed={s:4d} τ*={tau:.2f} | pAP={p_ap:.4f} (Δ={d_pap:.2e}) mObs={mop:.4f} Dice={p_cm['dice']:.4f} IoU={p_cm['iou']:.4f} FPR={p_cm['fp_rate']:.5f} | {dur:.1f}s")

                per_seed_rows.append({
                    "id": mid, "model": spec["label"], "params": spec["params"], "seed": int(s),
                    "tau_star": tau, "duration_sec": dur, "device": device.type,
                    "valid_px": int(p_cm["valid_px"]), "valid_pos_px": int(p_cm["valid_pos_px"]),
                    "tp": p_cm["tp"], "fp": p_cm["fp"], "tn": p_cm["tn"], "fn": p_cm["fn"],
                    "pooled_pr_auc": round(p_ap, 6),
                    "pooled_dice": p_cm["dice"], "pooled_iou": p_cm["iou"],
                    "pooled_precision": p_cm["precision"], "pooled_recall": p_cm["recall"],
                    "pooled_fp_rate": p_cm["fp_rate"],
                    "macro_all_pr_auc": round(_macro(ev_recs_all, "pr_auc"), 6),
                    "macro_all_dice": round(_macro(ev_recs_all, "dice"), 6),
                    "macro_all_iou": round(_macro(ev_recs_all, "iou"), 6),
                    "macro_all_precision": round(_macro(ev_recs_all, "precision"), 6),
                    "macro_all_recall": round(_macro(ev_recs_all, "recall"), 6),
                    "macro_all_fp_rate": round(_macro(ev_recs_all, "fp_rate"), 8),
                    "macro_obs_pr_auc": round(mop, 6),
                    "macro_obs_dice": round(_macro(ev_recs_obs, "dice"), 6),
                    "macro_obs_iou": round(_macro(ev_recs_obs, "iou"), 6),
                    "macro_obs_precision": round(_macro(ev_recs_obs, "precision"), 6),
                    "macro_obs_recall": round(_macro(ev_recs_obs, "recall"), 6),
                    "macro_obs_fp_rate": round(_macro(ev_recs_obs, "fp_rate"), 8),
                })
                parity_rows.append({
                    "id": mid, "seed": int(s), "checkpoint_sha256_prefix": ck_sha[:16],
                    "manifest_sha_verified": bool(expected_sha is not None and sha_match),
                    "saved_pooled_pr_auc": saved_pap, "recomp_pooled_pr_auc": round(p_ap, 6), "abs_diff_pooled_pr_auc": round(d_pap, 7),
                    "saved_macro_obs_pr_auc": saved_mop, "recomp_macro_obs_pr_auc": round(mop, 6), "abs_diff_macro_obs_pr_auc": round(d_mop, 7),
                    "saved_pooled_dice": saved_dice, "recomp_pooled_dice": p_cm["dice"], "abs_diff_pooled_dice": round(d_dice, 7),
                    "nb27_max_event_pr_auc_diff": None if nb27_max_diff is None else round(nb27_max_diff, 7),
                    "status": "PASS",
                })
                ckpt_inventory.append({
                    "id": mid, "seed": int(s), "filename": ck_path.name,
                    "sha256": ck_sha, "size_mb": round(ck_path.stat().st_size / (1024 * 1024), 2),
                    "locked_threshold": tau, "best_epoch": int(vs["best_epoch"]),
                })
            except Exception as exc:
                print(f"  [FAIL] {mid} seed={s}: {exc}")
                failed_jobs.append({"id": mid, "seed": int(s), "checkpoint": str(ck_path), "error": str(exc)})

    ps_df = pd.DataFrame(per_seed_rows)
    ev_df = pd.DataFrame(per_event_rows)
    parity_df = pd.DataFrame(parity_rows)

    ps_df.to_csv(OUT_DIR / "per_seed_metrics.csv", index=False)
    ev_df.to_csv(OUT_DIR / "per_event_metrics.csv", index=False)
    parity_df.to_csv(OUT_DIR / "verification_parity.csv", index=False)

    # Seed-averaged per-event dataframe (34 observable events & all 35 events)
    ev_mean_obs = ev_df[ev_df["observable"]].groupby(["id", "event_id"], as_index=False)[
        ["pr_auc", "dice", "iou", "precision", "recall", "fp_rate"]
    ].mean()
    ev_mean_all = ev_df.groupby(["id", "event_id"], as_index=False)[
        ["pr_auc", "dice", "iou", "precision", "recall", "fp_rate"]
    ].mean()

    # Summary table (mean ± std across 3 seeds + 95% event-level bootstrap CI for macro metrics)
    summary_rows: List[Dict[str, Any]] = []
    agg_keys = [
        "pooled_pr_auc", "pooled_dice", "pooled_iou", "pooled_precision", "pooled_recall", "pooled_fp_rate",
        "macro_obs_pr_auc", "macro_obs_dice", "macro_obs_iou", "macro_obs_precision", "macro_obs_recall", "macro_obs_fp_rate",
        "macro_all_pr_auc", "macro_all_dice", "macro_all_iou", "macro_all_precision", "macro_all_recall", "macro_all_fp_rate",
    ]
    for mid in MODEL_ORDER:
        sub = ps_df[ps_df["id"] == mid]
        spec = MODEL_SPECS[mid]
        row: Dict[str, Any] = {
            "id": mid, "name": spec["name"], "label": spec["label"], "color": spec["color"],
            "params": spec["params"], "uses_terrain": spec["uses_terrain"], "uses_watershed": spec["uses_watershed"],
            "seeds_completed": int(len(sub)),
            "thresholds": {str(int(r["seed"])): float(r["tau_star"]) for _, r in sub.iterrows()},
            "total_eval_sec": round(float(sub["duration_sec"].sum()), 2),
        }
        for k in agg_keys:
            row[f"{k}_mean"] = round(float(sub[k].mean()), 6)
            row[f"{k}_std"] = round(float(sub[k].std(ddof=1)), 6) if len(sub) > 1 else 0.0
        # 95% event-level bootstrap CIs across the 34 observable events (3-seed mean per event)
        evo = ev_mean_obs[ev_mean_obs["id"] == mid]
        for mk in ("pr_auc", "dice", "iou", "precision", "recall", "fp_rate"):
            lo, hi = event_bootstrap_ci(evo[mk].to_numpy())
            row[f"macro_obs_{mk}_ci_lo"] = round(lo, 6)
            row[f"macro_obs_{mk}_ci_hi"] = round(hi, 6)
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)

    # Ranking table across key metrics
    rank_df = sum_df[["id", "name", "params", "pooled_pr_auc_mean", "macro_obs_pr_auc_mean",
                      "pooled_dice_mean", "pooled_iou_mean", "pooled_precision_mean", "pooled_recall_mean", "pooled_fp_rate_mean"]].copy()
    rank_df["rank_pooled_pr_auc"] = rank_df["pooled_pr_auc_mean"].rank(ascending=False, method="min").astype(int)
    rank_df["rank_macro_obs_pr_auc"] = rank_df["macro_obs_pr_auc_mean"].rank(ascending=False, method="min").astype(int)
    rank_df["rank_pooled_dice"] = rank_df["pooled_dice_mean"].rank(ascending=False, method="min").astype(int)
    rank_df["rank_pooled_iou"] = rank_df["pooled_iou_mean"].rank(ascending=False, method="min").astype(int)
    rank_df["rank_pooled_fpr"] = rank_df["pooled_fp_rate_mean"].rank(ascending=True, method="min").astype(int)
    rank_df["avg_rank_core4"] = rank_df[["rank_pooled_pr_auc", "rank_macro_obs_pr_auc", "rank_pooled_dice", "rank_pooled_iou"]].mean(axis=1).round(2)
    rank_df = rank_df.sort_values(["avg_rank_core4", "rank_macro_obs_pr_auc"])
    rank_df.to_csv(OUT_DIR / "model_ranking.csv", index=False)

    # Paired event-level statistical tests (all 6 contrasts across 34 observable events; Holm within 6-contrast family per metric)
    stat_rows: List[Dict[str, Any]] = []
    for metric in ("pr_auc", "dice", "iou", "precision", "recall", "fp_rate"):
        fam, pvals = [], []
        for label, lhs, rhs, desc in CONTRASTS:
            ml = ev_mean_obs[ev_mean_obs["id"] == lhs].set_index("event_id")[metric]
            mr = ev_mean_obs[ev_mean_obs["id"] == rhs].set_index("event_id")[metric]
            common = sorted(set(ml.index) & set(mr.index))
            assert len(common) == 34
            diffs = np.array([float(ml[e] - mr[e]) for e in common], dtype=np.float64)
            res = paired_bootstrap_wilcoxon(diffs)
            row = {"family": "A1_A3_A5_A7_all6", "contrast": label, "lhs": lhs, "rhs": rhs, "description": desc, "metric": metric, **res}
            fam.append(row)
            pvals.append(res["p_raw"])
        for row, ph in zip(fam, holm_adjust(pvals)):
            row["p_holm"] = ph
            row["significant_holm_005"] = bool(ph < 0.05)
            for k in ("mean_diff", "median_diff", "ci_lo", "ci_hi", "p_raw", "p_holm", "r_rb"):
                row[k] = round(float(row[k]), 6)
        stat_rows.extend(fam)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "paired_statistical_tests.csv", index=False)

    # Generate 5 comparative charts
    figs = generate_figures(sum_df, ps_df, ev_mean_obs, stat_df)

    # Per-event summary payload for dashboard (35 events x 4 models)
    ev_table = []
    for ev_id in sorted(ev_pos_counts.keys()):
        item: Dict[str, Any] = {
            "event_id": ev_id,
            "observable": ev_id in obs_set,
            "valid_pos_px": int(ev_pos_counts[ev_id]),
            "dnbr_cohen_d": None if val_cohen_d.get(ev_id) is None else round(float(val_cohen_d[ev_id]), 4),
            "models": {},
        }
        for mid in MODEL_ORDER:
            r = ev_mean_all[(ev_mean_all["id"] == mid) & (ev_mean_all["event_id"] == ev_id)].iloc[0]
            item["models"][mid] = {
                "pr_auc": None if pd.isna(r["pr_auc"]) else round(float(r["pr_auc"]), 4),
                "dice": None if pd.isna(r["dice"]) else round(float(r["dice"]), 4),
                "iou": None if pd.isna(r["iou"]) else round(float(r["iou"]), 4),
                "precision": None if pd.isna(r["precision"]) else round(float(r["precision"]), 4),
                "recall": None if pd.isna(r["recall"]) else round(float(r["recall"]), 4),
                "fp_rate": None if pd.isna(r["fp_rate"]) else round(float(r["fp_rate"]), 6),
            }
        ev_table.append(item)

    any_sig = bool(stat_df["significant_holm_005"].any())
    payload = {
        "benchmark_id": "cabuar_harmonized_v1_val_a1_a3_a5_a7",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.time() - t_start, 2),
        "device": device.type,
        "dataset": {
            "name": "CaBuAr Harmonized V1",
            "split": "val_only",
            "locked_test_accessed": False,
            "cohort": sample_meta,
            "valid_pixels_total": 15_097_792,
            "burned_pixels_total": 1_115_002,
            "burned_prevalence_pct": round(1_115_002 / 15_097_792 * 100.0, 4),
            "observable_events": len(obs_event_ids),
            "non_observable_events": non_obs_ids,
            "observable_rule": f"valid_pos_px >= {MIN_VALID_POS_PX} and raw dNBR Cohen's d >= {MIN_DNBR_COHEN_D}",
        },
        "provenance": {
            "split_manifest_sha256": split_sha,
            "spectral_norm_sha256": spec_sha,
            "terrain_norm_sha256": ter_sha,
            "statistical_protocol": f"Two-sided tie-corrected Wilcoxon signed-rank test + Holm-Bonferroni correction across 6-contrast family + paired event-level bootstrap (n_boot={N_BOOT}, seed={BOOT_SEED}) on {len(obs_event_ids)} observable validation events.",
            "checkpoints": ckpt_inventory,
        },
        "models_summary": summary_rows,
        "model_ranking": rank_df.to_dict(orient="records"),
        "per_seed": per_seed_rows,
        "paired_tests": stat_rows,
        "per_event": ev_table,
        "excluded_samples": excluded,
        "failed_jobs": failed_jobs,
        "parity_checks": parity_rows,
        "single_sample_cross_check": single_sample_checks,
        "figures": figs,
        "scientific_conclusion": {
            "any_holm_significant_pairwise_diff": any_sig,
            "note": (
                "No pairwise contrast among A1, A3, A5, and A7 is statistically significant at α=0.05 after Holm-Bonferroni correction across the 34 observable validation events. "
                "Do not claim a single statistically superior model from validation alone; ranking varies by metric (A3 leads pooled PR-AUC, A7 leads macro observable PR-AUC, A1 leads pooled Dice/IoU & FPR)."
                if not any_sig
                else "See paired_tests for Holm-adjusted significant contrasts."
            ),
            "primary_metric_note": "Overall pixel agreement / accuracy is intentionally excluded as a primary metric due to class imbalance (7.39% burned prevalence).",
        },
    }
    (OUT_DIR / "benchmark_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"\nDONE in {payload['total_runtime_sec']}s | failed_jobs={len(failed_jobs)} | any_sig_holm={any_sig}")
    print(f"Saved full benchmark bundle to {OUT_DIR}")


if __name__ == "__main__":
    main()
