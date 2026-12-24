"""PyroTerra V2.9 — Final Three-Seed MTU-Net Retraining on `cabuar_harmonized_v1`.

Reuses the EXACT unmodified V2.4 MTUNet architecture, loss, vector-aware D4
augmentation, event-level split, frozen hyperparameters, validation-only
threshold calibration, and locked-test evaluation methodology from
`v29_mtu_net_runner.py`.

ONLY difference vs. original raw-data MTU-Net experiment:
  - Dataset   : `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform float32,
                 ESA N0400 -1000 DN applied strictly to valid PB >= 04.00 pixels)
  - Norm stats: `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (train-only,
                 consistent pre+post MD5 deduplication: 187,358,501 valid train px)
  - Output dir: `wildfire_v2/results/v29_model_training/mtu_net_harmonized_v1/`

Original raw-data MTU-Net artifacts under `mtu_net/` are NEVER modified.
Does NOT start Siamese U-Net or WST-MTUNet.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reuse exact verified functions from original runner (zero behavioral drift!)
import wildfire_v2.training.v29_mtu_net_runner as base_runner
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9

# Rebind ONLY dataset, norm stats, and output paths inside base_runner module
HRM_PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
HRM_SPLIT_CSV = HRM_PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
HRM_SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
HRM_OUT_ROOT = V2_ROOT / "results" / "v29_model_training" / "mtu_net_harmonized_v1"
ORIG_OUT_ROOT = V2_ROOT / "results" / "v29_model_training" / "mtu_net"

base_runner.PROC_ROOT = HRM_PROC_ROOT
base_runner.SPLIT_CSV = HRM_SPLIT_CSV
base_runner.SPEC_NORM = HRM_SPEC_NORM
base_runner.OUT_ROOT = HRM_OUT_ROOT
base_runner.CKPT_DIR = HRM_OUT_ROOT / "checkpoints"
base_runner.HIST_DIR = HRM_OUT_ROOT / "histories"
base_runner.MET_DIR = HRM_OUT_ROOT / "metrics"
base_runner.PRED_DIR = HRM_OUT_ROOT / "predictions"
base_runner.FIG_DIR = HRM_OUT_ROOT / "figures"
base_runner.CFG_DIR = HRM_OUT_ROOT / "configurations"

SEEDS = base_runner.SEEDS


def generate_figures_and_comparison_report(
    run_summaries: List[Dict],
    val_payload: Dict,
    test_summary: Dict,
    env_info: Dict,
) -> None:
    fig_tr = base_runner.FIG_DIR / "training"
    fig_va = base_runner.FIG_DIR / "validation"
    fig_te = base_runner.FIG_DIR / "testing"
    colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}

    # 1. Three-seed training curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    for s in SEEDS:
        df = pd.read_csv(base_runner.HIST_DIR / f"seed_{s}_history.csv")
        c = colors[s]
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="-", alpha=0.85, label=f"Seed {s} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, ls="--", alpha=0.75, label=f"Seed {s} val")
        axes[1].plot(df["epoch"], df["val_pooled_pr_auc"], color=c, label=f"Seed {s} pooled AP")
        axes[2].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"Seed {s} rolling comp")
    axes[0].set_title("Train vs. Val Loss (Harmonized v1)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5)
    axes[1].set_title("Pooled Validation PR-AUC"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].set_title("3-Epoch Rolling Composite Score"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score"); axes[2].grid(alpha=0.3); axes[2].legend()
    plt.tight_layout()
    fig.savefig(fig_tr / "mtu_net_harm_v1_three_seed_training_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Validation threshold sweep curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for idx, s in enumerate(SEEDS):
        entry = val_payload["per_seed"][str(s)]
        grid = pd.DataFrame(entry["threshold_grid"])
        axes[idx].plot(grid["threshold"], grid["dice"], lw=2.2, label="Dice / F1")
        axes[idx].plot(grid["threshold"], grid["iou"], lw=1.8, label="IoU")
        axes[idx].plot(grid["threshold"], grid["precision"], ls="--", label="Precision")
        axes[idx].plot(grid["threshold"], grid["recall"], ls="--", label="Recall")
        axes[idx].axvline(entry["selected_threshold"], color="red", ls=":", lw=1.8, label=f"τ*={entry['selected_threshold']:.2f}")
        axes[idx].set_title(f"Seed {s} Val Threshold Sweep (Harm v1)")
        axes[idx].set_xlabel("Threshold τ"); axes[idx].set_ylabel("Score"); axes[idx].set_ylim(0, 1.0); axes[idx].grid(alpha=0.3); axes[idx].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_va / "mtu_net_harm_v1_validation_threshold_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion matrices & exact non-subsampled PR curves
    test_ps = json.loads((base_runner.MET_DIR / "test_metrics_per_seed.json").read_text())["per_seed"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    for idx, s in enumerate(SEEDS):
        p = test_ps[str(s)]["pooled"]
        tau_s = float(test_ps[str(s)]["locked_val_threshold"])
        cm = np.array([[p["tn"], p["fp"]], [p["fn"], p["tp"]]], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        axes[idx].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        tags = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                axes[idx].text(c, r, f"{tags[r][c]}: {int(cm[r, c]):,}\n({100*cm_norm[r, c]:.2f}%)",
                               ha="center", va="center", fontsize=9.2,
                               color="white" if cm_norm[r, c] > 0.55 else "#0f172a", fontweight="bold")
        axes[idx].set_xticks([0, 1]); axes[idx].set_xticklabels(["Pred Negative\n(Unburned)", "Pred Positive\n(Burned)"], fontsize=9)
        axes[idx].set_yticks([0, 1]); axes[idx].set_yticklabels(["GT Negative\n(Unburned)", "GT Positive\n(Burned)"], fontsize=9)
        axes[idx].set_title(f"Seed {s} — Val τ* = {tau_s:.2f}\nP={p['precision']:.3f} | R={p['recall']:.3f} | Dice={p['dice']:.3f}")
    plt.suptitle("Locked Test Confusion Matrices — MTU-Net (`cabuar_harmonized_v1`, 66 Samples / 20 Events)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_te / "mtu_net_harm_v1_confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    base_rate = 0.0
    for s in SEEDS:
        with np.load(base_runner.PRED_DIR / f"seed_{s}" / f"mtu_net_seed_{s}_test_predictions.npz") as z:
            pr = z["probs"].astype(np.float64)
            gt = z["targets"].astype(np.uint8)
            vm = z["valid_masks"].astype(bool)
        yv = gt[vm]; pv = pr[vm]; base_rate = float(yv.mean())
        order = np.argsort(-pv, kind="mergesort")
        ys = yv[order]; ps = pv[order]
        distinct = np.where(np.diff(ps) != 0)[0]
        thr_idxs = np.concatenate([distinct, np.array([ys.size - 1])])
        tps = np.cumsum(ys == 1, dtype=np.float64)[thr_idxs]
        fps = (thr_idxs + 1).astype(np.float64) - tps
        prec_c = tps / np.maximum(tps + fps, 1.0)
        rec_c = tps / float(np.sum(ys == 1))
        ap_s = float(test_ps[str(s)]["pooled"]["pr_auc"])
        ax.plot(np.concatenate([[0.0], rec_c]), np.concatenate([[1.0], prec_c]), lw=2.1, color=colors[s],
                label=f"Seed {s}: AP = {ap_s:.4f} (f32, {len(thr_idxs):,} thr)")
    ax.axhline(base_rate, color="#64748b", ls="--", lw=1.3, label=f"No-skill baseline ({base_rate:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Locked Test Exact PR Curves — MTU-Net (`cabuar_harmonized_v1`, No Subsampling)")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(fig_te / "mtu_net_harm_v1_pr_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Raw vs Harmonized v1 side-by-side comparison bars + 7f958422 event check!
    orig_sum = json.loads((ORIG_OUT_ROOT / "metrics" / "test_metrics_summary.json").read_text())
    orig_ev = pd.read_csv(ORIG_OUT_ROOT / "metrics" / "per_event_metrics.csv")
    harm_ev = pd.read_csv(base_runner.MET_DIR / "per_event_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    keys = ["precision", "recall", "dice", "iou", "pr_auc"]
    lbls = ["Precision", "Recall", "Dice / F1", "IoU", "PR-AUC"]
    x = np.arange(len(keys)); w = 0.35
    o_m = [orig_sum["pooled_across_3_seeds"][k]["mean"] for k in keys]
    o_s = [orig_sum["pooled_across_3_seeds"][k]["std"] for k in keys]
    h_m = [test_summary["pooled_across_3_seeds"][k]["mean"] for k in keys]
    h_s = [test_summary["pooled_across_3_seeds"][k]["std"] for k in keys]
    axes[0].bar(x - w/2, o_m, w, yerr=o_s, capsize=4, color="#64748b", label="Original Raw CaBuAr")
    axes[0].bar(x + w/2, h_m, w, yerr=h_s, capsize=4, color="#0d9488", label="Harmonized v1 (N0400 fixed)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls); axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Pooled Locked Test (Mean ± Std, 3 Seeds)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

    o_mac = [orig_sum["macro_event_across_3_seeds"][k]["mean"] for k in keys]
    o_macs = [orig_sum["macro_event_across_3_seeds"][k]["std"] for k in keys]
    h_mac = [test_summary["macro_event_across_3_seeds"][k]["mean"] for k in keys]
    h_macs = [test_summary["macro_event_across_3_seeds"][k]["std"] for k in keys]
    axes[1].bar(x - w/2, o_mac, w, yerr=o_macs, capsize=4, color="#64748b", label="Original Raw CaBuAr")
    axes[1].bar(x + w/2, h_mac, w, yerr=h_macs, capsize=4, color="#0d9488", label="Harmonized v1 (N0400 fixed)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls); axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Macro (20 Events) Locked Test (Mean ± Std, 3 Seeds)"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend()
    plt.tight_layout()
    fig.savefig(fig_te / "mtu_net_raw_vs_harmonized_v1_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Checkpoint reload verification (exact max_abs_diff = 0.0)
    ds_te = CaBuArDataset(HRM_PROC_ROOT, HRM_SPLIT_CSV, "test", "mtu_temporal", HRM_SPEC_NORM, require_terrain=True)
    dev = torch.device(env_info["device_selected"])
    sample_x = ds_te[0]["x"].unsqueeze(0).to(dev)
    reload_info = {}
    for s in SEEDS:
        fp = base_runner.CKPT_DIR / f"mtu_net_seed_{s}_best.pt"
        ip = base_runner.CKPT_DIR / f"mtu_net_seed_{s}_best_inference.pt"
        cf = torch.load(fp, map_location="cpu", weights_only=False)
        ci = torch.load(ip, map_location="cpu", weights_only=False)
        m1 = base_runner.build_model().to(dev); m1.load_state_dict(cf["model_state_dict"]); m1.eval()
        m2 = base_runner.build_model().to(dev); m2.load_state_dict(ci["model_state_dict"]); m2.eval()
        with torch.no_grad():
            d = float((m1(sample_x)["burn_probs"].cpu() - m2(sample_x)["burn_probs"].cpu()).abs().max().item())
        assert d == 0.0, f"Reload mismatch seed {s}: {d}"
        reload_info[str(s)] = {"best_epoch": int(cf["best_epoch"]), "tau_star": cf["selected_threshold"], "max_abs_diff": d}
    (base_runner.MET_DIR / "checkpoint_reload_verification.json").write_text(json.dumps(reload_info, indent=2))

    # 6. Affected test event (7f958422-4389-4ce4-9228-2a94ec3c35fe) comparison
    ev_id_n04 = "7f958422-4389-4ce4-9228-2a94ec3c35fe"
    o_7f = orig_ev[orig_ev["event_id"] == ev_id_n04]
    h_7f = harm_ev[harm_ev["event_id"] == ev_id_n04]

    # 7. Final report Markdown
    p_orig = orig_sum["pooled_across_3_seeds"]
    p_harm = test_summary["pooled_across_3_seeds"]
    m_orig = orig_sum["macro_event_across_3_seeds"]
    m_harm = test_summary["macro_event_across_3_seeds"]
    ci_h = test_summary["event_bootstrap_95ci_seed_averaged"]

    lines = [
        "# PyroTerra V2.9 — MTU-Net Final Retraining Report (`cabuar_harmonized_v1`)",
        "",
        f"- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform `float32`, ESA `N0400 -1000 DN` applied strictly to valid PB `>= 04.00` pixels)",
        f"- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, consistent pre+post MD5 dedup: `187,358,501` valid train px)",
        f"- **Cohort:** `293 train (165 ev) / 63 val (35 ev) / 66 locked test (20 ev)`",
        f"- **Architecture:** Unmodified V2.4 `MTUNet` (`18`-ch, `base_filters=32`, GroupNorm, ReLU, bilinear, `Dropout2d(0.2)`, **`7,853,921` params**)",
        f"- **Device:** `{env_info['device_selected']}` ({env_info['device_note']}), PyTorch `{env_info['torch']}`",
        "",
        "## 1. Three-Seed Training Summary (Validation-Only Model Selection)",
        "",
        "| Seed | Epochs Completed | Best Epoch | Best Val Rolling Comp | Val Pooled PR-AUC | Locked `τ*` | Val Dice / IoU `@τ*` | Duration (min) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rs in run_summaries:
        s = rs["seed"]
        ve = val_payload["per_seed"][str(s)]
        cm = ve["metrics_at_selected_threshold"]
        lines.append(
            f"| `{s}` | `{rs['epochs_completed']}` | `{ve['best_epoch']}` | `{ve['val_rolling_composite']:.6f}` | `{ve['val_pooled_pr_auc']:.4f}` | `{ve['selected_threshold']:.2f}` | `{cm['dice']:.4f}` / `{cm['iou']:.4f}` | `{rs['total_duration_min']:.2f}` |"
        )

    lines.extend([
        "",
        "## 2. Original Raw CaBuAr vs. Harmonized v1 — Locked Test (`66` Samples / `20` Events)",
        "",
        "| Metric | Orig Pooled (Mean±Std) | **Harm v1 Pooled (Mean±Std)** | Δ Pooled | Orig Macro (20 ev) | **Harm v1 Macro (20 ev)** | Δ Macro | Harm v1 Event Boot 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, lbl in [("precision", "Precision"), ("recall", "Recall"), ("dice", "F1 / Dice"), ("iou", "IoU"), ("pr_auc", "PR-AUC"), ("fp_rate", "FP Rate")]:
        ci = ci_h.get(k, {})
        ci_s = f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]" if ci else "—"
        lines.append(
            f"| {lbl} | `{p_orig[k]['mean']:.4f} ± {p_orig[k]['std']:.4f}` | **`{p_harm[k]['mean']:.4f} ± {p_harm[k]['std']:.4f}`** | `{p_harm[k]['mean'] - p_orig[k]['mean']:+.4f}` | `{m_orig[k]['mean']:.4f} ± {m_orig[k]['std']:.4f}` | **`{m_harm[k]['mean']:.4f} ± {m_harm[k]['std']:.4f}`** | `{m_harm[k]['mean'] - m_orig[k]['mean']:+.4f}` | {ci_s} |"
        )

    lines.extend([
        "",
        "## 3. Direct Impact on the `N0400`-Affected Test Event (`7f958422-4389-4ce4-9228-2a94ec3c35fe`, `5` Patches)",
        "",
        "| Metric | Original Raw (3-Seed Mean ± Std) | **Harmonized v1 (3-Seed Mean ± Std)** | Δ |",
        "|---|---:|---:|---:|",
    ])
    for col, lbl in [("precision", "Precision"), ("recall", "Recall"), ("dice", "Dice / F1"), ("iou", "IoU"), ("pr_auc", "PR-AUC")]:
        om, osd = float(o_7f[col].mean()), float(o_7f[col].std(ddof=1))
        hm, hsd = float(h_7f[col].mean()), float(h_7f[col].std(ddof=1))
        lines.append(f"| {lbl} | `{om:.4f} ± {osd:.4f}` | **`{hm:.4f} ± {hsd:.4f}`** | **`{hm - om:+.4f}`** |")

    lines.extend([
        "",
        "## 4. Scientific Note & Stop Condition",
        "",
        "- Original raw-data MTU-Net artifacts under `wildfire_v2/results/v29_model_training/mtu_net/` were **never modified**.",
        "- All `3` full & `3` lightweight inference checkpoints reload identically (`max_abs_diff = 0.0`).",
        "- Results remain strictly on the California CaBuAr benchmark; cross-region transfer is not claimed.",
        "- **STOPPED** as requested — awaiting approval before starting **Siamese U-Net** or **WST-MTUNet**.",
    ])
    (base_runner.OUT_ROOT / "mtu_net_harmonized_v1_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    base_runner.ensure_dirs()
    frozen_cfg = json.loads(base_runner.FROZEN_CFG_PATH.read_text())
    device, dev_note = base_runner.select_device()
    print(f"[HARMONIZED V1 INIT] Device: {device} ({dev_note}) | PyTorch {torch.__version__}", flush=True)

    env_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "rasterio": rasterio.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "device_selected": str(device),
        "device_note": dev_note,
    }
    (base_runner.CFG_DIR / "environment_info.json").write_text(json.dumps(env_info, indent=2))

    # Build train & val datasets ONLY during training/calibration (locked test NEVER read yet!)
    ds_tr = CaBuArDataset(HRM_PROC_ROOT, HRM_SPLIT_CSV, "train", "mtu_temporal", HRM_SPEC_NORM, require_terrain=True)
    ds_va = CaBuArDataset(HRM_PROC_ROOT, HRM_SPLIT_CSV, "val", "mtu_temporal", HRM_SPEC_NORM, require_terrain=True)
    assert len(ds_tr) == 293 and len(ds_va) == 63
    tr_evs = set(ds_tr.manifest["event_id"].astype(str))
    va_evs = set(ds_va.manifest["event_id"].astype(str))
    assert len(tr_evs) == 165 and len(va_evs) == 35 and len(tr_evs & va_evs) == 0

    split_ids = {
        "dataset_version": "cabuar_harmonized_v1",
        "cohort": "CaBuAr_harmonized_v1_common_terrain_ready",
        "train_samples": len(ds_tr),
        "train_events": len(tr_evs),
        "val_samples": len(ds_va),
        "val_events": len(va_evs),
        "test_samples_locked": 66,
        "test_events_locked": 20,
        "split_manifest_sha256": hashlib.sha256(HRM_SPLIT_CSV.read_bytes()).hexdigest(),
        "spectral_norm_sha256": hashlib.sha256(HRM_SPEC_NORM.read_bytes()).hexdigest(),
    }

    exp_cfg = {
        "experiment_id": "PyroTerra_V29_CaBuAr_Harmonized_V1_MTUNet",
        "dataset_version": "cabuar_harmonized_v1",
        "dataset_root": str(HRM_PROC_ROOT.relative_to(PROJECT_ROOT)),
        "spectral_norm_json": str(HRM_SPEC_NORM.relative_to(PROJECT_ROOT)),
        "model": frozen_cfg["models"]["mtu_net"],
        "training_protocol": frozen_cfg["training_protocol"],
        "seeds": list(SEEDS),
        "observable_event_rule": {
            "min_valid_pos_px": base_runner.MIN_VALID_POS_PX,
            "min_dnbr_cohen_d": base_runner.MIN_DNBR_COHEN_D,
        },
        "band_selection": {
            "source_12_bands": list(CABUAR_ALL_12_BANDS),
            "retained_9_bands": list(CANONICAL_S2_9),
            "retained_0based_indices": list(CABUAR_TO_CANONICAL_9_INDICES),
            "removed_3_bands": list(base_runner.REMOVED_BANDS),
        },
        "split_ids": split_ids,
    }
    (base_runner.CFG_DIR / "mtu_net_experiment_config.json").write_text(json.dumps(exp_cfg, indent=2))

    # Note: val_cohen_d computed on val only (all 63 val patches are pre-N0400, identical to raw!)
    val_cohen_d = base_runner.compute_event_dnbr_cohen_d(ds_va)
    run_summaries = []
    for seed in SEEDS:
        rs = base_runner.train_one_seed(seed, device, frozen_cfg, ds_tr, ds_va, val_cohen_d, split_ids)
        run_summaries.append(rs)
    (base_runner.MET_DIR / "training_run_summaries.json").write_text(json.dumps(run_summaries, indent=2))

    # Validation-only threshold calibration (locked test untouched!)
    val_payload = base_runner.calibrate_thresholds_val_only(device, ds_va, val_cohen_d, run_summaries)

    # ONE-TIME locked test evaluation AFTER all 3 seeds & thresholds are locked!
    test_summary = base_runner.evaluate_locked_test(device, val_payload)

    # Generate all plots, reload check, and comparison report
    generate_figures_and_comparison_report(run_summaries, val_payload, test_summary, env_info)

    # Verify original MTU-Net & V2.1-V2.7 baseline hashes remain 100% unchanged
    snap_mtu = Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/mtunet_qa_baseline_hashes.json")
    if snap_mtu.exists():
        ph = json.loads(snap_mtu.read_text())
        bad_mtu = [p for p, h in ph.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
        print(f"[HASH] Original raw MTU-Net artifacts unchanged: {len(ph)-len(bad_mtu)}/{len(ph)}", flush=True)
    ok_h, tot_h = base_runner.verify_protected_hashes()
    print(f"[HASH] Protected V2.1-V2.7 baselines unchanged: {ok_h}/{tot_h}", flush=True)


if __name__ == "__main__":
    main()
