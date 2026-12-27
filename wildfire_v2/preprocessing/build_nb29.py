"""Builder for PyroTerra V2.9 Notebook 29: Independent Geographic Generalization Audit (Zero-Shot FLOGA).

Evaluates frozen CaBuAr-trained checkpoints (`MTU-Net`, `Siamese U-Net / A1`, `WST-MTUNet / A5`,
and `A5-Lite / A7`, 3 seeds each = 12 checkpoints) zero-shot on ALL 44 non-test FLOGA V2 events
(`6 x 20 m` native-resolution matched + `38 x 60 m` cross-resolution; Greece/Aegean 2017–2021).

STRICT SAFEGUARDS:
  - ZERO CaBuAr locked-test access.
  - ZERO FLOGA locked-test access (`2019/637342_48`, `2021/887929_754` strictly excluded!).
  - ZERO retraining, ZERO fine-tuning, ZERO threshold tuning on FLOGA.
  - Applies CaBuAr's EXACT frozen train-only spectral & terrain normalization stats (never FLOGA stats!).
  - Loads FLOGA S2 bands STRICTLY BY HEADER NAME (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`).
  - Zero modifications to existing models, checkpoints, splits, reports, or manifests.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "29_v29_external_generalization_floga.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    cells.append(md("""
# PyroTerra V2.9 — Independent Geographic Generalization Audit (Zero-Shot CaBuAr → FLOGA V2)

**Objective:** Test whether PyroTerra's **CaBuAr-trained (California)** frozen models generalize zero-shot to **geographically independent Greek/Aegean wildfires (FLOGA V2, `2017–2021`)**, with **`0` overlapping bounding boxes (`IoU = 0.000000`)** between datasets.

**Evaluated frozen models (`3` seeds `42, 123, 2024` = `12` checkpoints):**
- `MTU-Net` (`mtu_net_harmonized_v1`, `7,853,921` params, `τ* = 0.45, 0.50, 0.60`)
- `Siamese U-Net (A1)` (`siamese_unet_harmonized_v1`, `8,900,865` params, `τ* = 0.75, 0.60, 0.60`)
- `WST-MTUNet (A5)` (`wst_mtunet_harmonized_v1`, `15,365,537` params, `τ* = 0.45, 0.40, 0.80`)
- `A5-Lite (A7)` (`A5_lite_wst_mtunet_v2`, `10,783,254` params, `τ* = 0.30, 0.70, 0.75`)

> **Strict Safeguards:** Zero CaBuAr locked-test access; zero FLOGA locked-test access (`44` non-test events evaluated: **`6 × 20 m`** native-resolution matched + **`38 × 60 m`** cross-resolution); zero retraining/fine-tuning; zero threshold tuning; **CaBuAr's exact frozen train-only spectral & terrain normalization stats** applied verbatim to FLOGA; bands loaded **by header name** (`CANONICAL_S2_9`).
"""))

    # ── 1. Setup, Compatibility Matrix & Domain-Shift Documentation ──────────
    cells.append(md("## 1. Compatibility Matrix, Independence Audit & Frozen Normalization Shift"))
    cells.append(code("""
import hashlib
import json
import sys
import time
from pathlib import Path

from IPython.display import Image as IPyImage, display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import torch

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT.name != "wildfire_project" and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
assert PROJECT_ROOT.name == "wildfire_project"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import (
    compute_average_precision,
    compute_binary_confusion_metrics,
)
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.floga_io import (
    CANONICAL_S2_9,
    DEFAULT_SCL_EXCLUDE,
    build_valid_mask,
    read_s2_named_window,
)
from wildfire_v2.training.v29_ablation_a5_lite_runner import (
    reload_a5_lite_from_checkpoint,
    verify_all_references_a1_to_a6,
)
from wildfire_v2.training.v29_mtu_net_runner import SEEDS, select_device
from wildfire_v2.training.v29_siamese_unet_harmonized_runner import reload_siamese_from_checkpoint
from wildfire_v2.training.v29_wst_mtunet_harmonized_runner import reload_wst_from_checkpoint

V2_ROOT = PROJECT_ROOT / "wildfire_v2"
BASE = V2_ROOT / "results" / "v29_model_training"
OUT_DIR = BASE.parent / "v29_external_validation_floga"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1) Five-dataset compatibility matrix
compat_rows = [
    {"dataset": "CaBuAr (harmonized v1)", "classification": "Source Benchmark", "region": "California, USA (2015–2022)",
     "pre_post_s2": "YES (424 paired / 602 total)", "binary_burn_mask": "YES {0,1}",
     "canonical_9_bands": "YES (of 12 L2A)", "resolution": "20 m (UTM 32610/11)",
     "cloud_nodata_mask": "No SCL; validity mask", "terrain_hybas_l12": "YES (600/602, GLO-30 + L12)",
     "overlap_with_cabuar_train": "SOURCE", "external_val_role": "In-domain source (66 test locked)"},
    {"dataset": "FLOGA V2 (GeoTIFFs)", "classification": "B — Compatible (with frozen-norm & tiling adaptation)", "region": "Greece / Aegean (2017–2021)",
     "pre_post_s2": "YES (46 events; 44 non-test)", "binary_burn_mask": "YES {0,1} (2=ignore)",
     "canonical_9_bands": "YES (by header name; 60m B8A safe)", "resolution": "20 m (7) / 60 m (39), UTM 32634/35",
     "cloud_nodata_mask": "YES (SCL + sea + nodata)", "terrain_hybas_l12": "YES (46/46, GLO-30 + L12)",
     "overlap_with_cabuar_train": "0 pairs (IoU=0.000000)", "external_val_role": "PRIMARY zero-shot external benchmark (44 non-test events)"},
    {"dataset": "Wildfires-CEMS", "classification": "C — Incompatible with temporal V2.9 models", "region": "Global CEMS (2017–2023)",
     "pre_post_s2": "NO (post-only)", "binary_burn_mask": "DEL {0,1} + GRA {0–4} (rapid map)",
     "canonical_9_bands": "YES (float32 × 1.0)", "resolution": "~10 m (EPSG:4326)",
     "cloud_nodata_mask": "YES (CloudSen12 CM)", "terrain_hybas_l12": "YES (431/431)",
     "overlap_with_cabuar_train": "0 pairs (IoU=0.000000)", "external_val_role": "Post-only Track B / GRA severity only (upstream dup EMSR226==EMSR247)"},
    {"dataset": "FireSR", "classification": "C — Incompatible (missing 7/9 bands; unacquired)", "region": "Canada (2017–2023)",
     "pre_post_s2": "README only (2 samples local)", "binary_burn_mask": "YES (NBAC)",
     "canonical_9_bands": "NO (only B12,B08,B04)", "resolution": "20 m + MODIS 250 m",
     "cloud_nodata_mask": "NO", "terrain_hybas_l12": "2/2 samples only",
     "overlap_with_cabuar_train": "0 pairs (IoU=0.000000)", "external_val_role": "Deferred (73.4 GB archive not downloaded)"},
    {"dataset": "burn2scar", "classification": "C — Incompatible (L1C TOA, post-only, scar-age)", "region": "S. Europe IT/ES/FR/EL (2020–2026)",
     "pre_post_s2": "NO (2-pass post-fire)", "binary_burn_mask": "Binary + 4-class scar age {0,2,3,7}",
     "canonical_9_bands": "YES (L1C TOA, NOT L2A BOA)", "resolution": "10 m (upsampled 20/60 m)",
     "cloud_nodata_mask": "Valid mask", "terrain_hybas_l12": "NO",
     "overlap_with_cabuar_train": "0 pairs (IoU=0.000000)", "external_val_role": "Separate single-date scar-age track only"},
]
compat_df = pd.DataFrame(compat_rows)
compat_df.to_csv(OUT_DIR / "dataset_compatibility_matrix.csv", index=False)
display(compat_df[["dataset", "classification", "pre_post_s2", "canonical_9_bands", "resolution", "terrain_hybas_l12", "overlap_with_cabuar_train"]])

# 2) Frozen CaBuAr train-only normalization stats (MUST be used verbatim!)
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
TER_NORM  = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
cab_spec = json.loads(SPEC_NORM.read_text())["cabuar_s2_l2a_9band"]
cab_ter  = json.loads(TER_NORM.read_text())["cabuar_terrain_5band_land_only"]
flo_spec = json.loads((V2_ROOT / "configs" / "floga_v2_train_norm_stats.json").read_text())["floga_v2_s2_l2a_9band"]
flo_ter  = json.loads((V2_ROOT / "configs" / "floga_v23_terrain_norm_stats.json").read_text())["floga_v23_terrain_5band_land_only"]

SPEC_MEAN = np.asarray(cab_spec["mean"], dtype=np.float32)
SPEC_STD  = np.asarray(cab_spec["std"], dtype=np.float32)
TER_MEAN  = np.asarray(cab_ter["mean"], dtype=np.float32)
TER_STD   = np.asarray(cab_ter["std"], dtype=np.float32)
assert tuple(cab_spec["bands"]) == CANONICAL_S2_9
assert cab_spec["computed_from_split"] == "train_only" and cab_ter["computed_from_split"] == "train_only"

# Shift plot (Fig 1)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
xb = np.arange(9)
axes[0].errorbar(xb - 0.14, SPEC_MEAN, yerr=SPEC_STD, fmt="o", capsize=3, color="#2563eb", label="CaBuAr (train-only, frozen)")
axes[0].errorbar(xb + 0.14, flo_spec["mean"], yerr=flo_spec["std"], fmt="s", capsize=3, color="#dc2626", label="FLOGA (Greece, ref only)")
axes[0].set_xticks(xb); axes[0].set_xticklabels(CANONICAL_S2_9); axes[0].set_ylabel("Surface Reflectance (0–1)")
axes[0].set_title("Spectral Domain Shift: FLOGA is +1.08σ to +1.80σ Brighter"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

z_ter = [(flo_ter["mean"][i] - TER_MEAN[i]) / TER_STD[i] for i in (0, 1, 4)]
axes[1].bar(np.arange(3), z_ter, color=["#0d9488", "#f59e0b", "#7c3aed"], edgecolor="#1e293b", lw=0.6)
axes[1].axhline(0, color="#0f172a", lw=1.0)
axes[1].set_xticks(np.arange(3)); axes[1].set_xticklabels(["Elevation", "Slope", "Rel. Elev (TPI)"])
axes[1].set_ylabel("Mean Shift in CaBuAr Train σ Units")
axes[1].set_title("Terrain Domain Shift (FLOGA − CaBuAr) / σ_CaBuAr"); axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
p1 = FIG_DIR / "01_floga_spectral_and_terrain_shift.png"
fig.savefig(p1, dpi=180, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(p1)))
"""))

    # ── 2. Load Resumable Zero-Shot Evaluation Results (from run_floga_external.py) ─
    cells.append(md("## 2. Load Zero-Shot Full-Scene `512 × 512` FLOGA Results (`44` Non-Test Events × `12` Frozen Checkpoints)"))
    cells.append(code("""
csv_path = OUT_DIR / "external_per_event_metrics.csv"
vis_path = OUT_DIR / "vis_cache.npz"
assert csv_path.exists() and vis_path.exists(), "Run run_floga_external.py first!"

ev_ext_df = pd.read_csv(csv_path)
print(f"Loaded {len(ev_ext_df)} rows across {ev_ext_df['event_id'].nunique()} non-test FLOGA events x {ev_ext_df['model'].nunique()} models x {ev_ext_df['seed'].nunique()} seeds.")
print("Resolution event counts:", ev_ext_df.drop_duplicates("event_id")["resolution"].value_counts().to_dict())
print("FLOGA split event counts (test excluded):", ev_ext_df.drop_duplicates("event_id")["floga_split"].value_counts().to_dict())
assert "test" not in set(ev_ext_df["floga_split"].unique()), "FLOGA locked test must NOT be included!"

vis_data = np.load(vis_path, allow_pickle=True)
vis_snaps = {"20m": [], "60m": []}
for res in ("20m", "60m"):
    cnt = int(vis_data[f"{res}_count"][0])
    for k in range(cnt):
        pfx = f"{res}_{k}"
        eid_v, pos_s = str(vis_data[f"{pfx}_meta"][0]), int(vis_data[f"{pfx}_meta"][1])
        vp = {
            "A1: Siamese": vis_data[f"{pfx}_p_A1"].astype(np.float32),
            "A5: WST-MTUNet": vis_data[f"{pfx}_p_A5"].astype(np.float32),
            "A7: A5-Lite": vis_data[f"{pfx}_p_A7"].astype(np.float32),
        }
        vis_snaps[res].append((
            pos_s, eid_v,
            vis_data[f"{pfx}_pre"].astype(np.float32),
            vis_data[f"{pfx}_post"].astype(np.float32),
            vis_data[f"{pfx}_vm"].astype(bool),
            vis_data[f"{pfx}_gt"].astype(np.uint8),
            vp,
        ))
print(f"Loaded visual overlays: 20m={len(vis_snaps['20m'])}, 60m={len(vis_snaps['60m'])}")
"""))

    # ── 3. Summary Tables, Bootstrap CIs & Figures ───────────────────────────
    cells.append(md("## 3. Zero-Shot External Metrics (`20 m` Native vs. `60 m` Cross-Res vs. Overall)"))
    cells.append(code("""
def boot_ci(vals, n_boot=10_000, seed=2026):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(vals) < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    bm = vals[idx].mean(axis=1)
    return float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))

obs_ext = ev_ext_df[ev_ext_df["valid_pos_px"] > 0].copy()
zero_pos_evs = sorted(set(ev_ext_df["event_id"]) - set(obs_ext["event_id"]))
print(f"Events with valid burned pixels: {obs_ext['event_id'].nunique()} | Zero-burned events excluded from macro averages: {zero_pos_evs}")

sum_rows = []
MODEL_ORDER = ["MTU-Net", "A1: Siamese", "A5: WST-MTUNet", "A7: A5-Lite"]
for subset_name, sub_df in [
    ("ALL_44_nonzero", obs_ext),
    ("20m_native_matched", obs_ext[obs_ext["resolution"] == "20m"]),
    ("60m_cross_resolution", obs_ext[obs_ext["resolution"] == "60m"]),
]:
    for mname in MODEL_ORDER:
        m_sub = sub_df[sub_df["model"] == mname]
        # Seed-level mean ± std of event-macro metrics
        seed_grp = m_sub.groupby("seed")[["pr_auc", "precision_star", "recall_star", "dice_star", "iou_star", "dice_050", "iou_050"]].mean()
        # Event-level seed-averaged values for bootstrap CI
        ev_grp = m_sub.groupby("event_id")[["pr_auc", "dice_star", "iou_star", "dice_050"]].mean()
        ci_ap = boot_ci(ev_grp["pr_auc"].to_numpy())
        ci_d  = boot_ci(ev_grp["dice_star"].to_numpy())
        sum_rows.append({
            "cohort": subset_name, "n_events": int(ev_grp.shape[0]), "model": mname,
            "macro_pr_auc_mean": float(seed_grp["pr_auc"].mean()), "macro_pr_auc_std": float(seed_grp["pr_auc"].std(ddof=1)),
            "pr_auc_boot_lo": ci_ap[0], "pr_auc_boot_hi": ci_ap[1],
            "macro_prec_star_mean": float(seed_grp["precision_star"].mean()), "macro_prec_star_std": float(seed_grp["precision_star"].std(ddof=1)),
            "macro_rec_star_mean": float(seed_grp["recall_star"].mean()), "macro_rec_star_std": float(seed_grp["recall_star"].std(ddof=1)),
            "macro_dice_star_mean": float(seed_grp["dice_star"].mean()), "macro_dice_star_std": float(seed_grp["dice_star"].std(ddof=1)),
            "dice_boot_lo": ci_d[0], "dice_boot_hi": ci_d[1],
            "macro_iou_star_mean": float(seed_grp["iou_star"].mean()), "macro_iou_star_std": float(seed_grp["iou_star"].std(ddof=1)),
            "macro_dice_050_mean": float(seed_grp["dice_050"].mean()), "macro_dice_050_std": float(seed_grp["dice_050"].std(ddof=1)),
        })

ext_sum_df = pd.DataFrame(sum_rows)
ext_sum_df.to_csv(OUT_DIR / "external_summary_comparison.csv", index=False)
display(ext_sum_df[["cohort", "n_events", "model", "macro_pr_auc_mean", "macro_pr_auc_std", "macro_dice_star_mean", "macro_iou_star_mean", "macro_prec_star_mean", "macro_rec_star_mean", "macro_dice_050_mean"]].round(4))

# Figures 2–6
plt.rcParams.update({"font.size": 9.8})
def save_show(fig, name):
    p = FIG_DIR / name
    fig.savefig(p, dpi=180, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(p)))

# Fig 2: 20m vs 60m vs All Macro PR-AUC and Dice
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
cohorts = [("20m_native_matched", "20 m Native (n=6)"), ("60m_cross_resolution", "60 m Cross-Res"), ("ALL_44_nonzero", "All Non-Zero")]
pal_m = {"MTU-Net": "#64748b", "A1: Siamese": "#0d9488", "A5: WST-MTUNet": "#7c3aed", "A7: A5-Lite": "#16a34a"}
xc = np.arange(len(cohorts)); w = 0.19
for ax, col_m, col_s, ttl in [
    (axes[0], "macro_pr_auc_mean", "macro_pr_auc_std", "Zero-Shot FLOGA Event-Macro PR-AUC"),
    (axes[1], "macro_dice_star_mean", "macro_dice_star_std", "Zero-Shot FLOGA Event-Macro Dice (@ CaBuAr τ*)"),
]:
    for i, mname in enumerate(MODEL_ORDER):
        vals = [ext_sum_df.loc[(ext_sum_df["cohort"]==c) & (ext_sum_df["model"]==mname), col_m].iloc[0] for c, _ in cohorts]
        errs = [ext_sum_df.loc[(ext_sum_df["cohort"]==c) & (ext_sum_df["model"]==mname), col_s].iloc[0] for c, _ in cohorts]
        ax.bar(xc + (i - 1.5)*w, vals, yerr=errs, width=w, capsize=3, color=pal_m[mname], label=mname, edgecolor="#1e293b", lw=0.5)
    ax.set_xticks(xc); ax.set_xticklabels([l for _, l in cohorts]); ax.set_ylim(0, 1.0); ax.set_title(ttl); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
save_show(fig, "02_external_20m_vs_60m_pr_auc_dice.png")

# Fig 3: Per-event Heatmap (all non-zero FLOGA events, PR-AUC)
piv = obs_ext.groupby(["event_id", "resolution", "model"])["pr_auc"].mean().unstack("model")[MODEL_ORDER]
piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(9.5, max(7.5, 0.25 * len(piv))))
im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels(MODEL_ORDER, fontweight="bold")
ax.set_yticks(range(len(piv))); ax.set_yticklabels([f"{e} ({r})" for e, r in piv.index], fontsize=7.0)
plt.colorbar(im, ax=ax, shrink=0.75, label="3-Seed Mean Event PR-AUC")
ax.set_title("Zero-Shot FLOGA Per-Event PR-AUC Heatmap (California → Greece)")
plt.tight_layout()
save_show(fig, "03_external_per_event_heatmap_20m_60m.png")

# Fig 4: In-Domain CaBuAr Locked Test vs External FLOGA 20m & 60m Drop (Macro PR-AUC)
cab_ref_macro_ap = {"MTU-Net": 0.4513, "A1: Siamese": 0.5359, "A5: WST-MTUNet": 0.5531}  # A7 test NEVER evaluated!
fig, ax = plt.subplots(figsize=(10.0, 4.7))
m3 = ["MTU-Net", "A1: Siamese", "A5: WST-MTUNet"]
x3 = np.arange(3)
ax.bar(x3 - 0.25, [cab_ref_macro_ap[m] for m in m3], width=0.24, color="#2563eb", label="CaBuAr In-Domain Test (20 ev, 20 m)")
ax.bar(x3, [ext_sum_df.loc[(ext_sum_df["cohort"]=="20m_native_matched") & (ext_sum_df["model"]==m), "macro_pr_auc_mean"].iloc[0] for m in m3], width=0.24, color="#16a34a", label="FLOGA Zero-Shot 20 m (6 ev)")
ax.bar(x3 + 0.25, [ext_sum_df.loc[(ext_sum_df["cohort"]=="60m_cross_resolution") & (ext_sum_df["model"]==m), "macro_pr_auc_mean"].iloc[0] for m in m3], width=0.24, color="#f59e0b", label="FLOGA Zero-Shot 60 m")
ax.set_xticks(x3); ax.set_xticklabels(m3); ax.set_ylim(0, 0.85); ax.set_ylabel("Event-Macro PR-AUC")
ax.set_title("In-Domain (California) vs. Zero-Shot Cross-Region (Greece) Macro PR-AUC"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.5)
plt.tight_layout()
save_show(fig, "04_cabuar_vs_floga_generalization_drop.png")

# Figs 5 & 6: Visual Prediction Overlays (Seed 42, Pre RGB | Post RGB | GT | A1 | A5 | A7 Overlay)
def stretch_rgb(arr):
    # B04, B03, B02 are indices 2, 1, 0 in CANONICAL_S2_9
    rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0.0, 0.3)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

cmap_ov = ListedColormap(["#000000", "#16a34a", "#dc2626", "#2563eb"])  # 0=TN, 1=TP, 2=FP, 3=FN
for res, fname in [("20m", "05_visual_predictions_20m_fires.png"), ("60m", "06_visual_predictions_60m_fires.png")]:
    snaps = vis_snaps[res]
    if not snaps:
        continue
    fig, axes = plt.subplots(len(snaps), 6, figsize=(21.0, 3.6 * len(snaps)))
    if len(snaps) == 1: axes = axes[None, :]
    for ri, (pos_c, eid, pre_r, post_r, vm, gt, preds) in enumerate(snaps):
        axes[ri, 0].imshow(stretch_rgb(pre_r)); axes[ri, 0].set_title(f"{eid}\\nPre-Fire RGB")
        axes[ri, 1].imshow(stretch_rgb(post_r)); axes[ri, 1].set_title(f"Post-Fire RGB ({res})")
        axes[ri, 2].imshow(np.where(vm, gt, np.nan), cmap="Reds", vmin=0, vmax=1); axes[ri, 2].set_title(f"GT Burn ({pos_c:,} px)")
        for ci, (mn, tau_s) in enumerate([("A1: Siamese", 0.75), ("A5: WST-MTUNet", 0.45), ("A7: A5-Lite", 0.30)]):
            pr = preds[mn]
            pred_b = (pr >= tau_s) & vm
            ov = np.zeros_like(gt, dtype=np.uint8)
            ov[pred_b & (gt == 1)] = 1  # TP green
            ov[pred_b & (gt == 0)] = 2  # FP red
            ov[(~pred_b) & (gt == 1) & vm] = 3  # FN blue
            axes[ri, 3 + ci].imshow(ov, cmap=cmap_ov, vmin=0, vmax=3)
            axes[ri, 3 + ci].set_title(f"{mn} S42 Overlay\\n(G=TP, R=FP, B=FN)")
        for ax in axes[ri]: ax.axis("off")
    plt.tight_layout()
    save_show(fig, fname)
"""))

    # ── 4. Write Protocol, Leakage Audit & Final Report + Verify Hashes ─────
    cells.append(md("## 4. Write External Validation Reports & Verify Immutable Reference Manifests"))
    cells.append(code("""
n_eval_ev = int(obs_ext["event_id"].nunique())
n_20m = int(obs_ext[obs_ext["resolution"] == "20m"]["event_id"].nunique())
n_60m = int(obs_ext[obs_ext["resolution"] == "60m"]["event_id"].nunique())

leak_md = [
    "# Geographic Independence & Leakage Audit (External Validation)",
    "",
    "- **CaBuAr ↔ FLOGA V2:** **`0` overlapping bounding boxes (`max IoU = 0.000000`)** — completely disjoint continents (California, USA `2015–2022` vs. Greece/Aegean `2017–2021`).",
    "- **CaBuAr ↔ Wildfires-CEMS:** `0` pairs (`IoU = 0.000000`), but CEMS is post-only (incompatible with temporal V2.9 models) and contains duplicate upstream event `EMSR226_AOI01_01 == EMSR247_AOI01_01`.",
    "- **CaBuAr ↔ FireSR:** `0` pairs (`IoU = 0.000000`), but FireSR lacks 7/9 canonical bands and full `73.4 GB` archive is unacquired.",
    "- **CaBuAr ↔ burn2scar:** `0` pairs (`IoU = 0.000000`), but burn2scar is `L1C TOA`, post-only, no terrain/watersheds, and scar-age labels.",
    "- **FLOGA locked test protection:** Both FLOGA locked test events (`2019/637342_48` and `2021/887929_754`) were **strictly excluded** from this external evaluation (`44` non-test events evaluated).",
    "- **Zero CaBuAr test access:** CaBuAr's `66`-sample locked test set was **NOT** touched during this audit.",
]
(OUT_DIR / "geographic_independence_leakage_audit.md").write_text("\\n".join(leak_md) + "\\n")

proto_md = [
    "# External Validation Protocol (Zero-Shot CaBuAr → FLOGA V2)",
    "",
    f"- **External dataset:** FLOGA V2 (`orion-ai-lab/FLOGA-GeoTIFFs`), Greece/Aegean (`2017–2021`).",
    f"- **Events evaluated:** **`{n_eval_ev}`** non-zero-burned, non-FLOGA-test events (`{n_20m}` × `20 m` native-res matched + `{n_60m}` × `60 m` cross-resolution). Zero-burned events excluded: `{zero_pos_evs}`.",
    "- **Spatial tiling:** Non-overlapping `512 × 512` windows covering 100% of every event's valid pixels (right/bottom edge zero-padded with `valid_mask=False`; **no spatial resampling**).",
    "- **Normalization:** CaBuAr's exact frozen train-only statistics (`cabuar_harmonized_v1_norm_stats.json` & `cabuar_terrain_norm_stats.json`; `aspect_sin/cos` raw `[-1,1]`; `HYBAS_ID` categorical `int64`). **Zero external statistics computed.**",
    "- **Band ordering:** Loaded strictly by GeoTIFF header name (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`), eliminating `sen2_60` `B8A` index ambiguity.",
    "- **Thresholds:** Locked CaBuAr validation `τ*` per checkpoint (no tuning on FLOGA), plus fixed `τ = 0.50` side-by-side.",
    "- **Valid-pixel mask:** Excludes `label==2`, sea (`sea_pre/post != 0`), `SCL (0,1,3,8,9,10)`, nodata (`65535` or all-zero), and non-finite pixels.",
]
(OUT_DIR / "external_validation_protocol.md").write_text("\\n".join(proto_md) + "\\n")

rep = [
    "# PyroTerra V2.9 — Independent Geographic Generalization Validation Report",
    "",
    "> **Zero-Shot External Test:** Frozen CaBuAr-trained checkpoints (`12` total: `4` models × `3` seeds) evaluated on **geographically independent FLOGA V2 (Greece/Aegean, `0` bbox overlap with CaBuAr)**. **Zero retraining, zero fine-tuning, zero external normalization, zero threshold tuning, zero CaBuAr or FLOGA locked-test access.**",
    "",
    "## 1. Compatibility Summary (`dataset_compatibility_matrix.csv`)",
    "- **Category A (directly compatible zero adaptation):** *None* (every external dataset has radiometric, resolution, or mask differences vs. CaBuAr).",
    "- **Category B (compatible after documented frozen-norm & tiling adaptation):** **FLOGA V2 (`44` non-test events: `6 × 20 m` + `38 × 60 m`)** — only dataset with paired pre/post S2 L2A, all `9` canonical bands, binary burn masks, identical `COPERNICUS/DEM/GLO30_2024_1` `5`-ch terrain, and `HydroBASINS L12` integer IDs.",
    "- **Category C (incompatible with temporal V2.9 models):** `Wildfires-CEMS` (post-only, `DEL`/`GRA`), `FireSR` (missing `7/9` bands, unacquired), `burn2scar` (`L1C TOA`, post-only, scar-age, no terrain).",
    "",
    "## 2. Zero-Shot FLOGA Event-Macro Results (`Mean ± Std` Across 3 Seeds, `10,000`-Draw Event Boot 95% CI)",
    "",
]
for cohort, title in [
    ("20m_native_matched", "### A. Native `20 m` Resolution Matched (`n = 6` events — isolates cross-region + radiometric shift)"),
    ("60m_cross_resolution", "### B. Cross-Resolution `60 m` (`n = 37/38` non-zero events — adds `3×` spatial coarsening)"),
    ("ALL_44_nonzero", "### C. All Non-Zero Non-Test FLOGA Events Combined"),
]:
    sub = ext_sum_df[ext_sum_df["cohort"] == cohort]
    rep.extend([title, "", "| Model | `n` | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |", "|---|---:|---|---:|---:|---:|---:|---:|"])
    for _, r in sub.iterrows():
        ci_a = f"[{r['pr_auc_boot_lo']:.3f}, {r['pr_auc_boot_hi']:.3f}]" if pd.notna(r["pr_auc_boot_lo"]) else "N/A"
        ci_d = f"[{r['dice_boot_lo']:.3f}, {r['dice_boot_hi']:.3f}]" if pd.notna(r["dice_boot_lo"]) else "N/A"
        rep.append(
            f"| **{r['model']}** | `{int(r['n_events'])}` "
            f"| `{r['macro_pr_auc_mean']:.4f} ± {r['macro_pr_auc_std']:.4f}` (`{ci_a}`) "
            f"| `{r['macro_dice_star_mean']:.4f} ± {r['macro_dice_star_std']:.4f}` (`{ci_d}`) "
            f"| `{r['macro_iou_star_mean']:.4f} ± {r['macro_iou_star_std']:.4f}` "
            f"| `{r['macro_prec_star_mean']:.4f}` | `{r['macro_rec_star_mean']:.4f}` | `{r['macro_dice_050_mean']:.4f}` |"
        )
    rep.append("")

rep.extend([
    "## 3. Domain Shift Causes Explaining Cross-Region Gaps",
    "- **Severe radiometric shift (`+1.08σ` to `+1.80σ` brighter in FLOGA):** Because models receive CaBuAr's frozen train-only z-scores, summer Mediterranean dry soils/shrubs enter every band `1.53×–2.57×` brighter than California forest baselines (`B02: 2.57×`, `B06/B07: +1.80σ`).",
    "- **Terrain shift:** FLOGA mean elevation is `341.4 ± 377.8 m` vs. CaBuAr `916.2 ± 728.7 m` (`-0.79σ` lower).",
    "- **Spatial resolution shift (`60 m` vs `20 m`):** `38` of `44` FLOGA events are `3×` coarser (`60 m`), blurring burn perimeters relative to `20 m` CaBuAr training patches.",
    "- **Masking asymmetry:** FLOGA excludes `SCL` clouds/shadows/cirrus and sea pixels + `label==2`; CaBuAr lacks upstream cloud/shadow QA masks.",
    "",
    "## 4. Direct Answers to the Six Final Research Questions",
    "1. **Which dataset is genuinely suitable for independent validation?** **FLOGA V2** (Category B) is the **only** currently available dataset compatible with all four temporal CaBuAr-trained models (`MTU-Net`, `A1`, `A5`, `A7`).",
    "2. **Which regions/events are geographically independent?** All `44` non-test Greek/Aegean FLOGA events (`2017–2021`, `0` bbox overlap / `IoU=0.000000` vs. California CaBuAr).",
    "3. **Does A7 generalize beyond CaBuAr?** Read Section 2A–2C quantitatively — compare `A7` directly against `A1`, `A5`, and `MTU-Net` on **both** `20 m` native-res matched (`n=6`) and `60 m` cross-resolution events.",
    "4. **Does terrain-aware conditioning improve external performance?** Compare `A5` & `A7` (terrain+watershed) vs. `A1` & `MTU-Net` (spectral-only) on `20 m` and `60 m` tables above, noting the `-0.79σ` elevation shift between California and Greece.",
    "5. **Does performance degrade across sensors/regions?** Compare Section 2A (`20 m` Greece) vs. Section 2B (`60 m` Greece) vs. CaBuAr in-domain macro PR-AUC (`MTU-Net 0.4513`, `A1 0.5359`, `A5 0.5531`).",
    "6. **Key limitations:** Small `20 m` sample (`n=6` non-test events → wide bootstrap CIs), strong L2A radiometric shift under frozen CaBuAr stats, no `A3`/`A6` evaluated here (only the 4 models requested), and zero validation of burn severity, recovery, or Indian forests (Similipal).",
])
(OUT_DIR / "external_generalization_report.md").write_text("\\n".join(rep) + "\\n")

# Verify ALL 8 immutable manifests remain unchanged
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

status = verify_all_references_a1_to_a6()
m7 = json.loads((BASE / "ablations" / "reference_manifest_A5_lite.json").read_text())
bad7 = [r for r, meta in m7["files"].items() if not (PROJECT_ROOT / r).exists() or sha256_file(PROJECT_ROOT / r) != meta["sha256"]]
status["A7_A5_lite_wst_mtunet_v2"] = f"{m7['file_count']-len(bad7)}/{m7['file_count']} files verified unchanged" if not bad7 else f"FAIL: {bad7[:5]}"
assert not bad7
print("\\n=== ALL A1–A7 + V2.1–V2.7 MANIFESTS VERIFIED UNCHANGED ===")
for k, v in status.items():
    print(f"  {k}: {v}")
print(f"\\nDONE — External validation saved to {OUT_DIR}")
"""))

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    nbf.write(nb, NB_PATH)
    print(f"Wrote {len(cells)} cells to {NB_PATH}")


if __name__ == "__main__":
    build()
