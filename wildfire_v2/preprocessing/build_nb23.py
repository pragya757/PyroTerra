"""Builder for PyroTerra V2.9 Notebook 23: Complete MTU-Net Training, Evaluation & Visualization.

Generates `wildfire_v2/notebooks/23_v29_mtu_net_complete_training.ipynb` with all 31
required sections. Loads completed 3-seed checkpoints/histories by default (`FORCE_RETRAIN = False`)
so re-executing the notebook verifies and visualizes everything end-to-end without accidentally
retraining completed runs.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "23_v29_mtu_net_complete_training.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    cells = []

    # ── TITLE ────────────────────────────────────────────────────────────────
    cells.append(md("""
# PyroTerra V2.9 — MTU-Net Complete Implementation, Training, Evaluation & Visualization

**Experiment ID:** `PyroTerra_V29_CaBuAr_TrackA2`  
**Model:** Terrain-independent Multi-Task U-Net (`MTUNet`, temporal burned-area mode, `18 → 1`)  
**Benchmark Dataset:** CaBuAr (California Burned Areas, Sentinel-2 L2A, 20 m, native `512 × 512`)  
**Common Terrain-Ready Cohort:** `293 train (165 events) / 63 val (35 events) / 66 locked test (20 events)` = **`422` paired samples (`220` events)**  
**Seeds:** `42`, `123`, `2024` (sequentially trained, independently checkpointed; weights never averaged)

> **Scope note:** This notebook covers **exclusively MTU-Net**. It does **not** run Siamese U-Net or WST-MTUNet, does **not** consume terrain/watershed/DEM/embedding inputs, and preserves all legacy V2.1–V2.9 artifacts unmodified.
"""))

    # ── SECTION 1 ────────────────────────────────────────────────────────────
    cells.append(md("""
## 1. Research Objective and MTU-Net Role

The objective of this experiment is to establish a rigorous, reproducible, **terrain-independent** multi-temporal burned-area segmentation baseline (**MTU-Net**) on the CaBuAr California Sentinel-2 benchmark as the first pillar of the three-model PyroTerra V2.9 comparison:

1. **MTU-Net (this notebook):** Early-fusion temporal U-Net concatenating 9 pre-fire and 9 post-fire canonical Sentinel-2 bands into an 18-channel tensor (`[B, 18, 512, 512]`).
2. **Siamese U-Net (future, separate notebook):** Shared-weight dual-branch temporal encoder with signed difference fusion.
3. **WST-MTUNet (future, separate notebook):** Siamese temporal encoder fused with 5-channel DEM terrain and categorical `int64` HydroBASINS Level 12 watershed pooling.

To guarantee a scientifically fair comparison across all three architectures, MTU-Net is trained and evaluated on the exact **422-sample terrain-ready common cohort** (including the exact **66-sample locked test cohort**), even though MTU-Net itself does not consume terrain inputs.
"""))

    # ── SECTION 2 ────────────────────────────────────────────────────────────
    cells.append(md("## 2. Environment and Dependency Checks"))
    cells.append(code("""
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import warnings
from pathlib import Path

import h5py
from IPython.display import Image as IPyImage, display
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180, "axes.titlesize": 11, "axes.labelsize": 10})

PROJECT_ROOT = Path.cwd().resolve()
while PROJECT_ROOT.name != "wildfire_project" and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
assert PROJECT_ROOT.name == "wildfire_project", f"Run inside wildfire_project, got {Path.cwd()}"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"Project root : {PROJECT_ROOT}")
print(f"Platform     : {platform.platform()} ({platform.machine()})")
print(f"Python       : {sys.version.split()[0]}")
print(f"PyTorch      : {torch.__version__} | MPS available: {torch.backends.mps.is_available()} | CUDA available: {torch.cuda.is_available()}")
print(f"NumPy        : {np.__version__} | Pandas: {pd.__version__} | Rasterio: {rasterio.__version__} | h5py: {h5py.__version__}")
print(f"Matplotlib   : {matplotlib.__version__}")
"""))

    # ── SECTION 3 ────────────────────────────────────────────────────────────
    cells.append(md("## 3. Project Paths and Frozen Experimental Configuration"))
    cells.append(code("""
from wildfire_v2.evaluation.validation_reporting import (
    EventEvalInput,
    compute_average_precision,
    compute_binary_confusion_metrics,
    evaluate_two_tier_validation,
)
from wildfire_v2.models.common.blocks import count_parameters
from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    CaBuArDataset,
    load_cabuar_norm_stats,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.vector_d4_augmentation import D4_BY_NAME, D4_OPS, apply_d4_sample
from wildfire_v2.training.v29_mtu_net_runner import (
    CKPT_DIR,
    CFG_DIR,
    FIG_DIR,
    FROZEN_CFG_PATH,
    HIST_DIR,
    MET_DIR,
    MIN_DNBR_COHEN_D,
    MIN_VALID_POS_PX,
    OUT_ROOT,
    PRED_DIR,
    PROC_ROOT,
    REMOVED_BAND_INDICES,
    REMOVED_BANDS,
    SEEDS,
    SPEC_NORM,
    SPLIT_CSV,
    THRESHOLD_GRID,
    TrainOnlyD4Wrapper,
    build_model,
    select_device,
    verify_protected_hashes,
)
from wildfire_v2.training.v29_stage2_mtunet_smoke_test import masked_bce_soft_dice

# Restore inline backend (v29_stage2_mtunet_smoke_test sets 'Agg' at import time)
try:
    matplotlib.use("module://matplotlib_inline.backend_inline", force=True)
except Exception:
    pass

# Safety guard: load completed 3-seed checkpoints instead of accidentally retraining!
FORCE_RETRAIN = False

RAW_CABUAR_DIR = PROJECT_ROOT / "wildfire_v2" / "data" / "raw" / "cabuar"
frozen_cfg = json.loads(FROZEN_CFG_PATH.read_text())
exp_cfg_path = CFG_DIR / "mtu_net_experiment_config.json"

print(f"Raw CaBuAr dir       : {RAW_CABUAR_DIR}")
print(f"Processed CaBuAr dir : {PROC_ROOT}")
print(f"Split manifest       : {SPLIT_CSV}")
print(f"Spectral norm JSON   : {SPEC_NORM}")
print(f"Frozen config JSON   : {FROZEN_CFG_PATH}")
print(f"Output root          : {OUT_ROOT}")
print(f"FORCE_RETRAIN        : {FORCE_RETRAIN}")
print(f"Frozen status        : {frozen_cfg['status']}")
print(f"Frozen seeds         : {frozen_cfg['seeds']}")
print(f"Augmentation         : {frozen_cfg['training_protocol']['augmentation']} ({frozen_cfg['training_protocol']['augmentation_applies_to']})")
print(f"Resolution           : {frozen_cfg['training_protocol']['resolution']} | random_crops={frozen_cfg['training_protocol']['random_crops']}")
"""))

    # ── SECTION 4 ────────────────────────────────────────────────────────────
    cells.append(md("## 4. Dataset Source and CaBuAr Statistics"))
    cells.append(code("""
manifest_full = pd.read_csv(SPLIT_CSV)
paired_all = manifest_full[manifest_full["has_pre_fire"].astype(bool) & manifest_full["has_post_fire"].astype(bool)]
common_all = paired_all[paired_all["terrain_available"].astype(bool)]

rows = []
for sp in ("train", "val", "test"):
    m_sp = manifest_full[manifest_full["split"] == sp]
    p_sp = paired_all[paired_all["split"] == sp]
    c_sp = common_all[common_all["split"] == sp]
    pos_px = int(c_sp["burned_px"].sum())
    val_px = int(c_sp["valid_px"].sum())
    rows.append({
        "split": sp,
        "total_patches": len(m_sp),
        "total_events": int(m_sp["event_id"].nunique()),
        "paired_patches": len(p_sp),
        "common_paired_terrain_patches": len(c_sp),
        "common_events": int(c_sp["event_id"].nunique()),
        "excluded_post_only": len(m_sp) - len(p_sp),
        "excluded_no_terrain": len(p_sp) - len(c_sp),
        "valid_px": val_px,
        "burned_px": pos_px,
        "unburned_px": val_px - pos_px,
        "burned_pct_of_valid": round(100.0 * pos_px / max(val_px, 1), 3),
    })
stats_df = pd.DataFrame(rows)
display(stats_df)

print(f"Raw HDF5 files: {sorted(p.name for p in RAW_CABUAR_DIR.iterdir())}")
print(f"Total common benchmark cohort: {len(common_all)} paired patches across {common_all['event_id'].nunique()} events.")
"""))

    # ── SECTION 5 ────────────────────────────────────────────────────────────
    cells.append(md("## 5. Event-Level Split Verification and Zero-Leakage Checks"))
    cells.append(code("""
ev_sets = {
    sp: set(common_all.loc[common_all["split"] == sp, "event_id"].astype(str))
    for sp in ("train", "val", "test")
}
assert len(ev_sets["train"]) == 165 and len(ev_sets["val"]) == 35 and len(ev_sets["test"]) == 20
assert len(ev_sets["train"] & ev_sets["val"]) == 0
assert len(ev_sets["train"] & ev_sets["test"]) == 0
assert len(ev_sets["val"] & ev_sets["test"]) == 0

excl_test = paired_all[(paired_all["split"] == "test") & (~paired_all["terrain_available"].astype(bool))]
print("Event counts (common cohort):", {k: len(v) for k, v in ev_sets.items()})
print("Cross-split event UUID overlaps: train∩val=0, train∩test=0, val∩test=0 -> PASS")
print("Excluded terrain-unavailable test samples (for strict 3-model fairness):")
display(excl_test[["sample_id", "event_id", "split", "terrain_available", "coord_verified"]])

# Verify CRS and date range summary on train/val (keeping test labels untouched here)
tr_va = common_all[common_all["split"].isin(["train", "val"])]
print("Train+Val CRS distribution:", tr_va["crs"].value_counts().to_dict())
print("Train+Val pre-fire date span:", tr_va["pre_timestamp"].min(), "to", tr_va["pre_timestamp"].max())
print("Train+Val post-fire date span:", tr_va["post_timestamp"].min(), "to", tr_va["post_timestamp"].max())
print("Manifest SHA-256:", hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest())
"""))

    # ── SECTION 6 ────────────────────────────────────────────────────────────
    cells.append(md("""
## 6. Satellite Imagery Inspection (Training Split Example)

We inspect real CaBuAr pre-fire and post-fire Sentinel-2 L2A reflectance composites using true colour (`B04, B03, B02`), NIR false colour (`B8A, B04, B03`), and SWIR false colour (`B12, B8A, B04`). Display stretching uses 2nd–98th percentile contrast scaling for **visualization only** — never fed into the model.
"""))
    cells.append(code("""
def stretch_rgb(chw_3: np.ndarray, valid_hw: np.ndarray) -> np.ndarray:
    out = np.zeros((chw_3.shape[1], chw_3.shape[2], 3), dtype=np.float32)
    for c in range(3):
        vals = chw_3[c][valid_hw]
        if vals.size == 0:
            continue
        lo, hi = np.percentile(vals, [2, 98])
        out[..., c] = np.clip((chw_3[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    out[~valid_hw] = 0.15
    return out

ds_tr = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "train", "mtu_temporal", SPEC_NORM, require_terrain=True)
ds_va = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "val", "mtu_temporal", SPEC_NORM, require_terrain=True)

# Pick a high-visibility training sample (strictly train split!)
tr_mf = ds_tr.manifest
pick_row = tr_mf[(tr_mf["burned_pct_of_valid"] >= 8.0) & (tr_mf["burned_pct_of_valid"] <= 35.0) & (tr_mf["valid_pct"] >= 99.0)].iloc[0]
pre_r, pre_v = ds_tr._read_s2_npz(str(pick_row["pre_rel_path"]))
post_r, post_v = ds_tr._read_s2_npz(str(pick_row["post_rel_path"]))
with np.load(PROC_ROOT / str(pick_row["mask_rel_path"])) as mz:
    gt_m = mz["mask"].astype(np.uint8)
    m_v = mz["valid_mask"].astype(bool)
vm = pre_v & post_v & m_v

# Canonical indices: B02=0, B03=1, B04=2, B05=3, B06=4, B07=5, B8A=6, B11=7, B12=8
fig, axes = plt.subplots(2, 4, figsize=(16, 7.8))
comps = [
    ("True Color (B04,B03,B02)", [2, 1, 0]),
    ("NIR FCC (B8A,B04,B03)", [6, 2, 1]),
    ("SWIR FCC (B12,B8A,B04)", [8, 6, 2]),
]
for col, (title, idxs) in enumerate(comps):
    axes[0, col].imshow(stretch_rgb(pre_r[idxs], vm))
    axes[0, col].set_title(f"Pre-fire {title}")
    axes[1, col].imshow(stretch_rgb(post_r[idxs], vm))
    axes[1, col].set_title(f"Post-fire {title}")

nbr_pre = (pre_r[6] - pre_r[8]) / np.maximum(pre_r[6] + pre_r[8], 1e-6)
nbr_post = (post_r[6] - post_r[8]) / np.maximum(post_r[6] + post_r[8], 1e-6)
dnbr = np.where(vm, nbr_pre - nbr_post, np.nan)
im = axes[0, 3].imshow(dnbr, cmap="RdYlGn_r", vmin=-0.2, vmax=0.8)
axes[0, 3].set_title("dNBR (Pre NBR − Post NBR)")
plt.colorbar(im, ax=axes[0, 3], fraction=0.046)
axes[1, 3].imshow(gt_m, cmap=ListedColormap(["#1e293b", "#ef4444"]), vmin=0, vmax=1)
axes[1, 3].set_title(f"CAL FIRE Mask ({int(gt_m[vm].sum()):,} burn px)")
for ax in axes.ravel():
    ax.axis("off")

plt.suptitle(
    f"CaBuAr Training Sample Inspection: {pick_row['sample_id']} | Pre: {str(pick_row['pre_timestamp'])[:10]} → Post: {str(pick_row['post_timestamp'])[:10]} | {pick_row['crs']}",
    fontsize=12, fontweight="bold",
)
plt.tight_layout()
_p = FIG_DIR / "satellite_visualizations" / "mtu_net_input_composites.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 7 ────────────────────────────────────────────────────────────
    cells.append(md("## 7. Original 12-Band HDF5 Inspection (Training Sample)"))
    cells.append(code("""
raw_h5 = RAW_CABUAR_DIR / "512x512.hdf5"
sample_key = str(pick_row["sample_id"])
with h5py.File(raw_h5, "r") as hf:
    raw_pre_12 = hf[sample_key]["pre_fire"][:]   # (512, 512, 12) uint16
    raw_post_12 = hf[sample_key]["post_fire"][:] # (512, 512, 12) uint16
    raw_msk = hf[sample_key]["mask"][:]          # (512, 512, 1) uint16

print(f"HDF5 sample key   : {sample_key}")
print(f"raw pre_fire      : shape={raw_pre_12.shape}, dtype={raw_pre_12.dtype}")
print(f"raw post_fire     : shape={raw_post_12.shape}, dtype={raw_post_12.dtype}")
print(f"raw mask          : shape={raw_msk.shape}, dtype={raw_msk.dtype}, unique={np.unique(raw_msk)}")

band_meta = [
    (0, "B01", "Coastal aerosol", "60 m", False, "Removed: coarse atmospheric band, not in canonical 9-band S2 set"),
    (1, "B02", "Blue", "10 m", True, "Retained: true colour, smoke/haze contrast"),
    (2, "B03", "Green", "10 m", True, "Retained: true colour, vegetation vigor"),
    (3, "B04", "Red", "10 m", True, "Retained: chlorophyll absorption, burn scar contrast"),
    (4, "B05", "Red Edge 1", "20 m", True, "Retained: canopy chlorophyll stress"),
    (5, "B06", "Red Edge 2", "20 m", True, "Retained: canopy structure / leaf area"),
    (6, "B07", "Red Edge 3", "20 m", True, "Retained: canopy structure / burn edge"),
    (7, "B08", "Broad NIR", "10 m", False, "Removed: avoids redundancy with B8A (never substituted for B8A)"),
    (8, "B8A", "Narrow NIR", "20 m", True, "Retained: native 20 m NIR for NBR/NDVI & char separation"),
    (9, "B09", "Water vapour", "60 m", False, "Removed: coarse atmospheric correction band"),
    (10, "B11", "SWIR 1", "20 m", True, "Retained: moisture loss & soil exposure"),
    (11, "B12", "SWIR 2", "20 m", True, "Retained: strongest burn-scar / char response (NBR)"),
]
b_rows = []
for idx, name, desc, res, keep, reason in band_meta:
    sl = raw_post_12[..., idx].astype(np.float32) * 0.0001
    b_rows.append({
        "idx_0based": idx,
        "band": name,
        "description": desc,
        "native_res": res,
        "retained": "YES" if keep else "REMOVED",
        "post_mean_refl": round(float(sl.mean()), 4),
        "post_std_refl": round(float(sl.std()), 4),
        "rationale": reason,
    })
display(pd.DataFrame(b_rows))
"""))

    # ── SECTION 8 ────────────────────────────────────────────────────────────
    cells.append(md("## 8. Canonical Nine-Band Selection and Three-Band Removal Verification"))
    cells.append(code("""
assert CABUAR_TO_CANONICAL_9_INDICES == (1, 2, 3, 4, 5, 6, 8, 10, 11)
selected_names = tuple(CABUAR_ALL_12_BANDS[i] for i in CABUAR_TO_CANONICAL_9_INDICES)
removed_names = tuple(CABUAR_ALL_12_BANDS[i] for i in REMOVED_BAND_INDICES)
assert selected_names == CANONICAL_S2_9
assert removed_names == REMOVED_BANDS

# Exact element-wise equivalence check between raw HDF5 slice and preprocessed NPZ
post_from_h5 = np.transpose(raw_post_12[..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1)).astype(np.float32) * 0.0001
max_diff_h5_npz = float(np.max(np.abs(post_from_h5 - post_r)))
assert max_diff_h5_npz < 1e-6, f"Mismatch between HDF5 slice and processed NPZ: {max_diff_h5_npz}"

print(f"Original 12 bands         : {CABUAR_ALL_12_BANDS}")
print(f"Retained 9 canonical idx  : {CABUAR_TO_CANONICAL_9_INDICES}")
print(f"Retained 9 canonical bands: {selected_names}")
print(f"Removed 3 bands (idx)     : {list(zip(REMOVED_BAND_INDICES, removed_names))}")
print(f"Raw HDF5 slice vs processed NPZ max |diff|: {max_diff_h5_npz:.2e} -> EXACT MATCH")
"""))

    # ── SECTION 9 ────────────────────────────────────────────────────────────
    cells.append(md("## 9. Pre-Fire / Post-Fire Temporal Input Construction"))
    cells.append(code("""
ch_map = []
for i, b in enumerate(CANONICAL_S2_9):
    ch_map.append({"channel_idx": i, "temporal_phase": "pre_fire", "band": b})
for i, b in enumerate(CANONICAL_S2_9):
    ch_map.append({"channel_idx": i + 9, "temporal_phase": "post_fire", "band": b})
ch_df = pd.DataFrame(ch_map)
display(ch_df)
print("No terrain, DEM, slope, aspect, TPI, HydroBASINS, LST, MODIS, or pretrained embeddings are included.")
"""))

    # ── SECTION 10 ───────────────────────────────────────────────────────────
    cells.append(md("## 10. Train-Only Normalization and Valid-Pixel Masking"))
    cells.append(code("""
s2_mean, s2_std, norm_meta = load_cabuar_norm_stats(SPEC_NORM)
print("computed_from_split     :", norm_meta["computed_from_split"])
print("uses_val_or_test_pixels :", norm_meta["uses_val_or_test_pixels"])
print("valid_pixels (train)    :", f"{norm_meta['valid_pixels']:,}")
print("pre_valid_pixels        :", f"{norm_meta['pre_valid_pixels']:,}")
print("post_valid_pixels       :", f"{norm_meta['post_valid_pixels']:,}")
print("reflectance_scale_factor:", norm_meta["reflectance_scale_factor"])
print("nodata_rule             :", norm_meta["nodata_rule"])
print("invalid_fill_after_norm :", norm_meta["invalid_fill_after_norm"])

norm_tbl = pd.DataFrame({
    "band": CANONICAL_S2_9,
    "train_mean_refl": s2_mean,
    "train_std_refl": s2_std,
    "observed_min": norm_meta["observed_min"],
    "observed_max": norm_meta["observed_max"],
})
display(norm_tbl)
"""))

    # ── SECTION 11 ───────────────────────────────────────────────────────────
    cells.append(md("## 11. Input Tensor and Target Shape Verification"))
    cells.append(code("""
s0 = ds_tr[0]
print("Sample keys    :", list(s0.keys()))
print("x shape/dtype  :", tuple(s0["x"].shape), s0["x"].dtype)
print("mask shape/dt  :", tuple(s0["mask"].shape), s0["mask"].dtype, "| unique:", torch.unique(s0["mask"]).tolist())
print("valid shape/dt :", tuple(s0["valid_mask"].shape), s0["valid_mask"].dtype, "| valid %:", round(100.0 * float(s0["valid_mask"].float().mean()), 2))
assert tuple(s0["x"].shape) == (18, 512, 512)
assert tuple(s0["mask"].shape) == (1, 512, 512)
assert tuple(s0["valid_mask"].shape) == (512, 512)
assert bool(torch.all(torch.isfinite(s0["x"])).item())
assert set(torch.unique(s0["mask"]).tolist()).issubset({0.0, 1.0})
assert "x_terrain" not in s0 and "watershed_ids" not in s0
print("Strict terrain-free 18-channel tensor verification -> PASS")
"""))

    # ── SECTION 12 ───────────────────────────────────────────────────────────
    cells.append(md("""
## 12. MTU-Net Architecture (Unmodified V2.4)

MTU-Net uses a symmetric 4-stage U-Net encoder (`32 → 64 → 128 → 256`), a `512`-channel bottleneck with `Dropout2d(0.2)`, a 4-stage bilinear-upsampling decoder with skip concatenations, and a `1 × 1` convolution head outputting burned-area logits. Every `ConvBlock` applies `Conv2d(3×3, pad=1, bias=False) → GroupNorm(≤8 groups) → ReLU → Conv2d(3×3, pad=1, bias=False) → GroupNorm(≤8 groups) → ReLU`.
"""))
    cells.append(code("""
model_cpu = build_model()
print("Model configuration:", json.dumps(model_cpu.get_config(), indent=2))
print("Exact parameter counts:", count_parameters(model_cpu))
assert count_parameters(model_cpu)["trainable_params"] == 7_853_921
"""))

    # ── SECTION 13 ───────────────────────────────────────────────────────────
    cells.append(md("## 13. Layer-by-Layer Architecture Summary (Forward Hooks + Exact MACs/FLOPs)"))
    cells.append(code("""
stage_modules = [
    ("Input", None),
    ("Encoder Stage 1 (enc1)", model_cpu.encoder.enc1),
    ("Pool 1", model_cpu.encoder.pool),
    ("Encoder Stage 2 (enc2)", model_cpu.encoder.enc2),
    ("Pool 2", model_cpu.encoder.pool),
    ("Encoder Stage 3 (enc3)", model_cpu.encoder.enc3),
    ("Pool 3", model_cpu.encoder.pool),
    ("Encoder Stage 4 (enc4)", model_cpu.encoder.enc4),
    ("Pool 4", model_cpu.encoder.pool),
    ("Bottleneck (Dropout2d=0.2)", model_cpu.encoder.bottleneck),
    ("Decoder Stage 1 (dec4)", model_cpu.burn_decoder.dec4),
    ("Decoder Stage 2 (dec3)", model_cpu.burn_decoder.dec3),
    ("Decoder Stage 3 (dec2)", model_cpu.burn_decoder.dec2),
    ("Decoder Stage 4 (dec1)", model_cpu.burn_decoder.dec1),
    ("Output Head (burn_head 1x1)", model_cpu.burn_head),
]

# Capture actual output shapes & exact Conv2d MACs via forward hooks
hook_shapes = {}
total_macs = 0
hooks = []

def make_hook(name):
    def _fn(mod, inp, out):
        global total_macs
        if isinstance(out, torch.Tensor):
            hook_shapes[name] = tuple(out.shape)
        if isinstance(mod, nn.Conv2d):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            c_in = mod.in_channels // mod.groups
            total_macs += int(c_out * h_out * w_out * c_in * k_h * k_w)
    return _fn

for name, mod in [
    ("enc1", model_cpu.encoder.enc1), ("enc2", model_cpu.encoder.enc2),
    ("enc3", model_cpu.encoder.enc3), ("enc4", model_cpu.encoder.enc4),
    ("bottleneck", model_cpu.encoder.bottleneck),
    ("dec4", model_cpu.burn_decoder.dec4), ("dec3", model_cpu.burn_decoder.dec3),
    ("dec2", model_cpu.burn_decoder.dec2), ("dec1", model_cpu.burn_decoder.dec1),
    ("burn_head", model_cpu.burn_head),
]:
    hooks.append(mod.register_forward_hook(make_hook(name)))
for m_name, m in model_cpu.named_modules():
    if isinstance(m, nn.Conv2d) and m is not model_cpu.burn_head:
        hooks.append(m.register_forward_hook(make_hook(f"conv::{m_name}")))

with torch.no_grad():
    dummy = torch.zeros(1, 18, 512, 512)
    dummy_out = model_cpu(dummy)
for h in hooks:
    h.remove()

def describe_block(label, mod, key, in_ch, out_ch, k, s, p, norm, act, extra=""):
    n_conv = sum(1 for m in mod.modules() if isinstance(m, nn.Conv2d)) if mod is not None else 0
    n_par = sum(pp.numel() for pp in mod.parameters()) if mod is not None else 0
    shp = (1, 18, 512, 512) if key == "input" else hook_shapes[key]
    return {
        "component": label,
        "conv_layers": n_conv,
        "in_ch": in_ch,
        "out_ch": out_ch,
        "kernel": k,
        "stride": s,
        "padding": p,
        "norm": norm,
        "activation": act,
        "output_shape": str(shp),
        "params": n_par,
        "notes": extra,
    }

arch_rows = [
    describe_block("Input", None, "input", 18, 18, "-", "-", "-", "train z-score", "-", "9 pre + 9 post"),
    describe_block("Encoder 1", model_cpu.encoder.enc1, "enc1", 18, 32, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "Skip e1 -> dec1"),
    describe_block("Encoder 2", model_cpu.encoder.enc2, "enc2", 32, 64, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "MaxPool(2) -> Skip e2"),
    describe_block("Encoder 3", model_cpu.encoder.enc3, "enc3", 64, 128, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "MaxPool(2) -> Skip e3"),
    describe_block("Encoder 4", model_cpu.encoder.enc4, "enc4", 128, 256, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "MaxPool(2) -> Skip e4"),
    describe_block("Bottleneck", model_cpu.encoder.bottleneck, "bottleneck", 256, 512, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "MaxPool(2) + Dropout2d(0.2)"),
    describe_block("Decoder 1 (dec4)", model_cpu.burn_decoder.dec4, "dec4", "512+256", 256, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "Bilinear up + cat(e4)"),
    describe_block("Decoder 2 (dec3)", model_cpu.burn_decoder.dec3, "dec3", "256+128", 128, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "Bilinear up + cat(e3)"),
    describe_block("Decoder 3 (dec2)", model_cpu.burn_decoder.dec2, "dec2", "128+64", 64, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "Bilinear up + cat(e2)"),
    describe_block("Decoder 4 (dec1)", model_cpu.burn_decoder.dec1, "dec1", "64+32", 32, "3x3", "1", "1", "GroupNorm(8)", "ReLU", "Bilinear up + cat(e1)"),
    describe_block("Output Head", model_cpu.burn_head, "burn_head", 32, 1, "1x1", "1", "0", "None", "Sigmoid (eval)", "Binary burn logits"),
]
arch_df = pd.DataFrame(arch_rows)
display(arch_df)
total_params = sum(arch_df["params"])
fp32_mib = (total_params * 4) / (1024 ** 2)
print(f"Sum of stage params : {total_params:,}")
print(f"FP32 weights memory : {fp32_mib:.2f} MiB (AdamW training state ~{fp32_mib*3:.1f} MiB + activations)")
print(f"Exact Conv2d MACs   : {total_macs/1e9:.2f} GMACs  ({2*total_macs/1e9:.2f} GFLOPs per 512x512 image)")
"""))

    # ── SECTION 14 ───────────────────────────────────────────────────────────
    cells.append(md("## 14. Parameter Count Breakdown and Architecture Diagram"))
    cells.append(code("""
fig, ax = plt.subplots(figsize=(15.5, 6.8))
ax.set_xlim(0, 15.6)
ax.set_ylim(-0.15, 7.2)
ax.axis("off")

def draw_box(x, y, w, h, title, sub, color):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                          linewidth=1.4, edgecolor="#1e293b", facecolor=color)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.text(x + w/2, y + h*0.30, sub, ha="center", va="center", fontsize=7.6, color="#334155")

# Encoder (left column descending)
enc_specs = [
    (0.3, 5.7, "Input", "18×512×512\\n(9 pre + 9 post)", "#e2e8f0"),
    (1.4, 4.5, "Enc 1", "32×512×512\\n2×3×3 Conv+GN", "#bfdbfe"),
    (2.5, 3.3, "Enc 2", "64×256×256\\n2×3×3 Conv+GN", "#93c5fd"),
    (3.6, 2.1, "Enc 3", "128×128×128\\n2×3×3 Conv+GN", "#60a5fa"),
    (4.7, 0.9, "Enc 4", "256×64×64\\n2×3×3 Conv+GN", "#3b82f6"),
]
for x, y, t, s, c in enc_specs:
    draw_box(x, y, 1.55, 0.92, t, s, c)

# Bottleneck (centered cleanly below Enc 4 and Dec 1)
draw_box(6.9, 0.05, 1.8, 0.92, "Bottleneck", "512×32×32\\nDropout2d(0.2)", "#fcd34d")

# Decoder (right column ascending)
dec_specs = [
    (9.35, 0.9, "Dec 1 (dec4)", "256×64×64\\nUp+cat(e4)", "#a7f3d0"),
    (10.45, 2.1, "Dec 2 (dec3)", "128×128×128\\nUp+cat(e3)", "#6ee7b7"),
    (11.55, 3.3, "Dec 3 (dec2)", "64×256×256\\nUp+cat(e2)", "#34d399"),
    (12.65, 4.5, "Dec 4 (dec1)", "32×512×512\\nUp+cat(e1)", "#10b981"),
    (13.75, 5.7, "Burn Head", "1×512×512\\n1×1 Conv+σ", "#fda4af"),
]
for x, y, t, s, c in dec_specs:
    draw_box(x, y, 1.55, 0.92, t, s, c)

# Skip arrows
for ey, ex_l, dx_r, lbl in [
    (4.96, 1.4+1.55, 12.65, "skip e1 (32ch)"),
    (3.76, 2.5+1.55, 11.55, "skip e2 (64ch)"),
    (2.56, 3.6+1.55, 10.45, "skip e3 (128ch)"),
    (1.36, 4.7+1.55, 9.35, "skip e4 (256ch)"),
]:
    ax.annotate("", xy=(dx_r, ey), xytext=(ex_l, ey), arrowprops=dict(arrowstyle="->", linestyle="--", color="#475569", lw=1.25))
    ax.text((ex_l + dx_r)/2, ey + 0.12, lbl, ha="center", va="bottom", fontsize=7.6, color="#475569")

ax.annotate("", xy=(6.9, 0.51), xytext=(4.7+1.55, 1.05), arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2))
ax.annotate("", xy=(9.35, 1.05), xytext=(6.9+1.8, 0.51), arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2))

ax.set_title(
    f"MTU-Net Architecture (Terrain-Independent Temporal Mode) — {total_params:,} Trainable Params | {total_macs/1e9:.2f} GMACs",
    fontsize=12.5, fontweight="bold", pad=10,
)
plt.tight_layout()
_p = FIG_DIR / "architecture" / "mtu_net_architecture_diagram.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 15 ───────────────────────────────────────────────────────────
    cells.append(md("""
## 15. D4 Augmentation Demonstration (Training Only, Zero Interpolation)

We demonstrate exact spatial D4 transformations (`I`, `R90`, `FH`, `FV`) applied identically to pre-fire, post-fire, burn mask, and valid-pixel mask on a real **training** sample. Validation and test splits are strictly forbidden from augmentation (`split="train"` guard enforced inside `vector_d4_augmentation.py`).
"""))
    cells.append(code("""
demo_sample = ds_tr[0]
# Confirm strict val/test refusal
for bad_split in ("val", "test"):
    try:
        apply_d4_sample(demo_sample, D4_BY_NAME["R90"], split=bad_split)
        raise AssertionError(f"Expected ValueError for split={bad_split}")
    except ValueError:
        pass
print("Confirmed apply_d4_sample refuses split='val' and split='test' -> PASS")

ops_show = [D4_BY_NAME["I"], D4_BY_NAME["R90"], D4_BY_NAME["FH"], D4_BY_NAME["FV"]]
fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
for c, op in enumerate(ops_show):
    aug = apply_d4_sample(
        {"x": demo_sample["x"], "mask": demo_sample["mask"], "valid_mask": demo_sample["valid_mask"]},
        op, split="train",
    )
    vm_a = aug["valid_mask"].numpy().astype(bool)
    # Post-fire SWIR FCC in normalized z-space -> display stretch only
    post_fcc = aug["x"][[17, 15, 11]].numpy()
    axes[0, c].imshow(stretch_rgb(post_fcc, vm_a))
    axes[0, c].set_title(f"{op.name}: Post SWIR FCC")
    axes[1, c].imshow(aug["mask"][0].numpy(), cmap=ListedColormap(["#1e293b", "#ef4444"]), vmin=0, vmax=1)
    axes[1, c].set_title(f"{op.name}: Mask ({int(aug['mask'].sum().item()):,} px)")
    axes[0, c].axis("off"); axes[1, c].axis("off")

plt.suptitle("Interpolation-Free D4 Augmentation QA on Training Sample (Preserves Exact Pixel Values & Burn Count)", fontsize=11.5, fontweight="bold")
plt.tight_layout()
_p = FIG_DIR / "training" / "mtu_net_d4_augmentation_qa.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 16 ───────────────────────────────────────────────────────────
    cells.append(md("""
## 16. Loss Function and Evaluation Metrics

**Loss (`masked_bce_soft_dice`):** Over valid pixels only ($M_i = 1$):
$$\\mathcal{L} = \\mathcal{L}_{\\text{BCE}}(z_M, y_M; \\text{pos\\_weight}=1.0) + \\mathcal{L}_{\\text{SoftDice}}(\\sigma(z_M), y_M; \\text{smooth}=1.0)$$

- **Binary Cross-Entropy (BCE):** Calibrated per-pixel log-likelihood over all valid pixels (including negative patches).
- **Soft Dice Loss:** Directly optimizes spatial overlap under class imbalance (`~7.0%` burned pixels in train). Safely skipped when a batch has zero valid positive pixels so BCE still updates background predictions cleanly.
- **Invalid pixels:** Strictly excluded before loss and metric calculations.
- **Metrics:** Continuous **PR-AUC** (exact step-wise Average Precision), plus thresholded **Precision**, **Recall**, **F1 / Dice**, **IoU**, **False-Positive Rate**, and exact valid-pixel confusion matrices (`TP, FP, TN, FN`). **MAE/RMSE and accuracy-as-primary are intentionally omitted** for this binary segmentation task.
"""))

    # ── SECTION 17 ───────────────────────────────────────────────────────────
    cells.append(md("## 17. Frozen Hyperparameter Summary"))
    cells.append(code("""
exp_cfg = json.loads(exp_cfg_path.read_text()) if exp_cfg_path.exists() else frozen_cfg
tp = exp_cfg["training_protocol"]
hp_rows = [
    ("Optimizer", tp["optimizer"]),
    ("Learning Rate", tp["learning_rate"]),
    ("Weight Decay", tp["weight_decay"]),
    ("Batch Size", tp["batch_size"]),
    ("Max Epochs", tp["max_epochs"]),
    ("Loss Function", tp["loss"]),
    ("Scheduler", tp["scheduler"]),
    ("Early Stopping", f"monitor={tp['early_stopping']['monitor']}, patience={tp['early_stopping']['patience']}, min_delta={tp['early_stopping']['min_delta']}, warmup={tp['early_stopping']['warmup_epochs']}"),
    ("Checkpoint Selection", tp["checkpoint_selection"]["primary_metric"]),
    ("Threshold Selection", tp["threshold_selection"]),
    ("Input Resolution", tp["resolution"]),
    ("Random Crops", tp["random_crops"]),
    ("Augmentation", f"{tp['augmentation']} ({tp['augmentation_applies_to']})"),
    ("Base Filters / Dropout", "32 / 0.2"),
    ("Seeds", str(exp_cfg["seeds"])),
]
display(pd.DataFrame(hp_rows, columns=["Parameter", "Frozen Configuration"]))
"""))

    # ── SECTION 18 ───────────────────────────────────────────────────────────
    cells.append(md("## 18. Device Selection and Real-Data Forward/Backward Smoke Check"))
    cells.append(code("""
device, dev_note = select_device()
print(f"Selected device: {device} ({dev_note})")

# Single real-data batch fwd+bwd check
smoke_loader = DataLoader(ds_tr, batch_size=2, shuffle=False, num_workers=0)
sb = next(iter(smoke_loader))
sm = build_model().to(device)
sx, sy, svm = sb["x"].to(device), sb["mask"].to(device), sb["valid_mask"].to(device)
out = sm(sx)
loss, bce_v, dice_v = masked_bce_soft_dice(out["burn_logits"], sy, svm, pos_weight=1.0, smooth=1.0)
loss.backward()
gn = float(torch.nn.utils.clip_grad_norm_(sm.parameters(), float("inf")).item())
assert bool(torch.isfinite(loss).item()) and np.isfinite(gn) and gn > 0
print(f"Real-data smoke OK | x={tuple(sx.shape)} | loss={loss.item():.4f} (bce={bce_v:.4f}, dice={dice_v:.4f}) | grad_norm={gn:.4f}")
del sm, out, loss, sx, sy, svm
if device.type == "mps":
    torch.mps.empty_cache()

# Optional runner invocation if FORCE_RETRAIN=True or checkpoints are missing
all_present = all((CKPT_DIR / f"mtu_net_seed_{s}_best.pt").exists() for s in SEEDS)
if FORCE_RETRAIN or not all_present:
    print("Launching v29_mtu_net_runner.py --stage all ...")
    subprocess.run([sys.executable, "-u", str(PROJECT_ROOT / "wildfire_v2" / "training" / "v29_mtu_net_runner.py"), "--stage", "all"], check=True)
else:
    print("All 3 completed MTU-Net checkpoints detected — skipping retraining and proceeding to verification & visualization.")
"""))

    # ── SECTIONS 19, 20, 21 (Seeds 42, 123, 2024) ────────────────────────────
    run_sum_code = """
def show_seed_training(seed: int):
    h_path = HIST_DIR / f"seed_{seed}_history.csv"
    df = pd.read_csv(h_path)
    ck = torch.load(CKPT_DIR / f"mtu_net_seed_{seed}_best.pt", map_location="cpu", weights_only=False)
    best_ep = int(ck["best_epoch"])
    total_min = float(df["epoch_sec"].sum()) / 60.0
    print(f"Seed {seed} | Epochs run: {len(df)} | Best epoch: {best_ep} | Best rolling composite: {ck['val_score']:.6f} | Duration: {total_min:.2f} min")
    display(df.loc[df["epoch"].isin([1, best_ep, len(df)])][["epoch", "lr", "train_loss", "val_loss", "val_pooled_pr_auc", "val_macro_observable_pr_auc", "val_rolling_composite", "val_dice_at_050", "epoch_sec"]])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss")
    axes[0].axvline(best_ep, color="red", linestyle="--", alpha=0.7, label=f"Best ep {best_ep}")
    axes[0].set_title(f"Seed {seed} Loss Curves"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].plot(df["epoch"], df["val_pooled_pr_auc"], label="Pooled Val PR-AUC")
    axes[1].plot(df["epoch"], df["val_macro_observable_pr_auc"], label="Macro Obs PR-AUC")
    axes[1].plot(df["epoch"], df["val_rolling_composite"], lw=2.2, label="3-ep Rolling Composite")
    axes[1].axvline(best_ep, color="red", linestyle="--", alpha=0.7)
    axes[1].set_title(f"Seed {seed} Validation PR-AUC & Selector"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score"); axes[1].grid(alpha=0.3); axes[1].legend()

    axes[2].plot(df["epoch"], df["lr"], marker=".", color="purple")
    axes[2].set_yscale("log")
    axes[2].axvline(best_ep, color="red", linestyle="--", alpha=0.7)
    axes[2].set_title(f"Seed {seed} Learning Rate"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR (log)"); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    _p = FIG_DIR / "training" / f"mtu_net_seed_{seed}_curves.png"
    fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""
    cells.append(md("## 19. Seed 42 Training Results"))
    cells.append(code(run_sum_code + "\nshow_seed_training(42)"))
    cells.append(md("## 20. Seed 123 Training Results"))
    cells.append(code("show_seed_training(123)"))
    cells.append(md("## 21. Seed 2024 Training Results"))
    cells.append(code("show_seed_training(2024)"))

    # ── SECTION 22 ───────────────────────────────────────────────────────────
    cells.append(md("## 22. Training-History Comparison Across All Three Seeds"))
    cells.append(code("""
run_summaries = json.loads((MET_DIR / "training_run_summaries.json").read_text())
display(pd.DataFrame(run_summaries))

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
colors = {42: "#2563eb", 123: "#16a34a", 2024: "#dc2626"}
for s in SEEDS:
    df = pd.read_csv(HIST_DIR / f"seed_{s}_history.csv")
    c = colors[s]
    axes[0].plot(df["epoch"], df["train_loss"], color=c, linestyle="-", alpha=0.85, label=f"Seed {s} train")
    axes[0].plot(df["epoch"], df["val_loss"], color=c, linestyle="--", alpha=0.75, label=f"Seed {s} val")
    axes[1].plot(df["epoch"], df["val_pooled_pr_auc"], color=c, label=f"Seed {s} pooled AP")
    axes[2].plot(df["epoch"], df["val_rolling_composite"], color=c, lw=2, label=f"Seed {s} rolling comp")

axes[0].set_title("Train vs. Val Loss (3 Seeds)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5)
axes[1].set_title("Pooled Validation PR-AUC"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("PR-AUC"); axes[1].grid(alpha=0.3); axes[1].legend()
axes[2].set_title("3-Epoch Rolling Composite Score"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score"); axes[2].grid(alpha=0.3); axes[2].legend()
plt.tight_layout()
_p = FIG_DIR / "training" / "mtu_net_three_seed_training_comparison.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 23 ───────────────────────────────────────────────────────────
    cells.append(md("## 23. Validation-Only Threshold Selection (Locked Before Test Access)"))
    cells.append(code("""
val_metrics = json.loads((MET_DIR / "validation_metrics.json").read_text())
assert val_metrics["split"] == "val_only" and val_metrics["test_set_accessed"] is False

val_rows = []
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
for idx, s in enumerate(SEEDS):
    entry = val_metrics["per_seed"][str(s)]
    cm_s = entry["metrics_at_selected_threshold"]
    val_rows.append({
        "seed": s,
        "best_epoch": entry["best_epoch"],
        "val_rolling_comp": entry["val_rolling_composite"],
        "val_pooled_pr_auc": entry["val_pooled_pr_auc"],
        "val_macro_obs_pr_auc": entry["val_macro_observable_pr_auc"],
        "selected_tau*": entry["selected_threshold"],
        "val_precision": cm_s["precision"],
        "val_recall": cm_s["recall"],
        "val_dice_f1": cm_s["dice"],
        "val_iou": cm_s["iou"],
    })
    grid = pd.DataFrame(entry["threshold_grid"])
    axes[idx].plot(grid["threshold"], grid["dice"], lw=2.2, label="Dice / F1")
    axes[idx].plot(grid["threshold"], grid["iou"], lw=1.8, label="IoU")
    axes[idx].plot(grid["threshold"], grid["precision"], linestyle="--", label="Precision")
    axes[idx].plot(grid["threshold"], grid["recall"], linestyle="--", label="Recall")
    axes[idx].axvline(entry["selected_threshold"], color="red", linestyle=":", lw=1.8, label=f"τ*={entry['selected_threshold']:.2f}")
    axes[idx].set_title(f"Seed {s} Val Threshold Sweep")
    axes[idx].set_xlabel("Threshold τ"); axes[idx].set_ylabel("Score")
    axes[idx].set_ylim(0, 1.0); axes[idx].grid(alpha=0.3); axes[idx].legend(fontsize=8)

display(pd.DataFrame(val_rows))
plt.tight_layout()
_p = FIG_DIR / "validation" / "mtu_net_validation_threshold_curves.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 24 ───────────────────────────────────────────────────────────
    cells.append(md("""
## 24. Final Locked-Test Evaluation (`66` Common Samples / `20` Events)

Evaluated **once per seed** using its validation-locked threshold `τ*`, strictly after all three training runs and threshold calibrations completed.
"""))
    cells.append(code("""
test_per_seed = json.loads((MET_DIR / "test_metrics_per_seed.json").read_text())
test_summary = json.loads((MET_DIR / "test_metrics_summary.json").read_text())
per_event_df = pd.read_csv(MET_DIR / "per_event_metrics.csv")

assert test_per_seed["evaluated_once_after_training_and_val_selection"] is True
print("Cohort:", test_per_seed["cohort"])
print("Excluded no-terrain test samples:", test_per_seed["excluded_no_terrain_test_samples"])

p_rows = []
for s in SEEDS:
    e = test_per_seed["per_seed"][str(s)]
    p = e["pooled"]
    m = e["macro_event_level"]
    p_rows.append({
        "seed": s,
        "tau*": e["locked_val_threshold"],
        "pooled_P": p["precision"], "pooled_R": p["recall"],
        "pooled_F1_Dice": p["dice"], "pooled_IoU": p["iou"],
        "pooled_PR_AUC": p["pr_auc"], "pooled_FPR": p["fp_rate"],
        "macro_Dice": m["dice"], "macro_IoU": m["iou"], "macro_PR_AUC": m["pr_auc"],
        "TP": p["tp"], "FP": p["fp"], "TN": p["tn"], "FN": p["fn"],
    })
print("\\nPer-Seed Locked Test Results (Valid Pixels Only):")
display(pd.DataFrame(p_rows))

print("\\nThree-Seed Mean ± Std (Pooled & Macro Event-Level) + 20-Event Bootstrap 95% CI:")
agg_rows = []
for key in ("precision", "recall", "f1", "dice", "iou", "pr_auc", "fp_rate"):
    pv = test_summary["pooled_across_3_seeds"][key]
    mv = test_summary["macro_event_across_3_seeds"][key]
    ci = test_summary["event_bootstrap_95ci_seed_averaged"].get(key, {})
    agg_rows.append({
        "metric": key,
        "pooled_mean": pv["mean"], "pooled_std": pv["std"],
        "macro_mean": mv["mean"], "macro_std": mv["std"],
        "event_boot95_low": ci.get("ci95_low"),
        "event_boot95_high": ci.get("ci95_high"),
    })
display(pd.DataFrame(agg_rows))
"""))

    # ── SECTION 25 ───────────────────────────────────────────────────────────
    cells.append(md("## 25. Confusion Matrices and Precision-Recall Curves (Locked Test)"))
    cells.append(code("""
# Confusion matrices (valid pixels, normalized row-wise & raw counts)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
for idx, s in enumerate(SEEDS):
    p = test_per_seed["per_seed"][str(s)]["pooled"]
    cm = np.array([[p["tn"], p["fp"]], [p["fn"], p["tp"]]], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    axes[idx].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for r in range(2):
        for c in range(2):
            lbl = f"{int(cm[r, c]):,}\\n({100*cm_norm[r, c]:.1f}%)"
            axes[idx].text(c, r, lbl, ha="center", va="center", fontsize=9.5,
                           color="white" if cm_norm[r, c] > 0.55 else "#0f172a", fontweight="bold")
    axes[idx].set_xticks([0, 1]); axes[idx].set_xticklabels(["Pred Unburned", "Pred Burned"])
    axes[idx].set_yticks([0, 1]); axes[idx].set_yticklabels(["GT Unburned", "GT Burned"])
    axes[idx].set_title(f"Seed {s} (τ*={test_per_seed['per_seed'][str(s)]['locked_val_threshold']:.2f})")
plt.suptitle("Locked Test Valid-Pixel Confusion Matrices (66 Samples / 20 Events)", fontsize=12, fontweight="bold")
plt.tight_layout()
_p = FIG_DIR / "testing" / "mtu_net_confusion_matrices.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))

# Precision-Recall curves computed directly from saved test prediction archives
fig, ax = plt.subplots(figsize=(7.5, 5.8))
for s in SEEDS:
    with np.load(PRED_DIR / f"seed_{s}" / f"mtu_net_seed_{s}_test_predictions.npz") as z:
        pr = z["probs"].astype(np.float32)
        gt = z["targets"].astype(np.uint8)
        vm = z["valid_masks"].astype(bool)
    yv = gt[vm]; pv = pr[vm]
    order = np.argsort(-pv)
    ys = yv[order]
    # Subsample 400 evenly spaced points along curve for fast crisp plotting
    n = ys.size
    step = max(1, n // 400)
    idx_pts = np.unique(np.concatenate([np.arange(0, n, step), [n - 1]]))
    tp_c = np.cumsum(ys == 1, dtype=np.float64)[idx_pts]
    prec_c = tp_c / (idx_pts + 1.0)
    rec_c = tp_c / max(float((ys == 1).sum()), 1.0)
    ap = test_per_seed["per_seed"][str(s)]["pooled"]["pr_auc"]
    ax.plot(rec_c, prec_c, lw=2.2, color=colors[s], label=f"Seed {s} (PR-AUC = {ap:.4f})")

base_rate = float(yv.mean())
ax.axhline(base_rate, color="#64748b", linestyle="--", lw=1.2, label=f"No-skill baseline ({base_rate:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Locked Test Pooled Precision–Recall Curves (Valid Pixels Only)")
ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left")
plt.tight_layout()
_p = FIG_DIR / "testing" / "mtu_net_pr_curves.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 26 ───────────────────────────────────────────────────────────
    cells.append(md("## 26. Satellite Prediction Visualizations (Locked Test Samples — Seed 42)"))
    cells.append(code("""
ds_te = CaBuArDataset(PROC_ROOT, SPLIT_CSV, "test", "mtu_temporal", SPEC_NORM, require_terrain=True)
with np.load(PRED_DIR / "seed_42" / "mtu_net_seed_42_test_predictions.npz") as z42:
    s42_ids = [str(x) for x in z42["sample_ids"]]
    s42_probs = z42["probs"].astype(np.float32)
    s42_tgts = z42["targets"].astype(np.uint8)
    s42_vms = z42["valid_masks"].astype(bool)
    tau42 = float(z42["threshold"][0])

# Pick 4 diverse test patches (large burn, medium burn, small burn, lowest Dice challenging)
s42_meta = []
for i, sid in enumerate(s42_ids):
    vm_i = s42_vms[i]
    pos_i = int(s42_tgts[i][vm_i].sum())
    if pos_i > 0:
        cm_i = compute_binary_confusion_metrics(s42_tgts[i][vm_i], s42_probs[i][vm_i], threshold=tau42)
        s42_meta.append({"idx": i, "sid": sid, "pos_px": pos_i, "dice": cm_i["dice"] or 0.0})
s42_df = pd.DataFrame(s42_meta).sort_values("dice", ascending=False)
pick_idxs = [
    int(s42_df.iloc[0]["idx"]),                               # Strongest Dice
    int(s42_df.iloc[len(s42_df)//3]["idx"]),                  # Upper-mid
    int(s42_df.iloc[2*len(s42_df)//3]["idx"]),                # Lower-mid
    int(s42_df[s42_df["pos_px"] >= 500].iloc[-1]["idx"]),     # Challenging (>=500 burn px)
]

err_cmap = ListedColormap(["#1e293b", "#22c55e", "#f59e0b", "#ef4444", "#9ca3af"])
err_legend = [
    mpatches.Patch(color="#1e293b", label="TN"),
    mpatches.Patch(color="#22c55e", label="TP"),
    mpatches.Patch(color="#f59e0b", label="FP"),
    mpatches.Patch(color="#ef4444", label="FN"),
    mpatches.Patch(color="#9ca3af", label="Invalid"),
]

fig, axes = plt.subplots(len(pick_idxs), 6, figsize=(19, 3.3 * len(pick_idxs)))
for r, p_i in enumerate(pick_idxs):
    sid = s42_ids[p_i]
    mrow = ds_te.manifest[ds_te.manifest["sample_id"] == sid].iloc[0]
    pre_s, _ = ds_te._read_s2_npz(str(mrow["pre_rel_path"]))
    post_s, _ = ds_te._read_s2_npz(str(mrow["post_rel_path"]))
    vm_i = s42_vms[p_i]
    gt_i = s42_tgts[p_i]
    pr_i = s42_probs[p_i]
    pb_i = (pr_i >= tau42).astype(np.uint8)
    dice_i = compute_binary_confusion_metrics(gt_i[vm_i], pr_i[vm_i], threshold=tau42)["dice"]

    # Error code: 0=TN, 1=TP, 2=FP, 3=FN, 4=Invalid
    err = np.full(gt_i.shape, 4, dtype=np.uint8)
    err[vm_i & (gt_i == 0) & (pb_i == 0)] = 0
    err[vm_i & (gt_i == 1) & (pb_i == 1)] = 1
    err[vm_i & (gt_i == 0) & (pb_i == 1)] = 2
    err[vm_i & (gt_i == 1) & (pb_i == 0)] = 3

    axes[r, 0].imshow(stretch_rgb(pre_s[[8, 6, 2]], vm_i)); axes[r, 0].set_title(f"Pre SWIR FCC\\n{sid[:12]}")
    axes[r, 1].imshow(stretch_rgb(post_s[[8, 6, 2]], vm_i)); axes[r, 1].set_title("Post SWIR FCC")
    axes[r, 2].imshow(np.where(vm_i, gt_i, 2), cmap=ListedColormap(["#1e293b", "#ef4444", "#9ca3af"]), vmin=0, vmax=2); axes[r, 2].set_title("Ground Truth")
    im = axes[r, 3].imshow(np.where(vm_i, pr_i, np.nan), cmap="inferno", vmin=0, vmax=1); axes[r, 3].set_title("Pred Prob [0–1]")
    axes[r, 4].imshow(np.where(vm_i, pb_i, 2), cmap=ListedColormap(["#1e293b", "#38bdf8", "#9ca3af"]), vmin=0, vmax=2); axes[r, 4].set_title(f"Pred ≥ {tau42:.2f}")
    axes[r, 5].imshow(err, cmap=err_cmap, vmin=0, vmax=4); axes[r, 5].set_title(f"Error Overlay (Dice={dice_i:.3f})")
    for c in range(6):
        axes[r, c].axis("off")

fig.legend(handles=err_legend, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, -0.015), fontsize=10)
plt.suptitle("Locked Test Burned-Area Predictions — MTU-Net Seed 42 (Visualizations Across Performance Spectrum)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.02, 1, 0.97])
_p = FIG_DIR / "satellite_visualizations" / "mtu_net_burned_area_comparisons.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
"""))

    # ── SECTION 27 ───────────────────────────────────────────────────────────
    cells.append(md("""
## 27. Geospatial Prediction Maps (Preserving Native CRS, Extent, Scale Bar & North Arrow)

Reads the saved georeferenced 4-band GeoTIFF predictions (`predictions/seed_42/geotiffs/*.tif`) directly via `rasterio`, preserving exact CRS (`EPSG:32610` / `EPSG:32611`) and affine coordinates.
"""))
    cells.append(code("""
def add_scale_bar_and_north_arrow(ax, bounds, bar_km=2.0):
    xmin, ymin, xmax, ymax = bounds
    w = xmax - xmin
    h = ymax - ymin
    bar_m = bar_km * 1000.0
    x0 = xmin + 0.06 * w
    y0 = ymin + 0.06 * h
    ax.plot([x0, x0 + bar_m], [y0, y0], color="white", lw=4.5, solid_capstyle="butt")
    ax.plot([x0, x0 + bar_m], [y0, y0], color="#0f172a", lw=2.3, solid_capstyle="butt")
    ax.text(x0 + bar_m/2, y0 + 0.025*h, f"{bar_km:g} km", color="white", fontsize=8, fontweight="bold",
            ha="center", va="bottom", bbox=dict(facecolor="#0f172a", alpha=0.65, pad=1.2, edgecolor="none"))
    # North arrow
    nx = xmax - 0.08 * w
    ny_bot = ymax - 0.17 * h
    ny_top = ymax - 0.06 * h
    ax.annotate("N", xy=(nx, ny_top), xytext=(nx, ny_bot),
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="white",
                arrowprops=dict(facecolor="white", edgecolor="#0f172a", width=2.2, headwidth=7),
                bbox=dict(facecolor="#0f172a", alpha=0.65, pad=1.2, edgecolor="none"))

geo_picks = [s42_ids[pick_idxs[0]], s42_ids[pick_idxs[1]]]
fig, axes = plt.subplots(2, 3, figsize=(16, 10.2))
for r, sid in enumerate(geo_picks):
    tif_path = PRED_DIR / "seed_42" / "geotiffs" / f"{sid}_pred.tif"
    mrow = ds_te.manifest[ds_te.manifest["sample_id"] == sid].iloc[0]
    post_s, _ = ds_te._read_s2_npz(str(mrow["post_rel_path"]))
    with rasterio.open(tif_path) as src:
        prob_g = src.read(1)
        pred_g = src.read(2).astype(np.uint8)
        gt_g = src.read(3).astype(np.uint8)
        vm_g = src.read(4).astype(bool)
        b = src.bounds
        crs_str = str(src.crs)
        extent = [b.left, b.right, b.bottom, b.top]

    err_g = np.full(gt_g.shape, 4, dtype=np.uint8)
    err_g[vm_g & (gt_g == 0) & (pred_g == 0)] = 0
    err_g[vm_g & (gt_g == 1) & (pred_g == 1)] = 1
    err_g[vm_g & (gt_g == 0) & (pred_g == 1)] = 2
    err_g[vm_g & (gt_g == 1) & (pred_g == 0)] = 3

    axes[r, 0].imshow(stretch_rgb(post_s[[8, 6, 2]], vm_g), extent=extent)
    axes[r, 0].set_title(f"{sid[:12]} | Post SWIR FCC\\nCRS: {crs_str}")
    axes[r, 1].imshow(np.where(vm_g, gt_g, 2), extent=extent, cmap=ListedColormap(["#1e293b", "#ef4444", "#9ca3af"]), vmin=0, vmax=2)
    axes[r, 1].set_title(f"Reference Burn Mask\\n{str(mrow['post_timestamp'])[:10]}")
    axes[r, 2].imshow(err_g, extent=extent, cmap=err_cmap, vmin=0, vmax=4)
    axes[r, 2].set_title(f"Prediction vs. Reference (τ*={tau42:.2f})\\n[{b.left:.0f}–{b.right:.0f} E]")

    for c in range(3):
        add_scale_bar_and_north_arrow(axes[r, c], (b.left, b.bottom, b.right, b.top), bar_km=2.0)
        axes[r, c].ticklabel_format(style="plain", useOffset=False)
        axes[r, c].tick_params(axis="x", labelrotation=20, labelsize=7.5)
        axes[r, c].tick_params(axis="y", labelsize=7.5)
        axes[r, c].set_xlabel("Easting (m)"); axes[r, c].set_ylabel("Northing (m)")

fig.legend(handles=err_legend, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, -0.01))
plt.suptitle("Georeferenced MTU-Net Burned-Area Prediction Maps (Native UTM Projection, 20 m Pixels)", fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0.02, 1, 0.97])
_p = FIG_DIR / "geospatial_maps" / "mtu_net_geospatial_prediction_maps.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))
print(f"Total georeferenced GeoTIFFs saved per seed: {test_per_seed['per_seed']['42']['geotiffs_written']}")
"""))

    # ── SECTION 28 ───────────────────────────────────────────────────────────
    cells.append(md("## 28. Three-Seed Comparison and Per-Event Performance (20 Locked Test Events)"))
    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))

# Left: Pooled & Macro Mean +/- Std across 3 seeds
m_keys = ["precision", "recall", "dice", "iou", "pr_auc"]
m_labels = ["Precision", "Recall", "Dice / F1", "IoU", "PR-AUC"]
x = np.arange(len(m_keys))
w = 0.35
p_means = [test_summary["pooled_across_3_seeds"][k]["mean"] for k in m_keys]
p_stds = [test_summary["pooled_across_3_seeds"][k]["std"] for k in m_keys]
m_means = [test_summary["macro_event_across_3_seeds"][k]["mean"] for k in m_keys]
m_stds = [test_summary["macro_event_across_3_seeds"][k]["std"] for k in m_keys]

axes[0].bar(x - w/2, p_means, w, yerr=p_stds, capsize=4, color="#2563eb", label="Pooled (micro)")
axes[0].bar(x + w/2, m_means, w, yerr=m_stds, capsize=4, color="#0d9488", label="Macro (20 events)")
for i, v in enumerate(p_means):
    axes[0].text(i - w/2, v + p_stds[i] + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
for i, v in enumerate(m_means):
    axes[0].text(i + w/2, v + m_stds[i] + 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
axes[0].set_xticks(x); axes[0].set_xticklabels(m_labels)
axes[0].set_ylim(0, 1.08); axes[0].set_ylabel("Score")
axes[0].set_title("Locked Test Summary (Mean ± Std, 3 Seeds)"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

# Right: Per-event Dice (mean +/- std across 3 seeds) sorted ascending
ev_agg = per_event_df.groupby("event_id").agg(
    dice_mean=("dice", "mean"), dice_std=("dice", "std"),
    pr_auc_mean=("pr_auc", "mean"), pos_px=("valid_pos_px", "first"),
).sort_values("dice_mean", ascending=True)
y_pos = np.arange(len(ev_agg))
axes[1].barh(y_pos, ev_agg["dice_mean"], xerr=ev_agg["dice_std"].fillna(0), capsize=2.5, color="#3b82f6", alpha=0.88)
axes[1].set_yticks(y_pos); axes[1].set_yticklabels([e[:10] for e in ev_agg.index], fontsize=7.8)
axes[1].set_xlim(0, 1.05); axes[1].set_xlabel("Event Dice / F1 (Mean ± Std, 3 Seeds)")
axes[1].set_title("Per-Event Locked Test Dice (20 California Events)"); axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
_p = FIG_DIR / "testing" / "mtu_net_three_seed_summary_bars.png"
fig.savefig(_p, bbox_inches="tight"); plt.close(fig); display(IPyImage(filename=str(_p)))

display(ev_agg.round(4).sort_values("dice_mean", ascending=False))
"""))

    # ── SECTION 29 ───────────────────────────────────────────────────────────
    cells.append(md("## 29. Model Checkpoint Reload & Exact Reproducibility Verification"))
    cells.append(code("""
recheck_rows = []
sample_x = ds_te[0]["x"].unsqueeze(0).to(device)
for s in SEEDS:
    full_p = CKPT_DIR / f"mtu_net_seed_{s}_best.pt"
    inf_p = CKPT_DIR / f"mtu_net_seed_{s}_best_inference.pt"
    ck_full = torch.load(full_p, map_location="cpu", weights_only=False)
    ck_inf = torch.load(inf_p, map_location="cpu", weights_only=False)
    m_full = MTUNet(**{k: v for k, v in ck_full["model_config"].items() if k not in ("architecture", "in_channels")}).to(device)
    m_inf = MTUNet(**{k: v for k, v in ck_inf["model_config"].items() if k not in ("architecture", "in_channels")}).to(device)
    m_full.load_state_dict(ck_full["model_state_dict"]); m_full.eval()
    m_inf.load_state_dict(ck_inf["model_state_dict"]); m_inf.eval()
    with torch.no_grad():
        p1 = m_full(sample_x)["burn_probs"].detach().cpu()
        p2 = m_inf(sample_x)["burn_probs"].detach().cpu()
    diff = float((p1 - p2).abs().max().item())
    assert diff == 0.0, f"Reload mismatch for seed {s}: {diff}"
    recheck_rows.append({
        "seed": s,
        "best_epoch": ck_full["best_epoch"],
        "val_score": round(float(ck_full["val_score"]), 6),
        "locked_tau*": ck_full["selected_threshold"],
        "full_ckpt_mb": round(full_p.stat().st_size / 1024**2, 2),
        "inf_ckpt_mb": round(inf_p.stat().st_size / 1024**2, 2),
        "max_abs_diff_full_vs_inf": diff,
    })
display(pd.DataFrame(recheck_rows))
print("All 3 full & lightweight inference checkpoints reload identically (max_abs_diff = 0.0) -> PASS")
"""))

    # ── SECTION 30 ───────────────────────────────────────────────────────────
    cells.append(md("## 30. Final Results, Research Interpretation & Report Generation"))
    cells.append(code("""
p_agg = test_summary["pooled_across_3_seeds"]
m_agg = test_summary["macro_event_across_3_seeds"]
ci_agg = test_summary["event_bootstrap_95ci_seed_averaged"]
env_info = json.loads((CFG_DIR / "environment_info.json").read_text())
ok_h, tot_h = verify_protected_hashes()

report_lines = [
    "# PyroTerra V2.9 — MTU-Net Complete Training & Locked-Test Evaluation Report",
    "",
    f"- **Experiment:** `PyroTerra_V29_CaBuAr_TrackA2`",
    f"- **Architecture:** Unmodified V2.4 `MTUNet` (`18`-ch temporal input, `base_filters=32`, GroupNorm, ReLU, Bilinear upsample, `Dropout2d(0.2)`, **`7,853,921` trainable params**, **`{total_macs/1e9:.2f}` GMACs**)",
    f"- **Cohort:** CaBuAr common terrain-ready (`293 train / 63 val / 66 locked test` across `220` events; `2` terrain-unavailable test samples excluded for 3-model fairness)",
    f"- **Augmentation:** Interpolation-free D4 (`train_only`); native `512×512`, `random_crops=false`",
    f"- **Device:** `{env_info['device_selected']}` ({env_info['device_note']}), PyTorch `{env_info['torch']}`",
    f"- **Protected baseline SHA-256 hashes:** **`{ok_h} / {tot_h}` unchanged**",
    "",
    "## 1. Training Runs (Validation-Only Model Selection)",
    "",
    "| Seed | Epochs Completed | Best Epoch | Best Val Rolling Composite | Locked `τ*` (Val) | Val Pooled PR-AUC | Duration (min) |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for rs in run_summaries:
    s = rs["seed"]
    ve = val_metrics["per_seed"][str(s)]
    report_lines.append(
        f"| `{s}` | `{rs.get('epochs_completed', 'N/A')}` | `{ve['best_epoch']}` | `{ve['val_rolling_composite']:.4f}` | `{ve['selected_threshold']:.2f}` | `{ve['val_pooled_pr_auc']:.4f}` | `{rs.get('total_duration_min', 'N/A')}` |"
    )

report_lines.extend([
    "",
    "## 2. Locked Test Evaluation (`66` Samples / `20` Events, Valid Pixels Only)",
    "",
    "| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** |",
    "|---|---:|---:|---:|---:|---:|---:|",
])
for k, lbl in [("precision", "Precision"), ("recall", "Recall"), ("dice", "F1 / Dice"), ("iou", "IoU"), ("pr_auc", "PR-AUC"), ("fp_rate", "FP Rate")]:
    ps = p_agg[k]["per_seed"]
    ci = ci_agg.get(k, {})
    ci_s = f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]" if ci else "—"
    report_lines.append(
        f"| {lbl} | `{ps['42']:.4f}` | `{ps['123']:.4f}` | `{ps['2024']:.4f}` | **`{p_agg[k]['mean']:.4f} ± {p_agg[k]['std']:.4f}`** | `{m_agg[k]['mean']:.4f} ± {m_agg[k]['std']:.4f}` | {ci_s} |"
    )

report_lines.extend([
    "",
    "## 3. Limitations & Scientific Caveats",
    "",
    "- **Geographic scope:** CaBuAr is a California Sentinel-2 benchmark. These results do **not** claim generalization to India (Similipal) or Europe (FLOGA); cross-region transfer is evaluated separately.",
    "- **MPS nondeterminism:** Apple Silicon MPS exhibits minor floating-point reduction nondeterminism across runs; mitigated via deterministic seeding and 3-seed mean ± std aggregation.",
    "- **Fixed-grid caveat (from Stage 1 audit):** Although Track A2 has `0` direct `train↔test` burned-pixel leakage, `16/20` test events share static background grid cells with fires from other years; cross-region transfer remains necessary to confirm unseen-terrain generalization.",
    "- **Next step:** Stop here and await explicit approval before starting **Siamese U-Net**.",
])

report_path = OUT_ROOT / "mtu_net_training_report.md"
report_path.write_text("\\n".join(report_lines) + "\\n")
print("\\n".join(report_lines))
print(f"\\nSaved report: {report_path}")
"""))

    # ── SECTION 31 ───────────────────────────────────────────────────────────
    cells.append(md("## 31. Artifact Inventory and Reproducibility Check"))
    cells.append(code("""
inv_rows = []
for p in sorted(OUT_ROOT.rglob("*")):
    if p.is_file() and "_selector_meta_" not in str(p):
        rel = p.relative_to(OUT_ROOT)
        if rel.parts[0] == "predictions" and "geotiffs" in rel.parts:
            continue  # summarize GeoTIFFs cleanly below
        inv_rows.append({"artifact": str(rel), "size_kb": round(p.stat().st_size / 1024, 1)})
inv_df = pd.DataFrame(inv_rows)
print(f"Core artifact files (excluding per-sample GeoTIFFs): {len(inv_df)}")
display(inv_df)
for s in SEEDS:
    n_tifs = len(list((PRED_DIR / f"seed_{s}" / "geotiffs").glob("*.tif")))
    print(f"Seed {s} georeferenced GeoTIFF predictions: {n_tifs}")
print(f"Protected baseline SHA-256 verification: {ok_h} / {tot_h} unchanged.")
print("Notebook 23 complete — MTU-Net done. Stopping before Siamese U-Net.")
"""))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Wrote {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
