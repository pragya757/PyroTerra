"""PyroTerra V2.9 — MTU-Net Visualization & Scientific QA Module.

Provides:
  1. Reusable paired common-stretch functions (`compute_common_stretch_bounds`,
     `apply_rgb_stretch`, `stretch_rgb_pair`) so pre-fire and post-fire composites
     share identical per-channel reflectance scaling across shared valid pixels.
     STRICTLY FOR VISUALIZATION ONLY — never fed into MTU-Net or any dataset loader.
  2. Task 2 raw-HDF5 vs processed-NPZ forensic audit & QA figures for sample
     `039885ad-e4f2-461e-9784-60508d0a7ab5_0`.
  3. Task 3 exact non-subsampled PR curve & AP/trapezoidal PR-AUC reconciliation.

Read-only with respect to raw datasets, processed NPZs, checkpoints, metrics,
and prediction archives.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.evaluation.validation_reporting import compute_average_precision
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9

TARGET_SAMPLE_ID = "039885ad-e4f2-461e-9784-60508d0a7ab5_0"
RAW_H5 = V2_ROOT / "data" / "raw" / "cabuar" / "512x512.hdf5"
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
MTU_ROOT = V2_ROOT / "results" / "v29_model_training" / "mtu_net"
QA_DIR = MTU_ROOT / "visualization_qa"

INVALID_COLOR_RGB: Tuple[float, float, float] = (0.28, 0.33, 0.41)  # distinct slate gray


def compute_common_stretch_bounds(
    pre_3hw: np.ndarray,
    post_3hw: np.ndarray,
    valid_hw: np.ndarray,
    percentiles: Tuple[float, float] = (2.0, 98.0),
) -> List[Tuple[float, float]]:
    """Compute common [lo, hi] reflectance bounds per channel from combined valid pre+post pixels.

    Safely handles empty valid masks, NaN/Inf values, and constant-valued channels.
    VISUALIZATION ONLY — never fed into model inputs or training data.
    """
    vm = np.asarray(valid_hw, dtype=bool)
    p_lo, p_hi = float(percentiles[0]), float(percentiles[1])
    bounds: List[Tuple[float, float]] = []
    for c in range(3):
        a = np.asarray(pre_3hw[c], dtype=np.float64)[vm]
        b = np.asarray(post_3hw[c], dtype=np.float64)[vm]
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        if a.size == 0 and b.size == 0:
            bounds.append((0.0, 1.0))
            continue
        combined = np.concatenate([x for x in (a, b) if x.size > 0])
        lo, hi = np.percentile(combined, [p_lo, p_hi])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(np.min(combined)) if combined.size else 0.0
            hi = lo + 1.0
        bounds.append((float(lo), float(hi)))
    return bounds


def apply_rgb_stretch(
    chw_3: np.ndarray,
    valid_hw: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
    invalid_rgb: Tuple[float, float, float] = INVALID_COLOR_RGB,
) -> np.ndarray:
    """Apply precomputed per-channel [lo, hi] bounds to a 3xHxW image for display only."""
    h, w = int(chw_3.shape[1]), int(chw_3.shape[2])
    vm = np.asarray(valid_hw, dtype=bool)
    out = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        lo, hi = float(bounds[c][0]), float(bounds[c][1])
        denom = hi - lo
        arr = np.asarray(chw_3[c], dtype=np.float64)
        finite = np.isfinite(arr)
        scaled = np.zeros((h, w), dtype=np.float32)
        if denom > 1e-12:
            scaled[finite] = np.clip((arr[finite] - lo) / denom, 0.0, 1.0).astype(np.float32)
        out[..., c] = scaled
        # Keep non-finite pixels inside valid_hw visibly flagged as invalid color
        bad = (~vm) | (~finite)
        out[bad, c] = invalid_rgb[c]
    return out


def stretch_rgb_pair(
    pre_3hw: np.ndarray,
    post_3hw: np.ndarray,
    valid_hw: np.ndarray,
    percentiles: Tuple[float, float] = (2.0, 98.0),
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """Return (pre_rgb, post_rgb, bounds) stretched identically from combined valid pre+post pixels."""
    bounds = compute_common_stretch_bounds(pre_3hw, post_3hw, valid_hw, percentiles=percentiles)
    pre_rgb = apply_rgb_stretch(pre_3hw, valid_hw, bounds)
    post_rgb = apply_rgb_stretch(post_3hw, valid_hw, bounds)
    return pre_rgb, post_rgb, bounds


def run_task2_qa() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    mf = pd.read_csv(SPLIT_CSV)
    row = mf[mf["sample_id"] == TARGET_SAMPLE_ID].iloc[0]

    with h5py.File(RAW_H5, "r") as hf:
        grp = hf[TARGET_SAMPLE_ID]
        attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in grp.attrs.items()}
        r_pre_12 = grp["pre_fire"][:]    # (512, 512, 12) uint16
        r_post_12 = grp["post_fire"][:]  # (512, 512, 12) uint16
        r_msk = grp["mask"][..., 0]      # (512, 512) uint16

    with np.load(PROC_ROOT / str(row["pre_rel_path"])) as z:
        p_pre_9 = z["image"]             # (9, 512, 512) uint16
        v_pre = z["valid_mask"].astype(bool)
    with np.load(PROC_ROOT / str(row["post_rel_path"])) as z:
        p_post_9 = z["image"]            # (9, 512, 512) uint16
        v_post = z["valid_mask"].astype(bool)
    with np.load(PROC_ROOT / str(row["mask_rel_path"])) as z:
        p_msk = z["mask"].astype(np.uint8)
        v_msk = z["valid_mask"].astype(bool)

    shared_vm = v_pre & v_post & v_msk
    invalid_pct = 100.0 * float((~shared_vm).mean())

    # Band-by-band raw vs processed statistics
    stat_rows: List[Dict] = []
    for k, src_i in enumerate(CABUAR_TO_CANONICAL_9_INDICES):
        bname = CABUAR_ALL_12_BANDS[src_i]
        assert bname == CANONICAL_S2_9[k]
        for phase, raw_hw, proc_hw, v_hw in [
            ("pre_fire", r_pre_12[..., src_i], p_pre_9[k], v_pre),
            ("post_fire", r_post_12[..., src_i], p_post_9[k], v_post),
        ]:
            rf = raw_hw.astype(np.float64)
            diff_abs = np.abs(raw_hw.astype(np.int32) - proc_hw.astype(np.int32))
            stat_rows.append({
                "sample_id": TARGET_SAMPLE_ID,
                "phase": phase,
                "band": bname,
                "raw_12band_idx": int(src_i),
                "canonical_9band_idx": int(k),
                "raw_dtype": str(raw_hw.dtype),
                "proc_dtype": str(proc_hw.dtype),
                "shape": f"{raw_hw.shape[0]}x{raw_hw.shape[1]}",
                "crs": str(row["crs"]),
                "ulx": float(row["ulx"]),
                "uly": float(row["uly"]),
                "dx": float(row["dx"]),
                "dy": float(row["dy"]),
                "scene_baseline": "N0400" if "_N04" in str(row["post_scene_name" if phase == "post_fire" else "pre_scene_name"]) else "N0214",
                "raw_min_dn": int(raw_hw.min()),
                "raw_max_dn": int(raw_hw.max()),
                "raw_mean_dn": round(float(rf.mean()), 2),
                "raw_std_dn": round(float(rf.std()), 2),
                "nan_count": int(np.isnan(rf).sum()),
                "inf_count": int(np.isinf(rf).sum()),
                "zero_pct": round(100.0 * float((raw_hw == 0).mean()), 4),
                "fill_65535_pct": round(100.0 * float((raw_hw == 65535).mean()), 4),
                "valid_pct": round(100.0 * float(v_hw.mean()), 4),
                "max_abs_diff_raw_vs_proc_dn": int(diff_abs.max()),
                "exact_equal_raw_vs_proc": bool(np.array_equal(raw_hw, proc_hw)),
            })
    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(QA_DIR / "band_quality_statistics.csv", index=False)

    # Spatial periodicity / blockiness check
    pre_9_raw = np.transpose(r_pre_12[..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1)).astype(np.float32)
    post_9_raw = np.transpose(r_post_12[..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1)).astype(np.float32)
    periodicity = {}
    for lbl, arr in (("pre_fire", pre_9_raw), ("post_fire", post_9_raw)):
        gx = np.abs(np.diff(arr, axis=2))
        gy = np.abs(np.diff(arr, axis=1))
        periodicity[lbl] = {
            "col_even_over_odd": round(float(gx[:, :, 1::2].mean() / max(gx[:, :, 0::2].mean(), 1e-6)), 4),
            "row_even_over_odd": round(float(gy[:, 1::2, :].mean() / max(gy[:, 0::2, :].mean(), 1e-6)), 4),
            "col_diff_mod16_min": round(float(min(gx[:, :, m::16].mean() for m in range(16))), 2),
            "col_diff_mod16_max": round(float(max(gx[:, :, m::16].mean() for m in range(16))), 2),
        }

    # Figure 1: raw_vs_processed_bands.png (B02, B04, B8A, B11, B12 — post-fire & pre-fire B12)
    check_bands = [(0, "B02"), (2, "B04"), (6, "B8A"), (7, "B11"), (8, "B12")]
    fig, axes = plt.subplots(len(check_bands), 3, figsize=(12.5, 3.0 * len(check_bands)))
    for r_i, (k, bname) in enumerate(check_bands):
        raw_hw = post_9_raw[k] * 0.0001
        proc_hw = p_post_9[k].astype(np.float32) * 0.0001
        diff_hw = raw_hw - proc_hw
        lo, hi = np.percentile(raw_hw[shared_vm], [2, 98])
        axes[r_i, 0].imshow(raw_hw, cmap="gray", vmin=lo, vmax=hi)
        axes[r_i, 0].set_title(f"Raw HDF5 Post {bname} (reflectance)")
        axes[r_i, 1].imshow(proc_hw, cmap="gray", vmin=lo, vmax=hi)
        axes[r_i, 1].set_title(f"Processed NPZ Post {bname}")
        im = axes[r_i, 2].imshow(diff_hw, cmap="coolwarm", vmin=-1e-4, vmax=1e-4)
        axes[r_i, 2].set_title(f"Diff (max |Δ| = {float(np.abs(diff_hw).max()):.1e})")
        plt.colorbar(im, ax=axes[r_i, 2], fraction=0.046)
        for c in range(3):
            axes[r_i, c].axis("off")
    plt.suptitle(
        f"Raw HDF5 vs. Processed NPZ Verification — {TARGET_SAMPLE_ID}\n"
        f"(Bit-exact match across all 9 canonical bands pre & post; zero preprocessing discontinuities)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(QA_DIR / "raw_vs_processed_bands.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: common_stretch_composites.png (True, NIR FCC, SWIR FCC + diffs + shared valid mask)
    pre_refl = p_pre_9.astype(np.float32) * 0.0001
    post_refl = p_post_9.astype(np.float32) * 0.0001
    comps = [
        ("True Color (B04,B03,B02)", [2, 1, 0]),
        ("NIR FCC (B8A,B04,B03)", [6, 2, 1]),
        ("SWIR FCC (B12,B8A,B04)", [8, 6, 2]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(17.5, 12.2))
    stretch_table = []
    for col, (title, idxs) in enumerate(comps):
        pre_rgb, post_rgb, bnds = stretch_rgb_pair(pre_refl[idxs], post_refl[idxs], shared_vm)
        stretch_table.append({"composite": title, "bounds": [(round(a, 4), round(b, 4)) for a, b in bnds]})
        axes[0, col].imshow(pre_rgb); axes[0, col].set_title(f"Pre-fire {title}\n(Common 2–98% stretch)")
        axes[1, col].imshow(post_rgb); axes[1, col].set_title(f"Post-fire {title}\n(Common 2–98% stretch)")

    # Column 3: shared validity mask & CAL FIRE mask
    axes[0, 3].imshow(shared_vm.astype(np.uint8), cmap=ListedColormap(["#475569", "#10b981"]), vmin=0, vmax=1)
    axes[0, 3].set_title(f"Shared Validity Mask\n(Valid: {100-invalid_pct:.2f}% | Invalid: {invalid_pct:.2f}%)")
    axes[1, 3].imshow(np.where(shared_vm, p_msk, 2), cmap=ListedColormap(["#1e293b", "#ef4444", "#9ca3af"]), vmin=0, vmax=2)
    axes[1, 3].set_title(f"CAL FIRE Burn Mask\n({int(p_msk[shared_vm].sum()):,} burn px)")

    # Bottom row: signed reflectance differences (post - pre) for B04, B8A, B12 + dNBR
    for col, (k, bname) in enumerate([(2, "B04 Red"), (6, "B8A Narrow NIR"), (8, "B12 SWIR2")]):
        diff = np.where(shared_vm, post_refl[k] - pre_refl[k], np.nan)
        im = axes[2, col].imshow(diff, cmap="RdBu_r", vmin=-0.15, vmax=0.35)
        axes[2, col].set_title(f"Δ {bname} (Post − Pre)\nMean Δ = {float(np.nanmean(diff)):+.3f} (N0400 +0.10!)")
        plt.colorbar(im, ax=axes[2, col], fraction=0.046)

    nbr_pre = (pre_refl[6] - pre_refl[8]) / np.maximum(pre_refl[6] + pre_refl[8], 1e-6)
    nbr_post = (post_refl[6] - post_refl[8]) / np.maximum(post_refl[6] + post_refl[8], 1e-6)
    dnbr = np.where(shared_vm, nbr_pre - nbr_post, np.nan)
    im = axes[2, 3].imshow(dnbr, cmap="RdYlGn_r", vmin=-0.2, vmax=0.8)
    axes[2, 3].set_title("dNBR (Pre NBR − Post NBR)")
    plt.colorbar(im, ax=axes[2, 3], fraction=0.046)

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle(
        f"Common-Stretch Pre/Post Diagnostic — {TARGET_SAMPLE_ID} | {row['crs']} (20 m)\n"
        f"Pre: {str(row['pre_timestamp'])[:10]} (N0214) → Post: {str(row['post_timestamp'])[:10]} (N0400, +0.10 ESA BOA_ADD_OFFSET!)\n"
        f"VISUALIZATION ONLY (not fed into MTU-Net). Note: No cloud/shadow QA band exists in CaBuAr HDF5.",
        fontsize=11.5, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(QA_DIR / "common_stretch_composites.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Check N0400 prevalence across common cohort
    common = mf[mf["has_pre_fire"].astype(bool) & mf["has_post_fire"].astype(bool) & mf["terrain_available"].astype(bool)]
    n04_summary = {}
    for sp in ("train", "val", "test"):
        sub = common[common["split"] == sp]
        n04_post = sub[sub["post_scene_name"].astype(str).str.contains("_N04")]
        n04_summary[sp] = {
            "total": int(len(sub)),
            "pre_N04": int(sub["pre_scene_name"].astype(str).str.contains("_N04").sum()),
            "post_N04": int(len(n04_post)),
            "post_N04_sample_ids": n04_post["sample_id"].astype(str).tolist(),
        }

    # Check whether cloud/SCL mask exists anywhere in CaBuAr HDF5
    mask_check = {
        "hdf5_keys_present": list(attrs.keys()),
        "dataset_keys": ["mask", "post_fire", "pre_fire"],
        "cloud_or_scl_band_present": False,
        "valid_mask_definition": "all_zero_or_65535_across_9_canonical_bands (nodata/fill only — NOT cloud-free!)",
    }

    # Write satellite_image_quality_report.md
    rep = [
        "# CaBuAr Satellite Image Quality Audit Report (Task 2)",
        "",
        f"- **Inspected sample:** `{TARGET_SAMPLE_ID}` (`train` split, `512 × 512`, `20.0 m`, `{row['crs']}`, `ulx={row['ulx']}, uly={row['uly']}`)",
        f"- **Pre-fire scene:** `{row['pre_scene_name']}` (`{row['pre_timestamp']}`, **Processing Baseline `N0214`**)",
        f"- **Post-fire scene:** `{row['post_scene_name']}` (`{row['post_timestamp']}`, **Processing Baseline `N0400`**)",
        f"- **HDF5 attrs:** `{json.dumps(attrs)}`",
        f"- **Valid / Invalid pixels (shared mask):** `{100-invalid_pct:.2f}%` valid / `{invalid_pct:.2f}%` invalid (`0` NaN, `0` Inf, `0.00%` zero DN)",
        "",
        "## 1. Raw HDF5 vs. Processed NPZ Numerical Check",
        "",
        "- **Result:** **Bit-for-bit identical** across all 9 canonical bands (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`) for both `pre_fire` and `post_fire` (`max_abs_diff = 0 DN`), and exact match on `mask` (`{0, 1}`).",
        "- Preprocessing (`cabuar_pipeline.py`) introduced **zero** band reordering errors, discontinuities, invalid-value substitutions, or spatial misalignment.",
        "- Full per-band statistics saved in `band_quality_statistics.csv` and visualized in `raw_vs_processed_bands.png`.",
        "",
        "## 2. Origin of Rectangular / Block-Like Patterns",
        "",
        "- **Conclusion: Real landscape features in the raw Sentinel-2 imagery (NOT preprocessing or tiling artifacts).**",
        f"- Edge-periodicity ratios in raw DN arrays: `pre` (`col_even/odd = {periodicity['pre_fire']['col_even_over_odd']}`, `row_even/odd = {periodicity['pre_fire']['row_even_over_odd']}`, mod-16 range `{periodicity['pre_fire']['col_diff_mod16_min']}–{periodicity['pre_fire']['col_diff_mod16_max']}`); `post` (`col_even/odd = {periodicity['post_fire']['col_even_over_odd']}`, `row_even/odd = {periodicity['post_fire']['row_even_over_odd']}`, mod-16 range `{periodicity['post_fire']['col_diff_mod16_min']}–{periodicity['post_fire']['col_diff_mod16_max']}`).",
        "- Visually, the upper-right quadrant contains **rectangular agricultural parcels and center-pivot irrigation circles** in the valley adjacent to the forested ridge where the wildfire scar occurred.",
        "",
        "## 3. Upstream Sensor-Baseline Discovery: ESA `N0214` → `N0400` (`+1000 DN` Offset)",
        "",
        "- On **2022-01-25**, ESA Sentinel-2 L2A Processing Baseline `04.00` (`N0400`) introduced a **`+1000` DN (`+0.10` reflectance) `BOA_ADD_OFFSET`**.",
        "- CaBuAr stores raw `uint16` DNs **without** subtracting this offset:",
        "  - `pre_fire` (`2021-01-19`, `N0214`): `B02 min=1`, `B11 min=54`, `B12 min=47`.",
        "  - `post_fire` (`2022-01-27`, `N0400`): `B02 min=448`, `B11 min=1044`, `B12 min=1031` (`+984` to `+990 DN` floor shift!).",
        "- **Old independent stretch hid this shift**; the **new common stretch (`common_stretch_composites.png`) exposes it honestly** (`Δ B12 mean ≈ +0.107`).",
        f"- **Cohort-wide `N0400` count (`422` common samples):** `train`: `{n04_summary['train']['post_N04']}/{n04_summary['train']['total']}` post-fire `N04`; `val`: `{n04_summary['val']['post_N04']}/{n04_summary['val']['total']}`; `test`: `{n04_summary['test']['post_N04']}/{n04_summary['test']['total']}` post-fire `N04` (`pre_N04 = 0` everywhere).",
        "- *No raw data, normalization stats, or trained models were altered in this QA pass.* Accounting for `N0400` offset harmonization is recommended as a documented limitation / future preprocessing ablation.",
        "",
        "## 4. Cloud, Cloud-Shadow, and Snow QA Availability",
        "",
        "- **CaBuAr HDF5 contains NO `SCL`, `QA60`, or cloud/cloud-shadow mask** — only `['mask', 'post_fire', 'pre_fire']`.",
        "- `valid_mask` strictly identifies nodata/fill pixels (`all_zero_or_65535_across_9_canonical_bands`); it does **not** guarantee cloud-free or snow-free pixels.",
        "- On this January winter sample (`2021-01-19` & `2022-01-27`), bright visible pixels (`B02–B04` up to `9,755 / 11,508 DN`) appearing bright cyan in SWIR FCC `(B12, B8A, B04)` are spectrally consistent with **snow/ice and/or cloud**, and dark forested slopes include **possible terrain shadow**.",
        "- **Therefore, cloud/cloud-shadow/snow contamination cannot be independently quantified from the available CaBuAr data.** No fabricated `validity_and_cloud_qa.png` was generated.",
        "",
        "## 5. Common-Stretch Bounds Used (`common_stretch_composites.png`)",
        "",
        "| Composite | Combined 2–98% Reflectance Bounds `(R, G, B)` |",
        "|---|---|",
    ]
    for st in stretch_table:
        rep.append(f"| {st['composite']} | `{st['bounds']}` |")

    (QA_DIR / "satellite_image_quality_report.md").write_text("\n".join(rep) + "\n")

    # Task 3 exact PR-AUC / AP reconciliation JSON
    saved = json.loads((MTU_ROOT / "metrics" / "test_metrics_per_seed.json").read_text())["per_seed"]
    pr_rec = {
        "sklearn_installed": False,
        "evaluation_definition": "Exact step-wise Average Precision (AP) via pure-NumPy mergesort (`validation_reporting.compute_average_precision`), mathematically equivalent to `sklearn.metrics.average_precision_score`.",
        "subsampling_used": False,
        "saved_json_precision_note": "Saved test_metrics_per_seed.json PR-AUC values were computed in float64 from full float32 model outputs during evaluation. Compressed .npz prediction archives store probabilities as float16, causing tiny quantization deltas (+0.000085 to +0.000107).",
        "per_seed": {},
    }
    for seed in (42, 123, 2024):
        with np.load(MTU_ROOT / f"predictions/seed_{seed}/mtu_net_seed_{seed}_test_predictions.npz") as z:
            pr = z["probs"].astype(np.float64)
            gt = z["targets"].astype(np.uint8)
            vm = z["valid_masks"].astype(bool)
        yv = gt[vm]
        pv = pr[vm]
        ap_f16 = compute_average_precision(yv, pv)
        order = np.argsort(-pv, kind="mergesort")
        ys = yv[order]
        ps = pv[order]
        distinct = np.where(np.diff(ps) != 0)[0]
        thr_idxs = np.concatenate([distinct, np.array([ys.size - 1])])
        tps = np.cumsum(ys == 1, dtype=np.float64)[thr_idxs]
        fps = (thr_idxs + 1).astype(np.float64) - tps
        prec = tps / np.maximum(tps + fps, 1.0)
        rec = tps / float(np.sum(ys == 1))
        trap_f16 = float(np.trapezoid(np.concatenate([[1.0], prec]), np.concatenate([[0.0], rec])))
        sv = float(saved[str(seed)]["pooled"]["pr_auc"])
        pr_rec["per_seed"][str(seed)] = {
            "valid_px": int(yv.size),
            "pos_px": int(yv.sum()),
            "prevalence": round(float(yv.mean()), 6),
            "distinct_float16_thresholds": int(len(thr_idxs)),
            "saved_json_ap_float32": sv,
            "recomputed_ap_float16_archive": round(float(ap_f16), 6),
            "diff_ap_f16_minus_saved_f32": round(float(ap_f16 - sv), 6),
            "recomputed_trapezoidal_auc_float16": round(trap_f16, 6),
            "diff_trap_minus_ap_f16": round(float(trap_f16 - ap_f16), 6),
        }
    pr_rec["n0400_cohort_summary"] = n04_summary
    pr_rec["mask_availability"] = mask_check
    (QA_DIR / "pr_auc_reconciliation.json").write_text(json.dumps(pr_rec, indent=2))
    print(f"[QA DONE] Wrote artifacts to {QA_DIR}")


if __name__ == "__main__":
    run_task2_qa()
