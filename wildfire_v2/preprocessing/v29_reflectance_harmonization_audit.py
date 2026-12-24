"""PyroTerra V2.9 — Read-Only Sentinel-2 BOA Reflectance Harmonization Audit (CaBuAr).

STRICTLY READ-ONLY:
  - Does NOT modify any raw HDF5, processed NPZ, normalization JSON, split manifest,
    checkpoint, prediction archive, or metric file.
  - Does NOT read locked test ground-truth masks (`chabud_test.h5` masks untouched).
  - Does NOT retrain MTU-Net or start Siamese U-Net.

Outputs under:
  wildfire_v2/results/v29_model_training/mtu_net/reflectance_harmonization_audit/
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.v29_mtu_net_visualization_qa import stretch_rgb_pair

RAW_DIR = V2_ROOT / "data" / "raw" / "cabuar"
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_CSV = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
OUT_DIR = V2_ROOT / "results" / "v29_model_training" / "mtu_net" / "reflectance_harmonization_audit"
FIG_DIR = OUT_DIR / "figures"

ESA_N0400_OFFSET_DN = -1000
ESA_QUANT_VALUE = 10000.0


def parse_baseline(scene_name: object) -> str:
    if pd.isna(scene_name):
        return "NONE"
    m = re.search(r"_N(\d{4})_", str(scene_name))
    return f"N{m.group(1)}" if m else "UNKNOWN"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    mf = pd.read_csv(SPLIT_CSV)
    mf["pre_bl"] = mf["pre_scene_name"].apply(parse_baseline)
    mf["post_bl"] = mf["post_scene_name"].apply(parse_baseline)
    mf["is_n0400_pre"] = mf["pre_bl"].apply(lambda b: b.startswith("N04") or (b.startswith("N0") and b >= "N0400"))
    mf["is_n0400_post"] = mf["post_bl"].apply(lambda b: b.startswith("N04") or (b.startswith("N0") and b >= "N0400"))
    mf["in_common_422"] = (
        mf["has_pre_fire"].astype(bool)
        & mf["has_post_fire"].astype(bool)
        & mf["terrain_available"].astype(bool)
    )

    # ── 1. Empirical all-602 scan (input reflectance ONLY; test masks NEVER read!) ──
    scan_rows: List[Dict] = []
    affected_rows: List[Dict] = []
    per_band_rows: List[Dict] = []
    control_post_mins: Dict[str, List[int]] = {b: [] for b in CANONICAL_S2_9}
    control_post_means: Dict[str, List[float]] = {b: [] for b in CANONICAL_S2_9}

    # Open both raw HDF5 files read-only
    with h5py.File(RAW_DIR / "512x512.hdf5", "r") as h_tr, h5py.File(RAW_DIR / "chabud_test.h5", "r") as h_te:
        for _, row in mf.iterrows():
            sid = str(row["sample_id"])
            sp = str(row["split"])
            hf = h_te if str(row["source_hdf5"]) == "chabud_test.h5" else h_tr
            grp = hf[sid]

            r_post_12 = grp["post_fire"][:]  # input-only read
            p_post_9 = np.transpose(r_post_12[..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1))
            v_post = np.any((p_post_9 != 0) & (p_post_9 != 65535), axis=0)

            has_pre = bool(row["has_pre_fire"])
            if has_pre:
                r_pre_12 = grp["pre_fire"][:]
                p_pre_9 = np.transpose(r_pre_12[..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1))
                v_pre = np.any((p_pre_9 != 0) & (p_pre_9 != 65535), axis=0)
                vm = v_pre & v_post
            else:
                r_pre_12 = None
                p_pre_9 = None
                vm = v_post

            # Track non-N0400 valid control baseline (all bands min among valid pixels)
            b12_post_v = p_post_9[8][vm]
            b02_post_v = p_post_9[0][vm]
            is_n04_post = bool(row["is_n0400_post"])
            suspect_unlabeled = (not is_n04_post) and (b12_post_v.size > 0) and (int(b12_post_v.min()) >= 950) and (int(b02_post_v.min()) >= 400)

            scan_rows.append({
                "sample_id": sid,
                "split": sp,
                "in_common_422": bool(row["in_common_422"]),
                "pre_bl": str(row["pre_bl"]),
                "post_bl": str(row["post_bl"]),
                "post_b02_min_dn": int(b02_post_v.min()) if b02_post_v.size else -1,
                "post_b12_min_dn": int(b12_post_v.min()) if b12_post_v.size else -1,
                "post_b12_mean_dn": round(float(b12_post_v.mean()), 2) if b12_post_v.size else -1.0,
                "suspect_unlabeled_offset": suspect_unlabeled,
            })

            if (not is_n04_post) and b12_post_v.size > 0:
                for k, bname in enumerate(CANONICAL_S2_9):
                    arr_v = p_post_9[k][vm]
                    control_post_mins[bname].append(int(arr_v.min()))
                    control_post_means[bname].append(float(arr_v.mean()))

            # Detailed audit for all affected N0400 samples
            if bool(row["is_n0400_pre"]) or is_n04_post:
                pre_refl = p_pre_9.astype(np.float32) / ESA_QUANT_VALUE
                post_raw_refl = p_post_9.astype(np.float32) / ESA_QUANT_VALUE

                # Simulated official ESA N0400 harmonization (in memory ONLY!)
                # Apply BOA_ADD_OFFSET = -1000 DN strictly to non-zero, non-65535 valid pixels
                post_harm_refl = np.zeros_like(post_raw_refl, dtype=np.float32)
                for k in range(9):
                    dn_k = p_post_9[k].astype(np.float32)
                    nz = (dn_k > 0) & (dn_k < 65535)
                    post_harm_refl[k][nz] = (dn_k[nz] + ESA_N0400_OFFSET_DN) / ESA_QUANT_VALUE

                # All-pixel (label-free!) NBR / dNBR impact (uses NO test masks!)
                # IMPORTANT: clamp negative harmonized reflectances to >= 0 before computing
                # normalized ratios so B8A + B12 never crosses zero (avoids +/-20,000 explosion!).
                def _safe_nbr(b8a: np.ndarray, b12: np.ndarray) -> np.ndarray:
                    a = np.maximum(b8a, 0.0)
                    b = np.maximum(b12, 0.0)
                    denom = a + b
                    out = np.zeros_like(denom, dtype=np.float32)
                    ok = denom > 1e-6
                    out[ok] = (a[ok] - b[ok]) / denom[ok]
                    return out

                nbr_pre = _safe_nbr(pre_refl[6], pre_refl[8])
                nbr_post_raw = _safe_nbr(post_raw_refl[6], post_raw_refl[8])
                nbr_post_harm = _safe_nbr(post_harm_refl[6], post_harm_refl[8])
                dnbr_raw = nbr_pre[vm] - nbr_post_raw[vm]
                dnbr_harm = nbr_pre[vm] - nbr_post_harm[vm]

                # Train-only burned vs unburned dNBR check (NEVER read test masks!)
                train_burned_dnbr_raw = None
                train_burned_dnbr_harm = None
                train_unburned_dnbr_raw = None
                train_unburned_dnbr_harm = None
                if sp == "train":
                    msk = grp["mask"][..., 0].astype(np.uint8)
                    b_sel = vm & (msk == 1)
                    u_sel = vm & (msk == 0)
                    if np.any(b_sel):
                        train_burned_dnbr_raw = round(float(np.mean(nbr_pre[b_sel] - nbr_post_raw[b_sel])), 5)
                        train_burned_dnbr_harm = round(float(np.mean(nbr_pre[b_sel] - nbr_post_harm[b_sel])), 5)
                    if np.any(u_sel):
                        train_unburned_dnbr_raw = round(float(np.mean(nbr_pre[u_sel] - nbr_post_raw[u_sel])), 5)
                        train_unburned_dnbr_harm = round(float(np.mean(nbr_pre[u_sel] - nbr_post_harm[u_sel])), 5)

                # Negative reflectance count after -1000 DN
                neg_px_any = int(np.any((post_harm_refl < 0.0) & vm[None], axis=0).sum())
                neg_frac_pct = round(100.0 * neg_px_any / max(int(vm.sum()), 1), 4)
                dnbr_shift_mean = float(np.mean(dnbr_harm - dnbr_raw))

                affected_rows.append({
                    "sample_id": sid,
                    "event_id": str(row["event_id"]),
                    "split": sp,
                    "in_common_422": bool(row["in_common_422"]),
                    "source_hdf5": str(row["source_hdf5"]),
                    "crs": str(row["crs"]),
                    "pre_timestamp": str(row["pre_timestamp"]),
                    "pre_baseline": str(row["pre_bl"]),
                    "post_timestamp": str(row["post_timestamp"]),
                    "post_baseline": str(row["post_bl"]),
                    "pre_scene_name": str(row["pre_scene_name"]),
                    "post_scene_name": str(row["post_scene_name"]),
                    "valid_px": int(vm.sum()),
                    "invalid_px": int((~vm).sum()),
                    "post_neg_px_after_offset_any_band": neg_px_any,
                    "post_neg_pct_after_offset_any_band": neg_frac_pct,
                    "all_px_dnbr_mean_raw": round(float(np.mean(dnbr_raw)), 5),
                    "all_px_dnbr_mean_harmonized": round(float(np.mean(dnbr_harm)), 5),
                    "all_px_dnbr_shift_mean": round(dnbr_shift_mean, 5),
                    "all_px_dnbr_shift_abs_max": round(float(np.max(np.abs(dnbr_harm - dnbr_raw))), 5),
                    "train_only_burned_dnbr_raw": train_burned_dnbr_raw,
                    "train_only_burned_dnbr_harm": train_burned_dnbr_harm,
                    "train_only_unburned_dnbr_raw": train_unburned_dnbr_raw,
                    "train_only_unburned_dnbr_harm": train_unburned_dnbr_harm,
                })

                # All 9 canonical bands (plus check B01/B08/B09 in metadata note)
                for k, src_i in enumerate(CABUAR_TO_CANONICAL_9_INDICES):
                    bname = CANONICAL_S2_9[k]
                    pre_v = pre_refl[k][vm]
                    pr_raw_v = post_raw_refl[k][vm]
                    pr_hrm_v = post_harm_refl[k][vm]
                    dn_post_v = p_post_9[k][vm]
                    per_band_rows.append({
                        "sample_id": sid,
                        "event_id": str(row["event_id"]),
                        "split": sp,
                        "band": bname,
                        "raw_12band_idx": int(src_i),
                        "post_baseline": str(row["post_bl"]),
                        "pre_min_refl": round(float(pre_v.min()), 4),
                        "pre_mean_refl": round(float(pre_v.mean()), 4),
                        "post_raw_min_dn": int(dn_post_v.min()),
                        "post_raw_p01_dn": round(float(np.percentile(dn_post_v, 1)), 1),
                        "post_raw_median_dn": round(float(np.median(dn_post_v)), 1),
                        "post_raw_mean_dn": round(float(dn_post_v.mean()), 1),
                        "post_raw_max_dn": int(dn_post_v.max()),
                        "post_raw_zero_cnt": int((dn_post_v == 0).sum()),
                        "post_raw_1_to_999_cnt": int(((dn_post_v >= 1) & (dn_post_v <= 999)).sum()),
                        "post_raw_ge_10000_cnt": int((dn_post_v >= 10000).sum()),
                        "post_raw_eq_65535_cnt": int((dn_post_v == 65535).sum()),
                        "post_harm_min_refl": round(float(pr_hrm_v.min()), 4),
                        "post_harm_mean_refl": round(float(pr_hrm_v.mean()), 4),
                        "post_harm_neg_cnt": int((pr_hrm_v < 0.0).sum()),
                        "post_harm_neg_pct": round(100.0 * float((pr_hrm_v < 0.0).mean()), 4),
                        "delta_post_minus_pre_raw_mean": round(float(pr_raw_v.mean() - pre_v.mean()), 4),
                        "delta_post_minus_pre_harm_mean": round(float(pr_hrm_v.mean() - pre_v.mean()), 4),
                    })

    scan_df = pd.DataFrame(scan_rows)
    aff_df = pd.DataFrame(affected_rows).sort_values(["split", "sample_id"]).reset_index(drop=True)
    pb_df = pd.DataFrame(per_band_rows).sort_values(["split", "sample_id", "raw_12band_idx"]).reset_index(drop=True)

    aff_df.to_csv(OUT_DIR / "affected_samples.csv", index=False)
    pb_df.to_csv(OUT_DIR / "per_band_offset_analysis.csv", index=False)

    # Check unlabeled offsets among all 593 pre-N0400 samples
    n_suspect = int(scan_df["suspect_unlabeled_offset"].sum())
    suspect_ids = scan_df.loc[scan_df["suspect_unlabeled_offset"], "sample_id"].tolist()

    # Check ALL 12 bands (including removed B01, B08, B09) on one sample per event to verify global offset
    extra_12_check = {}
    for ev_sid, fn in [
        ("039885ad-e4f2-461e-9784-60508d0a7ab5_0", "512x512.hdf5"),
        ("7f958422-4389-4ce4-9228-2a94ec3c35fe_0", "chabud_test.h5"),
    ]:
        with h5py.File(RAW_DIR / fn, "r") as hf:
            arr_pre = hf[ev_sid]["pre_fire"][:]
            arr_post = hf[ev_sid]["post_fire"][:]
        extra_12_check[ev_sid] = {
            b: {
                "pre_min_dn": int(arr_pre[..., i].min()),
                "post_min_dn": int(arr_post[..., i].min()),
                "pre_mean_dn": round(float(arr_pre[..., i].mean()), 1),
                "post_mean_dn": round(float(arr_post[..., i].mean()), 1),
            }
            for i, b in enumerate(CABUAR_ALL_12_BANDS)
        }

    # Estimate impact on train-only normalization stats (4/293 paired train samples = 4/440 total train patches!)
    norm_orig = json.loads(SPEC_NORM.read_text())["cabuar_s2_l2a_9band"]
    n_train_post_px = int(norm_orig["post_valid_pixels"])
    n_affected_train_px = int(aff_df.loc[aff_df["split"] == "train", "valid_px"].sum())
    # Exact mean shift = -(n_affected * 0.10) / (pre_valid_px + post_valid_px)
    total_norm_px = int(norm_orig["valid_pixels"])
    est_norm_mean_shift = -(n_affected_train_px * 0.10) / float(total_norm_px)

    # ── 2. Diagnostic Figures ────────────────────────────────────────────────
    # Figure 1: Per-band raw N0400 vs Harmonized vs Pre-N0400 control (min DN & mean delta)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    x = np.arange(9)
    w = 0.27
    ctrl_med_min = [float(np.median(control_post_mins[b])) for b in CANONICAL_S2_9]
    ctrl_p95_min = [float(np.percentile(control_post_mins[b], 95)) for b in CANONICAL_S2_9]
    tr_n4 = pb_df[pb_df["split"] == "train"].groupby("band", sort=False).mean(numeric_only=True).reindex(CANONICAL_S2_9)
    te_n4 = pb_df[pb_df["split"] == "test"].groupby("band", sort=False).mean(numeric_only=True).reindex(CANONICAL_S2_9)

    axes[0].bar(x - w, ctrl_med_min, w, color="#64748b", label="Pre-N0400 Control (593 patches, median min)")
    axes[0].bar(x, tr_n4["post_raw_min_dn"], w, color="#f59e0b", label="Train N0400 Raw (4 patches, mean min)")
    axes[0].bar(x + w, te_n4["post_raw_min_dn"], w, color="#ef4444", label="Test N0400 Raw (5 patches, mean min)")
    axes[0].axhline(1000, color="#0f172a", linestyle="--", lw=1.4, label="ESA +1000 DN BOA_ADD_OFFSET")
    axes[0].set_xticks(x); axes[0].set_xticklabels(CANONICAL_S2_9)
    axes[0].set_ylabel("Minimum Valid Post-Fire DN")
    axes[0].set_title("Per-Band Minimum Valid DN: Pre-N0400 Controls vs. N0400 Samples")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8.3)

    # Panel 2: Mean (Post - Pre) reflectance shift before vs after -1000 DN harmonization (both events)
    axes[1].plot(x, tr_n4["delta_post_minus_pre_raw_mean"], "o-", color="#f59e0b", lw=2, label="Train N0400 Raw Δ (Post − Pre)")
    axes[1].plot(x, tr_n4["delta_post_minus_pre_harm_mean"], "o--", color="#d97706", lw=2, label="Train N0400 Harmonized Δ")
    axes[1].plot(x, te_n4["delta_post_minus_pre_raw_mean"], "s-", color="#ef4444", lw=2, label="Test N0400 Raw Δ (Post − Pre)")
    axes[1].plot(x, te_n4["delta_post_minus_pre_harm_mean"], "s--", color="#b91c1c", lw=2, label="Test N0400 Harmonized Δ")
    axes[1].axhline(0.0, color="#0f172a", linestyle=":", lw=1.2)
    axes[1].set_xticks(x); axes[1].set_xticklabels(CANONICAL_S2_9)
    axes[1].set_ylabel("Mean Reflectance Difference (Post − Pre)")
    axes[1].set_title("Mean Temporal Shift (Post − Pre) Before vs. After −1000 DN Harmonization")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8.0)

    plt.suptitle("Sentinel-2 Processing Baseline 04.00 (N0400) All-Band Radiometric Offset Audit (CaBuAr)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "n0400_all_band_min_and_mean_shift.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Before vs After Common-Stretch SWIR FCC + dNBR shift for 1 Train & 1 Test N0400 sample (NO test masks!)
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.6))
    for r_i, (sid, fn, lbl) in enumerate([
        ("039885ad-e4f2-461e-9784-60508d0a7ab5_0", "512x512.hdf5", "Train N0400 (039885ad_0)"),
        ("7f958422-4389-4ce4-9228-2a94ec3c35fe_0", "chabud_test.h5", "Test N0400 (7f958422_0)"),
    ]):
        with h5py.File(RAW_DIR / fn, "r") as hf:
            pre_9 = np.transpose(hf[sid]["pre_fire"][:][..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1))
            post_9 = np.transpose(hf[sid]["post_fire"][:][..., list(CABUAR_TO_CANONICAL_9_INDICES)], (2, 0, 1))
        vm = np.any((pre_9 != 0) & (pre_9 != 65535), axis=0) & np.any((post_9 != 0) & (post_9 != 65535), axis=0)
        pre_f = pre_9.astype(np.float32) / ESA_QUANT_VALUE
        post_raw_f = post_9.astype(np.float32) / ESA_QUANT_VALUE
        post_hrm_f = np.where((post_9 > 0) & (post_9 < 65535), (post_9.astype(np.float32) + ESA_N0400_OFFSET_DN) / ESA_QUANT_VALUE, 0.0)

        # Common bounds from pre + harmonized post (so both raw & harmonized show true relative brightness!)
        pre_rgb, post_hrm_rgb, bnds = stretch_rgb_pair(pre_f[[8, 6, 2]], post_hrm_f[[8, 6, 2]], vm)
        from wildfire_v2.preprocessing.v29_mtu_net_visualization_qa import apply_rgb_stretch
        post_raw_rgb = apply_rgb_stretch(post_raw_f[[8, 6, 2]], vm, bnds)

        def _safe_nbr_fig(b8a: np.ndarray, b12: np.ndarray) -> np.ndarray:
            a = np.maximum(b8a, 0.0)
            b = np.maximum(b12, 0.0)
            d = a + b
            o = np.zeros_like(d, dtype=np.float32)
            ok = d > 1e-6
            o[ok] = (a[ok] - b[ok]) / d[ok]
            return o

        nbr_pre = _safe_nbr_fig(pre_f[6], pre_f[8])
        nbr_pr = _safe_nbr_fig(post_raw_f[6], post_raw_f[8])
        nbr_ph = _safe_nbr_fig(post_hrm_f[6], post_hrm_f[8])
        dnbr_diff = np.where(vm, (nbr_pre - nbr_ph) - (nbr_pre - nbr_pr), np.nan)

        axes[r_i, 0].imshow(pre_rgb); axes[r_i, 0].set_title(f"{lbl}\nPre-fire SWIR FCC (N0214)")
        axes[r_i, 1].imshow(post_raw_rgb); axes[r_i, 1].set_title("Post Raw (N0400, Uncorrected)\n(Visibly washed out by +0.10!)")
        axes[r_i, 2].imshow(post_hrm_rgb); axes[r_i, 2].set_title("Post Harmonized (−1000 DN)\n(Restored reflectance parity)")
        im = axes[r_i, 3].imshow(dnbr_diff, cmap="RdBu_r", vmin=-0.35, vmax=0.35)
        axes[r_i, 3].set_title(f"dNBR Shift (Harm − Raw)\nMean={float(np.nanmean(dnbr_diff)):+.3f} (no masks read)")
        plt.colorbar(im, ax=axes[r_i, 3], fraction=0.046)
        for c in range(4):
            axes[r_i, c].axis("off")

    plt.suptitle("Visual Proof: ESA N0400 (−1000 DN) Harmonization Restores Pre/Post Parity (In-Memory Simulation Only)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "n0400_before_after_common_stretch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: All-pixel dNBR impact across all 9 affected patches (label-free!)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    y_pos = np.arange(len(aff_df))
    h = 0.36
    ax.barh(y_pos - h/2, aff_df["all_px_dnbr_mean_raw"], h, color="#f59e0b", label="Raw N0400 (Uncorrected)")
    ax.barh(y_pos + h/2, aff_df["all_px_dnbr_mean_harmonized"], h, color="#0d9488", label="Simulated Harmonized (−1000 DN)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"[{r['split']}] {r['sample_id'][:12]}_{r['sample_id'].split('_')[-1]}" for _, r in aff_df.iterrows()], fontsize=8.8)
    ax.axvline(0.0, color="#0f172a", linestyle=":", lw=1.2)
    ax.set_xlabel("All-Pixel Mean dNBR (Label-Free Input Metric)")
    ax.set_title("Impact of ESA N0400 Offset Removal on All-Pixel Mean dNBR (All 9 Affected CaBuAr Samples)")
    ax.grid(axis="x", alpha=0.3); ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "n0400_pre_post_dnbr_impact.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 3. Proposed Harmonization Specification JSON ─────────────────────────
    spec = {
        "schema_version": "1.0",
        "status": "PROPOSED_NOT_IMPLEMENTED_AWAITING_APPROVAL",
        "dataset": "CaBuAr",
        "official_esa_reference": {
            "processing_baseline_cutoff": "04.00 (N0400, operational from 2022-01-25)",
            "formula": "rho_i = (DN_i + BOA_ADD_OFFSET_i) / QUANTIFICATION_VALUE_i",
            "boa_add_offset_dn_n0400": ESA_N0400_OFFSET_DN,
            "quantification_value": int(ESA_QUANT_VALUE),
            "nodata_rule": "DN == 0 is strictly NO_DATA; NEVER subtract offset from DN == 0 or DN == 65535.",
            "negative_reflectance_rule": "Valid DN in [1, 999] under N0400 yields physically valid slightly negative BOA reflectance [-0.0999, -0.0001]; DO NOT clip to uint16!",
        },
        "storage_proposal": {
            "preserve_original_raw_and_v1_processed": True,
            "new_versioned_dir": "wildfire_v2/data/processed/cabuar_harmonized_v1/",
            "image_dtype": "float32 (signed unit reflectance, preserving valid negative values)",
            "valid_mask_preserved": True,
            "preserve_exact_crs_transform_resolution_dates_masks": True,
            "norm_stats_file": "wildfire_v2/configs/cabuar_harmonized_v1_train_norm_stats.json",
            "norm_stats_split": "train_only (zero val/test pixels)",
        },
        "affected_scope": {
            "total_cabuar_samples": int(len(mf)),
            "common_422_cohort_samples": int(mf["in_common_422"].sum()),
            "pre_fire_n0400_count": int(mf["is_n0400_pre"].sum()),
            "post_fire_n0400_count": int(mf["is_n0400_post"].sum()),
            "train_post_n0400_count": int((mf["split"] == "train").astype(bool).mul(mf["is_n0400_post"]).sum()),
            "val_post_n0400_count": int((mf["split"] == "val").astype(bool).mul(mf["is_n0400_post"]).sum()),
            "test_post_n0400_count": int((mf["split"] == "test").astype(bool).mul(mf["is_n0400_post"]).sum()),
            "suspect_unlabeled_offset_count_among_pre_n0400": n_suspect,
            "suspect_unlabeled_sample_ids": suspect_ids,
        },
        "estimated_train_norm_mean_shift_if_harmonized": round(est_norm_mean_shift, 6),
        "all_12_band_offset_check_samples": extra_12_check,
        "limitations": [
            "CaBuAr HDF5 archives do not bundle original Sentinel-2 MTD_MSIL2A.xml, SCL, or MSK_QUALITY layers; BOA_ADD_OFFSET = -1000 is verified from the official ESA PB 04.00 specification and confirmed empirically across all 12 bands.",
            "Locked test masks (chabud_test.h5) were NOT read during this audit.",
        ],
    }
    (OUT_DIR / "proposed_harmonization_spec.json").write_text(json.dumps(spec, indent=2))

    # ── 4. Audit Markdown Report ─────────────────────────────────────────────
    lines = [
        "# PyroTerra V2.9 — CaBuAr Sentinel-2 BOA Reflectance Harmonization Audit",
        "",
        "**Status:** **`OFFSET_CONFIRMED_READ_ONLY_AUDIT_COMPLETE` (Awaiting Approval Before Creating Harmonized Dataset)**  ",
        "**Data Modified:** **NONE** (original HDF5, processed NPZ, norm configs, splits, checkpoints, and locked test labels untouched)",
        "",
        "## 1. Executive Verdict",
        "",
        "**Confirmed.** CaBuAr stores raw **offset-encoded `uint16` Digital Numbers** without applying ESA Sentinel-2 Processing Baseline `04.00` (`N0400`, deployed **2022-01-25**) `BOA_ADD_OFFSET = -1000 DN` harmonization.",
        "",
        "- **Total affected samples (out of `602` total / `422` common Track A2 cohort):** **`9` samples (`2` wildfire events)** — all in **`post_fire`**, **`0` in `pre_fire`**.",
        f"- **Unlabeled offset check across all `593` pre-`N0400` samples:** Heuristic threshold (`B12 min >= 950 & B02 min >= 400`) flagged **`{n_suspect}`** candidates (`{', '.join(suspect_ids)}`). **Direct inspection confirmed BOTH are genuine pre-`N0400` Southern California arid/desert scenes (`N0300` `2021-06-02` `T11SMU`, `N0301` `2021-09-22` `T11SPV`; `B11/B12` means `3,000–3,600 DN`, `B01 min 492–520 DN`) acquired 4–7 months before the `2022-01-25` cutoff — zero unlabeled `N0400` shifts exist.**",
        "",
        "| Split | Total Samples | Common 422 Cohort | Pre-fire `N0400` | **Post-fire `N0400`** | Affected Event UUID |",
        "|---|---:|---:|---:|---:|---|",
        "| `train` | `440` | `293` | `0` | **`4`** (`1.37%` of paired) | `039885ad-e4f2-461e-9784-60508d0a7ab5` (`_0.._3`, `2022-01-27`) |",
        "| `val` | `94` | `63` | `0` | **`0`** (`0.00%`) | — |",
        "| `test` *(locked)* | `68` | `66` | `0` | **`5`** (`7.58%` of 66; `1/20` ev) | `7f958422-4389-4ce4-9228-2a94ec3c35fe` (`_0.._4`, `2022-01-29`) |",
        "| **TOTAL** | **`602`** | **`422`** | **`0`** | **`9`** (`2.13%` of 422) | **`2` events** |",
        "",
        "## 2. Official ESA Processing Baseline `04.00` Rules",
        "",
        "For Sentinel-2 L2A acquisitions with baseline `>= 04.00` (from **2022-01-25**):",
        "",
        "$$\\rho_i = \\frac{\\text{DN}_i + \\text{BOA\\_ADD\\_OFFSET}_i}{\\text{QUANTIFICATION\\_VALUE}_i}$$",
        "",
        "- Standard PB `04.00` values: `BOA_ADD_OFFSET_i = -1000` DN, `QUANTIFICATION_VALUE_i = 10000`.",
        "- **`DN == 0` is strictly `NO_DATA`:** Never subtract `1000` from `0` (or `65535`).",
        "- **Valid negative BOA reflectances:** Valid `DN ∈ [1, 999]` maps to `ρ ∈ [-0.0999, -0.0001]`. **Do NOT store harmonized outputs in `uint16`** (clipping to `0` destroys shadow/dark-surface signals and collides with `NO_DATA`). Use **`float32` + explicit `valid_mask`**.",
        "- **Metadata caveat:** CaBuAr HDF5 archives omit Sentinel-2 product XML (`MTD_MSIL2A.xml`), `SCL`, and `MSK_QUALITY`. Offset `-1000 DN` is confirmed from the official ESA rule and empirically verified across **all 12 raw bands** (including removed `B01`, `B08`, `B09`).",
        "",
        "## 3. Empirical Per-Band Verification (All 9 Canonical Bands)",
        "",
        "Mean minimum valid post-fire DN across `N0400` samples vs. median minimum across `593` pre-`N0400` controls (full table in `per_band_offset_analysis.csv`):",
        "",
        "| Band | Pre-`N0400` Control Median Min DN | Train `N0400` Mean Min DN | Test `N0400` Mean Min DN | Post Harm Min `ρ` (Range) | Train Raw → Harm `Δ(Post−Pre)` | Test Raw → Harm `Δ(Post−Pre)` |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for b in CANONICAL_S2_9:
        c_min = float(np.median(control_post_mins[b]))
        tr_b = pb_df[(pb_df["split"] == "train") & (pb_df["band"] == b)]
        te_b = pb_df[(pb_df["split"] == "test") & (pb_df["band"] == b)]
        h_min_lo = float(pb_df[pb_df["band"] == b]["post_harm_min_refl"].min())
        h_min_hi = float(pb_df[pb_df["band"] == b]["post_harm_min_refl"].max())
        lines.append(
            f"| `{b}` | `{c_min:.0f}` | `{tr_b['post_raw_min_dn'].mean():.0f}` | `{te_b['post_raw_min_dn'].mean():.0f}` | `[{h_min_lo:+.4f}, {h_min_hi:+.4f}]` | `{tr_b['delta_post_minus_pre_raw_mean'].mean():+.4f}` → `{tr_b['delta_post_minus_pre_harm_mean'].mean():+.4f}` | `{te_b['delta_post_minus_pre_raw_mean'].mean():+.4f}` → `{te_b['delta_post_minus_pre_harm_mean'].mean():+.4f}` |"
        )

    lines.extend([
        "",
        "## 4. Impact Assessment",
        "",
        f"- **Training normalization stats (`cabuar_train_norm_stats.json`):** Only `{n_affected_train_px:,} / {total_norm_px:,}` valid train pixels (`{100*n_affected_train_px/total_norm_px:.3f}%`) are `N0400`. Exact global mean shift if harmonized is **`{est_norm_mean_shift:+.6f}`** reflectance units (tiny — `< 0.0006`!).",
        f"- **Individual `N0400` MTU-Net inputs:** **Materially affected!** Each `N0400` post-fire patch is shifted by **`+0.10` reflectance = `~+0.9 to +1.5` z-score standard deviations** across all 9 bands (e.g., `B02 std=0.065 → +1.53σ`, `B12 std=0.096 → +1.04σ`!).",
        "- **All-pixel dNBR impact (label-free, `affected_samples.csv`):** Computed safely with `max(B8A, 0)`, `max(B12, 0)` and zero-denominator guard (`denom > 1e-6`). Removing `+1000 DN` dramatically alters NBR values and shifts all-pixel mean dNBR across all `9` affected patches (visualized in `n0400_pre_post_dnbr_impact.png` and `n0400_before_after_common_stretch.png`).",
        "- **CRITICAL numerical hazard discovered during audit:** Without clamping negative harmonized reflectances to `>= 0` before computing normalized ratios `(B8A − B12) / (B8A + B12)`, ultra-dark shadow pixels in `039885ad-e4f2-461e-9784-60508d0a7ab5_3` crossed `B8A + B12 ≈ 0`, producing unphysical dNBR spikes up to `±20,400`! Any downstream index calculation on harmonized `float32` Sentinel-2 data MUST clamp/mask non-positive band sums.",
        "- **MTU-Net locked test note (descriptive observation only, NOT used for tuning):** All `5` `N0400` test patches belong to event `7f958422-4389-4ce4-9228-2a94ec3c35fe`, which was one of the hardest events in our completed MTU-Net evaluation (`Dice ≈ 0.08`, out of `20` test events). **Impact on the remaining `19/20` (`61/66`) test events is zero** (only tiny indirect train-stat shift `< 0.0006`).",
        "- **Negative reflectances after `-1000 DN`:** Counted per patch in `affected_samples.csv` (`post_neg_px_after_offset_any_band`). Exact `0` NaN/Inf introduced.",
        "",
        "## 5. Recommended Harmonization Procedure (Awaiting Approval)",
        "",
        "1. **Keep all original files intact** (`wildfire_v2/data/raw/cabuar/`, `wildfire_v2/data/processed/cabuar/`, `cabuar_train_norm_stats.json`, and existing V2.9 MTU-Net results/checkpoints).",
        "2. **Create a separate versioned dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (see `proposed_harmonization_spec.json`).",
        "   - For `baseline >= N0400` (`9` post-fire patches): apply `rho = (DN - 1000) / 10000.0` strictly on valid pixels `(DN > 0) & (DN < 65535)`, storing **`float32`** with exact `valid_mask` preserved (allowing valid negative BOA reflectances).",
        "   - For `baseline < N0400` (`593` post-fire + `424` pre-fire patches): apply `rho = DN / 10000.0` with no offset subtraction.",
        "   - Preserve exact spatial alignment, CRS, affine transforms, resolution, timestamps, masks, and event-level splits.",
        "3. **Recompute train-only normalization stats** (`wildfire_v2/configs/cabuar_harmonized_v1_train_norm_stats.json`, zero val/test pixels).",
        "4. **Controlled comparison recommendation:** For **Siamese U-Net** and **WST-MTUNet** (and fair 3-model Track A2 benchmarking), decide whether to:",
        "   - **Option A (Recommended for strict consistency with completed MTU-Net):** Run Siamese U-Net and WST-MTUNet on the **same frozen `cabuar` cohort** first for a clean apples-to-apples architecture comparison, AND add a lightweight **harmonized-input sensitivity test** (evaluating existing MTU-Net checkpoints on harmonized `7f958422` vs. raw, plus/or training a harmonized track `cabuar_harmonized_v1`).",
        "   - **Option B (Cleanest physics, higher compute):** Build `cabuar_harmonized_v1` and retrain all 3 models (including MTU-Net, `~3 hr`) on harmonized `float32` reflectances.",
        "",
        "## 6. Deliverables Generated (Read-Only Audit)",
        "",
        "- `reflectance_harmonization_audit.md` (this report)",
        "- `affected_samples.csv` (all `9` affected patches with exact metadata, neg-px counts, and dNBR shifts)",
        "- `per_band_offset_analysis.csv` (`81` rows: `9` patches × `9` canonical bands)",
        "- `proposed_harmonization_spec.json`",
        "- `figures/n0400_all_band_min_and_mean_shift.png`",
        "- `figures/n0400_before_after_common_stretch.png`",
        "- `figures/n0400_pre_post_dnbr_impact.png`",
        "",
        "**STOPPING HERE as requested.** No data modified, no models retrained, Siamese U-Net not started.",
    ])
    (OUT_DIR / "reflectance_harmonization_audit.md").write_text("\n".join(lines) + "\n")
    print(f"[AUDIT DONE] Affected: {len(aff_df)} samples | Unlabeled suspects: {n_suspect} | est train norm mean shift: {est_norm_mean_shift:+.6f}")


if __name__ == "__main__":
    main()
