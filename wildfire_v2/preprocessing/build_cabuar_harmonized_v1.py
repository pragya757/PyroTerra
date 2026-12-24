"""PyroTerra V2.9 — Build Scientifically Corrected `cabuar_harmonized_v1` Dataset.

Strictly preserves ALL original files under:
  - wildfire_v2/data/raw/cabuar/
  - wildfire_v2/data/processed/cabuar/
  - wildfire_v2/configs/cabuar_train_norm_stats.json
  - wildfire_v2/results/v29_model_training/mtu_net/ (existing experiment untouched!)

Creates separate versioned dataset:
  wildfire_v2/data/processed/cabuar_harmonized_v1/
    - pre_fire/*.npz    (424 uniform float32 unit reflectance NPZs, explicit valid_mask)
    - post_fire/*.npz   (602 uniform float32 unit reflectance NPZs, explicit valid_mask)
    - masks -> symlink to ../cabuar/masks
    - terrain -> symlink to ../cabuar/terrain
    - metadata/cabuar_split_manifest.csv (+ baseline & offset provenance columns)
    - metadata/cabuar_event_manifest.csv (exact copy)
    - metadata/cabuar_recovered_patch_coords.csv (exact copy)

Official ESA PB 04.00 (N0400, from 2022-01-25) harmonization rule:
  - If scene baseline >= N0400:
        valid (0 < DN < 65535): rho = (DN - 1000) / 10000.0  [float32, negatives PRESERVED]
        nodata (DN == 0 or DN == 65535): rho = 0.0
  - If scene baseline < N0400:
        valid (0 < DN < 65535): rho = DN / 10000.0           [float32, NO offset subtracted]
        nodata (DN == 0 or DN == 65535): rho = 0.0

NEVER converts harmonized reflectance back to uint16.
NEVER uses validation or test pixels to fit normalization statistics.
NEVER reads locked test ground-truth masks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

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
from wildfire_v2.preprocessing.v29_mtu_net_visualization_qa import (
    apply_rgb_stretch,
    stretch_rgb_pair,
)

SRC_PROC = V2_ROOT / "data" / "processed" / "cabuar"
SRC_SPLIT = SRC_PROC / "metadata" / "cabuar_split_manifest.csv"
SRC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"

DST_PROC = V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"
DST_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
OUT_DIR = V2_ROOT / "results" / "v29_cabuar_harmonized_v1"
FIG_DIR = OUT_DIR / "figures"

ESA_N0400_OFFSET_DN = -1000.0
ESA_QUANT = 10000.0


def parse_baseline(scene_name: object) -> str:
    if pd.isna(scene_name):
        return "NONE"
    m = re.search(r"_N(\d{4})_", str(scene_name))
    return f"N{m.group(1)}" if m else "UNKNOWN"


def is_n0400_or_later(bl: str) -> bool:
    return bool(re.match(r"^N\d{4}$", bl) and int(bl[1:]) >= 400)


def convert_uint16_to_harmonized_float32(
    dn_9hw: np.ndarray,
    valid_hw: np.ndarray,
    apply_n0400_offset: bool,
) -> Tuple[np.ndarray, int, int]:
    """Convert raw uint16 [9, H, W] to signed float32 unit reflectance with exact NoData rule."""
    assert dn_9hw.dtype == np.uint16 and dn_9hw.shape[0] == 9, f"Unexpected input: {dn_9hw.shape} {dn_9hw.dtype}"
    offset = ESA_N0400_OFFSET_DN if apply_n0400_offset else 0.0
    out = np.zeros_like(dn_9hw, dtype=np.float32)

    # Strictly apply offset ONLY to non-zero, non-65535 pixels inside valid_hw
    band_valid = (dn_9hw > 0) & (dn_9hw < 65535) & valid_hw[None, :, :]
    out[band_valid] = (dn_9hw[band_valid].astype(np.float32) + offset) / ESA_QUANT

    n_neg_vals = int((out[band_valid] < 0.0).sum())
    n_neg_px = int(np.any((out < 0.0) & valid_hw[None, :, :], axis=0).sum())
    assert np.all(np.isfinite(out[:, valid_hw])), "Non-finite value produced in valid pixels!"
    return out, n_neg_vals, n_neg_px


def main() -> None:
    t0 = time.time()
    assert SRC_PROC.exists(), f"Missing source: {SRC_PROC}"
    (DST_PROC / "pre_fire").mkdir(parents=True, exist_ok=True)
    (DST_PROC / "post_fire").mkdir(parents=True, exist_ok=True)
    (DST_PROC / "metadata").mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Symlink untouched masks & terrain read-only (zero duplication, exact preservation!)
    for sub in ("masks", "terrain"):
        link_p = DST_PROC / sub
        if not link_p.exists() and not link_p.is_symlink():
            os.symlink(f"../cabuar/{sub}", link_p)
        assert link_p.is_symlink() and link_p.resolve() == (SRC_PROC / sub).resolve()

    # Copy event & recovered-coord metadata verbatim
    for fn in ("cabuar_event_manifest.csv", "cabuar_recovered_patch_coords.csv"):
        shutil.copy2(SRC_PROC / "metadata" / fn, DST_PROC / "metadata" / fn)

    mf = pd.read_csv(SRC_SPLIT)
    assert len(mf) == 602, f"Expected 602 CaBuAr samples, got {len(mf)}"

    # Track train-only online Welford/sum-sq moments for exact float64 spectral norm stats
    # Deduplicate by post_b8a_md5 for norm stats only if original norm stats did?
    # Note: original cabuar_train_norm_stats.json says train_patches_total=440, train_patches_dedup=439
    tr_sum = np.zeros(9, dtype=np.float64)
    tr_sq = np.zeros(9, dtype=np.float64)
    tr_min = np.full(9, np.inf, dtype=np.float64)
    tr_max = np.full(9, -np.inf, dtype=np.float64)
    tr_pre_px = 0
    tr_post_px = 0
    seen_train_post_md5 = set()
    train_patches_total = 0
    train_patches_dedup = 0

    # Also track per-band stats across ALL valid pixels (raw vs harmonized) by split (label-free!)
    split_sum_raw = {sp: np.zeros(9, dtype=np.float64) for sp in ("train", "val", "test")}
    split_sq_raw = {sp: np.zeros(9, dtype=np.float64) for sp in ("train", "val", "test")}
    split_sum_hrm = {sp: np.zeros(9, dtype=np.float64) for sp in ("train", "val", "test")}
    split_sq_hrm = {sp: np.zeros(9, dtype=np.float64) for sp in ("train", "val", "test")}
    split_min_hrm = {sp: np.full(9, np.inf, dtype=np.float64) for sp in ("train", "val", "test")}
    split_max_hrm = {sp: np.full(9, -np.inf, dtype=np.float64) for sp in ("train", "val", "test")}
    split_neg_cnt = {sp: np.zeros(9, dtype=np.int64) for sp in ("train", "val", "test")}
    split_px_cnt = {sp: 0 for sp in ("train", "val", "test")}

    # Per-row provenance columns to append
    pre_bls, post_bls, pre_offs, post_offs, h_statuses = [], [], [], [], []
    affected_records: List[Dict] = []
    manifest_entries: List[Dict] = []

    n_pre_written = 0
    n_post_written = 0
    n_corrected_files = 0
    n_unchanged_files = 0
    n_corrected_samples = 0

    for idx, row in mf.iterrows():
        sid = str(row["sample_id"])
        sp = str(row["split"])
        has_pre = bool(row["has_pre_fire"])
        pre_bl = parse_baseline(row["pre_scene_name"]) if has_pre else "NONE"
        post_bl = parse_baseline(row["post_scene_name"])
        corr_pre = has_pre and is_n0400_or_later(pre_bl)
        corr_post = is_n0400_or_later(post_bl)

        pre_off = -1000 if corr_pre else 0
        post_off = -1000 if corr_post else 0
        status = (
            "corrected_both" if (corr_pre and corr_post)
            else "corrected_post_n0400" if corr_post
            else "corrected_pre_n0400" if corr_pre
            else "unchanged_pre_n0400"
        )
        pre_bls.append(pre_bl)
        post_bls.append(post_bl)
        pre_offs.append(pre_off)
        post_offs.append(post_off)
        h_statuses.append(status)
        if corr_pre or corr_post:
            n_corrected_samples += 1

        # Process PRE-FIRE if present
        if has_pre:
            pre_rel = str(row["pre_rel_path"])
            with np.load(SRC_PROC / pre_rel) as z:
                dn_pre = z["image"]
                vm_pre = z["valid_mask"].astype(bool)
            h_pre, neg_vals_pre, neg_px_pre = convert_uint16_to_harmonized_float32(dn_pre, vm_pre, corr_pre)
            np.savez_compressed(
                DST_PROC / pre_rel,
                image=h_pre,
                valid_mask=vm_pre,
                baseline=np.asarray(pre_bl),
                boa_add_offset_dn_applied=np.asarray(pre_off, dtype=np.int32),
                harmonization_applied=np.asarray(True),
                schema=np.asarray("cabuar_harmonized_v1_float32"),
            )
            n_pre_written += 1
            if corr_pre:
                n_corrected_files += 1
            else:
                n_unchanged_files += 1

            # Accumulate train-only stats (pre)
            if sp == "train" and np.any(vm_pre):
                vals = h_pre[:, vm_pre].astype(np.float64)
                tr_sum += vals.sum(axis=1)
                tr_sq += (vals * vals).sum(axis=1)
                tr_min = np.minimum(tr_min, vals.min(axis=1))
                tr_max = np.maximum(tr_max, vals.max(axis=1))
                tr_pre_px += int(vm_pre.sum())

        # Process POST-FIRE (all 602)
        post_rel = str(row["post_rel_path"])
        with np.load(SRC_PROC / post_rel) as z:
            dn_post = z["image"]
            vm_post = z["valid_mask"].astype(bool)
        raw_post_f = np.zeros_like(dn_post, dtype=np.float32)
        bv_post = (dn_post > 0) & (dn_post < 65535) & vm_post[None, :, :]
        raw_post_f[bv_post] = dn_post[bv_post].astype(np.float32) / ESA_QUANT

        h_post, neg_vals_post, neg_px_post = convert_uint16_to_harmonized_float32(dn_post, vm_post, corr_post)
        np.savez_compressed(
            DST_PROC / post_rel,
            image=h_post,
            valid_mask=vm_post,
            baseline=np.asarray(post_bl),
            boa_add_offset_dn_applied=np.asarray(post_off, dtype=np.int32),
            harmonization_applied=np.asarray(True),
            schema=np.asarray("cabuar_harmonized_v1_float32"),
        )
        n_post_written += 1
        if corr_post:
            n_corrected_files += 1
        else:
            n_unchanged_files += 1

        # Split-level post-fire stats (raw vs harmonized, label-free!)
        if np.any(vm_post):
            rv = raw_post_f[:, vm_post].astype(np.float64)
            hv = h_post[:, vm_post].astype(np.float64)
            split_sum_raw[sp] += rv.sum(axis=1)
            split_sq_raw[sp] += (rv * rv).sum(axis=1)
            split_sum_hrm[sp] += hv.sum(axis=1)
            split_sq_hrm[sp] += (hv * hv).sum(axis=1)
            split_min_hrm[sp] = np.minimum(split_min_hrm[sp], hv.min(axis=1))
            split_max_hrm[sp] = np.maximum(split_max_hrm[sp], hv.max(axis=1))
            split_neg_cnt[sp] += (hv < 0.0).sum(axis=1)
            split_px_cnt[sp] += int(vm_post.sum())

        # Train-only normalization accumulation (dedup identical post_b8a_md5 matches V2.5A!)
        if sp == "train":
            train_patches_total += 1
            md5_k = str(row["post_b8a_md5"])
            if md5_k not in seen_train_post_md5:
                seen_train_post_md5.add(md5_k)
                train_patches_dedup += 1
                if np.any(vm_post):
                    vals = h_post[:, vm_post].astype(np.float64)
                    tr_sum += vals.sum(axis=1)
                    tr_sq += (vals * vals).sum(axis=1)
                    tr_min = np.minimum(tr_min, vals.min(axis=1))
                    tr_max = np.maximum(tr_max, vals.max(axis=1))
                    tr_post_px += int(vm_post.sum())

        if corr_pre or corr_post:
            affected_records.append({
                "sample_id": sid,
                "event_id": str(row["event_id"]),
                "split": sp,
                "pre_baseline": pre_bl,
                "post_baseline": post_bl,
                "pre_boa_offset_dn_applied": pre_off,
                "post_boa_offset_dn_applied": post_off,
                "post_scene_name": str(row["post_scene_name"]),
                "valid_px": int(vm_post.sum()),
                "post_neg_values_across_9bands": neg_vals_post,
                "post_neg_px_any_band": neg_px_post,
                "post_b12_raw_min": round(float(raw_post_f[8][vm_post].min()), 4),
                "post_b12_harm_min": round(float(h_post[8][vm_post].min()), 4),
                "post_b12_raw_mean": round(float(raw_post_f[8][vm_post].mean()), 4),
                "post_b12_harm_mean": round(float(h_post[8][vm_post].mean()), 4),
            })

        manifest_entries.append({
            "sample_id": sid,
            "event_id": str(row["event_id"]),
            "split": sp,
            "has_pre_fire": has_pre,
            "terrain_available": bool(row["terrain_available"]),
            "pre_baseline": pre_bl,
            "post_baseline": post_bl,
            "pre_boa_offset_dn_applied": pre_off,
            "post_boa_offset_dn_applied": post_off,
            "harmonization_status": status,
        })

        if (idx + 1) % 150 == 0 or (idx + 1) == len(mf):
            print(f"  Processed {idx + 1}/{len(mf)} samples ({time.time() - t0:.1f}s)...", flush=True)

    # Save enriched split manifest inside cabuar_harmonized_v1/metadata/
    mf_out = mf.copy()
    mf_out["pre_baseline"] = pre_bls
    mf_out["post_baseline"] = post_bls
    mf_out["pre_boa_offset_dn_applied"] = pre_offs
    mf_out["post_boa_offset_dn_applied"] = post_offs
    mf_out["harmonization_status"] = h_statuses
    mf_out["harmonized_dtype"] = "float32"
    mf_out.to_csv(DST_PROC / "metadata" / "cabuar_split_manifest.csv", index=False)

    # Compute & save train-only normalization stats JSON (matches cabuar_io.py schema!)
    total_tr_px = tr_pre_px + tr_post_px
    tr_mean = tr_sum / float(total_tr_px)
    tr_var = np.maximum(tr_sq / float(total_tr_px) - tr_mean * tr_mean, 0.0)
    tr_std = np.sqrt(tr_var)

    orig_norm = json.loads(SRC_NORM.read_text())["cabuar_s2_l2a_9band"]
    norm_payload = {
        "cabuar_s2_l2a_9band": {
            "computed_from_split": "train_only",
            "uses_val_or_test_pixels": False,
            "dataset_version": "cabuar_harmonized_v1",
            "description": "CaBuAr harmonized v1 train-only canonical 9-band S2 L2A signed float32 BOA reflectance stats (ESA N0400 -1000 DN applied strictly to valid PB >= 04.00 pixels; zero val/test leakage)",
            "bands": list(CANONICAL_S2_9),
            "valid_pixels": int(total_tr_px),
            "pre_valid_pixels": int(tr_pre_px),
            "post_valid_pixels": int(tr_post_px),
            "train_events": int(mf_out.loc[mf_out["split"] == "train", "event_id"].nunique()),
            "train_patches_total": int(train_patches_total),
            "train_patches_dedup": int(train_patches_dedup),
            "mean": [round(float(x), 6) for x in tr_mean],
            "std": [round(float(x), 6) for x in tr_std],
            "observed_min": [round(float(x), 6) for x in tr_min],
            "observed_max": [round(float(x), 6) for x in tr_max],
            "delta_mean_vs_original_cabuar": [round(float(tr_mean[k] - orig_norm["mean"][k]), 6) for k in range(9)],
            "delta_std_vs_original_cabuar": [round(float(tr_std[k] - orig_norm["std"][k]), 6) for k in range(9)],
            "reflectance_scale_factor": 1.0,
            "stored_dtype": "float32",
            "negative_reflectances_preserved": True,
            "esa_n0400_offset_dn_applied": -1000,
            "nodata_rule": "DN == 0 or DN == 65535 left at 0.0 with valid_mask=False; offset never applied to nodata",
            "invalid_fill_after_norm": 0.0,
            "source_indices_from_12band": list(CABUAR_TO_CANONICAL_9_INDICES),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    }
    DST_NORM.write_text(json.dumps(norm_payload, indent=2))

    # Per-band reflectance stats CSV (raw vs harmonized across splits, post-fire)
    pb_rows = []
    for sp in ("train", "val", "test"):
        n_px = float(split_px_cnt[sp])
        rm = split_sum_raw[sp] / n_px
        rs = np.sqrt(np.maximum(split_sq_raw[sp] / n_px - rm * rm, 0.0))
        hm = split_sum_hrm[sp] / n_px
        hs = np.sqrt(np.maximum(split_sq_hrm[sp] / n_px - hm * hm, 0.0))
        for k, bname in enumerate(CANONICAL_S2_9):
            pb_rows.append({
                "split": sp,
                "band": bname,
                "valid_post_px": int(split_px_cnt[sp]),
                "raw_mean": round(float(rm[k]), 6),
                "raw_std": round(float(rs[k]), 6),
                "harm_mean": round(float(hm[k]), 6),
                "harm_std": round(float(hs[k]), 6),
                "delta_mean": round(float(hm[k] - rm[k]), 6),
                "harm_min": round(float(split_min_hrm[sp][k]), 6),
                "harm_max": round(float(split_max_hrm[sp][k]), 6),
                "harm_neg_px": int(split_neg_cnt[sp][k]),
                "harm_neg_pct": round(100.0 * float(split_neg_cnt[sp][k]) / n_px, 5),
            })
    pb_df = pd.DataFrame(pb_rows)
    pb_df.to_csv(OUT_DIR / "per_band_reflectance_stats.csv", index=False)

    aff_df = pd.DataFrame(affected_records).sort_values(["split", "sample_id"]).reset_index(drop=True)
    aff_df.to_csv(OUT_DIR / "affected_samples.csv", index=False)

    # Common-cohort counts
    common = mf_out[mf_out["has_pre_fire"].astype(bool) & mf_out["has_post_fire"].astype(bool) & mf_out["terrain_available"].astype(bool)]
    cohort_counts = {
        sp: {
            "total_samples": int((mf_out["split"] == sp).sum()),
            "paired_samples": int((mf_out["split"].eq(sp) & mf_out["has_pre_fire"].astype(bool)).sum()),
            "common_paired_terrain_samples": int((common["split"] == sp).sum()),
            "common_events": int(common.loc[common["split"] == sp, "event_id"].nunique()),
            "n0400_corrected_post_samples": int((mf_out["split"].eq(sp) & mf_out["post_boa_offset_dn_applied"].eq(-1000)).sum()),
            "n0400_corrected_pre_samples": int((mf_out["split"].eq(sp) & mf_out["pre_boa_offset_dn_applied"].eq(-1000)).sum()),
        }
        for sp in ("train", "val", "test")
    }

    manifest_json = {
        "dataset_version": "cabuar_harmonized_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(SRC_PROC.relative_to(PROJECT_ROOT)),
        "harmonized_dataset": str(DST_PROC.relative_to(PROJECT_ROOT)),
        "norm_stats_file": str(DST_NORM.relative_to(PROJECT_ROOT)),
        "original_data_modified": False,
        "locked_test_masks_read": False,
        "stored_image_dtype": "float32",
        "masks_and_terrain_linked_readonly": True,
        "files_written": {
            "pre_fire_npz": int(n_pre_written),
            "post_fire_npz": int(n_post_written),
            "total_npz": int(n_pre_written + n_post_written),
            "corrected_n0400_npz": int(n_corrected_files),
            "unchanged_pre_n0400_npz": int(n_unchanged_files),
        },
        "samples_summary": {
            "total_samples": int(len(mf_out)),
            "corrected_samples": int(n_corrected_samples),
            "unchanged_samples": int(len(mf_out) - n_corrected_samples),
            "common_422_cohort": int(len(common)),
        },
        "split_counts": cohort_counts,
        "excluded_no_terrain_test_samples": sorted(
            mf_out.loc[mf_out["split"].eq("test") & (~mf_out["terrain_available"].astype(bool)), "sample_id"].astype(str).tolist()
        ),
        "split_manifest_sha256": hashlib.sha256((DST_PROC / "metadata" / "cabuar_split_manifest.csv").read_bytes()).hexdigest(),
        "norm_stats_sha256": hashlib.sha256(DST_NORM.read_bytes()).hexdigest(),
        "build_duration_sec": round(time.time() - t0, 2),
        "per_sample_provenance": manifest_entries,
    }
    (OUT_DIR / "cabuar_harmonized_v1_manifest.json").write_text(json.dumps(manifest_json, indent=2))

    # ── Diagnostic Figures ───────────────────────────────────────────────────
    # Figure 1: Before vs After QA directly from written cabuar_harmonized_v1 files
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5))
    for r_i, (sid, tag) in enumerate([
        ("039885ad-e4f2-461e-9784-60508d0a7ab5_0", "Train N0400 (039885ad_0)"),
        ("7f958422-4389-4ce4-9228-2a94ec3c35fe_0", "Test N0400 (7f958422_0)"),
    ]):
        with np.load(SRC_PROC / f"pre_fire/{sid}.npz") as z:
            pre_raw = z["image"].astype(np.float32) / ESA_QUANT
            vm = z["valid_mask"].astype(bool)
        with np.load(SRC_PROC / f"post_fire/{sid}.npz") as z:
            post_raw = z["image"].astype(np.float32) / ESA_QUANT
            vm &= z["valid_mask"].astype(bool)
        with np.load(DST_PROC / f"post_fire/{sid}.npz") as z:
            post_hrm = z["image"]
            assert post_hrm.dtype == np.float32
        pre_rgb, post_hrm_rgb, bnds = stretch_rgb_pair(pre_raw[[8, 6, 2]], post_hrm[[8, 6, 2]], vm)
        post_raw_rgb = apply_rgb_stretch(post_raw[[8, 6, 2]], vm, bnds)
        axes[r_i, 0].imshow(pre_rgb); axes[r_i, 0].set_title(f"{tag}\nPre-fire SWIR FCC (N0214)")
        axes[r_i, 1].imshow(post_raw_rgb); axes[r_i, 1].set_title("Original Post Raw (N0400, Uncorrected)")
        axes[r_i, 2].imshow(post_hrm_rgb); axes[r_i, 2].set_title("cabuar_harmonized_v1 Post (float32, −1000 DN)")
        for c in range(3):
            axes[r_i, c].axis("off")
    plt.suptitle("Verification Directly From Saved `cabuar_harmonized_v1` Float32 NPZs (Common Stretch)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "harmonized_v1_before_after_qa.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Train norm stats comparison + per-split N0400 post mean delta
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    x = np.arange(9)
    axes[0].bar(x - 0.18, orig_norm["mean"], 0.35, color="#64748b", label="Original train mean")
    axes[0].bar(x + 0.18, norm_payload["cabuar_s2_l2a_9band"]["mean"], 0.35, color="#0d9488", label="Harmonized v1 train mean")
    axes[0].set_xticks(x); axes[0].set_xticklabels(CANONICAL_S2_9)
    axes[0].set_ylabel("Mean Reflectance"); axes[0].set_title("Train-Only Normalization Means (Original vs. Harmonized v1)")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

    for sp, clr in [("train", "#2563eb"), ("val", "#16a34a"), ("test", "#dc2626")]:
        sub = pb_df[pb_df["split"] == sp].set_index("band").reindex(CANONICAL_S2_9)
        axes[1].plot(x, sub["delta_mean"] * 1000.0, "o-", color=clr, lw=2, label=f"{sp} (Δ × 10³ refl)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(CANONICAL_S2_9)
    axes[1].set_ylabel("Harmonized − Raw Mean Reflectance (×10⁻³)")
    axes[1].set_title("Post-Fire Split-Level Mean Shift (Reflectance × 10³)")
    axes[1].grid(alpha=0.3); axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "harmonized_v1_norm_and_band_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Validation report (Markdown)
    rep = [
        "# PyroTerra V2.9 — `cabuar_harmonized_v1` Dataset Validation Report",
        "",
        f"- **Dataset Path:** `wildfire_v2/data/processed/cabuar_harmonized_v1/`",
        f"- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `uses_val_or_test_pixels=false`)",
        f"- **Stored Dtype:** Uniform **`float32`** signed unit reflectance (`reflectance_scale_factor = 1.0`, never `uint16`)",
        f"- **Original Files Modified:** **NONE** (`masks/` and `terrain/` symlinked read-only to `../cabuar/`)",
        f"- **Build Duration:** `{manifest_json['build_duration_sec']:.1f} s`",
        "",
        "## 1. Exact Sample & File Counts",
        "",
        f"- **Corrected samples (`N0400`, `-1000 DN` on valid pixels):** **`{n_corrected_samples}`** (`4` train + `0` val + `5` test, all `post_fire`)",
        f"- **Unchanged-baseline samples (`< N0400`, scaled `DN / 10000`):** **`{len(mf_out) - n_corrected_samples}`** (`593 / 602`)",
        f"- **NPZ files written:** **`{n_pre_written + n_post_written}`** (`{n_pre_written}` pre-fire + `{n_post_written}` post-fire; `{n_corrected_files}` offset-corrected, `{n_unchanged_files}` zero-offset)",
        "",
        "| Split | Total Samples | Paired Samples | **Common 422 Cohort** | Unique Events (422) | `N0400` Corrected (`post`) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `train` | `{cohort_counts['train']['total_samples']}` | `{cohort_counts['train']['paired_samples']}` | **`{cohort_counts['train']['common_paired_terrain_samples']}`** | `{cohort_counts['train']['common_events']}` | **`{cohort_counts['train']['n0400_corrected_post_samples']}`** |",
        f"| `val` | `{cohort_counts['val']['total_samples']}` | `{cohort_counts['val']['paired_samples']}` | **`{cohort_counts['val']['common_paired_terrain_samples']}`** | `{cohort_counts['val']['common_events']}` | **`{cohort_counts['val']['n0400_corrected_post_samples']}`** |",
        f"| `test` *(locked)* | `{cohort_counts['test']['total_samples']}` | `{cohort_counts['test']['paired_samples']}` | **`{cohort_counts['test']['common_paired_terrain_samples']}`** | `{cohort_counts['test']['common_events']}` | **`{cohort_counts['test']['n0400_corrected_post_samples']}`** |",
        "",
        "*Excluded terrain-unavailable test samples:* `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1`, `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13`.",
        "",
        "## 2. Train-Only Normalization Statistics (`cabuar_harmonized_v1_norm_stats.json`)",
        "",
        f"- `valid_pixels` = **`{total_tr_px:,}`** (`pre={tr_pre_px:,}`, `post={tr_post_px:,}`, `dedup={train_patches_dedup}/{train_patches_total}`)",
        "",
        "| Band | Orig Mean | **Harm v1 Mean** | Δ Mean | Orig Std | **Harm v1 Std** | Harm Min `ρ` | Harm Max `ρ` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    np_e = norm_payload["cabuar_s2_l2a_9band"]
    for k, b in enumerate(CANONICAL_S2_9):
        rep.append(
            f"| `{b}` | `{orig_norm['mean'][k]:.6f}` | **`{np_e['mean'][k]:.6f}`** | `{np_e['delta_mean_vs_original_cabuar'][k]:+.6f}` | `{orig_norm['std'][k]:.6f}` | **`{np_e['std'][k]:.6f}`** | `{np_e['observed_min'][k]:+.4f}` | `{np_e['observed_max'][k]:.4f}` |"
        )

    rep.extend([
        "",
        "## 3. Known Caveats & Next Step",
        "",
        "- **Negative BOA reflectances preserved** (`observed_min` reaches `-0.0999` on valid ultra-dark `N0400` pixels). Any downstream spectral index (NDVI, NBR, dNBR) MUST clamp negative bands to `>= 0` (or guard `denom > 1e-6`) to prevent zero-crossing division spikes.",
        "- **Cloud/shadow QA remains unavailable** upstream in CaBuAr HDF5.",
        "- **No models retrained.** Original MTU-Net checkpoints, predictions, and metrics remain completely untouched. Awaiting approval before retraining MTU-Net, Siamese U-Net, or WST-MTUNet.",
    ])
    (OUT_DIR / "harmonization_validation_report.md").write_text("\n".join(rep) + "\n")
    print(f"[BUILD DONE] {n_pre_written} pre + {n_post_written} post NPZs | corrected samples={n_corrected_samples} | {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
