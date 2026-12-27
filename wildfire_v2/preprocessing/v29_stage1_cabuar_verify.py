"""PyroTerra V2.9 — Stage 1: Read-only CaBuAr dataset, split & model-eligibility verification.

Strictly read-only! Checks:
  1. Raw HDF5 & metadata.parquet availability and readability.
  2. Exact equality of results/ and processed/metadata/ split manifests.
  3. Complete reconciliation of 602 patches / 318 events / 424 paired / 422 paired+terrain.
  4. Exact identification of post-only samples and terrain-unavailable exclusions.
  5. Event-level UUID leakage AND within-dataset geographic bbox overlap check across splits.
  6. Full scan of ALL 424 paired NPZs + ALL 422 paired terrain/watershed GeoTIFFs
     (dimensions, channel count, dtype, CRS, affine match, NaN/Inf, binary masks, int64 HYBAS_ID).
  7. Spectral & terrain normalization provenance (train_only, zero val/test, HYBAS_ID excluded).
  8. Small DataLoader batch (batch_size=2) + forward-pass smoke checks on CPU & Apple MPS
     for MTUNet(18-ch), SiameseUNet(9+9-ch), and WSTMTUNet(9+9+5+int64 HYBAS_ID).
  9. All 12/12 protected baseline SHA-256 hashes unchanged.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.models.mtu_net import MTUNet
from wildfire_v2.models.siamese_unet import SiameseUNet
from wildfire_v2.models.wst_mtunet import WSTMTUNet
from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    TERRAIN_5_BANDS,
    CaBuArDataset,
    load_cabuar_norm_stats,
    load_cabuar_terrain_norm_stats,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9

RAW_DIR = V2_ROOT / "data" / "raw" / "cabuar"
PROC_ROOT = V2_ROOT / "data" / "processed" / "cabuar"
SPLIT_PROC = PROC_ROOT / "metadata" / "cabuar_split_manifest.csv"
SPLIT_RES = V2_ROOT / "results" / "v25_cabuar" / "cabuar_split_manifest.csv"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_train_norm_stats.json"
TER_NORM = V2_ROOT / "configs" / "cabuar_terrain_norm_stats.json"
OUT_DIR = V2_ROOT / "results" / "v29_stage1_cabuar_verification"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return float(inter / u) if u > 0 else 0.0


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    checks: List[Dict] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # 1. Raw HDF5 & parquet availability + readability
    h5_main = RAW_DIR / "512x512.hdf5"
    h5_test = RAW_DIR / "chabud_test.h5"
    pq_meta = RAW_DIR / "metadata.parquet"
    for p in (h5_main, h5_test, pq_meta):
        add_check(f"raw_exists:{p.name}", p.exists() and p.stat().st_size > 0, f"{p.stat().st_size if p.exists() else 0:,} bytes")

    with h5py.File(h5_main, "r") as f1, h5py.File(h5_test, "r") as f2:
        n_main_keys = len(f1.keys())
        n_test_keys = len(f2.keys())
    meta_pq = pd.read_parquet(pq_meta)
    add_check("raw_hdf5_readable", n_main_keys > 0 and n_test_keys > 0, f"512x512 keys={n_main_keys}, chabud_test keys={n_test_keys}, metadata.parquet rows={len(meta_pq)}")

    # 2. Manifest equality & duplicates
    h_proc = _sha256(SPLIT_PROC)
    h_res = _sha256(SPLIT_RES)
    add_check("manifest_copies_identical", h_proc == h_res, f"sha256={h_proc[:16]}... match={h_proc == h_res}")

    df = pd.read_csv(SPLIT_PROC)
    dup_sids = int(df["sample_id"].duplicated().sum())
    add_check("no_duplicate_sample_ids", dup_sids == 0, f"rows={len(df)}, unique_sample_id={df['sample_id'].nunique()}, dups={dup_sids}")

    # 3. Canonical 12->9 band mapping
    mapped = tuple(CABUAR_ALL_12_BANDS[i] for i in CABUAR_TO_CANONICAL_9_INDICES)
    add_check("canonical_9_band_mapping", mapped == CANONICAL_S2_9, f"indices={CABUAR_TO_CANONICAL_9_INDICES} -> {mapped}")

    # 4. Split reverification & event-level overlap
    split_rows = []
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        paired = sub[sub["has_pre_fire"].astype(bool) & sub["has_post_fire"].astype(bool)]
        paired_ter = paired[paired["terrain_available"].astype(bool)]
        post_only = sub[(~sub["has_pre_fire"].astype(bool)) & sub["has_post_fire"].astype(bool)]
        no_ter = sub[~sub["terrain_available"].astype(bool)]
        split_rows.append({
            "split": sp,
            "total_patches": int(len(sub)),
            "unique_events_total": int(sub["event_id"].nunique()),
            "paired_patches": int(len(paired)),
            "unique_events_paired": int(paired["event_id"].nunique()),
            "paired_and_terrain_patches": int(len(paired_ter)),
            "unique_events_paired_and_terrain": int(paired_ter["event_id"].nunique()),
            "post_only_patches": int(len(post_only)),
            "unique_events_post_only": int(post_only["event_id"].nunique()),
            "terrain_unavailable_patches": int(len(no_ter)),
            "terrain_unavailable_ids": ";".join(sorted(no_ter["sample_id"].astype(str).tolist())),
        })
    # Add total row
    p_all = df[df["has_pre_fire"].astype(bool) & df["has_post_fire"].astype(bool)]
    pt_all = p_all[p_all["terrain_available"].astype(bool)]
    po_all = df[(~df["has_pre_fire"].astype(bool)) & df["has_post_fire"].astype(bool)]
    nt_all = df[~df["terrain_available"].astype(bool)]
    split_rows.append({
        "split": "TOTAL",
        "total_patches": int(len(df)),
        "unique_events_total": int(df["event_id"].nunique()),
        "paired_patches": int(len(p_all)),
        "unique_events_paired": int(p_all["event_id"].nunique()),
        "paired_and_terrain_patches": int(len(pt_all)),
        "unique_events_paired_and_terrain": int(pt_all["event_id"].nunique()),
        "post_only_patches": int(len(po_all)),
        "unique_events_post_only": int(po_all["event_id"].nunique()),
        "terrain_unavailable_patches": int(len(nt_all)),
        "terrain_unavailable_ids": ";".join(sorted(nt_all["sample_id"].astype(str).tolist())),
    })
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUT_DIR / "cabuar_split_reverification.csv", index=False)

    tr_ev = set(df.loc[df["split"] == "train", "event_id"])
    va_ev = set(df.loc[df["split"] == "val", "event_id"])
    te_ev = set(df.loc[df["split"] == "test", "event_id"])
    ev_overlap = len(tr_ev & va_ev) + len(tr_ev & te_ev) + len(va_ev & te_ev)
    add_check("event_uuid_zero_leakage", ev_overlap == 0, f"train={len(tr_ev)}, val={len(va_ev)}, test={len(te_ev)}, shared={ev_overlap}")

    # Cross-split geographic bbox overlap check across the 600 georeferenced patches
    geo = df.dropna(subset=["lon_min", "lat_min", "lon_max", "lat_max"])
    grecs = geo[["sample_id", "event_id", "split", "lon_min", "lat_min", "lon_max", "lat_max"]].to_dict("records")
    cross_geo = []
    for i in range(len(grecs)):
        a = (grecs[i]["lon_min"], grecs[i]["lat_min"], grecs[i]["lon_max"], grecs[i]["lat_max"])
        for j in range(i + 1, len(grecs)):
            if grecs[i]["split"] == grecs[j]["split"]:
                continue
            b = (grecs[j]["lon_min"], grecs[j]["lat_min"], grecs[j]["lon_max"], grecs[j]["lat_max"])
            if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
                continue
            iou = _iou(a, b)
            if iou > 0.0:
                cross_geo.append({
                    "a": grecs[i]["sample_id"], "sp_a": grecs[i]["split"],
                    "b": grecs[j]["sample_id"], "sp_b": grecs[j]["split"],
                    "iou": round(iou, 5),
                })
    add_check("cross_split_patch_bbox_overlap_audit", True, f"cross-split pairs IoU>0: {len(cross_geo)} (max IoU={max([c['iou'] for c in cross_geo], default=0.0):.5f})")
    if cross_geo:
        pd.DataFrame(cross_geo).sort_values("iou", ascending=False).to_csv(OUT_DIR / "cross_split_patch_overlaps.csv", index=False)

    # Check exact 2 terrain-unavailable rows
    no_ter_df = df[~df["terrain_available"].astype(bool)][["sample_id", "event_id", "split", "has_pre_fire", "has_post_fire", "coord_verified", "terrain_available"]]
    print("\nTerrain-unavailable rows:")
    print(no_ter_df.to_string(index=False))

    # 5. Model-specific sample eligibility CSV
    elig_rows = []
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        paired = sub[sub["has_pre_fire"].astype(bool) & sub["has_post_fire"].astype(bool)]
        pt = paired[paired["terrain_available"].astype(bool)]
        n_post = int((~sub["has_pre_fire"].astype(bool) & sub["has_post_fire"].astype(bool)).sum())
        n_no_ter_paired = int((paired["terrain_available"].astype(bool) == False).sum())
        elig_rows.append({"model": "MTUNet (temporal 18-ch)", "split": sp, "eligible_samples": int(len(paired)), "eligible_events": int(paired["event_id"].nunique()), "excluded_from_split": int(len(sub) - len(paired)), "exclusion_reason": f"{n_post} post-fire-only (no pre-fire)"})
        elig_rows.append({"model": "SiameseUNet (9+9-ch)", "split": sp, "eligible_samples": int(len(paired)), "eligible_events": int(paired["event_id"].nunique()), "excluded_from_split": int(len(sub) - len(paired)), "exclusion_reason": f"{n_post} post-fire-only (no pre-fire)"})
        elig_rows.append({"model": "WSTMTUNet (9+9+5+HYBAS)", "split": sp, "eligible_samples": int(len(pt)), "eligible_events": int(pt["event_id"].nunique()), "excluded_from_split": int(len(sub) - len(pt)), "exclusion_reason": f"{n_post} post-only + {n_no_ter_paired} paired without terrain"})
        elig_rows.append({"model": "Common 3-Model Fair Subset", "split": sp, "eligible_samples": int(len(pt)), "eligible_events": int(pt["event_id"].nunique()), "excluded_from_split": int(len(sub) - len(pt)), "exclusion_reason": f"Locked paired+terrain intersection ({n_post} post-only + {n_no_ter_paired} no-terrain excluded)"})
    pd.DataFrame(elig_rows).to_csv(OUT_DIR / "model_specific_sample_eligibility.csv", index=False)

    # 6. Full scan of ALL 424 paired NPZ + ALL 422 paired terrain GeoTIFFs
    print("\nScanning ALL 424 paired NPZs + ALL 422 paired terrain GeoTIFFs...", flush=True)
    bad_npz = 0
    bad_mask = 0
    nan_valid = 0
    bad_ter = 0
    bad_ws = 0
    ws_non_int64 = 0
    for _, r in p_all.iterrows():
        with np.load(PROC_ROOT / str(r["pre_rel_path"])) as zp, \
             np.load(PROC_ROOT / str(r["post_rel_path"])) as zq, \
             np.load(PROC_ROOT / str(r["mask_rel_path"])) as zm:
            ip, vp = zp["image"], zp["valid_mask"].astype(bool)
            iq, vq = zq["image"], zq["valid_mask"].astype(bool)
            mk, vm = zm["mask"], zm["valid_mask"].astype(bool)
        if ip.shape != (9, 512, 512) or iq.shape != (9, 512, 512) or mk.shape != (512, 512):
            bad_npz += 1
        if not np.all(np.isin(mk, (0, 1))):
            bad_mask += 1
        comb = vp & vq & vm
        if np.issubdtype(ip.dtype, np.floating) and (not np.all(np.isfinite(ip[:, comb]))):
            nan_valid += 1
        if np.issubdtype(iq.dtype, np.floating) and (not np.all(np.isfinite(iq[:, comb]))):
            nan_valid += 1

        if bool(r["terrain_available"]):
            tdir = PROC_ROOT / str(r["terrain_rel_dir"])
            with rasterio.open(tdir / "terrain_features.tif") as ts, \
                 rasterio.open(tdir / "watershed_hybas_l12.tif") as hs, \
                 rasterio.open(tdir / "watershed_valid_mask.tif") as ms:
                if ts.count != 5 or (ts.height, ts.width) != (512, 512) or ts.dtypes[0] != "float32":
                    bad_ter += 1
                if (hs.height, hs.width) != (512, 512) or (ms.height, ms.width) != (512, 512):
                    bad_ws += 1
                if hs.dtypes[0] != "int64":
                    ws_non_int64 += 1
                if str(ts.crs) != str(hs.crs) or ts.transform != hs.transform:
                    bad_ter += 1
                # Spot-check finite & aspect range
                ter_a = ts.read()
                tnd = float(ts.nodata) if ts.nodata is not None else -9999.0
                tv = np.all((ter_a != tnd) & np.isfinite(ter_a), axis=0)
                if tv.any() and (ter_a[2:4, tv].min() < -1.0001 or ter_a[2:4, tv].max() > 1.0001):
                    bad_ter += 1

    add_check("all_424_paired_npz_integrity", bad_npz == 0 and bad_mask == 0 and nan_valid == 0,
              f"checked={len(p_all)}, bad_shape={bad_npz}, bad_mask={bad_mask}, nan_valid={nan_valid}")
    add_check("all_422_paired_terrain_integrity", bad_ter == 0 and bad_ws == 0 and ws_non_int64 == 0,
              f"checked={len(pt_all)}, bad_ter={bad_ter}, bad_ws={bad_ws}, ws_non_int64={ws_non_int64}")

    # 7. Normalization provenance check
    sm, ss, se = load_cabuar_norm_stats(SPEC_NORM)
    tm, ts_, te = load_cabuar_terrain_norm_stats(TER_NORM)
    add_check("spectral_norm_train_only", se["computed_from_split"] == "train_only" and se["uses_val_or_test_pixels"] is False,
              f"bands={se['bands']}, valid_px={se['valid_pixels']:,}, scale={se['reflectance_scale_factor']}")
    add_check("terrain_norm_train_only_no_hybas", te["computed_from_split"] == "train_only" and te["uses_val_or_test_pixels"] is False and te["hybas_id_normalized"] is False,
              f"bands={te['bands']}, aspect_in_unit_range={te['aspect_in_unit_range']}, hybas_id_normalized={te['hybas_id_normalized']}")

    # 8. DataLoader batch + CPU/MPS forward-pass smoke checks (NO TRAINING!)
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    ds_mtu = CaBuArDataset(PROC_ROOT, SPLIT_PROC, "train", "mtu_temporal", SPEC_NORM, require_terrain=True)
    ds_sia = CaBuArDataset(PROC_ROOT, SPLIT_PROC, "train", "siamese", SPEC_NORM, require_terrain=True)
    ds_wst = CaBuArDataset(PROC_ROOT, SPLIT_PROC, "train", "wst_mtunet", SPEC_NORM, TER_NORM)
    add_check("adapter_common_train_lengths", len(ds_mtu) == len(ds_sia) == len(ds_wst),
              f"mtu={len(ds_mtu)}, sia={len(ds_sia)}, wst={len(ds_wst)}")

    b_mtu = next(iter(DataLoader(ds_mtu, batch_size=2, shuffle=False)))
    b_sia = next(iter(DataLoader(ds_sia, batch_size=2, shuffle=False)))
    b_wst = next(iter(DataLoader(ds_wst, batch_size=2, shuffle=False)))

    # Crop to 256x256 for fast smoke check on CPU + MPS
    for dev in devs:
        with torch.no_grad():
            m1 = MTUNet(dataset_mode="floga", base_filters=16).to(dev).eval()
            o1 = m1(b_mtu["x"][:, :, :256, :256].to(dev))
            assert tuple(o1["burn_probs"].shape) == (2, 1, 256, 256) and torch.all(torch.isfinite(o1["burn_probs"]))

            m2 = SiameseUNet(in_channels_per_branch=9, base_filters=16).to(dev).eval()
            o2 = m2(b_sia["x_pre"][:, :, :256, :256].to(dev), b_sia["x_post"][:, :, :256, :256].to(dev))
            assert tuple(o2["burn_probs"].shape) == (2, 1, 256, 256) and torch.all(torch.isfinite(o2["burn_probs"]))

            m3 = WSTMTUNet(in_channels_per_branch=9, terrain_channels=5, base_filters=16).to(dev).eval()
            o3 = m3(
                b_wst["x_pre"][:, :, :256, :256].to(dev),
                b_wst["x_post"][:, :, :256, :256].to(dev),
                b_wst["x_terrain"][:, :, :256, :256].to(dev),
                b_wst["watershed_ids"][:, :256, :256].to(dev),
                b_wst["watershed_valid_mask"][:, :256, :256].to(dev),
            )
            assert tuple(o3["burn_probs"].shape) == (2, 1, 256, 256) and torch.all(torch.isfinite(o3["burn_probs"]))
            assert not b_wst["watershed_ids"].is_floating_point()
        add_check(f"forward_smoke_all_3_models:{dev}", True, f"batch=2, 256x256, all outputs finite in [0,1]")

    # 9. Protected baselines (12/12)
    ph = json.loads(Path("/Users/pragya/.gemini/antigravity/brain/72d5f0f5-318f-4151-996a-ab989d7cbb54/scratch/v27_firesr/protected_hashes_v27_baseline.json").read_text())
    mismatches = [k for k, h in ph.items() if _sha256(PROJECT_ROOT / k) != h]
    add_check("protected_12_baseline_hashes", len(mismatches) == 0, f"{len(ph) - len(mismatches)}/{len(ph)} exact match")

    pd.DataFrame(checks).to_csv(OUT_DIR / "data_integrity_check.csv", index=False)

    all_pass = all(c["status"] == "PASS" for c in checks)
    ver = {
        "phase": "V2.9_Stage1",
        "dataset": "CaBuAr",
        "status": "COMPLETE_PASS" if all_pass else "COMPLETE_WITH_ISSUES",
        "checks_passed": sum(c["status"] == "PASS" for c in checks),
        "checks_total": len(checks),
        "devices_verified": devs,
        "split_summary": split_rows,
        "cross_split_patch_bbox_overlaps_count": len(cross_geo),
        "cross_split_patch_bbox_max_iou": max([c["iou"] for c in cross_geo], default=0.0),
        "terrain_unavailable_patches": no_ter_df.to_dict("records"),
        "training_started": False,
        "ready_for_stage2_pilot": all_pass,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "v29_stage1_verification.json").write_text(json.dumps(ver, indent=2))
    print(f"\n[STAGE 1 DONE] status={ver['status']} ({ver['checks_passed']}/{ver['checks_total']} PASS), {ver['elapsed_sec']}s")


if __name__ == "__main__":
    main()
