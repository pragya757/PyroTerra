"""PyroTerra V2.6A Wildfires-CEMS Audit, Split Check, Norm Stats & Terrain Pipeline.

Stages:
  - `audit`:
      * Discovers every extracted `*_S2L2A.tif` across `train`, `val`, `test`.
      * Verifies per-scene `*_S2L2A.json` evalscript band order, sampleType, acquisition date.
      * Inspects CRS, resolution, shape, affine transform, bounds, dtype, NaN/Inf, all-zero nodata.
      * Audits `DEL` (binary burned area), `GRA` (0..4 Copernicus EMS damage grading),
        `CM` (CloudSen12 mask), `ESA_LC` (remapped WorldCover 2020), and `DEL` vs `GRA` consistency.
      * Computes post-fire NBR/NDVI indicators (NOT ground truth!) by `DEL` and `GRA`.
      * Checks official `EMSR_id` event-level split isolation AND geographic overlap against FLOGA.
      * Computes `train_only` 9-band spectral normalization statistics (float64, zero val/test leakage)
        saving `wildfire_v2/configs/wildfires_cems_train_norm_stats.json`.
      * Writes `wildfires_cems_scene_manifest.csv`, `wildfires_cems_event_manifest.csv`,
        `wildfires_cems_floga_overlap.csv`, and `wildfires_cems_audit_summary.json`.
  - `terrain`:
      * Reuses `_compute_local_terrain_bands` and `choose_utm_crs` verbatim from V2.3.
      * Groups scenes by unique `EMSR_id/AOI_id` footprint + padded UTM grid to minimize GEE calls.
      * Fetches `COPERNICUS/DEM/GLO30_2024_1` (30 m) and `WWF/HydroSHEDS/v1/Basins/hybas_12`
        (categorical `int64` GeoTIFF so Europe + any overseas EU territories never overflow uint32).
      * Computes Horn 3x3 slope/aspect_sin/aspect_cos + masked 990 m TPI in LOCAL METRIC UTM
        (NEVER in EPSG:4326 degrees!), then bilinear-aligns continuous terrain and
        nearest-neighbor-rasterizes categorical `HYBAS_ID` onto each scene's exact grid.
      * Computes `train_only` land-only terrain norm stats (excluding `HYBAS_ID`) and updates
        `wildfires_cems_split_manifest.csv` with terrain QA metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

V2_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = V2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.v23_terrain_pipeline import (
    DEM_DATASET_ID,
    DEM_NODATA,
    HYDRO_DATASET_ID,
    HYDRO_NODATA,
    NATIVE_DEM_RES_M,
    RAW_BUFFER_M,
    TERRAIN_BANDS,
    _compute_local_terrain_bands,
    _fetch_elev_chunk,
    choose_utm_crs,
)
from wildfire_v2.preprocessing.wildfires_cems_io import (
    CEMS_ALL_12_BANDS,
    CEMS_TO_CANONICAL_9_INDICES,
)

RAW_EXTRACTED = V2_ROOT / "data" / "raw" / "wildfires_cems" / "extracted"
PROC_ROOT = V2_ROOT / "data" / "processed" / "wildfires_cems"
TERRAIN_RAW_DIR = PROC_ROOT / "terrain_raw_30m"
TERRAIN_ALIGNED_DIR = PROC_ROOT / "terrain_aligned"
META_DIR = PROC_ROOT / "metadata"
RESULTS_DIR = V2_ROOT / "results" / "v26_wildfires_cems"
SPEC_NORM_PATH = V2_ROOT / "configs" / "wildfires_cems_train_norm_stats.json"
TER_NORM_PATH = V2_ROOT / "configs" / "wildfires_cems_terrain_norm_stats.json"
FLOGA_MANIFEST = V2_ROOT / "results" / "v22_data_expansion" / "expanded_event_manifest.csv"

MIN_FREE_GIB = 15.0


def _rel(p: Optional[Path]) -> str:
    if p is None:
        return ""
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def _parse_json_metadata(json_path: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "json_exists": json_path.exists(),
        "evalscript_bands_ok": False,
        "evalscript_bands": "",
        "sample_type": "",
        "acquisition_date": "",
        "acq_year": None,
        "max_cloud_cfg": None,
        "time_from": "",
        "time_to": "",
    }
    if not json_path.exists():
        return meta
    try:
        d = json.loads(json_path.read_text())
        payload = d.get("payload", {})
        es = payload.get("evalscript", "")
        m_bands = re.search(r'bands:\s*\[([^\]]+)\]', es)
        if m_bands:
            bands = [b.strip().strip('"').strip("'") for b in m_bands.group(1).split(",") if b.strip()]
            meta["evalscript_bands"] = ",".join(bands)
            meta["evalscript_bands_ok"] = tuple(bands) == CEMS_ALL_12_BANDS
        m_st = re.search(r'sampleType:\s*["\']([^"\']+)["\']', es)
        if m_st:
            meta["sample_type"] = m_st.group(1)
        acq = payload.get("acquisition_date", [])
        if isinstance(acq, list) and acq:
            meta["acquisition_date"] = str(acq[0])
            m_yr = re.match(r"(\d{4})", str(acq[0]))
            if m_yr:
                meta["acq_year"] = int(m_yr.group(1))
        elif isinstance(acq, str) and acq:
            meta["acquisition_date"] = acq
            m_yr = re.match(r"(\d{4})", acq)
            if m_yr:
                meta["acq_year"] = int(m_yr.group(1))
        inp = payload.get("input", {})
        data_list = inp.get("data", [])
        if data_list:
            df = data_list[0].get("dataFilter", {})
            meta["max_cloud_cfg"] = df.get("maxCloudCoverage")
            tr = df.get("timeRange", {})
            meta["time_from"] = str(tr.get("from", ""))
            meta["time_to"] = str(tr.get("to", ""))
    except Exception as exc:
        meta["json_error"] = str(exc)
    return meta


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _meters_per_pixel(crs_str: str, res_x: float, res_y: float, center_lat: float) -> Tuple[float, float]:
    if "4326" in crs_str:
        m_lat = 111320.0
        m_lon = 111320.0 * math.cos(math.radians(center_lat))
        return abs(res_x) * m_lon, abs(res_y) * m_lat
    return abs(res_x), abs(res_y)


def run_audit() -> None:
    t0 = time.time()
    META_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    s2_files = sorted(RAW_EXTRACTED.rglob("*_S2L2A.tif"))
    print(f"[AUDIT] Found {len(s2_files)} *_S2L2A.tif files under {RAW_EXTRACTED}", flush=True)
    if not s2_files:
        raise SystemExit("No extracted *_S2L2A.tif files found!")

    rows: List[Dict[str, Any]] = []
    # Train-only float64 spectral accumulators (strictly excluding CM != 0 and nodata/non-finite)
    tr_sum_strict = np.zeros(9, dtype=np.float64)
    tr_sq_strict = np.zeros(9, dtype=np.float64)
    tr_n_strict = 0
    tr_min_strict = np.full(9, np.inf, dtype=np.float64)
    tr_max_strict = np.full(9, -np.inf, dtype=np.float64)
    tr_gt1_strict = np.zeros(9, dtype=np.int64)
    tr_lt0_strict = np.zeros(9, dtype=np.int64)
    # Comparison accumulator (CM != 1 thick-cloud-only mask)
    tr_sum_cm1 = np.zeros(9, dtype=np.float64)
    tr_sq_cm1 = np.zeros(9, dtype=np.float64)
    tr_n_cm1 = 0
    seen_train_md5 = set()
    dup_train_scenes = 0

    # Global class counters
    cm_global: Counter = Counter()
    gra_global: Counter = Counter()
    esa_global: Counter = Counter()
    del_global: Counter = Counter()
    evalscript_variants: Counter = Counter()
    crs_counter: Counter = Counter()
    dtype_counter: Counter = Counter()
    bandcount_counter: Counter = Counter()

    # Post-fire NBR/NDVI sums (indicator only — NOT ground truth!)
    nbr_del = {0: [0.0, 0], 1: [0.0, 0]}
    ndvi_del = {0: [0.0, 0], 1: [0.0, 0]}
    nbr_gra = {g: [0.0, 0] for g in range(5)}
    ndvi_gra = {g: [0.0, 0] for g in range(5)}

    for idx, s2_p in enumerate(s2_files):
        parts = s2_p.relative_to(RAW_EXTRACTED).parts
        orig_split = parts[0]  # train / val / test
        scene_dir = s2_p.parent
        scene_id = s2_p.name.removesuffix("_S2L2A.tif")
        m_id = re.match(r"(EMSR\d+)_(AOI\d+)_(\d+)", scene_id)
        emsr_id = m_id.group(1) if m_id else scene_dir.parents[1].name
        aoi_id = f"{emsr_id}_{m_id.group(2)}" if m_id else f"{emsr_id}_{scene_dir.parent.name}"

        del_p = scene_dir / f"{scene_id}_DEL.tif"
        gra_p = scene_dir / f"{scene_id}_GRA.tif"
        cm_p = scene_dir / f"{scene_id}_CM.tif"
        esa_p = scene_dir / f"{scene_id}_ESA_LC.tif"
        ann9_p = scene_dir / f"{scene_id}_Annual9_LC.tif"
        esri10_p = scene_dir / f"{scene_id}_Esri10_LC.tif"
        json_p = scene_dir / f"{scene_id}_S2L2A.json"

        jmeta = _parse_json_metadata(json_p)
        evalscript_variants[jmeta["evalscript_bands"] or "<missing>"] += 1

        row: Dict[str, Any] = {
            "scene_id": scene_id,
            "emsr_id": emsr_id,
            "aoi_id": aoi_id,
            "orig_split": orig_split,
            "split": orig_split,  # will verify event isolation below
            "has_del": del_p.exists(),
            "has_gra": gra_p.exists(),
            "has_cm": cm_p.exists(),
            "has_esa_lc": esa_p.exists(),
            "has_annual9_lc": ann9_p.exists(),
            "has_esri10_lc": esri10_p.exists(),
            "s2_rel_path": _rel(s2_p),
            "del_rel_path": _rel(del_p) if del_p.exists() else "",
            "gra_rel_path": _rel(gra_p) if gra_p.exists() else "",
            "cm_rel_path": _rel(cm_p) if cm_p.exists() else "",
            "esa_lc_rel_path": _rel(esa_p) if esa_p.exists() else "",
            "json_rel_path": _rel(json_p) if json_p.exists() else "",
            "acquisition_date": jmeta["acquisition_date"],
            "acq_year": jmeta["acq_year"],
            "evalscript_bands_ok": jmeta["evalscript_bands_ok"],
            "sample_type": jmeta["sample_type"],
            "max_cloud_cfg": jmeta["max_cloud_cfg"],
            "s2_size_bytes": s2_p.stat().st_size,
            "usable_for_post_only": False,
            "qc_flag": "OK",
        }

        try:
            with rasterio.open(s2_p) as src:
                crs_str = str(src.crs)
                h, w = int(src.height), int(src.width)
                bc = int(src.count)
                dt = str(src.dtypes[0])
                rx, ry = float(src.res[0]), float(src.res[1])
                b = src.bounds
                lon_min, lat_min, lon_max, lat_max = float(b.left), float(b.bottom), float(b.right), float(b.top)
                s2_arr = src.read()  # [C, H, W]
                s2_nodata = src.nodata
                crs_counter[crs_str] += 1
                dtype_counter[dt] += 1
                bandcount_counter[bc] += 1
                clat = 0.5 * (lat_min + lat_max)
                mx, my = _meters_per_pixel(crs_str, rx, ry, clat)
                row.update(
                    {
                        "crs": crs_str,
                        "shape_h": h,
                        "shape_w": w,
                        "band_count": bc,
                        "s2_dtype": dt,
                        "s2_nodata": str(s2_nodata),
                        "res_x": rx,
                        "res_y": ry,
                        "approx_res_x_m": round(mx, 3),
                        "approx_res_y_m": round(my, 3),
                        "lon_min": lon_min,
                        "lat_min": lat_min,
                        "lon_max": lon_max,
                        "lat_max": lat_max,
                        "total_px": h * w,
                    }
                )
        except Exception as exc:
            row["qc_flag"] = f"CORRUPT_S2:{exc}"
            rows.append(row)
            continue

        if bc != 12 or not del_p.exists():
            row["qc_flag"] = "BAD_BANDS_OR_MISSING_DEL"
            rows.append(row)
            continue

        # Check alignment and read masks
        with rasterio.open(del_p) as dsrc:
            del_arr = dsrc.read(1)
            del_aligned = (dsrc.height == h and dsrc.width == w and str(dsrc.crs) == crs_str)
            row["del_dtype"] = str(dsrc.dtypes[0])
            row["del_aligned"] = del_aligned

        cm_arr = None
        if cm_p.exists():
            with rasterio.open(cm_p) as csrc:
                cm_arr = csrc.read(1)
                row["cm_aligned"] = (csrc.height == h and csrc.width == w and str(csrc.crs) == crs_str)
                uv, uc = np.unique(cm_arr, return_counts=True)
                for k, v in zip(uv.tolist(), uc.tolist()):
                    cm_global[int(k)] += int(v)
                row["cm0_clear_px"] = int((cm_arr == 0).sum())
                row["cm1_cloud_px"] = int((cm_arr == 1).sum())
                row["cm2_light_smoke_px"] = int((cm_arr == 2).sum())
                row["cm3_shadow_px"] = int((cm_arr == 3).sum())
                row["cloud_shadow_pct"] = round(float((cm_arr != 0).mean() * 100.0), 3)
        else:
            row["cm_aligned"] = False
            row["cloud_shadow_pct"] = 0.0

        gra_arr = None
        gra_del_mismatch = 0
        if gra_p.exists():
            with rasterio.open(gra_p) as gsrc:
                gra_arr = gsrc.read(1)
                row["gra_dtype"] = str(gsrc.dtypes[0])
                row["gra_aligned"] = (gsrc.height == h and gsrc.width == w and str(gsrc.crs) == crs_str)
                uv, uc = np.unique(gra_arr, return_counts=True)
                for k, v in zip(uv.tolist(), uc.tolist()):
                    gra_global[int(k)] += int(v)
                for g in range(5):
                    row[f"gra{g}_px"] = int((gra_arr == g).sum())
                if del_aligned and row["gra_aligned"]:
                    gra_del_mismatch = int(((del_arr == 0) & (gra_arr > 0)).sum() + ((del_arr == 1) & (gra_arr == 0)).sum())
                row["gra_del_mismatch_px"] = gra_del_mismatch
        else:
            row["gra_aligned"] = False
            for g in range(5):
                row[f"gra{g}_px"] = 0
            row["gra_del_mismatch_px"] = None

        if esa_p.exists():
            with rasterio.open(esa_p) as esrc:
                esa_arr = esrc.read(1)
                uv, uc = np.unique(esa_arr, return_counts=True)
                for k, v in zip(uv.tolist(), uc.tolist()):
                    esa_global[int(k)] += int(v)

        s2_9 = s2_arr[list(CEMS_TO_CANONICAL_9_INDICES)].astype(np.float32)
        nan_inf_px = int((~np.all(np.isfinite(s2_9), axis=0)).sum())
        all_zero_px = int(np.all(s2_9 == 0.0, axis=0).sum())
        row["nan_inf_px"] = nan_inf_px
        row["all_zero_px"] = all_zero_px

        del_uv = np.unique(del_arr)
        row["del_unique"] = ",".join(str(int(v)) for v in del_uv)
        del_bin_ok = bool(np.all(np.isin(del_uv, [0, 1])))
        row["del_binary_ok"] = del_bin_ok
        for k, v in zip(*np.unique(del_arr, return_counts=True)):
            del_global[int(k)] += int(v)

        # Valid pixel mask: finite & non-zero & CM==0 (if CM exists) & DEL in {0,1}
        valid_strict = np.all(np.isfinite(s2_9), axis=0) & (~np.all(s2_9 == 0.0, axis=0)) & np.isin(del_arr, (0, 1))
        valid_cm1 = valid_strict.copy()
        if cm_arr is not None and row["cm_aligned"]:
            valid_strict &= (cm_arr == 0)
            valid_cm1 &= (cm_arr != 1)

        valid_px = int(valid_strict.sum())
        burned_px = int(((del_arr == 1) & valid_strict).sum())
        unburned_px = int(((del_arr == 0) & valid_strict).sum())
        row["valid_px"] = valid_px
        row["valid_pct"] = round(100.0 * valid_px / max(h * w, 1), 3)
        row["raw_burned_px"] = int((del_arr == 1).sum())
        row["valid_burned_px"] = burned_px
        row["valid_unburned_px"] = unburned_px
        row["burned_pct_of_valid"] = round(100.0 * burned_px / max(valid_px, 1), 4) if valid_px > 0 else 0.0

        # Post-fire NBR (B8A vs B12) and NDVI (B08 vs B04) — INDICATORS ONLY!
        b8a = s2_arr[8].astype(np.float64)
        b12 = s2_arr[11].astype(np.float64)
        b08 = s2_arr[7].astype(np.float64)
        b04 = s2_arr[3].astype(np.float64)
        nbr = (b8a - b12) / np.where(np.abs(b8a + b12) > 1e-6, b8a + b12, np.nan)
        ndvi = (b08 - b04) / np.where(np.abs(b08 + b04) > 1e-6, b08 + b04, np.nan)
        fin_idx = valid_strict & np.isfinite(nbr) & np.isfinite(ndvi)

        b_idx_m = fin_idx & (del_arr == 1)
        u_idx_m = fin_idx & (del_arr == 0)
        row["post_nbr_burned_mean"] = round(float(nbr[b_idx_m].mean()), 5) if b_idx_m.any() else None
        row["post_nbr_unburned_mean"] = round(float(nbr[u_idx_m].mean()), 5) if u_idx_m.any() else None
        row["post_ndvi_burned_mean"] = round(float(ndvi[b_idx_m].mean()), 5) if b_idx_m.any() else None
        row["post_ndvi_unburned_mean"] = round(float(ndvi[u_idx_m].mean()), 5) if u_idx_m.any() else None
        if b_idx_m.any():
            nbr_del[1][0] += float(nbr[b_idx_m].sum()); nbr_del[1][1] += int(b_idx_m.sum())
            ndvi_del[1][0] += float(ndvi[b_idx_m].sum()); ndvi_del[1][1] += int(b_idx_m.sum())
        if u_idx_m.any():
            nbr_del[0][0] += float(nbr[u_idx_m].sum()); nbr_del[0][1] += int(u_idx_m.sum())
            ndvi_del[0][0] += float(ndvi[u_idx_m].sum()); ndvi_del[0][1] += int(u_idx_m.sum())
        if gra_arr is not None and row["gra_aligned"]:
            for g in range(5):
                gm = fin_idx & (gra_arr == g)
                if gm.any():
                    nbr_gra[g][0] += float(nbr[gm].sum()); nbr_gra[g][1] += int(gm.sum())
                    ndvi_gra[g][0] += float(ndvi[gm].sum()); ndvi_gra[g][1] += int(gm.sum())

        # Scene usable flag
        usable = bool(del_aligned and del_bin_ok and jmeta["evalscript_bands_ok"] and valid_px > 0)
        row["usable_for_post_only"] = usable
        if not usable:
            reasons = []
            if not del_aligned: reasons.append("del_misaligned")
            if not del_bin_ok: reasons.append("del_nonbinary")
            if not jmeta["evalscript_bands_ok"]: reasons.append("evalscript_band_mismatch")
            if valid_px == 0: reasons.append("zero_valid_px")
            row["qc_flag"] = "|".join(reasons)
        elif burned_px == 0:
            row["qc_flag"] = "OK_NO_BURNED_PX"
        elif row["cloud_shadow_pct"] > 50.0:
            row["qc_flag"] = "OK_HIGH_CLOUD"

        # Deduplicate & accumulate TRAIN-ONLY spectral stats
        if orig_split == "train" and usable:
            md5 = hashlib.md5(s2_9[6].tobytes()[:65536] + s2_9[8].tobytes()[-65536:]).hexdigest()
            row["s2_quick_hash"] = md5
            if md5 in seen_train_md5:
                dup_train_scenes += 1
            else:
                seen_train_md5.add(md5)
                if valid_px > 0:
                    vals = s2_9[:, valid_strict].astype(np.float64)
                    tr_sum_strict += vals.sum(axis=1)
                    tr_sq_strict += np.square(vals).sum(axis=1)
                    tr_n_strict += vals.shape[1]
                    tr_min_strict = np.minimum(tr_min_strict, vals.min(axis=1))
                    tr_max_strict = np.maximum(tr_max_strict, vals.max(axis=1))
                    tr_gt1_strict += (vals > 1.0).sum(axis=1)
                    tr_lt0_strict += (vals < 0.0).sum(axis=1)
                if valid_cm1.any():
                    v2 = s2_9[:, valid_cm1].astype(np.float64)
                    tr_sum_cm1 += v2.sum(axis=1)
                    tr_sq_cm1 += np.square(v2).sum(axis=1)
                    tr_n_cm1 += v2.shape[1]
        else:
            row["s2_quick_hash"] = ""

        rows.append(row)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(s2_files):
            print(f"  [AUDIT] {idx + 1}/{len(s2_files)} scenes scanned ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)

    # Check EMSR event-level split isolation across train/val/test
    emsr_splits = df.groupby("emsr_id")["orig_split"].apply(lambda s: sorted(set(s))).to_dict()
    leaked_emsrs = {k: v for k, v in emsr_splits.items() if len(v) > 1}
    # Also check cross-split AOI bbox overlaps
    cross_overlaps = []
    valid_geo = df.dropna(subset=["lon_min", "lat_min", "lon_max", "lat_max"])
    aoi_boxes = (
        valid_geo.groupby(["orig_split", "emsr_id", "aoi_id"])
        .agg(lon_min=("lon_min", "min"), lat_min=("lat_min", "min"), lon_max=("lon_max", "max"), lat_max=("lat_max", "max"))
        .reset_index()
    )
    recs = aoi_boxes.to_dict("records")
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if recs[i]["orig_split"] == recs[j]["orig_split"]:
                continue
            ba = (recs[i]["lon_min"], recs[i]["lat_min"], recs[i]["lon_max"], recs[i]["lat_max"])
            bb = (recs[j]["lon_min"], recs[j]["lat_min"], recs[j]["lon_max"], recs[j]["lat_max"])
            iou = _bbox_iou(ba, bb)
            if iou > 0.0:
                cross_overlaps.append(
                    {
                        "split_a": recs[i]["orig_split"],
                        "aoi_a": recs[i]["aoi_id"],
                        "split_b": recs[j]["orig_split"],
                        "aoi_b": recs[j]["aoi_id"],
                        "bbox_iou": round(iou, 5),
                    }
                )

    # Check geographic overlap against FLOGA V2 (46 events)
    floga_overlaps = []
    if FLOGA_MANIFEST.exists():
        fdf = pd.read_csv(FLOGA_MANIFEST)
        for _, cr in aoi_boxes.iterrows():
            cb = (cr["lon_min"], cr["lat_min"], cr["lon_max"], cr["lat_max"])
            for _, fr in fdf.iterrows():
                fb = (float(fr["min_lon"]), float(fr["min_lat"]), float(fr["max_lon"]), float(fr["max_lat"]))
                iou = _bbox_iou(cb, fb)
                if iou > 0.0:
                    floga_overlaps.append(
                        {
                            "cems_split": cr["orig_split"],
                            "cems_emsr_id": cr["emsr_id"],
                            "cems_aoi_id": cr["aoi_id"],
                            "floga_split": str(fr["split"]),
                            "floga_event_id": str(fr["event_id"]),
                            "floga_year": int(fr["year"]),
                            "bbox_iou": round(iou, 6),
                        }
                    )
    floga_ov_df = pd.DataFrame(floga_overlaps)
    if len(floga_ov_df):
        floga_ov_df = floga_ov_df.sort_values("bbox_iou", ascending=False).reset_index(drop=True)
    floga_ov_df.to_csv(RESULTS_DIR / "wildfires_cems_floga_overlap.csv", index=False)

    # Event-level summary manifest
    ev_df = (
        df.groupby(["emsr_id", "orig_split"])
        .agg(
            n_aois=("aoi_id", "nunique"),
            n_scenes=("scene_id", "count"),
            n_usable=("usable_for_post_only", "sum"),
            n_has_gra=("has_gra", "sum"),
            acq_year_min=("acq_year", "min"),
            acq_year_max=("acq_year", "max"),
            total_px=("total_px", "sum"),
            valid_px=("valid_px", "sum"),
            valid_burned_px=("valid_burned_px", "sum"),
            mean_cloud_shadow_pct=("cloud_shadow_pct", "mean"),
            lon_min=("lon_min", "min"),
            lat_min=("lat_min", "min"),
            lon_max=("lon_max", "max"),
            lat_max=("lat_max", "max"),
        )
        .reset_index()
    )
    ev_df["split_leaked_emsr"] = ev_df["emsr_id"].isin(leaked_emsrs)

    # Save manifests
    df.to_csv(META_DIR / "wildfires_cems_scene_manifest.csv", index=False)
    df.to_csv(RESULTS_DIR / "wildfires_cems_scene_manifest.csv", index=False)
    ev_df.to_csv(META_DIR / "wildfires_cems_event_manifest.csv", index=False)
    ev_df.to_csv(RESULTS_DIR / "wildfires_cems_event_manifest.csv", index=False)
    # Initialize split manifest (updated with terrain columns in Stage `terrain`)
    df.to_csv(META_DIR / "wildfires_cems_split_manifest.csv", index=False)
    df.to_csv(RESULTS_DIR / "wildfires_cems_split_manifest.csv", index=False)

    # Save train-only spectral normalization config
    mean_s = tr_sum_strict / max(tr_n_strict, 1)
    var_s = np.maximum((tr_sq_strict / max(tr_n_strict, 1)) - np.square(mean_s), 0.0)
    std_s = np.sqrt(var_s)

    mean_c1 = tr_sum_cm1 / max(tr_n_cm1, 1)
    var_c1 = np.maximum((tr_sq_cm1 / max(tr_n_cm1, 1)) - np.square(mean_c1), 0.0)
    std_c1 = np.sqrt(var_c1)

    norm_doc = {
        "wildfires_cems_s2_l2a_9band": {
            "computed_from_split": "train_only",
            "uses_val_or_test_pixels": False,
            "description": (
                "Wildfires-CEMS train-only canonical 9-band POST-FIRE S2 L2A reflectance stats "
                "(float32 unit reflectance, excluding CM!=0 cloud/smoke/shadow and all-zero/non-finite nodata)"
            ),
            "bands": list(CANONICAL_S2_9),
            "source_indices_from_12band": list(CEMS_TO_CANONICAL_9_INDICES),
            "reflectance_scale_factor": 1.0,
            "cloud_exclude_values": [1, 2, 3],
            "train_scenes_unique": len(seen_train_md5),
            "train_scenes_duplicate_skipped": dup_train_scenes,
            "valid_pixels": int(tr_n_strict),
            "mean": [round(float(x), 6) for x in mean_s],
            "std": [round(float(x), 6) for x in std_s],
            "observed_min": [round(float(x), 6) for x in tr_min_strict],
            "observed_max": [round(float(x), 6) for x in tr_max_strict],
            "pct_gt_1_0": [round(float(100.0 * x / max(tr_n_strict, 1)), 4) for x in tr_gt1_strict],
            "pct_lt_0_0": [round(float(100.0 * x / max(tr_n_strict, 1)), 4) for x in tr_lt0_strict],
            "invalid_fill_after_norm": 0.0,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        "comparison_only": {
            "cm_exclude_1_only_thick_clouds": {
                "computed_from_split": "train_only",
                "uses_val_or_test_pixels": False,
                "cloud_exclude_values": [1],
                "valid_pixels": int(tr_n_cm1),
                "mean": [round(float(x), 6) for x in mean_c1],
                "std": [round(float(x), 6) for x in std_c1],
            }
        },
    }
    SPEC_NORM_PATH.write_text(json.dumps(norm_doc, indent=2))

    # Build comprehensive JSON summary
    split_counts_scenes = df.groupby("orig_split")["scene_id"].count().to_dict()
    split_counts_usable = df.groupby("orig_split")["usable_for_post_only"].sum().astype(int).to_dict()
    split_counts_emsr = df.groupby("orig_split")["emsr_id"].nunique().to_dict()
    split_counts_aoi = df.groupby("orig_split")["aoi_id"].nunique().to_dict()
    split_counts_gra = df.groupby("orig_split")["has_gra"].sum().astype(int).to_dict()
    years = sorted(int(y) for y in df["acq_year"].dropna().unique())

    summary = {
        "total_scenes": int(len(df)),
        "usable_post_only_scenes": int(df["usable_for_post_only"].sum()),
        "total_emsr_events": int(df["emsr_id"].nunique()),
        "total_aois": int(df["aoi_id"].nunique()),
        "scenes_with_gra": int(df["has_gra"].sum()),
        "scenes_with_cm": int(df["has_cm"].sum()),
        "scenes_with_esa_lc": int(df["has_esa_lc"].sum()),
        "scenes_with_annual9_lc": int(df["has_annual9_lc"].sum()),
        "scenes_with_esri10_lc": int(df["has_esri10_lc"].sum()),
        "acquisition_years": years,
        "split_counts_scenes": {k: int(v) for k, v in split_counts_scenes.items()},
        "split_counts_usable": {k: int(v) for k, v in split_counts_usable.items()},
        "split_counts_emsr": {k: int(v) for k, v in split_counts_emsr.items()},
        "split_counts_aoi": {k: int(v) for k, v in split_counts_aoi.items()},
        "split_counts_gra": {k: int(v) for k, v in split_counts_gra.items()},
        "qc_flag_counts": {str(k): int(v) for k, v in df["qc_flag"].value_counts().to_dict().items()},
        "crs_counts": dict(crs_counter),
        "dtype_counts": dict(dtype_counter),
        "bandcount_counts": dict(bandcount_counter),
        "evalscript_variants": dict(evalscript_variants),
        "global_del_px": {str(k): int(v) for k, v in sorted(del_global.items())},
        "global_gra_px": {str(k): int(v) for k, v in sorted(gra_global.items())},
        "global_cm_px": {str(k): int(v) for k, v in sorted(cm_global.items())},
        "global_esa_lc_px": {str(k): int(v) for k, v in sorted(esa_global.items())},
        "total_gra_del_mismatch_px": int(df["gra_del_mismatch_px"].dropna().sum()),
        "total_nan_inf_px": int(df["nan_inf_px"].sum()) if "nan_inf_px" in df else 0,
        "total_all_zero_px": int(df["all_zero_px"].sum()) if "all_zero_px" in df else 0,
        "approx_res_x_m_median": round(float(df["approx_res_x_m"].median()), 3) if "approx_res_x_m" in df else None,
        "approx_res_y_m_median": round(float(df["approx_res_y_m"].median()), 3) if "approx_res_y_m" in df else None,
        "shape_h_min_med_max": [int(df["shape_h"].min()), int(df["shape_h"].median()), int(df["shape_h"].max())],
        "shape_w_min_med_max": [int(df["shape_w"].min()), int(df["shape_w"].median()), int(df["shape_w"].max())],
        "post_fire_indicator_nbr_by_del": {
            str(k): round(v[0] / max(v[1], 1), 5) if v[1] > 0 else None for k, v in nbr_del.items()
        },
        "post_fire_indicator_ndvi_by_del": {
            str(k): round(v[0] / max(v[1], 1), 5) if v[1] > 0 else None for k, v in ndvi_del.items()
        },
        "post_fire_indicator_nbr_by_gra": {
            str(k): {"mean": round(v[0] / v[1], 5), "pixels": v[1]} if v[1] > 0 else None for k, v in nbr_gra.items()
        },
        "post_fire_indicator_ndvi_by_gra": {
            str(k): {"mean": round(v[0] / v[1], 5), "pixels": v[1]} if v[1] > 0 else None for k, v in ndvi_gra.items()
        },
        "leaked_emsr_events_across_splits": leaked_emsrs,
        "cross_split_aoi_bbox_overlaps": cross_overlaps,
        "floga_overlap_pairs_count": int(len(floga_ov_df)),
        "floga_overlap_unique_cems_emsr": sorted(floga_ov_df["cems_emsr_id"].unique().tolist()) if len(floga_ov_df) else [],
        "floga_overlap_unique_floga_events": sorted(floga_ov_df["floga_event_id"].unique().tolist()) if len(floga_ov_df) else [],
        "floga_overlap_max_iou": round(float(floga_ov_df["bbox_iou"].max()), 6) if len(floga_ov_df) else 0.0,
        "floga_overlap_with_locked_test": (
            floga_ov_df[floga_ov_df["floga_split"] == "test"].to_dict("records") if len(floga_ov_df) else []
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "lon_min": round(float(df["lon_min"].min()), 4),
        "lat_min": round(float(df["lat_min"].min()), 4),
        "lon_max": round(float(df["lon_max"].max()), 4),
        "lat_max": round(float(df["lat_max"].max()), 4),
    }
    (RESULTS_DIR / "wildfires_cems_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[AUDIT DONE] {len(df)} scenes, {summary['total_emsr_events']} EMSR events, {summary['scenes_with_gra']} with GRA, "
          f"leaked EMSR={len(leaked_emsrs)}, FLOGA overlaps={len(floga_ov_df)}, elapsed={summary['elapsed_sec']}s", flush=True)


def _fetch_hybas_features_for_bbox(bounds_lonlat: Tuple[float, float, float, float], buffer_deg: float = 0.03) -> List[Dict]:
    """Fetch WWF/HydroSHEDS/v1/Basins/hybas_12 polygons intersecting a single AOI bbox."""
    import ee
    w, s, e, n = bounds_lonlat
    region = ee.Geometry.Rectangle([w - buffer_deg, s - buffer_deg, e + buffer_deg, n + buffer_deg])
    fc = ee.FeatureCollection(HYDRO_DATASET_ID).filterBounds(region)
    last_err = None
    for attempt in range(1, 5):
        try:
            # Fetch in single paginated call (AOI bboxes are small ~5-30 km -> typically 1-40 basins!)
            data = fc.getInfo()
            return data.get("features", [])
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"HydroBASINS fetch failed for {bounds_lonlat}: {last_err}")


def _write_int64_rasterized_hybas(
    features: List[Dict],
    dst_crs: str,
    dst_transform,
    height: int,
    width: int,
    out_ids_tif: Path,
    out_vm_tif: Path,
) -> Dict[str, Any]:
    """Rasterize HydroBASINS HYBAS_ID polygons losslessly as native int64 GeoTIFF."""
    from rasterio.warp import transform_geom

    if not features:
        ids_arr = np.zeros((height, width), dtype=np.int64)
        vm_arr = np.zeros((height, width), dtype=np.uint8)
    else:
        hybas_ids = sorted({int(f["properties"]["HYBAS_ID"]) for f in features if f.get("properties", {}).get("HYBAS_ID") is not None})
        id_to_local = {hid: idx + 1 for idx, hid in enumerate(hybas_ids)}  # uint32/int32-safe 1..K
        lut = np.zeros(len(hybas_ids) + 1, dtype=np.int64)
        for hid, loc in id_to_local.items():
            lut[loc] = hid

        shapes_local = []
        need_reproj = "4326" not in dst_crs
        for f in features:
            hid = f.get("properties", {}).get("HYBAS_ID")
            geom = f.get("geometry")
            if hid is None or geom is None:
                continue
            g = transform_geom("EPSG:4326", dst_crs, geom) if need_reproj else geom
            shapes_local.append((g, id_to_local[int(hid)]))

        if shapes_local:
            local_arr = rasterize(
                shapes_local,
                out_shape=(height, width),
                transform=dst_transform,
                fill=0,
                dtype="int32",
                all_touched=False,
            )
            ids_arr = lut[local_arr]
            vm_arr = (ids_arr > 0).astype(np.uint8)
        else:
            ids_arr = np.zeros((height, width), dtype=np.int64)
            vm_arr = np.zeros((height, width), dtype=np.uint8)

    profile_i = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "int64",
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": 0,
        "compress": "deflate",
        "predictor": 2,
    }
    with rasterio.open(out_ids_tif, "w", **profile_i) as dst:
        dst.write(ids_arr, 1)
        dst.set_band_description(1, "HYBAS_ID")

    profile_m = {**profile_i, "dtype": "uint8", "nodata": 0, "predictor": 1}
    with rasterio.open(out_vm_tif, "w", **profile_m) as dst:
        dst.write(vm_arr, 1)
        dst.set_band_description(1, "watershed_valid_mask")

    uniq = np.unique(ids_arr[ids_arr > 0])
    return {
        "watershed_valid_pct": round(float(100.0 * (vm_arr > 0).mean()), 3),
        "n_basins": int(len(uniq)),
        "hybas_id_min": int(uniq.min()) if len(uniq) else 0,
        "hybas_id_max": int(uniq.max()) if len(uniq) else 0,
    }


def run_terrain(gee_project: str, max_aois: Optional[int] = None) -> None:
    import ee

    ee.Initialize(project=gee_project)
    free_gib = shutil.disk_usage(V2_ROOT).free / (1024**3)
    if free_gib < MIN_FREE_GIB:
        raise SystemExit(f"Insufficient disk space: {free_gib:.2f} GiB < {MIN_FREE_GIB:.1f} GiB")

    manifest_csv = META_DIR / "wildfires_cems_scene_manifest.csv"
    df = pd.read_csv(manifest_csv)
    usable = df[df["usable_for_post_only"].astype(bool)].copy()

    TERRAIN_RAW_DIR.mkdir(parents=True, exist_ok=True)
    TERRAIN_ALIGNED_DIR.mkdir(parents=True, exist_ok=True)

    # Group by AOI (typically 1-5 nearby scenes per AOI) -> huge GEE efficiency!
    aois = sorted(usable["aoi_id"].unique().tolist())
    if max_aois is not None:
        aois = aois[:max_aois]
    print(f"[TERRAIN] Preparing DEM + HydroBASINS L12 for {len(aois)} AOIs ({len(usable)} usable scenes), free={free_gib:.1f} GiB", flush=True)

    t0 = time.time()
    n_ok_aoi = 0
    n_fail_aoi = 0

    for col in ("terrain_available", "terrain_rel_dir", "dem_valid_pct", "watershed_valid_pct", "n_basins",
                "elev_min_m", "elev_max_m", "slope_max_deg", "aspect_in_unit_range", "slope_crs", "terrain_error"):
        if col not in df.columns:
            df[col] = False if col in ("terrain_available", "aspect_in_unit_range") else None

    def _process_one_aoi(aoi_id: str) -> Tuple[str, bool, List[Tuple[int, Dict[str, Any]]], str]:
        sub = usable[usable["aoi_id"] == aoi_id]
        w = float(sub["lon_min"].min())
        s = float(sub["lat_min"].min())
        e = float(sub["lon_max"].max())
        n = float(sub["lat_max"].max())
        clon, clat = 0.5 * (w + e), 0.5 * (s + n)
        utm_crs = choose_utm_crs(clon, clat)
        raw_tif = TERRAIN_RAW_DIR / f"{aoi_id}_dem_30m_utm.tif"
        hybas_json = TERRAIN_RAW_DIR / f"{aoi_id}_hybas_l12.json"
        updates: List[Tuple[int, Dict[str, Any]]] = []
        try:
            # 1. Fetch/compute native 30 m UTM 5-band terrain GeoTIFF once per AOI
            if not (raw_tif.exists() and raw_tif.stat().st_size > 0):
                xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", utm_crs, w, s, e, n, densify_pts=21)
                sc = NATIVE_DEM_RES_M
                xmin_s = math.floor((xmin - RAW_BUFFER_M) / sc) * sc
                ymin_s = math.floor((ymin - RAW_BUFFER_M) / sc) * sc
                xmax_s = math.ceil((xmax + RAW_BUFFER_M) / sc) * sc
                ymax_s = math.ceil((ymax + RAW_BUFFER_M) / sc) * sc
                W = int(round((xmax_s - xmin_s) / sc))
                H = int(round((ymax_s - ymin_s) / sc))

                aoi_buf = ee.Geometry.Rectangle([w - 0.05, s - 0.05, e + 0.05, n + 0.05])
                dem_col = ee.ImageCollection(DEM_DATASET_ID).filterBounds(aoi_buf).select("DEM")
                elev_img = (
                    dem_col.mosaic()
                    .setDefaultProjection("EPSG:4326", scale=sc)
                    .reproject(utm_crs, scale=sc)
                    .rename("elevation")
                    .unmask(DEM_NODATA)
                    .toFloat()
                )
                nx = max(1, math.ceil(W / 1024))
                ny = max(1, math.ceil(H / 1024))
                elev_full = np.full((H, W), DEM_NODATA, dtype=np.float32)
                cw_b, ch_b = math.ceil(W / nx), math.ceil(H / ny)
                for iy in range(ny):
                    y0 = iy * ch_b
                    ch = min(ch_b, H - y0)
                    if ch <= 0:
                        continue
                    for ix in range(nx):
                        x0 = ix * cw_b
                        cw = min(cw_b, W - x0)
                        if cw <= 0:
                            continue
                        elev_full[y0 : y0 + ch, x0 : x0 + cw] = _fetch_elev_chunk(
                            elev_img, utm_crs, xmin_s, ymax_s, x0, y0, cw, ch, scale_m=sc
                        )

                ter5 = _compute_local_terrain_bands(elev_full, res_m=sc, tpi_radius_px=33)
                tmp_tif = raw_tif.with_suffix(".tmp.tif")
                profile = {
                    "driver": "GTiff",
                    "height": H,
                    "width": W,
                    "count": 5,
                    "dtype": "float32",
                    "crs": utm_crs,
                    "transform": from_origin(xmin_s, ymax_s, sc, sc),
                    "nodata": DEM_NODATA,
                    "compress": "deflate",
                    "predictor": 3,
                }
                with rasterio.open(tmp_tif, "w", **profile) as dst:
                    dst.write(ter5)
                    for bi, bn in enumerate(TERRAIN_BANDS, 1):
                        dst.set_band_description(bi, bn)
                tmp_tif.replace(raw_tif)

            # 2. Fetch HydroBASINS L12 polygons once per AOI
            if hybas_json.exists() and hybas_json.stat().st_size > 0:
                features = json.loads(hybas_json.read_text())
            else:
                features = _fetch_hybas_features_for_bbox((w, s, e, n), buffer_deg=0.03)
                tmp_j = hybas_json.with_suffix(".tmp.json")
                tmp_j.write_text(json.dumps(features))
                tmp_j.replace(hybas_json)

            # 3. Align continuous terrain (bilinear) & categorical HYBAS_ID (exact int64 rasterize)
            with rasterio.open(raw_tif) as rsrc:
                raw_data = rsrc.read()
                raw_crs = rsrc.crs
                raw_tr = rsrc.transform

            for row_idx in sub.index:
                sid = str(df.at[row_idx, "scene_id"])
                s2_p = PROJECT_ROOT / str(df.at[row_idx, "s2_rel_path"])
                out_dir = TERRAIN_ALIGNED_DIR / sid
                out_dir.mkdir(parents=True, exist_ok=True)
                ter_out = out_dir / "terrain_features.tif"
                ws_out = out_dir / "watershed_hybas_l12.tif"
                vm_out = out_dir / "watershed_valid_mask.tif"

                if ter_out.exists() and ws_out.exists() and vm_out.exists():
                    with rasterio.open(ter_out) as ts, rasterio.open(ws_out) as hs, rasterio.open(vm_out) as ms:
                        aligned_ter = ts.read()
                        ws_ids = hs.read(1)
                        ws_vm = ms.read(1)
                    uniq = np.unique(ws_ids[ws_ids > 0])
                    ws_stats = {
                        "watershed_valid_pct": round(float(100.0 * (ws_vm > 0).mean()), 3),
                        "n_basins": int(len(uniq)),
                    }
                else:
                    with rasterio.open(s2_p) as ssrc:
                        dst_h, dst_w = ssrc.height, ssrc.width
                        dst_crs = str(ssrc.crs)
                        dst_tr = ssrc.transform

                    aligned_ter = np.full((5, dst_h, dst_w), DEM_NODATA, dtype=np.float32)
                    for bi in range(5):
                        reproject(
                            source=raw_data[bi],
                            destination=aligned_ter[bi],
                            src_transform=raw_tr,
                            src_crs=raw_crs,
                            src_nodata=DEM_NODATA,
                            dst_transform=dst_tr,
                            dst_crs=dst_crs,
                            dst_nodata=DEM_NODATA,
                            resampling=Resampling.bilinear,
                        )
                    t_prof = {
                        "driver": "GTiff",
                        "height": dst_h,
                        "width": dst_w,
                        "count": 5,
                        "dtype": "float32",
                        "crs": dst_crs,
                        "transform": dst_tr,
                        "nodata": DEM_NODATA,
                        "compress": "deflate",
                        "predictor": 3,
                    }
                    with rasterio.open(ter_out, "w", **t_prof) as dst:
                        dst.write(aligned_ter)
                        for bi, bn in enumerate(TERRAIN_BANDS, 1):
                            dst.set_band_description(bi, bn)
                    ws_stats = _write_int64_rasterized_hybas(features, dst_crs, dst_tr, dst_h, dst_w, ws_out, vm_out)

                valid_t = np.all((aligned_ter != DEM_NODATA) & np.isfinite(aligned_ter), axis=0)
                rec: Dict[str, Any] = {
                    "terrain_available": bool(valid_t.any()),
                    "terrain_rel_dir": _rel(out_dir),
                    "dem_valid_pct": round(float(100.0 * valid_t.mean()), 3),
                    "watershed_valid_pct": ws_stats["watershed_valid_pct"],
                    "n_basins": ws_stats["n_basins"],
                    "slope_crs": utm_crs,
                    "terrain_error": "",
                }
                if valid_t.any():
                    rec["elev_min_m"] = round(float(aligned_ter[0][valid_t].min()), 2)
                    rec["elev_max_m"] = round(float(aligned_ter[0][valid_t].max()), 2)
                    rec["slope_max_deg"] = round(float(aligned_ter[1][valid_t].max()), 2)
                    rec["aspect_in_unit_range"] = bool(
                        (aligned_ter[2][valid_t].min() >= -1.0001)
                        and (aligned_ter[2][valid_t].max() <= 1.0001)
                        and (aligned_ter[3][valid_t].min() >= -1.0001)
                        and (aligned_ter[3][valid_t].max() <= 1.0001)
                    )
                updates.append((int(row_idx), rec))
            return aoi_id, True, updates, ""
        except Exception as exc:
            err_s = str(exc)[:300]
            for row_idx in sub.index:
                updates.append((int(row_idx), {"terrain_available": False, "terrain_error": err_s}))
            return aoi_id, False, updates, err_s

    import concurrent.futures
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_process_one_aoi, aid) for aid in aois]
        for fut in concurrent.futures.as_completed(futs):
            aoi_id, ok, updates, err_s = fut.result()
            for ridx, rec in updates:
                for k, v in rec.items():
                    df.at[ridx, k] = v
            if ok:
                n_ok_aoi += 1
            else:
                n_fail_aoi += 1
                print(f"  [WARN] AOI {aoi_id} failed: {err_s}", flush=True)
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(aois):
                print(f"  [TERRAIN] {done_cnt}/{len(aois)} AOIs done (ok={n_ok_aoi}, fail={n_fail_aoi}, {time.time() - t0:.1f}s)", flush=True)

    # Save updated split manifest
    df.to_csv(META_DIR / "wildfires_cems_split_manifest.csv", index=False)
    df.to_csv(RESULTS_DIR / "wildfires_cems_split_manifest.csv", index=False)

    # Compute TRAIN-ONLY land-only 5-band terrain normalization stats (excludes HYBAS_ID!)
    t_sum = np.zeros(5, dtype=np.float64)
    t_sq = np.zeros(5, dtype=np.float64)
    t_min = np.full(5, np.inf, dtype=np.float64)
    t_max = np.full(5, -np.inf, dtype=np.float64)
    t_n = 0
    tr_scenes_ter = 0
    tr_rows = df[(df["split"] == "train") & (df["terrain_available"].astype(bool))]
    for _, r in tr_rows.iterrows():
        tdir = PROJECT_ROOT / str(r["terrain_rel_dir"])
        with rasterio.open(tdir / "terrain_features.tif") as ts, rasterio.open(tdir / "watershed_valid_mask.tif") as ms:
            ter = ts.read()
            wvm = ms.read(1)
        land = np.all((ter != DEM_NODATA) & np.isfinite(ter), axis=0) & (wvm > 0)
        if not land.any():
            continue
        vals = ter[:, land].astype(np.float64)
        t_sum += vals.sum(axis=1)
        t_sq += np.square(vals).sum(axis=1)
        t_min = np.minimum(t_min, vals.min(axis=1))
        t_max = np.maximum(t_max, vals.max(axis=1))
        t_n += vals.shape[1]
        tr_scenes_ter += 1

    t_mean = t_sum / max(t_n, 1)
    t_std = np.sqrt(np.maximum((t_sq / max(t_n, 1)) - np.square(t_mean), 0.0))

    ter_norm = {
        "wildfires_cems_terrain_5band_land_only": {
            "computed_from_split": "train_only",
            "uses_val_or_test_pixels": False,
            "hybas_id_normalized": False,
            "aspect_in_unit_range": bool(t_min[2] >= -1.0001 and t_max[2] <= 1.0001 and t_min[3] >= -1.0001 and t_max[3] <= 1.0001) if t_n > 0 else False,
            "bands": list(TERRAIN_BANDS),
            "dem_source": DEM_DATASET_ID,
            "hydro_source": HYDRO_DATASET_ID,
            "native_dem_resolution_m": NATIVE_DEM_RES_M,
            "train_scenes": tr_scenes_ter,
            "valid_land_pixels": int(t_n),
            "mean": [round(float(x), 6) for x in t_mean],
            "std": [round(float(x), 6) for x in t_std],
            "observed_min": [round(float(x), 4) for x in t_min] if t_n > 0 else [],
            "observed_max": [round(float(x), 4) for x in t_max] if t_n > 0 else [],
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    }
    TER_NORM_PATH.write_text(json.dumps(ter_norm, indent=2))

    # Terrain summary JSON
    t_summary = {
        "aois_attempted": len(aois),
        "aois_ok": n_ok_aoi,
        "aois_failed": n_fail_aoi,
        "scenes_terrain_available": int(df["terrain_available"].astype(bool).sum()),
        "scenes_usable_total": int(df["usable_for_post_only"].astype(bool).sum()),
        "dem_valid_pct_median": round(float(df["dem_valid_pct"].dropna().median()), 3) if df["dem_valid_pct"].notna().any() else None,
        "watershed_valid_pct_median": round(float(df["watershed_valid_pct"].dropna().median()), 3) if df["watershed_valid_pct"].notna().any() else None,
        "total_basins_max_per_scene": int(df["n_basins"].dropna().max()) if df["n_basins"].notna().any() else 0,
        "elev_min_m": round(float(df["elev_min_m"].dropna().min()), 2) if df["elev_min_m"].notna().any() else None,
        "elev_max_m": round(float(df["elev_max_m"].dropna().max()), 2) if df["elev_max_m"].notna().any() else None,
        "slope_max_deg": round(float(df["slope_max_deg"].dropna().max()), 2) if df["slope_max_deg"].notna().any() else None,
        "aspect_all_in_unit_range": bool(df.loc[df["terrain_available"].astype(bool), "aspect_in_unit_range"].all()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "wildfires_cems_terrain_summary.json").write_text(json.dumps(t_summary, indent=2))
    print(f"[TERRAIN DONE] {t_summary}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "terrain"])
    p.add_argument("--gee-project", default="sonic-platform-458519-a6")
    p.add_argument("--max-aois", type=int, default=None)
    args = p.parse_args()
    if args.stage == "audit":
        run_audit()
    elif args.stage == "terrain":
        run_terrain(args.gee_project, max_aois=args.max_aois)


if __name__ == "__main__":
    main()
