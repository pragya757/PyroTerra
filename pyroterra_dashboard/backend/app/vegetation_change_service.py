"""Module 2: Multi-Temporal Vegetation Change Analysis & Sensor Adapters.

Strict scientific safeguards:
- Pure read-only access to source datasets under wildfire_project/.
- Never accesses locked CaBuAr test split.
- Sensor-specific band mapping, reflectance scaling & QA bitmask decoding:
    * sentinel2_l2a   (B02/B03/B04/B08 or B8A/B11/B12; optional SCL cloud/shadow mask)
    * landsat_8_9_l2  (SR_B2..SR_B7; GEE uint16 x10000 OR raw C2 L2; optional QA_PIXEL)
    * modis_mod09ga   (sur_refl_b01..b07; optional state_1km QA)
- NEVER calculates LST from Sentinel-2 (no thermal band).
- NEVER applies CaBuAr offset blindly to other sensors.
- Preserves negative reflectance values where scientifically valid.
- Reference burn masks are NEVER used to calculate indices; only for optional regional comparisons.
- Clearly qualifies NDVI increases as spectral greenness trends (NOT proven ecological recovery).
- Two-date runs are explicitly flagged as two-date vegetation-change assessments, NOT long-term recovery.
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform as rio_transform, transform_bounds
from rasterio.windows import from_bounds as win_from_bounds

from .config import OUTPUTS_DIR, PROJECT_ROOT, V2_ROOT
from .db import get_conn, get_project_detail, get_upload, get_veg_analysis, utc_now
from .geo_utils import sha256_file
from .schemas import VegAnalysisCreate, VegObservationInput, VegThresholds

VEG_OUT_DIR = OUTPUTS_DIR / "_vegetation_change"
VEG_OUT_DIR.mkdir(parents=True, exist_ok=True)
NODATA_F32 = -9999.0
NODATA_CLASS = 255

# ── Verified Sensor Adapters ──────────────────────────────────────────────────
SENSOR_ADAPTERS: Dict[str, Dict[str, Any]] = {
    "sentinel2_l2a": {
        "id": "sentinel2_l2a",
        "name": "Sentinel-2 L2A",
        "native_res_m": 20.0,
        "has_thermal_lst": False,
        "band_aliases": {
            "blue": ["B02", "B2"],
            "green": ["B03", "B3"],
            "red": ["B04", "B4"],
            "nir": ["B08", "B8", "B8A"],  # prefers B08; falls back explicitly to B8A
            "swir1": ["B11"],
            "swir2": ["B12"],
        },
        "qa_type": "s2_scl",
        "default_scale_note": "Product-specific: float32 as-is, GEE S2_SR_HARMONIZED uint16 × 0.0001, or raw PB>=N0400 (DN-1000)/10000.",
    },
    "landsat_8_9_l2": {
        "id": "landsat_8_9_l2",
        "name": "Landsat 8/9 C2 L2",
        "native_res_m": 30.0,
        "has_thermal_lst": True,
        "band_aliases": {
            "blue": ["SR_B2", "B2"],
            "green": ["SR_B3", "B3"],
            "red": ["SR_B4", "B4"],
            "nir": ["SR_B5", "B5"],
            "swir1": ["SR_B6", "B6"],
            "swir2": ["SR_B7", "B7"],
        },
        "qa_type": "landsat_qa_pixel",
        "default_scale_note": "GEE-exported uint16 × 0.0001 OR raw USGS C2 L2 (DN × 0.0000275 − 0.2). Never guessed blindly.",
    },
    "modis_mod09ga": {
        "id": "modis_mod09ga",
        "name": "MODIS MOD09GA (500 m)",
        "native_res_m": 500.0,
        "has_thermal_lst": False,
        "band_aliases": {
            "blue": ["SUR_REFL_B03", "B03", "B3"],
            "green": ["SUR_REFL_B04", "B04", "B4"],
            "red": ["SUR_REFL_B01", "B01", "B1"],
            "nir": ["SUR_REFL_B02", "B02", "B2"],
            "swir1": ["SUR_REFL_B06", "B06", "B6"],
            "swir2": ["SUR_REFL_B07", "B07", "B7"],
        },
        "qa_type": "modis_state_1km",
        "default_scale_note": "MOD09GA surface reflectance: scale factor 0.0001 (offset 0.0).",
    },
}

CHANGE_CLASSES = [
    {"code": 1, "key": "strong_decline", "label": "Strong vegetation decline", "rgba": [185, 28, 28, 225]},
    {"code": 2, "key": "moderate_decline", "label": "Moderate vegetation decline", "rgba": [249, 115, 22, 210]},
    {"code": 3, "key": "no_change", "label": "Little or no detectable change", "rgba": [148, 163, 184, 115]},
    {"code": 4, "key": "moderate_increase", "label": "Moderate greenness increase", "rgba": [132, 204, 22, 210]},
    {"code": 5, "key": "strong_increase", "label": "Strong greenness increase", "rgba": [21, 128, 61, 225]},
]

RECOVERY_CAVEAT = (
    "Scientific limitation: An increase in NDVI reflects increased spectral greenness only. "
    "It does not automatically prove ecological recovery, restored biodiversity, forest productivity, or biomass recovery."
)


# ── Verified Local Real Dataset Catalog (ZERO locked test data!) ──────────────
def _sim_root() -> Path:
    return PROJECT_ROOT / "datasets" / "similipal_gee"


def _cabuar_root() -> Path:
    return V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"


def build_local_catalog() -> List[Dict[str, Any]]:
    sr = _sim_root()
    cb = _cabuar_root()
    items: List[Dict[str, Any]] = []

    # 1. MODIS 4-date multi-temporal (Similipal 2021–2023, state_1km QA, MCD64A1 ref mask)
    m_paths = [
        ("2021-01-28", "pre_fire", "Pre-fire 2021 composite (Jan 28–Feb 08)", sr / "similipal_2021/modis/modis_pre_sr_500m.tif", sr / "similipal_2021/modis/modis_pre_qa_500m.tif"),
        ("2021-03-14", "early_post_fire", "Early post-fire 2021 (Mar 14–28)", sr / "similipal_2021/modis/modis_post_sr_500m.tif", sr / "similipal_2021/modis/modis_post_qa_500m.tif"),
        ("2023-01-20", "intermediate_post_fire", "Pre-2023 winter baseline (~2 yr post-2021)", sr / "similipal_2023/modis/modis_pre_sr_500m.tif", sr / "similipal_2023/modis/modis_pre_qa_500m.tif"),
        ("2023-03-09", "long_term_post_fire", "Post-fire 2023 season (2nd fire — NOT pure post-2021 recovery)", sr / "similipal_2023/modis/modis_post_sr_500m.tif", sr / "similipal_2023/modis/modis_post_qa_500m.tif"),
    ]
    if all(p.exists() for _, _, _, p, _ in m_paths):
        ref_m = sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif"
        items.append({
            "id": "similipal_modis_2021_2023",
            "name": "Similipal 2021–2023 — MODIS MOD09GA (4 dates)",
            "sensor": "modis_mod09ga",
            "native_res_m": 500,
            "crs": "EPSG:32645",
            "shape": [180, 171],
            "has_cloud_qa": True,
            "qa_description": "MODIS state_1km (excludes cloud_state!=0, shadow, cirrus, internal_cloud, snow)",
            "reference_burn_mask_path": str(ref_m) if ref_m.exists() else None,
            "reference_burn_mask_label": "MCD64A1 2021-03 BurnDate (500 m, regional comparison only)",
            "observations": [
                {"date": d, "stage": st, "label": lbl, "path": str(p), "qa_path": str(qp) if qp.exists() else None, "reflectance_mode": "uint16_x10000"}
                for d, st, lbl, p, qp in m_paths
            ],
            "notes": "Verified 4-date multi-temporal series across 2021 & 2023 Similipal fire seasons (clear-sky median composites).",
        })

    # 2. CaBuAr Harmonized V1 VALIDATION sample (c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2 — NEVER test!)
    cb_pre = cb / "pre_fire/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    cb_post = cb / "post_fire/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    cb_msk = cb / "masks/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    if cb_pre.exists() and cb_post.exists():
        items.append({
            "id": "cabuar_val_c90b185b_2",
            "name": "CaBuAr Harmonized V1 (val) — Sentinel-2 L2A (2 dates)",
            "sensor": "sentinel2_l2a",
            "native_res_m": 20,
            "crs": "EPSG:32611",
            "shape": [512, 512],
            "has_cloud_qa": False,
            "qa_description": "Unavailable (CaBuAr provides no SCL/cloud mask)",
            "reference_burn_mask_path": str(cb_msk) if cb_msk.exists() else None,
            "reference_burn_mask_label": "CaBuAr val burn mask (regional comparison only)",
            "observations": [
                {"date": "2020-01-14", "stage": "pre_fire", "label": "Pre-fire N0213 (val sample)", "path": str(cb_pre), "qa_path": None, "reflectance_mode": "float_reflectance"},
                {"date": "2021-01-21", "stage": "early_post_fire", "label": "Post-fire N0214 (val sample)", "path": str(cb_post), "qa_path": None, "reflectance_mode": "float_reflectance"},
            ],
            "notes": "Two-date assessment ONLY (val split). Uses B8A as NIR (B08 absent). Cloud/shadow QA unavailable.",
        })

    # 3. Landsat 8/9 C2 L2 (Similipal 2021–2023, 30 m, QA_PIXEL!)
    l_paths = [
        ("2021-02-02", "pre_fire", "Pre-fire L8 2021-02-02", sr / "similipal_2021/landsat8/l8_pre_sr_30m.tif", sr / "similipal_2021/landsat8/l8_pre_qa_30m.tif"),
        ("2021-03-22", "early_post_fire", "Post-fire L8 2021-03-22/15", sr / "similipal_2021/landsat8/l8_post_sr_30m.tif", sr / "similipal_2021/landsat8/l8_post_qa_30m.tif"),
        ("2023-01-23", "intermediate_post_fire", "Pre-2023 winter L8/9 2023-01-23/24", sr / "similipal_2023/landsat89/l89_pre_sr_30m.tif", sr / "similipal_2023/landsat89/l89_pre_qa_30m.tif"),
        ("2023-03-12", "long_term_post_fire", "Post-fire 2023 season L8/9 (2nd fire — NOT pure post-2021 recovery)", sr / "similipal_2023/landsat89/l89_post_sr_30m.tif", sr / "similipal_2023/landsat89/l89_post_qa_30m.tif"),
    ]
    if all(p.exists() for _, _, _, p, _ in l_paths):
        items.append({
            "id": "similipal_landsat_2021_2023",
            "name": "Similipal 2021–2023 — Landsat 8/9 C2 L2 (4 dates, 30 m)",
            "sensor": "landsat_8_9_l2",
            "native_res_m": 30,
            "crs": "EPSG:32645",
            "shape": [3000, 2850],
            "has_cloud_qa": True,
            "qa_description": "Landsat QA_PIXEL bitmask (bits 0-5: fill, dilated cloud, cirrus, cloud, shadow, snow)",
            "reference_burn_mask_path": None,
            "reference_burn_mask_label": None,
            "observations": [
                {"date": d, "stage": st, "label": lbl, "path": str(p), "qa_path": str(qp) if qp.exists() else None, "reflectance_mode": "uint16_x10000"}
                for d, st, lbl, p, qp in l_paths
            ],
            "notes": "GEE-exported uint16 × 10,000 surface reflectance (NOT raw USGS C2 L2 DN). Supports optional bbox clipping for fast local processing.",
        })

    # 4. Sentinel-2 L2A (Similipal 2021 & 2023 separate events + 4-date combined!)
    s2_paths = [
        ("2021-02-06", "pre_fire", "Pre-fire S2 2021-02-06", sr / "similipal_2021/sentinel2/s2_pre_sr_20m.tif", sr / "similipal_2021/sentinel2/s2_pre_scl_20m.tif"),
        ("2021-03-28", "early_post_fire", "Post-fire S2 2021-03-28", sr / "similipal_2021/sentinel2/s2_post_sr_20m.tif", sr / "similipal_2021/sentinel2/s2_post_scl_20m.tif"),
        ("2023-01-27", "intermediate_post_fire", "Pre-2023 winter S2 2023-01-27", sr / "similipal_2023/sentinel2/s2_pre_sr_20m.tif", sr / "similipal_2023/sentinel2/s2_pre_scl_20m.tif"),
        ("2023-03-13", "long_term_post_fire", "Post-fire 2023 season S2 (2nd fire — NOT pure post-2021 recovery)", sr / "similipal_2023/sentinel2/s2_post_sr_20m.tif", sr / "similipal_2023/sentinel2/s2_post_scl_20m.tif"),
    ]
    if all(p.exists() for _, _, _, p, _ in s2_paths):
        items.append({
            "id": "similipal_s2_2021_event",
            "name": "Similipal 2021 Fire Event — Sentinel-2 L2A (2 dates, 20 m)",
            "sensor": "sentinel2_l2a",
            "native_res_m": 20,
            "crs": "EPSG:32645",
            "shape": [4500, 4275],
            "has_cloud_qa": True,
            "qa_description": "Sentinel-2 SCL mask (excludes 0,1,3,8,9,10,11)",
            "reference_burn_mask_path": None,
            "reference_burn_mask_label": None,
            "observations": [
                {"date": d, "stage": st, "label": lbl, "path": str(p), "qa_path": str(qp) if qp.exists() else None, "reflectance_mode": "uint16_x10000"}
                for d, st, lbl, p, qp in s2_paths[:2]
            ],
            "notes": "Single-event 50-day immediate 2021 fire-season comparison (2021-02-06 → 2021-03-28).",
        })
        items.append({
            "id": "similipal_s2_2023_event",
            "name": "Similipal 2023 Fire Event — Sentinel-2 L2A (2 dates, 20 m)",
            "sensor": "sentinel2_l2a",
            "native_res_m": 20,
            "crs": "EPSG:32645",
            "shape": [4500, 4275],
            "has_cloud_qa": True,
            "qa_description": "Sentinel-2 SCL mask (excludes 0,1,3,8,9,10,11)",
            "reference_burn_mask_path": None,
            "reference_burn_mask_label": None,
            "observations": [
                {"date": d, "stage": st, "label": lbl, "path": str(p), "qa_path": str(qp) if qp.exists() else None, "reflectance_mode": "uint16_x10000"}
                for d, st, lbl, p, qp in [(s2_paths[2][0], "pre_fire", "Pre-fire S2 2023-01-27", s2_paths[2][3], s2_paths[2][4]),
                                          (s2_paths[3][0], "early_post_fire", "Post-fire S2 2023-03-13", s2_paths[3][3], s2_paths[3][4])]
            ],
            "notes": "Single-event 45-day immediate 2023 fire-season comparison (2023-01-27 → 2023-03-13).",
        })
        items.append({
            "id": "similipal_s2_2021_2023",
            "name": "Similipal 2021–2023 (2 Fire Seasons!) — Sentinel-2 L2A (4 dates, 20 m)",
            "sensor": "sentinel2_l2a",
            "native_res_m": 20,
            "crs": "EPSG:32645",
            "shape": [4500, 4275],
            "has_cloud_qa": True,
            "qa_description": "Sentinel-2 SCL mask (excludes 0,1,3,8,9,10,11)",
            "reference_burn_mask_path": None,
            "reference_burn_mask_label": None,
            "observations": [
                {"date": d, "stage": st, "label": lbl, "path": str(p), "qa_path": str(qp) if qp.exists() else None, "reflectance_mode": "uint16_x10000"}
                for d, st, lbl, p, qp in s2_paths
            ],
            "notes": "Full 4500×4275 scenes; default core preview window recommended or full clip bbox via study area.",
        })
    return items


# ── Pure-NumPy Formula Helpers (independent & exact) ──────────────────────────
def normalized_diff(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (a - b) / (a + b) safely in float32 without arbitrary clipping."""
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    denom = af + bf
    ok = valid & np.isfinite(af) & np.isfinite(bf) & (np.abs(denom) > 1e-8)
    out = np.full(a.shape, np.nan, dtype=np.float32)
    out[ok] = ((af[ok] - bf[ok]) / denom[ok]).astype(np.float32)
    return out, ok


def decode_qa_mask(qa_arr: np.ndarray, qa_type: str) -> Tuple[np.ndarray, str]:
    """Return boolean clear-sky mask and human-readable QA rule description."""
    if qa_type == "s2_scl":
        # Mask: 0=no data, 1=saturated/defective, 3=cloud shadow, 8=cloud med, 9=cloud high, 10=thin cirrus, 11=snow/ice
        bad = np.isin(qa_arr, [0, 1, 3, 8, 9, 10, 11])
        return ~bad, "S2 SCL clear mask (excluded classes: 0,1,3,8,9,10,11)"
    if qa_type == "landsat_qa_pixel":
        # Bits: 0=fill, 1=dilated cloud, 2=cirrus, 3=cloud, 4=cloud shadow, 5=snow
        bad_bits = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
        bad = (qa_arr.astype(np.uint32) & bad_bits) != 0
        return ~bad, "Landsat QA_PIXEL bitmask (excluded bits 0=fill, 1=dilated, 2=cirrus, 3=cloud, 4=shadow, 5=snow)"
    if qa_type == "modis_state_1km":
        # Bits 0-1: cloud state (!=0), Bit 2: shadow, Bits 8-9: cirrus, Bit 10: internal cloud, Bit 12: snow/ice
        q = qa_arr.astype(np.uint32)
        bad = (
            ((q & 0b11) != 0)
            | (((q >> 2) & 0b1) != 0)
            | (((q >> 8) & 0b11) != 0)
            | (((q >> 10) & 0b1) != 0)
            | (((q >> 12) & 0b1) != 0)
        )
        return ~bad, "MODIS state_1km QA (excluded cloud_state!=0, shadow b2, cirrus b8-9, internal_cloud b10, snow b12)"
    return np.ones_like(qa_arr, dtype=bool), "Unknown QA type (no cloud masking applied)"


def _scale_reflectance(raw: np.ndarray, mode: str, nodata: Optional[float]) -> Tuple[np.ndarray, np.ndarray, str]:
    raw_f = raw.astype(np.float64)
    valid = np.all(np.isfinite(raw_f), axis=0)
    if nodata is not None and np.isfinite(nodata):
        valid &= ~np.any(raw == nodata, axis=0)
    eff = mode
    if eff == "auto":
        eff = "float_reflectance" if np.issubdtype(raw.dtype, np.floating) else "uint16_x10000"
    if eff == "uint16_x10000":
        valid &= ~np.any(raw == 65535, axis=0)
        arr = (raw_f * 0.0001).astype(np.float32)
        note = "DN × 0.0001 (offset 0.0)"
    elif eff == "int16_x10000":
        valid &= ~np.any(raw == -28672, axis=0) & ~np.any(raw == -32768, axis=0)
        arr = (raw_f * 0.0001).astype(np.float32)
        note = "int16 DN × 0.0001 (negative reflectance preserved)"
    elif eff == "s2_pb0400_0500_offset":
        valid &= ~np.all(raw == 0, axis=0) & ~np.any(raw == 65535, axis=0)
        arr = ((raw_f - 1000.0) * 0.0001).astype(np.float32)
        note = "(DN − 1000) × 0.0001 (ESA PB>=N0400 offset)"
    elif eff == "landsat_c2_l2_raw":
        valid &= ~np.all(raw == 0, axis=0) & ~np.any(raw == 65535, axis=0)
        arr = (raw_f * 0.0000275 - 0.2).astype(np.float32)
        note = "DN × 0.0000275 − 0.2 (USGS Landsat C2 L2; negative values preserved)"
    else:
        arr = raw.astype(np.float32)
        note = "float32 surface reflectance as stored (negative values preserved)"
    return arr, valid, note


def _load_observation(
    obs: VegObservationInput,
    sensor_id: str,
    apply_cloud_mask: bool,
    clip_bbox_wgs84: Optional[List[float]],
    ref_grid: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    adapter = SENSOR_ADAPTERS[sensor_id]
    path = Path(obs.path) if obs.path else None
    if obs.upload_id:
        u = get_upload(obs.upload_id)
        if not u:
            raise ValueError(f"Upload '{obs.upload_id}' not found.")
        path = Path(u["stored_path"])
    if not path or not path.exists():
        raise ValueError(f"Observation file missing: {path}")

    ops: List[str] = []
    warnings: List[str] = []
    qa_applied = False
    qa_note = "Cloud/shadow QA unavailable — no cloud masking performed."
    cloud_masked_px = 0

    if path.suffix.lower() == ".npz":
        # CaBuAr harmonized v1 NPZ path (recover CRS/transform from metadata!)
        from .npz_adapters import _recover_cabuar_geo
        geo = _recover_cabuar_geo(path.name)
        if not geo.get("georef_recovered"):
            raise ValueError(f"NPZ '{path.name}' lacks recoverable CRS/transform.")
        with np.load(path, allow_pickle=False) as z:
            raw = z["image"].astype(np.float32)
            vm = z["valid_mask"].astype(bool)
        if raw.shape[0] != 9:
            raise ValueError(f"Expected 9-band CaBuAr NPZ, got {raw.shape[0]} bands.")
        bnames = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
        crs = CRS.from_user_input(geo["crs"])
        tf_l = geo["transform"]
        tf = Affine(tf_l[0], tf_l[1], tf_l[2], tf_l[3], tf_l[4], tf_l[5])
        nodata = None
        arr, sc_valid, scale_note = _scale_reflectance(raw, obs.reflectance_mode, nodata)
        valid = sc_valid & vm
        warnings.append("Cloud/shadow QA mask unavailable for CaBuAr NPZ; no cloud masking applied.")
    else:
        with rasterio.open(path) as src:
            if not src.crs or src.transform.is_identity:
                raise ValueError(f"Image '{path.name}' is not georeferenced (missing CRS/transform).")
            bnames = [str(d).upper().strip() if d else f"BAND_{i+1}" for i, d in enumerate(src.descriptions)]
            crs = src.crs
            nodata = src.nodata
            win = None
            if clip_bbox_wgs84 and len(clip_bbox_wgs84) == 4:
                bx = transform_bounds("EPSG:4326", crs, *clip_bbox_wgs84, densify_pts=21)
                win = win_from_bounds(*bx, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                if win.width < 1 or win.height < 1:
                    raise ValueError(f"Clip bbox does not intersect '{path.name}'.")
                raw = src.read(window=win)
                tf = src.window_transform(win)
                ops.append(f"clipped_to_bbox({int(win.width)}x{int(win.height)})")
            else:
                raw = src.read()
                tf = src.transform
        arr, valid, scale_note = _scale_reflectance(raw, obs.reflectance_mode, nodata)
        # Optional QA cloud/shadow masking
        if apply_cloud_mask and obs.qa_path and Path(obs.qa_path).exists():
            with rasterio.open(obs.qa_path) as sqa:
                if clip_bbox_wgs84 and len(clip_bbox_wgs84) == 4:
                    bx = transform_bounds("EPSG:4326", sqa.crs, *clip_bbox_wgs84, densify_pts=21)
                    qwin = win_from_bounds(*bx, transform=sqa.transform).round_offsets().round_lengths()
                    qwin = qwin.intersection(rasterio.windows.Window(0, 0, sqa.width, sqa.height))
                    qa_arr = sqa.read(1, window=qwin)
                else:
                    qa_arr = sqa.read(1)
            if qa_arr.shape == valid.shape:
                clear, qa_note = decode_qa_mask(qa_arr, adapter["qa_type"])
                cloud_masked_px = int((valid & (~clear)).sum())
                valid &= clear
                qa_applied = True
                ops.append(f"cloud_mask({adapter['qa_type']}, masked={cloud_masked_px})")
            else:
                warnings.append("QA raster dimensions did not match imagery; cloud masking skipped.")
        elif apply_cloud_mask:
            warnings.append("No cloud/shadow QA raster supplied — cloud masking NOT performed.")

    # Map required optical bands strictly by name
    mapped: Dict[str, np.ndarray] = {}
    band_used: Dict[str, str] = {}
    for role in ("blue", "green", "red", "nir", "swir1", "swir2"):
        found = None
        for alias in adapter["band_aliases"][role]:
            if alias in bnames:
                found = alias
                break
        if found is None:
            if role in ("blue", "green"):
                continue  # optional for RGB preview
            raise ValueError(f"Missing required '{role}' band for {adapter['name']} in {path.name} (found: {bnames}).")
        idx = bnames.index(found)
        mapped[role] = arr[idx]
        band_used[role] = found
    if sensor_id == "sentinel2_l2a" and band_used.get("nir") == "B8A":
        warnings.append("Sentinel-2 B08 absent; using narrow-NIR B8A (recorded in metadata).")

    # Reproject/align to reference grid ONLY if needed
    h, w = mapped["red"].shape
    if ref_grid is not None:
        same_crs = crs == ref_grid["crs"]
        same_shape = (h, w) == (ref_grid["height"], ref_grid["width"])
        same_tf = all(abs(a - b) < 1e-6 for a, b in zip(tf[:6], ref_grid["transform"][:6]))
        if not (same_crs and same_shape and same_tf):
            ops.append(f"reprojected_aligned(to {ref_grid['crs'].to_string()} {ref_grid['width']}x{ref_grid['height']})")
            warnings.append("Resampled to match pre-fire pixel grid (does NOT increase native spatial resolution).")
            dst_h, dst_w = ref_grid["height"], ref_grid["width"]
            new_mapped = {}
            for k, band in mapped.items():
                dst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
                reproject(
                    source=np.where(valid, band, np.nan), destination=dst,
                    src_transform=tf, src_crs=crs,
                    dst_transform=ref_grid["transform"], dst_crs=ref_grid["crs"],
                    src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear,
                )
                new_mapped[k] = dst
            dst_v = np.zeros((dst_h, dst_w), dtype=np.uint8)
            reproject(
                source=valid.astype(np.uint8), destination=dst_v,
                src_transform=tf, src_crs=crs,
                dst_transform=ref_grid["transform"], dst_crs=ref_grid["crs"],
                resampling=Resampling.nearest,
            )
            mapped = new_mapped
            valid = (dst_v == 1) & np.all(np.isfinite(np.stack(list(mapped.values()))), axis=0)
            crs = ref_grid["crs"]
            tf = ref_grid["transform"]
            h, w = dst_h, dst_w

    bounds_nat = [float(min(tf.c, tf.c + w * tf.a)), float(min(tf.f, tf.f + h * tf.e)),
                  float(max(tf.c, tf.c + w * tf.a)), float(max(tf.f, tf.f + h * tf.e))]
    return {
        "date": obs.date,
        "stage": obs.stage,
        "label": obs.label or f"{obs.stage} ({obs.date})",
        "path": str(path),
        "filename": path.name,
        "sha256": sha256_file(path),
        "sensor": sensor_id,
        "native_res_m": adapter["native_res_m"],
        "bands": mapped,
        "band_used": band_used,
        "valid": valid,
        "crs": crs,
        "transform": tf,
        "height": h,
        "width": w,
        "res": (abs(float(tf.a)), abs(float(tf.e))),
        "bounds_native": bounds_nat,
        "scale_note": scale_note,
        "qa_applied": qa_applied,
        "qa_note": qa_note,
        "cloud_masked_px": cloud_masked_px,
        "operations": ops,
        "warnings": warnings,
    }


def _write_f32_tif(path: Path, arr: np.ndarray, crs: CRS, tf: Affine) -> None:
    h, w = arr.shape
    out = np.where(np.isfinite(arr), arr, NODATA_F32).astype(np.float32)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
        crs=crs, transform=tf, nodata=NODATA_F32, compress="lzw",
    ) as dst:
        dst.write(out, 1)


def _write_u8_tif(path: Path, arr: np.ndarray, crs: CRS, tf: Affine) -> None:
    h, w = arr.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8",
        crs=crs, transform=tf, nodata=NODATA_CLASS, compress="lzw",
    ) as dst:
        dst.write(arr.astype(np.uint8), 1)


def _save_rgb_preview(bands: Dict[str, np.ndarray], valid: np.ndarray, out_png: Path) -> None:
    h, w = valid.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    keys = ["red", "green", "blue"] if all(k in bands for k in ("red", "green", "blue")) else ["nir", "red", "swir1"]
    rgb = np.zeros((oh, ow, 3), dtype=np.uint8)
    vm = np.array(Image.fromarray((valid.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    for c, k in enumerate(keys):
        b = np.array(Image.fromarray(bands[k].astype(np.float32)).resize((ow, oh), Image.BILINEAR))
        vals = b[vm & np.isfinite(b)]
        if vals.size > 0:
            lo, hi = np.percentile(vals, [2, 98])
            if hi > lo:
                rgb[:, :, c] = np.clip((b - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    alpha = np.where(vm, 255, 0).astype(np.uint8)
    Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(out_png, format="PNG")


def _ramp_color(val: np.ndarray, stops: List[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    """Linearly interpolate RGB color ramp over normalized [0, 1] array."""
    v = np.clip(val, 0.0, 1.0)
    rgb = np.zeros((*v.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        x0, c0 = stops[i]
        x1, c1 = stops[i + 1]
        m = (v >= x0) & (v <= x1)
        t = (v[m] - x0) / max(x1 - x0, 1e-6)
        for ch in range(3):
            rgb[m, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _save_scalar_overlay(arr: np.ndarray, valid: np.ndarray, out_png: Path, vmin: float, vmax: float, palette: str) -> None:
    h, w = arr.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    a = np.array(Image.fromarray(np.where(np.isfinite(arr), arr, vmin).astype(np.float32)).resize((ow, oh), Image.NEAREST))
    vm = np.array(Image.fromarray((valid & np.isfinite(arr)).astype(np.uint8) * 255).resize((ow, oh), Image.NEAREST)) > 127
    norm = (a - vmin) / max(vmax - vmin, 1e-6)
    if palette == "ndvi":
        stops = [(0.0, (92, 48, 30)), (0.35, (194, 178, 128)), (0.65, (101, 163, 13)), (1.0, (20, 83, 45))]
    elif palette == "diff_div":
        stops = [(0.0, (185, 28, 28)), (0.35, (249, 115, 22)), (0.5, (226, 232, 240)), (0.65, (132, 204, 22)), (1.0, (21, 128, 61))]
    else:  # dnbr_burn (low/negative green, high positive red/orange)
        stops = [(0.0, (21, 128, 61)), (0.38, (226, 232, 240)), (0.6, (251, 146, 60)), (1.0, (153, 27, 27))]
    rgb = _ramp_color(norm, stops)
    alpha = np.where(vm, 220, 0).astype(np.uint8)
    Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(out_png, format="PNG")


def _save_class_overlay(cls_arr: np.ndarray, out_png: Path) -> None:
    h, w = cls_arr.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    c = np.array(Image.fromarray(cls_arr.astype(np.uint8)).resize((ow, oh), Image.NEAREST))
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    for spec in CHANGE_CLASSES:
        rgba[c == spec["code"]] = spec["rgba"]
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")


def _arr_stats(arr: np.ndarray, mask: np.ndarray) -> Dict[str, Optional[float]]:
    v = arr[mask & np.isfinite(arr)]
    if v.size == 0:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, "valid_px": 0}
    return {
        "mean": round(float(np.mean(v)), 5),
        "median": round(float(np.median(v)), 5),
        "std": round(float(np.std(v)), 5),
        "min": round(float(np.min(v)), 5),
        "max": round(float(np.max(v)), 5),
        "valid_px": int(v.size),
    }


def _load_optional_burn_mask(path_str: Optional[str], upload_id: Optional[str], target_crs: CRS, target_tf: Affine, h: int, w: int) -> Tuple[Optional[np.ndarray], Optional[str]]:
    p = Path(path_str) if path_str else None
    if upload_id:
        u = get_upload(upload_id)
        p = Path(u["stored_path"]) if u else None
    if not p or not p.exists():
        return None, None
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            key = "mask" if "mask" in z.files else ("label" if "label" in z.files else z.files[0])
            arr = z[key].squeeze()
        if arr.shape != (h, w):
            return None, None
        return (arr == 1), p.name
    with rasterio.open(p) as src:
        raw = src.read(1)
        is_mcd = "BurnDate" in [str(d) for d in src.descriptions]
        burned = ((raw > 0) & (raw <= 366)).astype(np.uint8) if is_mcd else (raw == 1).astype(np.uint8)
        if src.crs == target_crs and src.height == h and src.width == w and all(abs(a - b) < 1e-6 for a, b in zip(src.transform[:6], target_tf[:6])):
            return burned == 1, p.name
        dst = np.zeros((h, w), dtype=np.uint8)
        reproject(source=burned, destination=dst, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=target_tf, dst_crs=target_crs, resampling=Resampling.nearest)
        return dst == 1, p.name


def _generate_pdf_report(summary: Dict[str, Any], out_dir: Path, pdf_path: Path) -> None:
    """Zero-dependency real PDF report rendered cleanly with Pillow."""
    W, H = 1240, 1754  # A4 @ 150 dpi
    img = Image.new("RGB", (W, H), (14, 21, 18))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    from .brand_assets import paste_pyroterra_logo

    y = 50
    draw.rectangle([40, 36, W - 40, 128], fill=(22, 34, 28), outline=(255, 106, 26), width=2)
    logo_w = paste_pyroterra_logo(img, (58, 49), size_px=66)
    tx = 58 + logo_w + 18 if logo_w else 64
    draw.text((tx, 54), "PYROTERRA — MULTI-TEMPORAL VEGETATION CHANGE REPORT", fill=(255, 180, 120), font=font)
    draw.text((tx, 78), f"Analysis: {summary['name']}  |  ID: {summary['id']}  |  Sensor: {summary['sensor_name']}", fill=(240, 244, 241), font=font)
    draw.text((tx, 100), f"Mode: {summary['assessment_type']}  |  CRS: {summary['grid']['crs']}  |  Dates: {len(summary['timeline'])}", fill=(170, 190, 178), font=font)
    y = 152

    lines = [
        f"Formulas: NDVI=(NIR-Red)/(NIR+Red) | NDMI=(NIR-SWIR1)/(NIR+SWIR1) | NBR=(NIR-SWIR2)/(NIR+SWIR2)",
        f"Diffs: dNDVI = NDVI_post - NDVI_pre | dNDMI = NDMI_post - NDMI_pre | dNBR = NBR_pre - NBR_post",
        f"Cloud Masking: {summary['cloud_mask_summary']}",
        f"Common Valid Pixels: {summary['grid']['common_valid_pixels']:,} ({summary['grid']['valid_coverage_pct']:.2f}%)",
        "",
        "CHRONOLOGICAL TIMELINE SUMMARY:",
    ]
    for row in summary["timeline"]:
        lines.append(
            f"  {row['date']} [{row['stage']}]: NDVI mean={row['ndvi']['mean']} med={row['ndvi']['median']} | "
            f"NDMI mean={row['ndmi']['mean']} | NBR mean={row['nbr']['mean']} | valid={row['valid_px']:,}"
        )
    lines.append("")
    lines.append(f"CHANGE SUMMARY (pre -> latest post): dNDVI mean={summary['diffs']['dndvi']['mean']} | dNDMI mean={summary['diffs']['dndmi']['mean']} | dNBR mean={summary['diffs']['dnbr']['mean']}")
    lines.append(f"RECOVERY INDICATOR: {summary['recovery']['label']} — {summary['recovery']['caveat']}")
    for ln in lines:
        draw.text((54, y), ln[:140], fill=(225, 234, 228), font=font)
        y += 22

    # Embed 2x2 thumbnails if present
    y += 24
    thumbs = [
        ("Pre-fire RGB", out_dir / "pre_rgb.png"),
        ("Latest Post-fire RGB", out_dir / "post_rgb.png"),
        ("dNDVI (Post - Pre)", out_dir / "dndvi_overlay.png"),
        ("Change Classes", out_dir / "change_class_overlay.png"),
    ]
    tw, th = 540, 420
    for idx, (cap, tp) in enumerate(thumbs):
        px = 54 + (idx % 2) * (tw + 48)
        py = y + (idx // 2) * (th + 56)
        draw.rectangle([px - 4, py - 24, px + tw + 4, py + th + 4], fill=(20, 29, 25), outline=(60, 82, 70))
        draw.text((px + 6, py - 18), cap, fill=(255, 210, 170), font=font)
        if tp.exists():
            im_t = Image.open(tp).convert("RGBA")
            im_t.thumbnail((tw, th))
            bg = Image.new("RGB", im_t.size, (14, 21, 18))
            bg.paste(im_t, mask=im_t.split()[3])
            img.paste(bg, (px + (tw - bg.width) // 2, py + (th - bg.height) // 2))

    img.save(pdf_path, "PDF", resolution=150.0)


def run_vegetation_analysis(req: VegAnalysisCreate) -> Dict[str, Any]:
    t0 = time.time()
    aid = f"veg_{uuid.uuid4().hex[:10]}"
    out_dir = VEG_OUT_DIR / aid
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve observations from catalog dataset OR custom uploads/paths
    sensor = req.sensor
    pre_obs = req.pre_observation
    post_obs_list = list(req.post_observations)
    ref_mask_path = req.reference_burn_mask_path
    ref_mask_uid = req.reference_burn_mask_upload_id
    clip_bbox = req.clip_bbox_wgs84

    if req.catalog_dataset_id:
        cat = {c["id"]: c for c in build_local_catalog()}
        if req.catalog_dataset_id not in cat:
            raise ValueError(f"Unknown catalog dataset: {req.catalog_dataset_id}")
        ds = cat[req.catalog_dataset_id]
        sensor = ds["sensor"]
        obs_all = [VegObservationInput(**o) for o in ds["observations"]]
        if req.selected_dates:
            sel = set(req.selected_dates)
            obs_all = [o for o in obs_all if o.date in sel]
        obs_all.sort(key=lambda o: o.date)
        if len(obs_all) < 2:
            raise ValueError("Select at least 2 observation dates (1 pre-fire + ≥1 post-fire).")
        pre_obs = obs_all[0]
        post_obs_list = obs_all[1:]
        if not ref_mask_path and not ref_mask_uid:
            ref_mask_path = ds.get("reference_burn_mask_path")
        # Default safe core clip for huge 4500x4275 S2 scenes if user gave no bbox
        if ds["id"].startswith("similipal_s2_") and not clip_bbox:
            clip_bbox = [86.20, 21.72, 86.52, 22.02]

    if pre_obs is None or len(post_obs_list) == 0:
        raise ValueError("Provide a pre-fire observation and at least one post-fire observation.")

    # Load pre-fire first to establish the reference grid
    pre = _load_observation(pre_obs, sensor, req.apply_cloud_mask, clip_bbox, ref_grid=None)
    ref_grid = {"crs": pre["crs"], "transform": pre["transform"], "height": pre["height"], "width": pre["width"]}
    posts = [_load_observation(po, sensor, req.apply_cloud_mask, clip_bbox, ref_grid=ref_grid) for po in sorted(post_obs_list, key=lambda x: x.date)]
    all_obs = [pre] + posts

    # Common valid mask across ALL dates for apples-to-apples temporal diffs
    common_valid = np.ones((pre["height"], pre["width"]), dtype=bool)
    warnings: List[str] = []
    for o in all_obs:
        common_valid &= o["valid"]
        warnings.extend(o["warnings"])
    warnings = sorted(set(warnings))

    # Optional independent reference burn mask (NEVER used to compute indices!)
    burn_mask, burn_mask_label = _load_optional_burn_mask(ref_mask_path, ref_mask_uid, pre["crs"], pre["transform"], pre["height"], pre["width"])

    # Compute NDVI, NDMI, NBR for every observation
    timeline: List[Dict[str, Any]] = []
    idx_arrays: List[Dict[str, np.ndarray]] = []
    layer_files: Dict[str, str] = {}

    for o in all_obs:
        ndvi, ok_n = normalized_diff(o["bands"]["nir"], o["bands"]["red"], o["valid"])
        ndmi, ok_m = normalized_diff(o["bands"]["nir"], o["bands"]["swir1"], o["valid"])
        nbr, ok_b = normalized_diff(o["bands"]["nir"], o["bands"]["swir2"], o["valid"])
        idx_arrays.append({"ndvi": ndvi, "ndmi": ndmi, "nbr": nbr})
        tag = o["date"].replace("-", "")
        for nm, arr in (("ndvi", ndvi), ("ndmi", ndmi), ("nbr", nbr)):
            p = out_dir / f"{nm}_{tag}.tif"
            _write_f32_tif(p, arr, pre["crs"], pre["transform"])
            layer_files[f"{nm}_{tag}_tif"] = str(p)

        entry: Dict[str, Any] = {
            "date": o["date"],
            "stage": o["stage"],
            "label": o["label"],
            "filename": o["filename"],
            "sha256_prefix": o["sha256"][:16],
            "band_used": o["band_used"],
            "scale_note": o["scale_note"],
            "qa_applied": o["qa_applied"],
            "qa_note": o["qa_note"],
            "cloud_masked_px": o["cloud_masked_px"],
            "operations": o["operations"],
            "valid_px": int(common_valid.sum()),
            "ndvi": _arr_stats(ndvi, common_valid),
            "ndmi": _arr_stats(ndmi, common_valid),
            "nbr": _arr_stats(nbr, common_valid),
        }
        if burn_mask is not None:
            entry["burned_region_ndvi_mean"] = _arr_stats(ndvi, common_valid & burn_mask)["mean"]
            entry["unburned_region_ndvi_mean"] = _arr_stats(ndvi, common_valid & (~burn_mask))["mean"]
            entry["burned_region_ndmi_mean"] = _arr_stats(ndmi, common_valid & burn_mask)["mean"]
            entry["unburned_region_ndmi_mean"] = _arr_stats(ndmi, common_valid & (~burn_mask))["mean"]
            entry["burned_region_nbr_mean"] = _arr_stats(nbr, common_valid & burn_mask)["mean"]
            entry["unburned_region_nbr_mean"] = _arr_stats(nbr, common_valid & (~burn_mask))["mean"]
        timeline.append(entry)

    # Difference maps: Pre-fire vs Latest Post-fire (consistent sign conventions!)
    pre_idx = idx_arrays[0]
    post_idx = idx_arrays[-1]
    dndvi = np.where(common_valid, post_idx["ndvi"] - pre_idx["ndvi"], np.nan).astype(np.float32)  # post - pre
    dndmi = np.where(common_valid, post_idx["ndmi"] - pre_idx["ndmi"], np.nan).astype(np.float32)  # post - pre
    dnbr = np.where(common_valid, pre_idx["nbr"] - post_idx["nbr"], np.nan).astype(np.float32)     # pre - post (burn!)

    for nm, arr in (("dndvi", dndvi), ("dndmi", dndmi), ("dnbr", dnbr)):
        p = out_dir / f"{nm}.tif"
        _write_f32_tif(p, arr, pre["crs"], pre["transform"])
        layer_files[f"{nm}_tif"] = str(p)

    # Configurable vegetation-change classification on dNDVI
    th = req.thresholds
    cls_arr = np.full(dndvi.shape, NODATA_CLASS, dtype=np.uint8)
    ok_d = common_valid & np.isfinite(dndvi)
    cls_arr[ok_d & (dndvi <= th.strong_decline)] = 1
    cls_arr[ok_d & (dndvi > th.strong_decline) & (dndvi <= th.moderate_decline)] = 2
    cls_arr[ok_d & (dndvi > th.moderate_decline) & (dndvi < th.moderate_increase)] = 3
    cls_arr[ok_d & (dndvi >= th.moderate_increase) & (dndvi < th.strong_increase)] = 4
    cls_arr[ok_d & (dndvi >= th.strong_increase)] = 5
    cls_tif = out_dir / "change_class.tif"
    _write_u8_tif(cls_tif, cls_arr, pre["crs"], pre["transform"])
    layer_files["change_class_tif"] = str(cls_tif)

    n_ok_d = max(1, int(ok_d.sum()))
    class_dist = []
    for cs in CHANGE_CLASSES:
        cnt = int((cls_arr == cs["code"]).sum())
        class_dist.append({**cs, "pixels": cnt, "pct_of_valid": round(cnt / n_ok_d * 100.0, 3)})

    # Change direction shares on dNDVI
    neg_pct = round(float(((dndvi[ok_d] <= th.moderate_decline)).mean() * 100.0), 3) if ok_d.any() else 0.0
    pos_pct = round(float(((dndvi[ok_d] >= th.moderate_increase)).mean() * 100.0), 3) if ok_d.any() else 0.0
    negl_pct = round(max(0.0, 100.0 - neg_pct - pos_pct), 3)

    # Recovery monitoring (scientifically qualified!)
    is_two_date = len(posts) < 2
    pre_ndvi_mean = timeline[0]["ndvi"]["mean"]
    post_ndvi_vals = [t["ndvi"]["mean"] for t in timeline[1:] if t["ndvi"]["mean"] is not None]
    min_post_ndvi = min(post_ndvi_vals) if post_ndvi_vals else None
    latest_ndvi = timeline[-1]["ndvi"]["mean"]
    pct_recovered = None
    days_to_target = None
    if not is_two_date and pre_ndvi_mean is not None and min_post_ndvi is not None and latest_ndvi is not None:
        # Guard against non-monotonic second-fire drop (e.g. Similipal 2023 fire after 2021 fire!)
        non_monotonic_drop = (len(post_ndvi_vals) >= 2 and latest_ndvi < max(post_ndvi_vals[:-1]) - 0.05)
        if non_monotonic_drop:
            warnings.append(
                "Latest observation dropped >0.05 NDVI below an earlier post-fire observation (possible subsequent fire/disturbance or seasonal shift). "
                "Linear recovery extrapolation suppressed."
            )
        drop = pre_ndvi_mean - min_post_ndvi
        if (not non_monotonic_drop) and drop > 0.05:
            pct_recovered = round(max(0.0, min(200.0, (latest_ndvi - min_post_ndvi) / drop * 100.0)), 2)
            min_idx = 1 + post_ndvi_vals.index(min_post_ndvi)
            try:
                d0 = datetime.fromisoformat(timeline[min_idx]["date"])
                d1 = datetime.fromisoformat(timeline[-1]["date"])
                days_span = (d1 - d0).days
                if days_span > 0 and latest_ndvi > min_post_ndvi:
                    target_val = min_post_ndvi + (th.recovery_pct_target / 100.0) * drop
                    slope = (latest_ndvi - min_post_ndvi) / days_span
                    if slope > 0:
                        days_to_target = round(max(0.0, (target_val - min_post_ndvi) / slope), 1)
            except Exception:
                pass

    recovery_info = {
        "assessment_mode": "two_date_only" if is_two_date else "multi_temporal_trend",
        "label": "Two-Date Vegetation Change Assessment (not long-term recovery)" if is_two_date else "Multi-Temporal Spectral Greenness Trend",
        "pre_baseline_ndvi": pre_ndvi_mean,
        "min_post_ndvi": min_post_ndvi,
        "latest_post_ndvi": latest_ndvi,
        "recovery_target_pct": th.recovery_pct_target,
        "baseline_greenness_recovered_pct": pct_recovered,
        "estimated_days_to_target": days_to_target,
        "caveat": RECOVERY_CAVEAT,
    }

    # Overlays & RGB previews
    _save_rgb_preview(pre["bands"], common_valid, out_dir / "pre_rgb.png")
    _save_rgb_preview(posts[-1]["bands"], common_valid, out_dir / "post_rgb.png")
    _save_scalar_overlay(pre_idx["ndvi"], common_valid, out_dir / "pre_ndvi_overlay.png", -0.2, 0.9, "ndvi")
    _save_scalar_overlay(post_idx["ndvi"], common_valid, out_dir / "post_ndvi_overlay.png", -0.2, 0.9, "ndvi")
    _save_scalar_overlay(dndvi, common_valid, out_dir / "dndvi_overlay.png", -0.5, 0.5, "diff_div")
    _save_scalar_overlay(dndmi, common_valid, out_dir / "dndmi_overlay.png", -0.5, 0.5, "diff_div")
    _save_scalar_overlay(dnbr, common_valid, out_dir / "dnbr_overlay.png", -0.3, 0.8, "dnbr_burn")
    _save_class_overlay(cls_arr, out_dir / "change_class_overlay.png")
    for k, fn in [
        ("pre_rgb_png", "pre_rgb.png"), ("post_rgb_png", "post_rgb.png"),
        ("pre_ndvi_png", "pre_ndvi_overlay.png"), ("post_ndvi_png", "post_ndvi_overlay.png"),
        ("dndvi_png", "dndvi_overlay.png"), ("dndmi_png", "dndmi_overlay.png"),
        ("dnbr_png", "dnbr_overlay.png"), ("change_class_png", "change_class_overlay.png"),
    ]:
        layer_files[k] = str(out_dir / fn)
    if burn_mask is not None:
        _save_class_overlay(np.where(burn_mask, 1, NODATA_CLASS).astype(np.uint8), out_dir / "burn_mask_overlay.png")
        layer_files["burn_mask_png"] = str(out_dir / "burn_mask_overlay.png")

    minx, miny, maxx, maxy = transform_bounds(pre["crs"], "EPSG:4326", *pre["bounds_native"], densify_pts=21)
    bounds_wgs84 = [[float(minx), float(maxy)], [float(maxx), float(maxy)], [float(maxx), float(miny)], [float(minx), float(miny)]]

    # Build summary GeoJSON bounding box + metadata
    geojson_p = out_dir / "study_summary.geojson"
    geojson_p.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "analysis_id": aid, "sensor": sensor, "mean_dndvi": _arr_stats(dndvi, common_valid)["mean"],
                "mean_dndmi": _arr_stats(dndmi, common_valid)["mean"], "mean_dnbr": _arr_stats(dnbr, common_valid)["mean"],
            },
            "geometry": {"type": "Polygon", "coordinates": [bounds_wgs84 + [bounds_wgs84[0]]]},
        }],
    }))
    layer_files["summary_geojson"] = str(geojson_p)

    qa_count = sum(1 for o in all_obs if o["qa_applied"])
    cloud_summary = f"Applied on {qa_count}/{len(all_obs)} observations." if qa_count else "Unavailable — NO cloud masking performed."

    summary = {
        "id": aid,
        "name": req.name,
        "sensor": sensor,
        "sensor_name": SENSOR_ADAPTERS[sensor]["name"],
        "has_thermal_lst": False,
        "assessment_type": recovery_info["label"],
        "formulas": {
            "NDVI": "(NIR - Red) / (NIR + Red)",
            "NDMI": "(NIR - SWIR1) / (NIR + SWIR1)",
            "NBR": "(NIR - SWIR2) / (NIR + SWIR2)",
            "dNDVI": "NDVI_post - NDVI_pre",
            "dNDMI": "NDMI_post - NDMI_pre",
            "dNBR": "NBR_pre - NBR_post",
        },
        "classification_variable": "dNDVI (NDVI_post - NDVI_pre; negative = decline, opposite sign to dNBR)",
        "grid": {
            "crs": pre["crs"].to_string(),
            "height": pre["height"],
            "width": pre["width"],
            "resolution": list(pre["res"]),
            "transform": [float(v) for v in pre["transform"][:6]],
            "bounds_native": pre["bounds_native"],
            "total_pixels": int(pre["height"] * pre["width"]),
            "common_valid_pixels": int(common_valid.sum()),
            "valid_coverage_pct": round(float(common_valid.mean() * 100.0), 2),
        },
        "cloud_mask_summary": cloud_summary,
        "reference_burn_mask_label": burn_mask_label,
        "thresholds": th.model_dump(),
        "timeline": timeline,
        "diffs": {
            "dndvi": _arr_stats(dndvi, common_valid),
            "dndmi": _arr_stats(dndmi, common_valid),
            "dnbr": _arr_stats(dnbr, common_valid),
            "negative_change_pct": neg_pct,
            "negligible_change_pct": negl_pct,
            "positive_change_pct": pos_pct,
        },
        "change_classes": class_dist,
        "recovery": recovery_info,
        "warnings": warnings,
        "duration_sec": round(time.time() - t0, 2),
    }

    # Save CSV, JSON & PDF exports
    csv_p = out_dir / "temporal_statistics.csv"
    with csv_p.open("w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["date", "stage", "valid_px", "ndvi_mean", "ndvi_median", "ndvi_std", "ndvi_min", "ndvi_max",
                      "ndmi_mean", "nbr_mean", "qa_applied", "cloud_masked_px", "burned_ndvi_mean", "unburned_ndvi_mean"])
        for t in timeline:
            wtr.writerow([t["date"], t["stage"], t["valid_px"], t["ndvi"]["mean"], t["ndvi"]["median"],
                          t["ndvi"]["std"], t["ndvi"]["min"], t["ndvi"]["max"], t["ndmi"]["mean"], t["nbr"]["mean"],
                          t["qa_applied"], t["cloud_masked_px"], t.get("burned_region_ndvi_mean"), t.get("unburned_region_ndvi_mean")])
    layer_files["temporal_statistics_csv"] = str(csv_p)

    cfg_p = out_dir / "analysis_config.json"
    cfg_p.write_text(json.dumps({"request": req.model_dump(), "summary": summary}, indent=2))
    layer_files["analysis_config_json"] = str(cfg_p)

    pdf_p = out_dir / "report.pdf"
    _generate_pdf_report(summary, out_dir, pdf_p)
    layer_files["report_pdf"] = str(pdf_p)

    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO vegetation_analyses (
                id, project_id, name, dataset_id, sensor, status,
                config_json, summary_json, artifacts_json, bounds_wgs84_json,
                error_detail, created_utc, updated_utc
            ) VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                aid, req.project_id, req.name, req.catalog_dataset_id or "custom_upload", sensor,
                json.dumps(req.model_dump()), json.dumps(summary), json.dumps(layer_files),
                json.dumps(bounds_wgs84), now, now,
            ),
        )
    return get_veg_analysis(aid) or {"id": aid}


def inspect_pixel_value(analysis_id: str, lon: float, lat: float) -> Dict[str, Any]:
    """Read real pixel values directly from persisted GeoTIFFs at WGS84 (lon, lat)."""
    rec = get_veg_analysis(analysis_id)
    if not rec:
        raise ValueError("Vegetation analysis not found.")
    art = rec["artifacts"]
    out: Dict[str, Any] = {"lon": lon, "lat": lat, "values": {}}
    for key in ("dndvi_tif", "dndmi_tif", "dnbr_tif", "change_class_tif"):
        p = art.get(key)
        if not p or not Path(p).exists():
            continue
        with rasterio.open(p) as src:
            xs, ys = rio_transform("EPSG:4326", src.crs, [lon], [lat])
            row, col = src.index(xs[0], ys[0])
            if 0 <= row < src.height and 0 <= col < src.width:
                v = float(src.read(1, window=rasterio.windows.Window(col, row, 1, 1))[0, 0])
                out["values"][key.replace("_tif", "")] = None if (src.nodata is not None and v == src.nodata) or not np.isfinite(v) else round(v, 5)
            else:
                out["values"][key.replace("_tif", "")] = None
    # Include latest date NDVI/NDMI/NBR
    latest_tag = rec["summary"]["timeline"][-1]["date"].replace("-", "")
    for nm in ("ndvi", "ndmi", "nbr"):
        p = art.get(f"{nm}_{latest_tag}_tif")
        if p and Path(p).exists():
            with rasterio.open(p) as src:
                xs, ys = rio_transform("EPSG:4326", src.crs, [lon], [lat])
                row, col = src.index(xs[0], ys[0])
                if 0 <= row < src.height and 0 <= col < src.width:
                    v = float(src.read(1, window=rasterio.windows.Window(col, row, 1, 1))[0, 0])
                    out["values"][f"latest_{nm}"] = None if (src.nodata is not None and v == src.nodata) or not np.isfinite(v) else round(v, 5)
    return out
