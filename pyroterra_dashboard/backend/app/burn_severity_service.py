"""Module 3: Burn Severity Assessment Service (PyroTerra Dashboard).

Scientific safeguards (strictly enforced):
- Read-only access to source datasets under wildfire_project/.
- Zero modifications to Modules 1 & 2, research notebooks, datasets, or checkpoints.
- Never accesses locked CaBuAr test split.
- Strict distinction between:
    (1) Binary burned-area labels (CaBuAr, FLOGA, MCD64A1, CEMS DEL)
    (2) Spectral burn-severity indicators (dNBR, RdNBR, RBR, BAI, dNDVI, dNDMI)
    (3) Rapid satellite damage grading (CEMS GRA 0..4, post-fire only — NOT field CBI)
    (4) Scar-age classes (burn2scar — NOT burn severity)
    (5) Fire occurrence/hotspot information (GlobFire)
- Never fabricates ground-truth accuracy, model confidence, or thermal LST.
- Reuses verified sensor adapters, reflectance scaling, QA bitmasks, and safe
  normalized-difference utilities from vegetation_change_service.py.
- Float32 outputs computed via float64 intermediates, zero-denominator protection,
  no silent clipping, common valid-pixel mask, exact CRS pixel-area calculation.
"""

from __future__ import annotations

import csv
import json
import math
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
from .db import (
    get_conn,
    get_severity_analysis,
    get_upload,
    utc_now,
)
from .geo_utils import sha256_file
from .schemas import (
    SeverityAnalysisCreate,
    SeverityObservationInput,
    SeverityThresholds,
)
from .vegetation_change_service import (
    NODATA_CLASS,
    NODATA_F32,
    SENSOR_ADAPTERS,
    _arr_stats,
    _load_optional_burn_mask,
    _save_rgb_preview,
    _write_f32_tif,
    _write_u8_tif,
    decode_qa_mask,
    normalized_diff,
)

SEV_OUT_DIR = OUTPUTS_DIR / "_burn_severity"
SEV_OUT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSING_VERSION = "module3-v1.0.0"

# ── Configurable Severity Class Taxonomy (USGS-style initial reference) ──────
SEVERITY_CLASSES: List[Dict[str, Any]] = [
    {"code": 1, "key": "enhanced_regrowth", "label": "Enhanced regrowth / post-fire greening", "short": "Regrowth", "is_burned_severity": False, "rgba": [22, 163, 74, 220]},
    {"code": 2, "key": "unburned_low_change", "label": "Unburned to low change", "short": "Low change", "is_burned_severity": False, "rgba": [101, 163, 13, 175]},
    {"code": 3, "key": "unburned", "label": "Unburned", "short": "Unburned", "is_burned_severity": False, "rgba": [148, 163, 184, 110]},
    {"code": 4, "key": "low_severity", "label": "Low severity", "short": "Low", "is_burned_severity": True, "rgba": [250, 204, 21, 215]},
    {"code": 5, "key": "moderate_low", "label": "Moderate-low severity", "short": "Mod-Low", "is_burned_severity": True, "rgba": [251, 146, 60, 225]},
    {"code": 6, "key": "moderate_high", "label": "Moderate-high severity", "short": "Mod-High", "is_burned_severity": True, "rgba": [234, 88, 12, 235]},
    {"code": 7, "key": "high_severity", "label": "High severity", "short": "High", "is_burned_severity": True, "rgba": [153, 27, 27, 245]},
]

THRESHOLD_PRESETS: Dict[str, Dict[str, Any]] = {
    "usgs_reference": {
        "name": "USGS-style dNBR Reference (Key & Benson, 2006)",
        "description": "Widely cited initial spectral reference thresholds developed for temperate conifer forests (Landsat). Not universally calibrated across tropical/dry deciduous or shrubland biomes.",
        "t_regrowth": -0.25,
        "t_low_change": -0.10,
        "t_unburned_upper": 0.10,
        "t_low_upper": 0.27,
        "t_mod_low_upper": 0.44,
        "t_mod_high_upper": 0.66,
    },
    "sensitive_tropical": {
        "name": "Sensitive / Lower-Threshold Preset (Exploratory)",
        "description": "Exploratory shifted thresholds for dry-deciduous / savanna canopies where baseline NBR is lower. Uncalibrated — requires local field CBI verification before operational use.",
        "t_regrowth": -0.20,
        "t_low_change": -0.08,
        "t_unburned_upper": 0.08,
        "t_low_upper": 0.22,
        "t_mod_low_upper": 0.36,
        "t_mod_high_upper": 0.54,
    },
    "conservative_high": {
        "name": "Conservative High-Severity Preset (Exploratory)",
        "description": "Stricter upper breakpoints intended to suppress commission errors from dry-season senescence. Uncalibrated exploratory configuration.",
        "t_regrowth": -0.30,
        "t_low_change": -0.12,
        "t_unburned_upper": 0.15,
        "t_low_upper": 0.33,
        "t_mod_low_upper": 0.50,
        "t_mod_high_upper": 0.72,
    },
}

SCIENTIFIC_DISCLAIMER = (
    "Threshold-based dNBR burn severity is a spectral surface-change assessment, "
    "NOT independently field-validated ecological burn severity (e.g., CBI/GeoCBI). "
    "USGS-style breakpoints are initial reference thresholds and can be affected by "
    "pre-fire phenology, dry-season leaf drop, atmospheric/solar geometry, sensor bandpasses, "
    "and ecosystem structure."
)

# ── Verified Reference-Label Audit Summary (read-only facts from disk) ───────
REFERENCE_LABEL_AUDIT: Dict[str, Any] = {
    "bitemporal_severity_ground_truth_available": False,
    "supervised_severity_evaluation_enabled": False,
    "verdict": (
        "No genuine, field-validated ecological burn-severity reference labels (e.g., CBI/GeoCBI plots) "
        "exist locally for bi-temporal dNBR validation. Module 3 therefore operates strictly as a "
        "spectral burn-severity assessment tool without fabricated accuracy, F1, or confidence scores."
    ),
    "datasets": [
        {
            "id": "cabuar_harmonized_v1",
            "label_type": "Binary burned-area mask ({0,1})",
            "is_severity_truth": False,
            "note": "NOT severity ground truth. Validation split only (locked test split never accessed).",
        },
        {
            "id": "floga_v2",
            "label_type": "Binary burned-area annotation ({0,1}, 2=ignore)",
            "is_severity_truth": False,
            "note": "NOT severity ground truth. Prior audits also documented raw PB N0500 +1000 DN offset.",
        },
        {
            "id": "modis_mcd64a1",
            "label_type": "Burned-area product (BurnDate DOY 1–366)",
            "is_severity_truth": False,
            "note": "Burned-area reference product ONLY; used strictly for optional spatial context comparison.",
        },
        {
            "id": "burn2scar",
            "label_type": "Scar-age classes (fresh / old / older; 4–300 days post-fire)",
            "is_severity_truth": False,
            "note": "Scar age is NOT burn severity; dataset also lacks pre-fire imagery.",
        },
        {
            "id": "wildfires_cems",
            "label_type": "Copernicus EMS Rapid Mapping DEL (433) & GRA damage grading (312 scenes, uint8 {0..4})",
            "is_severity_truth": False,
            "note": (
                "Verified on disk: 433 S2L2A.tif (float32 unit reflectance, EPSG:4326, ~10 m resampled), "
                "433 DEL.tif, 433 CM.tif, and 312 GRA.tif (0=No visible damage, 1=Negligible-slight, "
                "2=Moderate, 3=High, 4=Destroyed). GRA is rapid satellite damage grading (not field CBI "
                "ecological severity) and Wildfires-CEMS has 0/433 pre-fire scenes, so it CANNOT validate "
                "bi-temporal dNBR/RdNBR/RBR classes."
            ),
        },
    ],
}


# ── Local Single-Event Severity Dataset Catalog (ZERO locked test data!) ─────
def _sim_root() -> Path:
    return PROJECT_ROOT / "datasets" / "similipal_gee"


def _cabuar_root() -> Path:
    return V2_ROOT / "data" / "processed" / "cabuar_harmonized_v1"


def build_severity_catalog() -> List[Dict[str, Any]]:
    sr = _sim_root()
    cb = _cabuar_root()
    dem_path = sr / "ancillary" / "copernicus_dem_glo30_2024_similipal_30m.tif"
    dem_str = str(dem_path) if dem_path.exists() else None
    items: List[Dict[str, Any]] = []

    def _add(entry: Dict[str, Any]) -> None:
        if all(Path(o["path"]).exists() for o in [entry["pre_observation"]] + entry["post_observations"]):
            items.append(entry)

    # ── Similipal 2021 Fire Event (3 sensors sharing exact EPSG:32645 extent) ─
    _add({
        "id": "similipal_2021_s2",
        "event_id": "similipal_2021",
        "event_name": "Similipal 2021 Fire Season",
        "name": "Similipal 2021 — Sentinel-2 L2A (20 m)",
        "sensor": "sentinel2_l2a",
        "sensor_name": SENSOR_ADAPTERS["sentinel2_l2a"]["name"],
        "native_res_m": 20.0,
        "crs": "EPSG:32645",
        "shape": [4500, 4275],
        "has_cloud_qa": True,
        "qa_description": "Sentinel-2 SCL mask (excludes 0,1,3,8,9,10,11)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535",
        "default_clip_bbox_wgs84": [86.20, 21.72, 86.52, 22.02],
        "pre_observation": {
            "date": "2021-02-06", "stage": "pre_fire", "label": "Pre-fire S2 L2A (2021-02-06)",
            "path": str(sr / "similipal_2021/sentinel2/s2_pre_sr_20m.tif"),
            "qa_path": str(sr / "similipal_2021/sentinel2/s2_pre_scl_20m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2021-03-28", "stage": "early_post_fire", "label": "Post-fire S2 L2A (2021-03-28)",
            "path": str(sr / "similipal_2021/sentinel2/s2_post_sr_20m.tif"),
            "qa_path": str(sr / "similipal_2021/sentinel2/s2_post_scl_20m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif") if (sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2021-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "50-day immediate 2021 fire-season pair. Uses B08 as NIR and B12 as SWIR2 (default core clip for responsive browser rendering; full tile supported via bbox).",
    })
    _add({
        "id": "similipal_2021_l8",
        "event_id": "similipal_2021",
        "event_name": "Similipal 2021 Fire Season",
        "name": "Similipal 2021 — Landsat 8 C2 L2 (30 m)",
        "sensor": "landsat_8_9_l2",
        "sensor_name": SENSOR_ADAPTERS["landsat_8_9_l2"]["name"],
        "native_res_m": 30.0,
        "crs": "EPSG:32645",
        "shape": [3000, 2850],
        "has_cloud_qa": True,
        "qa_description": "Landsat QA_PIXEL bitmask (bits 0–5: fill, dilated cloud, cirrus, cloud, shadow, snow)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535 (SR_B2–SR_B7 only; NO ST_B10 thermal band)",
        "default_clip_bbox_wgs84": [86.20, 21.72, 86.52, 22.02],
        "pre_observation": {
            "date": "2021-02-02", "stage": "pre_fire", "label": "Pre-fire L8 C2 L2 (2021-02-02)",
            "path": str(sr / "similipal_2021/landsat8/l8_pre_sr_30m.tif"),
            "qa_path": str(sr / "similipal_2021/landsat8/l8_pre_qa_30m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2021-03-22", "stage": "early_post_fire", "label": "Post-fire L8 C2 L2 composite (2021-03-15/22)",
            "path": str(sr / "similipal_2021/landsat8/l8_post_sr_30m.tif"),
            "qa_path": str(sr / "similipal_2021/landsat8/l8_post_qa_30m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif") if (sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2021-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "~48-day immediate 2021 fire-season pair. Local export omits ST_B10 thermal band; LST unavailable.",
    })
    _add({
        "id": "similipal_2021_modis",
        "event_id": "similipal_2021",
        "event_name": "Similipal 2021 Fire Season",
        "name": "Similipal 2021 — MODIS MOD09GA (500 m)",
        "sensor": "modis_mod09ga",
        "sensor_name": SENSOR_ADAPTERS["modis_mod09ga"]["name"],
        "native_res_m": 500.0,
        "crs": "EPSG:32645",
        "shape": [180, 171],
        "has_cloud_qa": True,
        "qa_description": "MODIS state_1km QA (cloud_state!=0, shadow b2, cirrus b8–9, internal_cloud b10, snow b12)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535",
        "default_clip_bbox_wgs84": None,
        "pre_observation": {
            "date": "2021-01-28", "stage": "pre_fire", "label": "Pre-fire MODIS composite (2021-01-28 to 02-08)",
            "path": str(sr / "similipal_2021/modis/modis_pre_sr_500m.tif"),
            "qa_path": str(sr / "similipal_2021/modis/modis_pre_qa_500m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2021-03-14", "stage": "early_post_fire", "label": "Post-fire MODIS composite (2021-03-14 to 03-28)",
            "path": str(sr / "similipal_2021/modis/modis_post_sr_500m.tif"),
            "qa_path": str(sr / "similipal_2021/modis/modis_post_qa_500m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif") if (sr / "similipal_2021/reference/mcd64a1_2021_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2021-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "Full 171×180 (85.5 × 90.0 km) tile. Clear-sky median composites.",
    })

    # ── Similipal 2023 Fire Event (STRICTLY separate from 2021!) ──────────────
    _add({
        "id": "similipal_2023_s2",
        "event_id": "similipal_2023",
        "event_name": "Similipal 2023 Fire Season",
        "name": "Similipal 2023 — Sentinel-2 L2A (20 m)",
        "sensor": "sentinel2_l2a",
        "sensor_name": SENSOR_ADAPTERS["sentinel2_l2a"]["name"],
        "native_res_m": 20.0,
        "crs": "EPSG:32645",
        "shape": [4500, 4275],
        "has_cloud_qa": True,
        "qa_description": "Sentinel-2 SCL mask (excludes 0,1,3,8,9,10,11)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535",
        "default_clip_bbox_wgs84": [86.20, 21.72, 86.52, 22.02],
        "pre_observation": {
            "date": "2023-01-27", "stage": "pre_fire", "label": "Pre-fire S2 L2A (2023-01-27)",
            "path": str(sr / "similipal_2023/sentinel2/s2_pre_sr_20m.tif"),
            "qa_path": str(sr / "similipal_2023/sentinel2/s2_pre_scl_20m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2023-03-13", "stage": "early_post_fire", "label": "Post-fire S2 L2A (2023-03-13)",
            "path": str(sr / "similipal_2023/sentinel2/s2_post_sr_20m.tif"),
            "qa_path": str(sr / "similipal_2023/sentinel2/s2_post_scl_20m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif") if (sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2023-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "Separate 2023 fire event (45-day gap). Do NOT compare directly against 2021 as one event.",
    })
    _add({
        "id": "similipal_2023_l89",
        "event_id": "similipal_2023",
        "event_name": "Similipal 2023 Fire Season",
        "name": "Similipal 2023 — Landsat 8/9 C2 L2 (30 m)",
        "sensor": "landsat_8_9_l2",
        "sensor_name": SENSOR_ADAPTERS["landsat_8_9_l2"]["name"],
        "native_res_m": 30.0,
        "crs": "EPSG:32645",
        "shape": [3000, 2850],
        "has_cloud_qa": True,
        "qa_description": "Landsat QA_PIXEL bitmask (bits 0–5: fill, dilated cloud, cirrus, cloud, shadow, snow)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535 (SR_B2–SR_B7 only; NO ST_B10 thermal band)",
        "default_clip_bbox_wgs84": [86.20, 21.72, 86.52, 22.02],
        "pre_observation": {
            "date": "2023-01-23", "stage": "pre_fire", "label": "Pre-fire L8/9 C2 L2 (2023-01-23/24)",
            "path": str(sr / "similipal_2023/landsat89/l89_pre_sr_30m.tif"),
            "qa_path": str(sr / "similipal_2023/landsat89/l89_pre_qa_30m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2023-03-12", "stage": "early_post_fire", "label": "Post-fire L8/9 C2 L2 (2023-03-12/13)",
            "path": str(sr / "similipal_2023/landsat89/l89_post_sr_30m.tif"),
            "qa_path": str(sr / "similipal_2023/landsat89/l89_post_qa_30m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif") if (sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2023-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "Separate 2023 fire event (~48-day gap). NO thermal band in local export.",
    })
    _add({
        "id": "similipal_2023_modis",
        "event_id": "similipal_2023",
        "event_name": "Similipal 2023 Fire Season",
        "name": "Similipal 2023 — MODIS MOD09GA (500 m)",
        "sensor": "modis_mod09ga",
        "sensor_name": SENSOR_ADAPTERS["modis_mod09ga"]["name"],
        "native_res_m": 500.0,
        "crs": "EPSG:32645",
        "shape": [180, 171],
        "has_cloud_qa": True,
        "qa_description": "MODIS state_1km QA (cloud_state!=0, shadow b2, cirrus b8–9, internal_cloud b10, snow b12)",
        "has_thermal_lst": False,
        "scale_info": "GEE uint16 × 0.0001, offset 0.0, nodata 65535",
        "default_clip_bbox_wgs84": None,
        "pre_observation": {
            "date": "2023-01-20", "stage": "pre_fire", "label": "Pre-fire MODIS composite (2023-01-20 to 02-04)",
            "path": str(sr / "similipal_2023/modis/modis_pre_sr_500m.tif"),
            "qa_path": str(sr / "similipal_2023/modis/modis_pre_qa_500m.tif"),
            "reflectance_mode": "uint16_x10000",
        },
        "post_observations": [{
            "date": "2023-03-09", "stage": "early_post_fire", "label": "Post-fire MODIS composite (2023-03-09 to 03-19)",
            "path": str(sr / "similipal_2023/modis/modis_post_sr_500m.tif"),
            "qa_path": str(sr / "similipal_2023/modis/modis_post_qa_500m.tif"),
            "reflectance_mode": "uint16_x10000",
        }],
        "reference_burn_mask_path": str(sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif") if (sr / "similipal_2023/reference/mcd64a1_2023_03_500m.tif").exists() else None,
        "reference_burn_mask_label": "MCD64A1 2023-03 BurnDate (500 m burned-area ref, NOT severity truth)",
        "dem_path": dem_str,
        "notes": "Separate 2023 fire event; clear-sky median composites.",
    })

    # ── CaBuAr Harmonized V1 VALIDATION sample ONLY (NEVER locked test!) ──────
    cb_pre = cb / "pre_fire/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    cb_post = cb / "post_fire/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    cb_msk = cb / "masks/c90b185b-3b2f-4e6a-a62b-8b847f0f7628_2.npz"
    if cb_pre.exists() and cb_post.exists():
        items.append({
            "id": "cabuar_val_c90b185b_2",
            "event_id": "cabuar_val_c90b185b_2",
            "event_name": "CaBuAr Val Sample c90b185b-3b2f..._2",
            "name": "CaBuAr Harmonized V1 (val) — Sentinel-2 L2A (20 m)",
            "sensor": "sentinel2_l2a",
            "sensor_name": SENSOR_ADAPTERS["sentinel2_l2a"]["name"],
            "native_res_m": 20.0,
            "crs": "EPSG:32611",
            "shape": [512, 512],
            "has_cloud_qa": False,
            "qa_description": "Unavailable (CaBuAr provides no SCL/cloud mask)",
            "has_thermal_lst": False,
            "scale_info": "Harmonized float32 unit surface reflectance (offset corrected)",
            "default_clip_bbox_wgs84": None,
            "pre_observation": {
                "date": "2020-01-14", "stage": "pre_fire", "label": "Pre-fire N0213 (val split)",
                "path": str(cb_pre), "qa_path": None, "reflectance_mode": "float_reflectance",
            },
            "post_observations": [{
                "date": "2021-01-21", "stage": "early_post_fire", "label": "Post-fire N0214 (val split)",
                "path": str(cb_post), "qa_path": None, "reflectance_mode": "float_reflectance",
            }],
            "reference_burn_mask_path": str(cb_msk) if cb_msk.exists() else None,
            "reference_burn_mask_label": "CaBuAr val binary burn mask (NOT severity truth)",
            "dem_path": None,
            "notes": "Validation split ONLY. Uses B8A as NIR (B08 absent). 373-day gap triggers phenology warning. No cloud/shadow QA.",
        })
    return items


# ── Pure-NumPy Mathematical Helpers (zero silent clipping!) ──────────────────
def compute_bai(red: np.ndarray, nir: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, int]:
    """Burned Area Index (Chuvieco et al., 2002) for unit surface reflectance.
    BAI = 1 / ((0.1 - Red)^2 + (0.06 - NIR)^2)
    Returns (bai_float32, zero_denom_masked_count).
    """
    rf = red.astype(np.float64)
    nf = nir.astype(np.float64)
    denom = (0.1 - rf) ** 2 + (0.06 - nf) ** 2
    base_ok = valid & np.isfinite(rf) & np.isfinite(nf)
    bad_denom = base_ok & (denom <= 1e-8)
    ok = base_ok & (denom > 1e-8)
    out = np.full(red.shape, np.nan, dtype=np.float32)
    out[ok] = (1.0 / denom[ok]).astype(np.float32)
    return out, int(bad_denom.sum())


def compute_rdnbr(dnbr: np.ndarray, nbr_pre: np.ndarray, valid: np.ndarray, min_abs_pre: float = 0.001) -> Tuple[np.ndarray, int]:
    """Miller & Thode (2007) RdNBR using the standard USGS x1000 scale convention:
    RdNBR = (1000 * dNBR) / sqrt(|1000 * NBR_pre|) = sqrt(1000) * dNBR / sqrt(|NBR_pre|)
    Masks pixels where |NBR_pre| < min_abs_pre to avoid denominator explosion.
    """
    d = dnbr.astype(np.float64)
    p = nbr_pre.astype(np.float64)
    base_ok = valid & np.isfinite(d) & np.isfinite(p)
    unstable = base_ok & (np.abs(p) < min_abs_pre)
    ok = base_ok & (np.abs(p) >= min_abs_pre)
    out = np.full(dnbr.shape, np.nan, dtype=np.float32)
    out[ok] = ((1000.0 * d[ok]) / np.sqrt(1000.0 * np.abs(p[ok]))).astype(np.float32)
    return out, int(unstable.sum())


def compute_rbr(dnbr: np.ndarray, nbr_pre: np.ndarray, valid: np.ndarray, min_denom: float = 0.001) -> Tuple[np.ndarray, int]:
    """Parks et al. (2014) Relativized Burn Ratio (dimensionless unit scale):
    RBR = dNBR / (NBR_pre + 1.001)
    Masks pixels where (NBR_pre + 1.001) < min_denom.
    """
    d = dnbr.astype(np.float64)
    p = nbr_pre.astype(np.float64)
    denom = p + 1.001
    base_ok = valid & np.isfinite(d) & np.isfinite(p)
    unstable = base_ok & (denom < min_denom)
    ok = base_ok & (denom >= min_denom)
    out = np.full(dnbr.shape, np.nan, dtype=np.float32)
    out[ok] = (d[ok] / denom[ok]).astype(np.float32)
    return out, int(unstable.sum())


def classify_dnbr(dnbr: np.ndarray, valid: np.ndarray, th: SeverityThresholds) -> np.ndarray:
    """Apply strictly ordered dNBR thresholds:
      1: dNBR < t_regrowth
      2: t_regrowth <= dNBR < t_low_change
      3: t_low_change <= dNBR < t_unburned_upper
      4: t_unburned_upper <= dNBR < t_low_upper
      5: t_low_upper <= dNBR < t_mod_low_upper
      6: t_mod_low_upper <= dNBR < t_mod_high_upper
      7: dNBR >= t_mod_high_upper
      255: NoData / invalid
    """
    vals = [
        th.t_regrowth, th.t_low_change, th.t_unburned_upper,
        th.t_low_upper, th.t_mod_low_upper, th.t_mod_high_upper,
    ]
    if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
        raise ValueError("Severity thresholds must be strictly increasing from enhanced regrowth to high severity.")
    cls_arr = np.full(dnbr.shape, NODATA_CLASS, dtype=np.uint8)
    ok = valid & np.isfinite(dnbr)
    cls_arr[ok & (dnbr < th.t_regrowth)] = 1
    cls_arr[ok & (dnbr >= th.t_regrowth) & (dnbr < th.t_low_change)] = 2
    cls_arr[ok & (dnbr >= th.t_low_change) & (dnbr < th.t_unburned_upper)] = 3
    cls_arr[ok & (dnbr >= th.t_unburned_upper) & (dnbr < th.t_low_upper)] = 4
    cls_arr[ok & (dnbr >= th.t_low_upper) & (dnbr < th.t_mod_low_upper)] = 5
    cls_arr[ok & (dnbr >= th.t_mod_low_upper) & (dnbr < th.t_mod_high_upper)] = 6
    cls_arr[ok & (dnbr >= th.t_mod_high_upper)] = 7
    return cls_arr


def compute_pixel_area_ha_map(crs: CRS, tf: Affine, height: int, width: int) -> Tuple[np.ndarray, float, str]:
    """Return (per-pixel area in ha [H, W], mean pixel area in ha, method note).
    Uses exact projected linear units when projected, or WGS84 ellipsoid row-latitude
    geodesic formula when geographic.
    """
    p_crs = CRS.from_user_input(crs.to_wkt()) if hasattr(crs, "to_wkt") else CRS.from_user_input(crs)
    if p_crs.is_projected:
        factor = 1.0
        if p_crs.axis_info and p_crs.axis_info[0].unit_conversion_factor:
            factor = float(p_crs.axis_info[0].unit_conversion_factor)
        det_m2 = abs(float(tf.a * tf.e - tf.b * tf.d)) * (factor ** 2)
        ha = det_m2 / 10000.0
        return np.full((height, width), ha, dtype=np.float64), ha, f"projected_affine_det ({crs.to_string()}, unit_m={factor})"
    # Geographic CRS (degrees) — WGS84 ellipsoidal arc-length approximation per row
    a = 6378137.0
    e2 = 0.0066943799901413165
    dlon = math.radians(abs(float(tf.a)))
    dlat = math.radians(abs(float(tf.e)))
    rows = np.arange(height, dtype=np.float64) + 0.5
    lats_deg = float(tf.f) + rows * float(tf.e)
    phi = np.radians(np.clip(lats_deg, -89.99, 89.99))
    sinp = np.sin(phi)
    w = np.sqrt(1.0 - e2 * sinp ** 2)
    M = a * (1.0 - e2) / (w ** 3)  # meridional radius of curvature
    N = a / w                      # prime vertical radius of curvature
    row_ha = (M * dlat) * (N * np.cos(phi) * dlon) / 10000.0
    area_map = np.repeat(row_ha[:, None], width, axis=1)
    return area_map, float(np.mean(row_ha)), f"wgs84_ellipsoidal_row_latitude ({crs.to_string()})"


def _threshold_ranges(th: SeverityThresholds) -> Dict[int, str]:
    return {
        1: f"< {th.t_regrowth:+.2f}",
        2: f"{th.t_regrowth:+.2f} to {th.t_low_change:+.2f}",
        3: f"{th.t_low_change:+.2f} to {th.t_unburned_upper:+.2f}",
        4: f"{th.t_unburned_upper:+.2f} to {th.t_low_upper:+.2f}",
        5: f"{th.t_low_upper:+.2f} to {th.t_mod_low_upper:+.2f}",
        6: f"{th.t_mod_low_upper:+.2f} to {th.t_mod_high_upper:+.2f}",
        7: f"≥ {th.t_mod_high_upper:+.2f}",
    }


def _load_sev_obs(
    obs: SeverityObservationInput,
    sensor_id: str,
    apply_cloud_mask: bool,
    clip_bbox_wgs84: Optional[List[float]],
    ref_grid: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load and validate a single observation using vegetation_change_service rules."""
    from .vegetation_change_service import _load_observation
    from .schemas import VegObservationInput

    vobs = VegObservationInput(
        date=obs.date,
        stage=obs.stage if obs.stage in ("pre_fire", "during_fire", "early_post_fire", "intermediate_post_fire", "long_term_post_fire") else "early_post_fire",
        label=obs.label,
        path=obs.path,
        upload_id=obs.upload_id,
        qa_path=obs.qa_path,
        reflectance_mode=obs.reflectance_mode,
    )
    loaded = _load_observation(vobs, sensor_id, apply_cloud_mask, clip_bbox_wgs84, ref_grid=ref_grid)
    loaded["valid_pct_native"] = round(float(loaded["valid"].mean() * 100.0), 2)
    return loaded


def _save_dnbr_overlay(dnbr: np.ndarray, valid: np.ndarray, out_png: Path) -> None:
    h, w = dnbr.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    a = np.array(Image.fromarray(np.where(np.isfinite(dnbr), dnbr, -0.3).astype(np.float32)).resize((ow, oh), Image.NEAREST))
    vm = np.array(Image.fromarray((valid & np.isfinite(dnbr)).astype(np.uint8) * 255).resize((ow, oh), Image.NEAREST)) > 127
    # Diverging ramp anchored across [-0.30, +0.90]
    vmin, vmax = -0.30, 0.90
    v = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    stops = [
        (0.00, (22, 163, 74)),    # -0.30 regrowth green
        (0.25, (203, 213, 225)),  #  0.00 unburned neutral
        (0.38, (250, 204, 21)),   # +0.16 low yellow
        (0.58, (251, 146, 60)),   # +0.40 mod-low orange
        (0.78, (234, 88, 12)),    # +0.64 mod-high deep orange
        (1.00, (127, 29, 29)),    # +0.90 high dark crimson
    ]
    rgb = np.zeros((*v.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        x0, c0 = stops[i]
        x1, c1 = stops[i + 1]
        m = (v >= x0) & (v <= x1)
        t = (v[m] - x0) / max(x1 - x0, 1e-6)
        for ch in range(3):
            rgb[m, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    alpha = np.where(vm, 225, 0).astype(np.uint8)
    Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha]), mode="RGBA").save(out_png, format="PNG")


def _save_severity_class_overlay(cls_arr: np.ndarray, out_png: Path) -> None:
    h, w = cls_arr.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    c = np.array(Image.fromarray(cls_arr.astype(np.uint8)).resize((ow, oh), Image.NEAREST))
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    for spec in SEVERITY_CLASSES:
        rgba[c == spec["code"]] = spec["rgba"]
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")


def _save_single_mask_overlay(mask: np.ndarray, out_png: Path, rgba_color: List[int]) -> None:
    h, w = mask.shape
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    m = np.array(Image.fromarray((mask.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[m] = rgba_color
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")


def _save_dem_context_overlay(dem_path: Optional[str], crs: CRS, tf: Affine, h: int, w: int, out_png: Path) -> Optional[Dict[str, Any]]:
    if not dem_path or not Path(dem_path).exists():
        return None
    dst = np.full((h, w), np.nan, dtype=np.float32)
    with rasterio.open(dem_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=tf,
            dst_crs=crs,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    ok = np.isfinite(dst)
    if not ok.any():
        return None
    lo, hi = float(np.percentile(dst[ok], 2)), float(np.percentile(dst[ok], 98))
    if hi <= lo:
        hi = lo + 1.0
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    d_s = np.array(Image.fromarray(np.where(ok, dst, lo)).resize((ow, oh), Image.BILINEAR))
    m_s = np.array(Image.fromarray((ok.astype(np.uint8) * 255)).resize((ow, oh), Image.NEAREST)) > 127
    v = np.clip((d_s - lo) / (hi - lo), 0.0, 1.0)
    stops = [(0.0, (30, 58, 95)), (0.3, (74, 103, 65)), (0.65, (148, 130, 96)), (1.0, (226, 232, 240))]
    rgb = np.zeros((*v.shape, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        x0, c0 = stops[i]
        x1, c1 = stops[i + 1]
        msk = (v >= x0) & (v <= x1)
        t = (v[msk] - x0) / max(x1 - x0, 1e-6)
        for ch in range(3):
            rgb[msk, ch] = c0[ch] + (c1[ch] - c0[ch]) * t
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.where(m_s, 200, 0).astype(np.uint8)])
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")
    return {
        "source": Path(dem_path).name,
        "native_res_m": 30.0,
        "min_m": round(float(np.min(dst[ok])), 1),
        "max_m": round(float(np.max(dst[ok])), 1),
        "mean_m": round(float(np.mean(dst[ok])), 1),
        "note": "Terrain elevation context only (resampled onto analysis grid; does not increase native DEM detail).",
    }


def _histogram(arr: np.ndarray, valid: np.ndarray, bins: int = 24, lo: float = -0.5, hi: float = 1.0) -> List[Dict[str, Any]]:
    v = arr[valid & np.isfinite(arr)]
    if v.size == 0:
        return []
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    total = max(1, int(v.size))
    out = []
    for i in range(len(counts)):
        out.append({
            "bin_start": round(float(edges[i]), 3),
            "bin_end": round(float(edges[i + 1]), 3),
            "label": f"{edges[i]:+.2f}",
            "count": int(counts[i]),
            "pct": round(float(counts[i]) / total * 100.0, 2),
        })
    return out


def _build_scientific_limitations_md(summary: Dict[str, Any]) -> str:
    lines = [
        f"# Scientific Limitations — {summary['name']} (`{summary['id']}`)",
        "",
        f"- **Processing version:** `{PROCESSING_VERSION}`",
        f"- **Sensor:** {summary['sensor_name']} (`{summary['sensor']}`)",
        f"- **Event ID:** `{summary['event_id']}`",
        f"- **Pre-fire -> Post-fire:** `{summary['pre_date']}` -> `{summary['post_date']}` ({summary['temporal_gap_days']} days)",
        f"- **CRS / grid:** `{summary['grid']['crs']}` ({summary['grid']['width']}×{summary['grid']['height']}, res={summary['grid']['resolution']} m)",
        "",
        "## Mandatory Scientific Qualifications",
        "",
        f"1. **Spectral indicator, not ground truth:** {SCIENTIFIC_DISCLAIMER}",
        "2. **Reference labels absent:** No field-measured ecological burn-severity plots (e.g., CBI/GeoCBI) exist for this dataset. No supervised accuracy, F1, kappa, or model confidence values are reported.",
        "3. **Distinction from non-severity labels:** CaBuAr, FLOGA, MODIS MCD64A1, and Wildfires-CEMS DEL are binary burned-area masks; burn2scar provides scar-age classes; Wildfires-CEMS GRA provides post-fire-only rapid satellite damage grading without pre-fire imagery.",
        "4. **Thermal / LST unavailable:** Neither Sentinel-2 L2A nor MODIS MOD09GA provides thermal LST, and local Landsat 8/9 C2 L2 exports omit ST_B10.",
        "5. **Threshold scheme:** Classes reflect the configured dNBR breakpoints only and were NOT calibrated to local field plots.",
        "",
        "## Active Run Warnings",
        "",
    ]
    if summary["warnings"]:
        for w in summary["warnings"]:
            lines.append(f"- {w}")
    else:
        lines.append("- None.")
    return "\n".join(lines) + "\n"


def _generate_severity_pdf(summary: Dict[str, Any], out_dir: Path, pdf_path: Path) -> None:
    """Zero-dependency A4 PDF report rendered with Pillow (clearly states non-ground-truth caveat)."""
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), (14, 20, 17))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    from .brand_assets import paste_pyroterra_logo

    draw.rectangle([40, 36, W - 40, 146], fill=(22, 34, 28), outline=(255, 106, 26), width=2)
    logo_w = paste_pyroterra_logo(img, (58, 51), size_px=80)
    tx = 58 + logo_w + 18 if logo_w else 64
    draw.text((tx, 54), "PYROTERRA — MODULE 3: BURN SEVERITY ASSESSMENT REPORT", fill=(255, 180, 120), font=font)
    draw.text((tx, 78), f"Analysis: {summary['name']}  |  ID: {summary['id']}  |  Event: {summary['event_id']}", fill=(240, 244, 241), font=font)
    draw.text((tx, 100), f"Sensor: {summary['sensor_name']}  |  {summary['pre_date']} -> {summary['post_date']} ({summary['temporal_gap_days']} d)  |  CRS: {summary['grid']['crs']}", fill=(170, 190, 178), font=font)
    draw.text((tx, 122), f"Version: {PROCESSING_VERSION}  |  Threshold scheme: {summary['threshold_scheme']}  |  NO ground-truth severity validation", fill=(252, 211, 77), font=font)

    y = 170
    lines = [
        "IMPORTANT: Threshold-based burn severity is a SPECTRAL SURFACE-CHANGE ASSESSMENT, not ground-truth-validated ecological damage.",
        "No field CBI/GeoCBI severity labels exist locally; no supervised accuracy, F1, or confidence scores are reported.",
        "",
        f"Formulas: NBR=(NIR-SWIR2)/(NIR+SWIR2) | dNBR=NBR_pre-NBR_post | NDVI=(NIR-Red)/(NIR+Red) | dNDVI=NDVI_post-NDVI_pre",
        f"          NDMI=(NIR-SWIR1)/(NIR+SWIR1) | dNDMI=NDMI_post-NDMI_pre | BAI=1/((0.1-Red)^2+(0.06-NIR)^2)",
        f"Area calculation: {summary['grid']['pixel_area_method']} (mean px area = {summary['grid']['pixel_area_ha']:.5f} ha)",
        f"Cloud masking: {summary['cloud_mask_summary']}",
        f"Valid pixels: {summary['grid']['common_valid_pixels']:,} / {summary['grid']['total_pixels']:,} ({summary['grid']['valid_coverage_pct']:.2f}%) | Assessed area: {summary['area_summary']['total_assessed_ha']:,.2f} ha",
        f"dNBR stats: mean={summary['indices']['dnbr']['mean']}  median={summary['indices']['dnbr']['median']}  std={summary['indices']['dnbr']['std']}  min={summary['indices']['dnbr']['min']}  max={summary['indices']['dnbr']['max']}",
        "",
        "SEVERITY CLASS AREA DISTRIBUTION (CONFIGURABLE REFERENCE THRESHOLDS):",
    ]
    for c in summary["classes"]:
        lines.append(f"  [{c['code']}] {c['label']:<42} {c['range_label']:<18} {c['area_ha']:>10,.2f} ha ({c['pct_of_valid']:>6.2f}%)  px={c['pixels']:,}")
    if summary["warnings"]:
        lines.append("")
        lines.append("WARNINGS:")
        for w in summary["warnings"][:6]:
            lines.append(f"  ! {w[:132]}")
    for ln in lines:
        col = (252, 211, 77) if ln.startswith("IMPORTANT") or ln.startswith("  !") else (225, 234, 228)
        draw.text((54, y), ln[:145], fill=col, font=font)
        y += 21

    y += 18
    thumbs = [
        ("Pre-fire RGB", out_dir / "pre_rgb.png"),
        ("Post-fire RGB", out_dir / "post_rgb.png"),
        ("dNBR (NBR_pre - NBR_post)", out_dir / "dnbr_overlay.png"),
        ("Indicative dNBR Severity Classes", out_dir / "severity_overlay.png"),
    ]
    tw, th = 540, 410
    for idx, (cap, tp) in enumerate(thumbs):
        px = 54 + (idx % 2) * (tw + 48)
        py = y + (idx // 2) * (th + 54)
        if py + th + 20 > H:
            continue
        draw.rectangle([px - 4, py - 24, px + tw + 4, py + th + 4], fill=(20, 29, 25), outline=(60, 82, 70))
        draw.text((px + 6, py - 18), cap, fill=(255, 210, 170), font=font)
        if tp.exists():
            im_t = Image.open(tp).convert("RGBA")
            im_t.thumbnail((tw, th))
            bg = Image.new("RGB", im_t.size, (14, 21, 18))
            bg.paste(im_t, mask=im_t.split()[3])
            img.paste(bg, (px + (tw - bg.width) // 2, py + (th - bg.height) // 2))

    img.save(pdf_path, "PDF", resolution=150.0)


def _date_gap_days(d0: str, d1: str) -> int:
    try:
        return (datetime.fromisoformat(d1[:10]) - datetime.fromisoformat(d0[:10])).days
    except Exception:
        return 0


def run_severity_analysis(req: SeverityAnalysisCreate) -> Dict[str, Any]:
    t0 = time.time()
    aid = f"sev_{uuid.uuid4().hex[:10]}"
    out_dir = SEV_OUT_DIR / aid
    out_dir.mkdir(parents=True, exist_ok=True)

    sensor = req.sensor
    event_id = req.event_id or "custom_event"
    pre_obs = req.pre_observation
    post_obs_list = list(req.post_observations)
    ref_mask_path = req.reference_burn_mask_path
    ref_mask_uid = req.reference_burn_mask_upload_id
    clip_bbox = req.clip_bbox_wgs84
    dem_path: Optional[str] = None
    cat_meta: Optional[Dict[str, Any]] = None

    if req.catalog_dataset_id:
        cat = {c["id"]: c for c in build_severity_catalog()}
        if req.catalog_dataset_id not in cat:
            raise ValueError(f"Unknown severity catalog dataset: {req.catalog_dataset_id}")
        cat_meta = cat[req.catalog_dataset_id]
        sensor = cat_meta["sensor"]
        event_id = cat_meta["event_id"]
        pre_obs = SeverityObservationInput(**cat_meta["pre_observation"])
        post_obs_list = [SeverityObservationInput(**o) for o in cat_meta["post_observations"]]
        if not ref_mask_path and not ref_mask_uid:
            ref_mask_path = cat_meta.get("reference_burn_mask_path")
        if not clip_bbox and cat_meta.get("default_clip_bbox_wgs84"):
            clip_bbox = cat_meta["default_clip_bbox_wgs84"]
        if req.include_dem_context:
            dem_path = cat_meta.get("dem_path")

    if pre_obs is None or len(post_obs_list) == 0:
        raise ValueError("Provide a pre-fire observation and at least one post-fire observation.")

    post_obs_list = sorted(post_obs_list, key=lambda o: o.date)
    primary_post_obs = post_obs_list[0]
    gap_days = _date_gap_days(pre_obs.date, primary_post_obs.date)

    warnings: List[str] = []
    if gap_days < 0:
        raise ValueError(f"Post-fire date ({primary_post_obs.date}) precedes pre-fire date ({pre_obs.date}). Check temporal pairing.")
    if gap_days == 0:
        warnings.append("Pre-fire and post-fire observations share the same acquisition date (0-day gap).")
    elif gap_days > 180:
        warnings.append(f"Long temporal gap ({gap_days} days) between pre-fire and post-fire images — seasonal phenology or unrelated disturbance may confound dNBR.")

    # Resolve threshold preset if requested
    th = req.thresholds
    scheme_name = req.threshold_scheme
    if scheme_name in THRESHOLD_PRESETS and scheme_name != "custom":
        pr = THRESHOLD_PRESETS[scheme_name]
        # Keep explicit user overrides only when scheme == "custom"; preset fills standard values
        th = SeverityThresholds(
            t_regrowth=pr["t_regrowth"],
            t_low_change=pr["t_low_change"],
            t_unburned_upper=pr["t_unburned_upper"],
            t_low_upper=pr["t_low_upper"],
            t_mod_low_upper=pr["t_mod_low_upper"],
            t_mod_high_upper=pr["t_mod_high_upper"],
        )
    # Validate strictly ascending order
    t_vals = [th.t_regrowth, th.t_low_change, th.t_unburned_upper, th.t_low_upper, th.t_mod_low_upper, th.t_mod_high_upper]
    if any(t_vals[i] >= t_vals[i + 1] for i in range(len(t_vals) - 1)):
        raise ValueError("Severity thresholds must be strictly increasing.")

    # Ecosystem / sensor calibration warning
    warnings.append(
        f"Threshold scheme '{scheme_name}' uses uncalibrated spectral reference breakpoints — NOT validated field CBI severity for this sensor/biome."
    )

    # Load pre-fire first to establish the reference pixel grid
    pre = _load_sev_obs(pre_obs, sensor, req.apply_cloud_mask, clip_bbox, ref_grid=None)
    ref_grid = {"crs": pre["crs"], "transform": pre["transform"], "height": pre["height"], "width": pre["width"]}
    post = _load_sev_obs(primary_post_obs, sensor, req.apply_cloud_mask, clip_bbox, ref_grid=ref_grid)

    extra_posts = []
    for eo in post_obs_list[1:]:
        extra_posts.append(_load_sev_obs(eo, sensor, req.apply_cloud_mask, clip_bbox, ref_grid=ref_grid))

    common_valid = pre["valid"] & post["valid"]
    for o in [pre, post] + extra_posts:
        warnings.extend(o["warnings"])
    warnings = sorted(set(warnings))

    # Optional independent burned-area reference mask (context ONLY — NOT severity truth!)
    burn_mask, burn_mask_label = _load_optional_burn_mask(ref_mask_path, ref_mask_uid, pre["crs"], pre["transform"], pre["height"], pre["width"])

    # Compute pixel area in hectares using CRS units or WGS84 ellipsoid
    area_ha_map, mean_px_ha, area_method = compute_pixel_area_ha_map(pre["crs"], pre["transform"], pre["height"], pre["width"])

    # Compute spectral indices in float32 (no silent clipping, zero-denom guarded!)
    nbr_pre, ok_nbr_pre = normalized_diff(pre["bands"]["nir"], pre["bands"]["swir2"], common_valid)
    nbr_post, ok_nbr_post = normalized_diff(post["bands"]["nir"], post["bands"]["swir2"], common_valid)
    ndvi_pre, ok_ndvi_pre = normalized_diff(pre["bands"]["nir"], pre["bands"]["red"], common_valid)
    ndvi_post, ok_ndvi_post = normalized_diff(post["bands"]["nir"], post["bands"]["red"], common_valid)
    ndmi_pre, ok_ndmi_pre = normalized_diff(pre["bands"]["nir"], pre["bands"]["swir1"], common_valid)
    ndmi_post, ok_ndmi_post = normalized_diff(post["bands"]["nir"], post["bands"]["swir1"], common_valid)

    ok_nbr = ok_nbr_pre & ok_nbr_post
    ok_ndvi = ok_ndvi_pre & ok_ndvi_post
    ok_ndmi = ok_ndmi_pre & ok_ndmi_post

    dnbr = np.where(ok_nbr, nbr_pre - nbr_post, np.nan).astype(np.float32)       # NBR_pre - NBR_post
    dndvi = np.where(ok_ndvi, ndvi_post - ndvi_pre, np.nan).astype(np.float32)   # NDVI_post - NDVI_pre
    dndmi = np.where(ok_ndmi, ndmi_post - ndmi_pre, np.nan).astype(np.float32)   # NDMI_post - NDMI_pre

    # BAI (Chuvieco et al., 2002) — unit reflectance
    bai_pre, bai_pre_zero = compute_bai(pre["bands"]["red"], pre["bands"]["nir"], common_valid)
    bai_post, bai_post_zero = compute_bai(post["bands"]["red"], post["bands"]["nir"], common_valid)

    # Relativized indices (optional, denominator-guarded)
    rdnbr_stats = None
    rdnbr_masked = 0
    rbr_stats = None
    rbr_masked = 0
    rdnbr_arr = None
    rbr_arr = None
    if req.compute_rdnbr:
        rdnbr_arr, rdnbr_masked = compute_rdnbr(dnbr, nbr_pre, ok_nbr, min_abs_pre=0.001)
        rdnbr_stats = _arr_stats(rdnbr_arr, np.isfinite(rdnbr_arr))
    if req.compute_rbr:
        rbr_arr, rbr_masked = compute_rbr(dnbr, nbr_pre, ok_nbr, min_denom=0.001)
        rbr_stats = _arr_stats(rbr_arr, np.isfinite(rbr_arr))

    # Classify dNBR into 7 configurable reference classes
    cls_arr = classify_dnbr(dnbr, ok_nbr, th)
    ranges = _threshold_ranges(th)

    valid_cls_mask = (cls_arr != NODATA_CLASS)
    total_assessed_ha = float(np.sum(area_ha_map[valid_cls_mask]))
    total_assessed_px = int(valid_cls_mask.sum())

    classes_out: List[Dict[str, Any]] = []
    for spec in SEVERITY_CLASSES:
        m = cls_arr == spec["code"]
        cnt = int(m.sum())
        ha = float(np.sum(area_ha_map[m]))
        pct = (cnt / total_assessed_px * 100.0) if total_assessed_px > 0 else 0.0
        classes_out.append({
            **spec,
            "range_label": ranges[spec["code"]],
            "pixels": cnt,
            "area_ha": round(ha, 3),
            "pct_of_valid": round(pct, 3),
        })

    by_code = {c["code"]: c for c in classes_out}
    area_summary = {
        "total_assessed_ha": round(total_assessed_ha, 3),
        "enhanced_regrowth_ha": by_code[1]["area_ha"],
        "unburned_total_ha": round(by_code[2]["area_ha"] + by_code[3]["area_ha"], 3),
        "low_severity_ha": by_code[4]["area_ha"],
        "moderate_severity_ha": round(by_code[5]["area_ha"] + by_code[6]["area_ha"], 3),
        "moderate_low_ha": by_code[5]["area_ha"],
        "moderate_high_ha": by_code[6]["area_ha"],
        "high_severity_ha": by_code[7]["area_ha"],
        "burned_severity_combined_ha": round(by_code[4]["area_ha"] + by_code[5]["area_ha"] + by_code[6]["area_ha"] + by_code[7]["area_ha"], 3),
    }

    # Optional additional post-fire observation summaries (chronological trend only)
    additional_obs_summary = []
    for eo in extra_posts:
        ev = pre["valid"] & eo["valid"]
        enbr_post, eok = normalized_diff(eo["bands"]["nir"], eo["bands"]["swir2"], ev)
        enbr_pre_s, eok0 = normalized_diff(pre["bands"]["nir"], pre["bands"]["swir2"], ev)
        ednbr = np.where(eok & eok0, enbr_pre_s - enbr_post, np.nan).astype(np.float32)
        additional_obs_summary.append({
            "date": eo["date"],
            "label": eo["label"],
            "valid_px": int((eok & eok0).sum()),
            "dnbr": _arr_stats(ednbr, eok & eok0),
            "nbr": _arr_stats(enbr_post, eok),
        })

    # Optional comparison against binary burned-area mask (NOT severity ground truth!)
    burn_mask_context = None
    if burn_mask is not None:
        m_b = ok_nbr & burn_mask
        m_u = ok_nbr & (~burn_mask)
        burn_mask_context = {
            "label": burn_mask_label,
            "note": "Contextual burned-area mask ONLY (NOT burn-severity ground truth).",
            "burned_pixels_in_valid": int(m_b.sum()),
            "unburned_pixels_in_valid": int(m_u.sum()),
            "burned_region_dnbr_mean": _arr_stats(dnbr, m_b)["mean"],
            "unburned_region_dnbr_mean": _arr_stats(dnbr, m_u)["mean"],
            "burned_region_dndvi_mean": _arr_stats(dndvi, ok_ndvi & burn_mask)["mean"],
            "unburned_region_dndvi_mean": _arr_stats(dndvi, ok_ndvi & (~burn_mask))["mean"],
        }

    # ── Write ALL required versioned exports ─────────────────────────────────
    layer_files: Dict[str, str] = {}
    for nm, arr in (("dNBR", dnbr), ("dNDVI", dndvi), ("dNDMI", dndmi)):
        p = out_dir / f"{nm}.tif"
        _write_f32_tif(p, arr, pre["crs"], pre["transform"])
        layer_files[f"{nm.lower()}_tif"] = str(p)

    cls_tif = out_dir / "severity_classes.tif"
    _write_u8_tif(cls_tif, cls_arr, pre["crs"], pre["transform"])
    layer_files["severity_classes_tif"] = str(cls_tif)

    # Extra optical/relativized rasters
    for nm, arr in (("BAI_pre", bai_pre), ("BAI_post", bai_post)):
        p = out_dir / f"{nm}.tif"
        _write_f32_tif(p, arr, pre["crs"], pre["transform"])
        layer_files[f"{nm.lower()}_tif"] = str(p)
    if rdnbr_arr is not None:
        p = out_dir / "RdNBR.tif"
        _write_f32_tif(p, rdnbr_arr, pre["crs"], pre["transform"])
        layer_files["rdnbr_tif"] = str(p)
    if rbr_arr is not None:
        p = out_dir / "RBR.tif"
        _write_f32_tif(p, rbr_arr, pre["crs"], pre["transform"])
        layer_files["rbr_tif"] = str(p)

    # MapLibre RGBA overlays
    _save_rgb_preview(pre["bands"], common_valid, out_dir / "pre_rgb.png")
    _save_rgb_preview(post["bands"], common_valid, out_dir / "post_rgb.png")
    _save_dnbr_overlay(dnbr, ok_nbr, out_dir / "dnbr_overlay.png")
    _save_severity_class_overlay(cls_arr, out_dir / "severity_overlay.png")
    layer_files.update({
        "pre_rgb_png": str(out_dir / "pre_rgb.png"),
        "post_rgb_png": str(out_dir / "post_rgb.png"),
        "dnbr_png": str(out_dir / "dnbr_overlay.png"),
        "severity_png": str(out_dir / "severity_overlay.png"),
    })
    if burn_mask is not None:
        _save_single_mask_overlay(burn_mask, out_dir / "burn_mask_overlay.png", [56, 189, 248, 210])
        layer_files["burn_mask_png"] = str(out_dir / "burn_mask_overlay.png")

    dem_info = _save_dem_context_overlay(dem_path, pre["crs"], pre["transform"], pre["height"], pre["width"], out_dir / "dem_overlay.png")
    if dem_info:
        layer_files["dem_png"] = str(out_dir / "dem_overlay.png")

    # WGS84 bounding polygon
    minx, miny, maxx, maxy = transform_bounds(pre["crs"], "EPSG:4326", *pre["bounds_native"], densify_pts=21)
    bounds_wgs84 = [[float(minx), float(maxy)], [float(maxx), float(maxy)], [float(maxx), float(miny)], [float(minx), float(miny)]]

    # Build summary payload
    qa_cnt = int(pre["qa_applied"]) + int(post["qa_applied"])
    cloud_summary = f"Applied on {qa_cnt}/2 primary observations ({pre['cloud_masked_px']:,} pre + {post['cloud_masked_px']:,} post px masked)." if qa_cnt else "Unavailable — NO cloud/shadow masking performed."

    zero_denom_counts = {
        "nbr_pre_or_post": int((common_valid & (~ok_nbr)).sum()),
        "ndvi_pre_or_post": int((common_valid & (~ok_ndvi)).sum()),
        "ndmi_pre_or_post": int((common_valid & (~ok_ndmi)).sum()),
        "bai_pre": bai_pre_zero,
        "bai_post": bai_post_zero,
        "rdnbr_unstable_pre": rdnbr_masked,
        "rbr_unstable_pre": rbr_masked,
    }

    summary: Dict[str, Any] = {
        "id": aid,
        "name": req.name,
        "processing_version": PROCESSING_VERSION,
        "event_id": event_id,
        "event_name": cat_meta["event_name"] if cat_meta else event_id,
        "sensor": sensor,
        "sensor_name": SENSOR_ADAPTERS[sensor]["name"],
        "has_thermal_lst": False,
        "thermal_lst_note": "Unavailable (Sentinel-2/MODIS have no thermal band; local Landsat 8/9 C2 L2 exports omit ST_B10).",
        "pre_date": pre["date"],
        "post_date": post["date"],
        "temporal_gap_days": gap_days,
        "threshold_scheme": scheme_name,
        "threshold_scheme_label": THRESHOLD_PRESETS[scheme_name]["name"] if scheme_name in THRESHOLD_PRESETS else "Custom user-defined thresholds",
        "thresholds": th.model_dump(),
        "formulas": {
            "NBR": "(NIR - SWIR2) / (NIR + SWIR2)",
            "dNBR": "NBR_pre - NBR_post",
            "NDVI": "(NIR - Red) / (NIR + Red)",
            "dNDVI": "NDVI_post - NDVI_pre",
            "NDMI": "(NIR - SWIR1) / (NIR + SWIR1)",
            "dNDMI": "NDMI_post - NDMI_pre",
            "BAI": "1 / ((0.1 - Red)^2 + (0.06 - NIR)^2) [unit reflectance]",
            "RdNBR": "(1000 * dNBR) / sqrt(|1000 * NBR_pre|) [|NBR_pre| >= 0.001]" if req.compute_rdnbr else None,
            "RBR": "dNBR / (NBR_pre + 1.001) [denom >= 0.001]" if req.compute_rbr else None,
        },
        "grid": {
            "crs": pre["crs"].to_string(),
            "height": pre["height"],
            "width": pre["width"],
            "resolution": [round(float(pre["res"][0]), 4), round(float(pre["res"][1]), 4)],
            "native_res_m": SENSOR_ADAPTERS[sensor]["native_res_m"],
            "transform": [float(v) for v in pre["transform"][:6]],
            "bounds_native": pre["bounds_native"],
            "total_pixels": int(pre["height"] * pre["width"]),
            "common_valid_pixels": total_assessed_px,
            "valid_coverage_pct": round(float(total_assessed_px / max(1, pre["height"] * pre["width"]) * 100.0), 2),
            "pixel_area_ha": round(mean_px_ha, 6),
            "pixel_area_method": area_method,
        },
        "cloud_mask_summary": cloud_summary,
        "observations": [
            {
                "role": "pre_fire", "date": pre["date"], "label": pre["label"],
                "filename": pre["filename"], "sha256": pre["sha256"],
                "sensor": sensor, "crs": pre["crs"].to_string(),
                "resolution": list(pre["res"]), "band_used": pre["band_used"],
                "scale_note": pre["scale_note"], "qa_applied": pre["qa_applied"],
                "qa_note": pre["qa_note"], "cloud_masked_px": pre["cloud_masked_px"],
                "valid_pct_native": pre["valid_pct_native"], "operations": pre["operations"],
            },
            {
                "role": "post_fire", "date": post["date"], "label": post["label"],
                "filename": post["filename"], "sha256": post["sha256"],
                "sensor": sensor, "crs": pre["crs"].to_string(),
                "resolution": list(post["res"]), "band_used": post["band_used"],
                "scale_note": post["scale_note"], "qa_applied": post["qa_applied"],
                "qa_note": post["qa_note"], "cloud_masked_px": post["cloud_masked_px"],
                "valid_pct_native": post["valid_pct_native"], "operations": post["operations"],
            },
        ],
        "additional_post_observations": additional_obs_summary,
        "indices": {
            "nbr_pre": _arr_stats(nbr_pre, ok_nbr),
            "nbr_post": _arr_stats(nbr_post, ok_nbr),
            "dnbr": _arr_stats(dnbr, ok_nbr),
            "ndvi_pre": _arr_stats(ndvi_pre, ok_ndvi),
            "ndvi_post": _arr_stats(ndvi_post, ok_ndvi),
            "dndvi": _arr_stats(dndvi, ok_ndvi),
            "ndmi_pre": _arr_stats(ndmi_pre, ok_ndmi),
            "ndmi_post": _arr_stats(ndmi_post, ok_ndmi),
            "dndmi": _arr_stats(dndmi, ok_ndmi),
            "bai_pre": _arr_stats(bai_pre, np.isfinite(bai_pre)),
            "bai_post": _arr_stats(bai_post, np.isfinite(bai_post)),
            "rdnbr": rdnbr_stats,
            "rbr": rbr_stats,
        },
        "zero_denom_masked": zero_denom_counts,
        "dnbr_histogram": _histogram(dnbr, ok_nbr, bins=24, lo=-0.40, hi=1.00),
        "classes": classes_out,
        "area_summary": area_summary,
        "burn_mask_context": burn_mask_context,
        "dem_context": dem_info,
        "reference_validation": {
            "supervised_metrics_computed": False,
            "reason": REFERENCE_LABEL_AUDIT["verdict"],
        },
        "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
        "warnings": warnings,
        "duration_sec": round(time.time() - t0, 2),
    }

    # ── Export CSVs, JSONs, GeoJSON, MD, PDF ─────────────────────────────────
    stats_csv = out_dir / "severity_statistics.csv"
    with stats_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "mean", "median", "std", "min", "max", "valid_px"])
        for nm, st in summary["indices"].items():
            if st is None:
                continue
            w.writerow([nm, st["mean"], st["median"], st["std"], st["min"], st["max"], st["valid_px"]])
    layer_files["severity_statistics_csv"] = str(stats_csv)

    area_csv = out_dir / "severity_area_summary.csv"
    with area_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_code", "class_key", "class_label", "dnbr_range", "pixels", "area_ha", "pct_of_valid", "is_burned_severity", "is_ground_truth_validated"])
        for c in classes_out:
            w.writerow([c["code"], c["key"], c["label"], c["range_label"], c["pixels"], c["area_ha"], c["pct_of_valid"], c["is_burned_severity"], False])
    layer_files["severity_area_summary_csv"] = str(area_csv)

    cfg_json = out_dir / "analysis_config.json"
    cfg_json.write_text(json.dumps({
        "processing_version": PROCESSING_VERSION,
        "request": req.model_dump(),
        "effective_thresholds": th.model_dump(),
        "threshold_scheme": scheme_name,
        "clip_bbox_wgs84": clip_bbox,
    }, indent=2))
    layer_files["analysis_config_json"] = str(cfg_json)

    prov_json = out_dir / "dataset_provenance.json"
    prov_json.write_text(json.dumps({
        "processing_version": PROCESSING_VERSION,
        "analysis_id": aid,
        "event_id": event_id,
        "sensor": sensor,
        "observations": summary["observations"],
        "reference_burn_mask": burn_mask_label,
        "reference_label_audit": REFERENCE_LABEL_AUDIT,
        "grid": summary["grid"],
        "zero_denom_masked": zero_denom_counts,
        "warnings": warnings,
    }, indent=2))
    layer_files["dataset_provenance_json"] = str(prov_json)

    gj_path = out_dir / "study_area.geojson"
    gj_path.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "analysis_id": aid, "event_id": event_id, "sensor": sensor,
                "pre_date": pre["date"], "post_date": post["date"],
                "mean_dnbr": summary["indices"]["dnbr"]["mean"],
                "total_assessed_ha": area_summary["total_assessed_ha"],
                "high_severity_ha": area_summary["high_severity_ha"],
                "ground_truth_validated": False,
            },
            "geometry": {"type": "Polygon", "coordinates": [bounds_wgs84 + [bounds_wgs84[0]]]},
        }],
    }, indent=2))
    layer_files["study_area_geojson"] = str(gj_path)

    lim_md = out_dir / "scientific_limitations.md"
    lim_md.write_text(_build_scientific_limitations_md(summary))
    layer_files["scientific_limitations_md"] = str(lim_md)

    pdf_p = out_dir / "report.pdf"
    _generate_severity_pdf(summary, out_dir, pdf_p)
    layer_files["report_pdf"] = str(pdf_p)

    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO burn_severity_analyses (
                id, project_id, name, event_id, dataset_id, sensor, status,
                config_json, summary_json, artifacts_json, bounds_wgs84_json,
                error_detail, created_utc, updated_utc
            ) VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                aid, req.project_id, req.name, event_id,
                req.catalog_dataset_id or "custom_upload", sensor,
                json.dumps(req.model_dump()), json.dumps(summary),
                json.dumps(layer_files), json.dumps(bounds_wgs84), now, now,
            ),
        )
    return get_severity_analysis(aid) or {"id": aid}


def inspect_severity_pixel(analysis_id: str, lon: float, lat: float) -> Dict[str, Any]:
    """Read real pixel values directly from persisted Module 3 GeoTIFFs at WGS84 (lon, lat)."""
    rec = get_severity_analysis(analysis_id)
    if not rec:
        raise ValueError("Burn severity analysis not found.")
    art = rec["artifacts"]
    out: Dict[str, Any] = {"lon": round(lon, 6), "lat": round(lat, 6), "values": {}, "class_label": None}
    for key in ("dnbr_tif", "dndvi_tif", "dndmi_tif", "severity_classes_tif", "bai_post_tif", "rdnbr_tif", "rbr_tif"):
        p = art.get(key)
        if not p or not Path(p).exists():
            continue
        with rasterio.open(p) as src:
            xs, ys = rio_transform("EPSG:4326", src.crs, [lon], [lat])
            row, col = src.index(xs[0], ys[0])
            if 0 <= row < src.height and 0 <= col < src.width:
                v = float(src.read(1, window=rasterio.windows.Window(col, row, 1, 1))[0, 0])
                clean = None if (src.nodata is not None and v == src.nodata) or not np.isfinite(v) else round(v, 5)
            else:
                clean = None
            out["values"][key.replace("_tif", "")] = clean
    cc = out["values"].get("severity_classes")
    if cc is not None:
        code = int(round(cc))
        match = next((s["label"] for s in SEVERITY_CLASSES if s["code"] == code), None)
        out["class_label"] = match
    return out


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3:
        return None
    # Rank arrays cleanly using argsort double-pass (handles large arrays quickly)
    rx = np.empty_like(x, dtype=np.float64)
    ry = np.empty_like(y, dtype=np.float64)
    rx[np.argsort(x, kind="mergesort")] = np.arange(x.size, dtype=np.float64)
    ry[np.argsort(y, kind="mergesort")] = np.arange(y.size, dtype=np.float64)
    sx, sy = np.std(rx), np.std(ry)
    if sx < 1e-12 or sy < 1e-12:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 5)


def _cohens_kappa(a: np.ndarray, b: np.ndarray, n_classes: int = 7) -> Optional[float]:
    n = a.size
    if n == 0:
        return None
    po = float(np.mean(a == b))
    pe = 0.0
    for c in range(1, n_classes + 1):
        pe += (float(np.sum(a == c)) / n) * (float(np.sum(b == c)) / n)
    if abs(1.0 - pe) < 1e-12:
        return None
    return round((po - pe) / (1.0 - pe), 5)


def compare_severity_analyses(analysis_ids: List[str]) -> Dict[str, Any]:
    """Compare ≥2 analyses of the SAME fire event across sensors/resolutions.
    Resamples finer grids onto the COARSEST common grid (never upsampling coarse to claim detail).
    Reports inter-sensor agreement (NOT ground-truth accuracy!).
    """
    if len(analysis_ids) < 2:
        raise ValueError("Select at least 2 completed analyses to compare.")
    recs = []
    for aid in analysis_ids:
        r = get_severity_analysis(aid)
        if not r:
            raise ValueError(f"Analysis '{aid}' not found.")
        recs.append(r)

    events = sorted({r["event_id"] for r in recs})
    if len(events) > 1:
        raise ValueError(
            f"Cannot compare unrelated fire events ({events}) as a single event. Select analyses sharing the same event_id."
        )

    # Sort finest -> coarsest; common grid = coarsest resolution raster
    recs_sorted = sorted(recs, key=lambda r: float(r["summary"]["grid"]["resolution"][0]))
    ref = recs_sorted[-1]
    ref_dnbr_path = Path(ref["artifacts"]["dnbr_tif"])
    with rasterio.open(ref_dnbr_path) as rsrc:
        dst_crs = rsrc.crs
        dst_tf = rsrc.transform
        dst_h, dst_w = rsrc.height, rsrc.width
        dst_res = (abs(float(dst_tf.a)), abs(float(dst_tf.e)))

    # Align continuous dNBR (average resampling when downsampling) & reclassify using each run's thresholds OR shared ref thresholds
    ref_th = SeverityThresholds(**ref["summary"]["thresholds"])
    aligned_dnbr: Dict[str, np.ndarray] = {}
    aligned_cls: Dict[str, np.ndarray] = {}
    common_valid = np.ones((dst_h, dst_w), dtype=bool)
    resampling_notes: List[str] = []

    for r in recs_sorted:
        aid = r["id"]
        with rasterio.open(r["artifacts"]["dnbr_tif"]) as src:
            same = (
                src.crs == dst_crs
                and src.height == dst_h
                and src.width == dst_w
                and all(abs(a - b) < 1e-6 for a, b in zip(src.transform[:6], dst_tf[:6]))
            )
            if same:
                arr = src.read(1).astype(np.float32)
                arr = np.where((src.nodata is not None and arr == src.nodata) | ~np.isfinite(arr), np.nan, arr)
                resampling_notes.append(f"{r['summary']['sensor_name']} ({aid}): native grid (no resampling).")
            else:
                arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1), destination=arr,
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=dst_tf, dst_crs=dst_crs,
                    src_nodata=src.nodata, dst_nodata=np.nan,
                    resampling=Resampling.average,
                )
                resampling_notes.append(
                    f"{r['summary']['sensor_name']} ({aid}): downsampled {src.res[0]:.1f} m -> {dst_res[0]:.1f} m using Resampling.average (does NOT increase spatial detail)."
                )
        aligned_dnbr[aid] = arr
        aligned_cls[aid] = classify_dnbr(arr, np.isfinite(arr), ref_th)
        common_valid &= np.isfinite(arr)

    native_summaries = []
    for r in recs_sorted:
        s = r["summary"]
        aid = r["id"]
        native_summaries.append({
            "id": aid,
            "name": s["name"],
            "sensor": s["sensor"],
            "sensor_name": s["sensor_name"],
            "pre_date": s["pre_date"],
            "post_date": s["post_date"],
            "temporal_gap_days": s["temporal_gap_days"],
            "native_res_m": s["grid"]["resolution"][0],
            "crs": s["grid"]["crs"],
            "valid_coverage_pct": s["grid"]["valid_coverage_pct"],
            "dnbr_mean_native": s["indices"]["dnbr"]["mean"],
            "dnbr_median_native": s["indices"]["dnbr"]["median"],
            "dnbr_mean_common_grid": _arr_stats(aligned_dnbr[aid], common_valid)["mean"],
            "dnbr_median_common_grid": _arr_stats(aligned_dnbr[aid], common_valid)["median"],
            "area_summary": s["area_summary"],
            "classes": s["classes"],
        })

    # Pairwise inter-sensor agreement (NOT ground-truth accuracy!)
    pairwise = []
    for i in range(len(recs_sorted)):
        for j in range(i + 1, len(recs_sorted)):
            ra, rb = recs_sorted[i], recs_sorted[j]
            da = aligned_dnbr[ra["id"]][common_valid]
            db = aligned_dnbr[rb["id"]][common_valid]
            ca = aligned_cls[ra["id"]][common_valid]
            cb = aligned_cls[rb["id"]][common_valid]
            if da.size < 3:
                pearson = spearman = mae = rmse = bias = exact_pct = kappa = None
            else:
                sa, sb = float(np.std(da)), float(np.std(db))
                pearson = round(float(np.corrcoef(da, db)[0, 1]), 5) if (sa > 1e-12 and sb > 1e-12) else None
                spearman = _spearman_corr(da, db)
                diff = da - db
                mae = round(float(np.mean(np.abs(diff))), 5)
                rmse = round(float(np.sqrt(np.mean(diff ** 2))), 5)
                bias = round(float(np.mean(diff)), 5)
                exact_pct = round(float(np.mean(ca == cb) * 100.0), 2)
                kappa = _cohens_kappa(ca, cb, n_classes=7)
            pre_gap = abs(_date_gap_days(ra["summary"]["pre_date"], rb["summary"]["pre_date"]))
            post_gap = abs(_date_gap_days(ra["summary"]["post_date"], rb["summary"]["post_date"]))
            pairwise.append({
                "analysis_a": ra["id"], "sensor_a": ra["summary"]["sensor_name"], "res_a_m": ra["summary"]["grid"]["resolution"][0],
                "analysis_b": rb["id"], "sensor_b": rb["summary"]["sensor_name"], "res_b_m": rb["summary"]["grid"]["resolution"][0],
                "pre_date_diff_days": pre_gap, "post_date_diff_days": post_gap,
                "common_pixels": int(da.size),
                "pearson_r": pearson, "spearman_rho": spearman,
                "mae_dnbr": mae, "rmse_dnbr": rmse, "bias_a_minus_b": bias,
                "class_agreement_pct": exact_pct,
                "inter_sensor_kappa": kappa,
                "metric_disclaimer": "Inter-sensor agreement only — NOT ground-truth accuracy.",
            })

    return {
        "event_id": events[0],
        "common_grid": {
            "crs": dst_crs.to_string(),
            "height": dst_h,
            "width": dst_w,
            "resolution_m": list(dst_res),
            "common_valid_pixels": int(common_valid.sum()),
            "thresholds_applied_for_agreement": ref_th.model_dump(),
        },
        "native_and_common_summaries": native_summaries,
        "pairwise_agreement": pairwise,
        "resampling_notes": resampling_notes,
        "limitations": [
            "Comparisons align finer rasters onto the coarsest sensor grid using area-average resampling; resampling never increases spatial detail.",
            "Different sensors have different spectral bandpasses (e.g., S2 B8 vs L8/9 B5 vs MODIS B2), solar/view geometry, and slightly different acquisition dates.",
            "Agreement statistics (r, rho, MAE, kappa) measure inter-sensor consistency ONLY — NOT validated burn-severity accuracy.",
        ],
    }
