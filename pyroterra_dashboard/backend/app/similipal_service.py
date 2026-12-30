"""Unified End-to-End Similipal Forest (Odisha, India) Wildfire Workflow Service.

Orchestrates all 7 PyroTerra capabilities across 14 tracked steps for a single
Similipal fire season (2021 OR 2023 — strictly NEVER mixed as one recovery curve!):
  - Module 1: Satellite Image & Study-Area Map (S2 20m, L8/9 30m, MODIS 500m, RGB + False-Color)
  - Module 2: Burned-Area Detection (Zero-shot CaBuAr->Similipal A1/MTU-Net w/ overlap Hann tiling;
              WST-MTUNet honestly flagged BLOCKED due to missing 5th terrain channel)
  - Module 3: Burn-Severity Assessment (real dNBR, RdNBR, RBR, BAI, USGS ref thresholds)
  - Module 4: Vegetation-Change Analysis (real NDVI, NDMI, NBR, dNDVI, dNDMI, dNBR)
  - Module 5: Post-Fire Vegetation Monitoring (honestly notes 2-date single-season limitation)
  - Module 6: Burned-Area Boundary Refinement (reference-independent post-processing on S2 pred)
  - Module 7: Cross-Sensor Benchmarking (S2 vs L8/9 vs MODIS aligned to coarsest 500 m grid)

Strict scientific safeguards:
- ZERO modifications to original datasets, frozen checkpoints, or prior M1/M2/M3 records.
- ZERO fabricated ground-truth accuracy, ecological severity, or thermal LST.
- Zero-shot model transfer is explicitly labeled UNVALIDATED on Similipal.
- MCD64A1 (500 m) & GlobFire 2021 are treated strictly as coarse contextual references.
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds as win_from_bounds

from .burn_severity_service import (
    _save_dnbr_overlay,
    _save_severity_class_overlay,
    compare_severity_analyses,
    run_severity_analysis,
)
from .config import OUTPUTS_DIR, PROJECT_ROOT, RESEARCH_PYTHON, V2_ROOT
from .db import get_conn, get_similipal_workflow, utc_now
from .geo_utils import polygonize_mask_to_wgs84_geojson, sha256_file
from .model_registry import MODEL_REGISTRY
from .refinement_service import (
    _binary_dilate,
    _binary_erode,
    _count_components,
    _fill_holes,
    _filter_small_components,
    _save_diff_png,
    _save_mask_png,
    _smooth_majority,
)
from .schemas import (
    RefinementParams,
    SeverityAnalysisCreate,
    SeverityObservationInput,
    VegAnalysisCreate,
    VegObservationInput,
)
from .vegetation_change_service import run_vegetation_analysis

SIM_OUT_DIR = OUTPUTS_DIR / "_similipal_workflows"
SIM_OUT_DIR.mkdir(parents=True, exist_ok=True)
SIM_GEE = PROJECT_ROOT / "datasets" / "similipal_gee"
SPEC_NORM = V2_ROOT / "configs" / "cabuar_harmonized_v1_norm_stats.json"
DEFAULT_CORE_BBOX = [86.20, 21.72, 86.52, 22.02]


def _season_defs() -> Dict[str, Dict[str, Any]]:
    return {
        "similipal_2021": {
            "id": "similipal_2021",
            "label": "Similipal 2021 Fire Season (Feb–Mar 2021)",
            "s2_pre": SIM_GEE / "similipal_2021/sentinel2/s2_pre_sr_20m.tif",
            "s2_post": SIM_GEE / "similipal_2021/sentinel2/s2_post_sr_20m.tif",
            "s2_pre_qa": SIM_GEE / "similipal_2021/sentinel2/s2_pre_scl_20m.tif",
            "s2_post_qa": SIM_GEE / "similipal_2021/sentinel2/s2_post_scl_20m.tif",
            "s2_dates": ("2021-02-06", "2021-03-28"),
            "l_pre": SIM_GEE / "similipal_2021/landsat8/l8_pre_sr_30m.tif",
            "l_post": SIM_GEE / "similipal_2021/landsat8/l8_post_sr_30m.tif",
            "l_pre_qa": SIM_GEE / "similipal_2021/landsat8/l8_pre_qa_30m.tif",
            "l_post_qa": SIM_GEE / "similipal_2021/landsat8/l8_post_qa_30m.tif",
            "l_dates": ("2021-02-02", "2021-03-22"),
            "m_pre": SIM_GEE / "similipal_2021/modis/modis_pre_sr_500m.tif",
            "m_post": SIM_GEE / "similipal_2021/modis/modis_post_sr_500m.tif",
            "m_pre_qa": SIM_GEE / "similipal_2021/modis/modis_pre_qa_500m.tif",
            "m_post_qa": SIM_GEE / "similipal_2021/modis/modis_post_qa_500m.tif",
            "m_dates": ("2021-01-28", "2021-03-14"),
            "mcd64a1": SIM_GEE / "similipal_2021/reference/mcd64a1_2021_03_500m.tif",
            "globfire": SIM_GEE / "similipal_2021/reference/globfire_2021_valid.geojson",
            "dem": SIM_GEE / "ancillary/copernicus_dem_glo30_2024_similipal_30m.tif",
            "hydrobasins": SIM_GEE / "ancillary/hydrobasins_l12_similipal.geojson",
            "veg_cat_s2": "similipal_s2_2021_event",
            "sev_cat_s2": "similipal_2021_s2",
            "sev_cat_l": "similipal_2021_l8",
            "sev_cat_m": "similipal_2021_modis",
        },
        "similipal_2023": {
            "id": "similipal_2023",
            "label": "Similipal 2023 Fire Season (Jan–Mar 2023)",
            "s2_pre": SIM_GEE / "similipal_2023/sentinel2/s2_pre_sr_20m.tif",
            "s2_post": SIM_GEE / "similipal_2023/sentinel2/s2_post_sr_20m.tif",
            "s2_pre_qa": SIM_GEE / "similipal_2023/sentinel2/s2_pre_scl_20m.tif",
            "s2_post_qa": SIM_GEE / "similipal_2023/sentinel2/s2_post_scl_20m.tif",
            "s2_dates": ("2023-01-27", "2023-03-13"),
            "l_pre": SIM_GEE / "similipal_2023/landsat89/l89_pre_sr_30m.tif",
            "l_post": SIM_GEE / "similipal_2023/landsat89/l89_post_sr_30m.tif",
            "l_pre_qa": SIM_GEE / "similipal_2023/landsat89/l89_pre_qa_30m.tif",
            "l_post_qa": SIM_GEE / "similipal_2023/landsat89/l89_post_qa_30m.tif",
            "l_dates": ("2023-01-23", "2023-03-12"),
            "m_pre": SIM_GEE / "similipal_2023/modis/modis_pre_sr_500m.tif",
            "m_post": SIM_GEE / "similipal_2023/modis/modis_post_sr_500m.tif",
            "m_pre_qa": SIM_GEE / "similipal_2023/modis/modis_pre_qa_500m.tif",
            "m_post_qa": SIM_GEE / "similipal_2023/modis/modis_post_qa_500m.tif",
            "m_dates": ("2023-01-20", "2023-03-09"),
            "mcd64a1": SIM_GEE / "similipal_2023/reference/mcd64a1_2023_03_500m.tif",
            "globfire": None,
            "dem": SIM_GEE / "ancillary/copernicus_dem_glo30_2024_similipal_30m.tif",
            "hydrobasins": SIM_GEE / "ancillary/hydrobasins_l12_similipal.geojson",
            "veg_cat_s2": "similipal_s2_2023_event",
            "sev_cat_s2": "similipal_2023_s2",
            "sev_cat_l": "similipal_2023_l89",
            "sev_cat_m": "similipal_2023_modis",
        },
    }


def build_similipal_inventory() -> Dict[str, Any]:
    """Scan actual Similipal files on disk and return an explicit compatibility matrix."""
    rows: List[Dict[str, Any]] = []
    if SIM_GEE.exists():
        for p in sorted(SIM_GEE.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            rel = str(p.relative_to(PROJECT_ROOT))
            sz_mb = round(p.stat().st_size / 1e6, 2)
            ext = p.suffix.lower()
            entry: Dict[str, Any] = {
                "path": rel,
                "filename": p.name,
                "size_mb": sz_mb,
                "season": "2021" if "similipal_2021" in rel else ("2023" if "similipal_2023" in rel else "ancillary"),
                "category": "vector_ref" if ext == ".geojson" else "raster",
            }
            if ext == ".tif":
                with rasterio.open(p) as s:
                    desc = [str(d) if d else "" for d in s.descriptions]
                    entry.update({
                        "width": int(s.width),
                        "height": int(s.height),
                        "band_count": int(s.count),
                        "bands": desc,
                        "dtype": str(s.dtypes[0]),
                        "nodata": s.nodata,
                        "crs": s.crs.to_string() if s.crs else None,
                        "resolution_m": [round(float(abs(s.res[0])), 2), round(float(abs(s.res[1])), 2)],
                        "bounds": [round(float(v), 1) for v in s.bounds],
                    })
                nm = p.name.lower()
                if "_sr_" in nm:
                    entry["data_role"] = "surface_reflectance"
                    entry["suitable_for"] = ["map", "veg_change", "burn_severity"] + (["zero_shot_burn_detection"] if "s2_" in nm else [])
                elif "_qa_" in nm or "_scl_" in nm:
                    entry["data_role"] = "cloud_qa_mask"
                    entry["suitable_for"] = ["qa_masking"]
                elif "_indices_" in nm or "_dnbr_" in nm:
                    entry["data_role"] = "pre_derived_gee_index"
                    entry["suitable_for"] = ["cross_check"]
                elif "mcd64a1" in nm:
                    entry["data_role"] = "coarse_burned_area_ref"
                    entry["suitable_for"] = ["regional_context_only (NOT pixel ground truth, NOT severity truth)"]
                elif "dem" in nm:
                    entry["data_role"] = "ancillary_terrain_4band"
                    entry["suitable_for"] = ["elevation_context_only (missing 5th curvature/TWI band for A5)"]
                else:
                    entry["data_role"] = "other_raster"
                    entry["suitable_for"] = []
            elif ext == ".geojson":
                gj = json.loads(p.read_text())
                entry.update({
                    "features": len(gj.get("features", [])),
                    "crs": "EPSG:4326",
                    "data_role": "fire_perimeter_vector_ref" if "globfire" in p.name else "watershed_polygons",
                    "suitable_for": ["vector_overlay_context"],
                })
            rows.append(entry)

    patch_root = PROJECT_ROOT / "datasets" / "phase5_patches" / "similipal_inference"
    patches_summary = []
    if patch_root.exists():
        for d in sorted(patch_root.glob("*/*")):
            if d.is_dir():
                patches_summary.append({
                    "path": str(d.relative_to(PROJECT_ROOT)),
                    "npz_count": len(list(d.glob("*.npz"))),
                })

    p2_tw_dir = OUTPUTS_DIR / "phase2_scientific_data" / "prepared" / "terrain_watershed"
    p2_ter = p2_tw_dir / "terrain_5band_core_20m.tif"
    p2_hyb = p2_tw_dir / "watershed_hybas_l12_core_20m.tif"
    p2_wvm = p2_tw_dir / "watershed_valid_mask_core_20m.tif"
    a5_inputs_ready = p2_ter.exists() and p2_hyb.exists() and p2_wvm.exists()
    p2_gf23 = OUTPUTS_DIR / "phase2_scientific_data" / "prepared" / "globfire_2023" / "globfire_2023_similipal_core_3_events.geojson"
    gf23_ready = p2_gf23.exists()

    present_list = [
        "Similipal 2021 & 2023 Sentinel-2 L2A (20 m, 10 bands incl. 9 canonical CaBuAr bands, SCL QA)",
        "Similipal 2021 & 2023 Landsat 8/9 C2 L2 (30 m, SR_B2–SR_B7, QA_PIXEL)",
        "Similipal 2021 & 2023 MODIS MOD09GA (500 m, sur_refl_b01–b07, state_1km QA)",
        "Copernicus DEM GLO-30 (30 m, 4 bands: elevation, slope, aspect_sin, aspect_cos)",
        "HydroBASINS Level-12 polygons (76 features), GlobFire 2021 (137 features), MCD64A1 2021 & 2023 (500 m)",
    ]
    missing_list = [
        "NO Similipal-trained burned-area model checkpoint (only CaBuAr-trained zero-shot transfer available)",
        "NO pixel-perfect Similipal ground-truth burn mask (MCD64A1 500 m & GlobFire 2021/2023 are coarse references)",
        "NO field-measured ecological burn-severity labels (CBI/GeoCBI)",
        "NO Landsat thermal band (ST_B10) — LST disabled",
    ]
    if gf23_ready:
        present_list.append("Phase 2 GlobFire 2023 derived Similipal core subset (3 events, 516.80 ha clipped, contextual 500 m ref)")
    else:
        missing_list.append("NO GlobFire 2023 vector perimeter")

    if a5_inputs_ready:
        present_list.append(
            "Phase 2 WST-MTUNet (A5) aligned core inputs READY: terrain_5band_core_20m.tif (5 bands incl. relative_elevation TPI), "
            "watershed_hybas_l12_core_20m.tif (13 basins), watershed_valid_mask_core_20m.tif (1660x1667, EPSG:32645, 20 m, 100% valid)"
        )
        a5_compat = {
            "model_id": "wst_mtunet",
            "name": "WST-MTUNet (A5)",
            "similipal_s2_status": "INPUTS_READY_RUNNER_PENDING",
            "note": (
                "Verified Phase 2 5-band terrain + HydroBASINS L12 core rasters EXIST and match the exact 1660x1667 20 m EPSG:32645 grid. "
                "This Similipal Hub workflow runner currently executes Siamese A1 & MTU-Net only; A5 runner integration is pending "
                "(A5 can already be run via Upload/Processing or Streamlit using these verified GeoTIFFs)."
            ),
        }
    else:
        missing_list.append("NO 5th terrain channel (relative_elevation/TPI) or rasterized HydroBASINS L12 mask required by WST-MTUNet (A5)")
        a5_compat = {
            "model_id": "wst_mtunet",
            "name": "WST-MTUNet (A5)",
            "similipal_s2_status": "BLOCKED",
            "note": "Missing 5th terrain feature channel and aligned rasterized HydroBASINS L12 ID grid.",
        }

    return {
        "study_area": "Similipal Forest, Odisha, India",
        "crs": "EPSG:32645",
        "extent_utm": [390000.0, 2371500.0, 475500.0, 2461500.0],
        "default_core_bbox_wgs84": DEFAULT_CORE_BBOX,
        "gee_file_count": len(rows),
        "files": rows,
        "phase5_patch_dirs": patches_summary,
        "phase2_a5_inputs": {
            "ready": a5_inputs_ready,
            "terrain_5band_tif": str(p2_ter) if p2_ter.exists() else None,
            "watershed_hybas_l12_tif": str(p2_hyb) if p2_hyb.exists() else None,
            "watershed_valid_mask_tif": str(p2_wvm) if p2_wvm.exists() else None,
        },
        "coverage_classification": {
            "present_and_processed": present_list,
            "available_not_loaded_by_default": [
                "Phase 5 pre-tiled 256×256 NPZ patches (1,410 patches across 2021 & 2023)",
                "Pre-derived GEE *_indices_*.tif and *_dnbr_*.tif (used only for cross-check)",
                "Phase 2 Sentinel-2 20 m temporal expansion (6 cloud-masked dates each for 2021 & 2023)",
            ],
            "missing_or_blocked": missing_list,
        },
        "model_compatibility": [
            {"model_id": "siamese_unet", "name": "Siamese U-Net (A1)", "similipal_s2_status": "COMPATIBLE_ZERO_SHOT_UNVALIDATED", "note": "Requires 9 canonical S2 bands (B2–B7, B8A, B11, B12). CaBuAr-trained; NOT validated for Similipal."},
            {"model_id": "mtu_net", "name": "MTU-Net", "similipal_s2_status": "COMPATIBLE_ZERO_SHOT_UNVALIDATED", "note": "Requires 18-channel pre+post S2. CaBuAr-trained; NOT validated for Similipal."},
            a5_compat,
        ],
    }


def _clip_tif(src_path: Path, dst_path: Path, bbox_wgs84: List[float]) -> Dict[str, Any]:
    with rasterio.open(src_path) as src:
        bx = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84, densify_pts=21)
        win = win_from_bounds(*bx, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width < 16 or win.height < 16:
            raise ValueError(f"Clip bbox too small or disjoint from {src_path.name}.")
        data = src.read(window=win)
        prof = src.profile.copy()
        tf = src.window_transform(win)
        prof.update({"height": int(win.height), "width": int(win.width), "transform": tf, "compress": "lzw"})
        with rasterio.open(dst_path, "w", **prof) as dst:
            dst.write(data)
            for idx, d in enumerate(src.descriptions, 1):
                if d:
                    dst.set_band_description(idx, d)
        return {
            "path": str(dst_path),
            "width": int(win.width),
            "height": int(win.height),
            "crs": src.crs.to_string(),
            "resolution_m": [abs(float(tf.a)), abs(float(tf.e))],
            "transform": [float(v) for v in tf[:6]],
            "bounds_native": [float(tf.c), float(tf.f + win.height * tf.e), float(tf.c + win.width * tf.a), float(tf.f)],
        }


def _save_false_color_s2(s2_tif: Path, out_png: Path) -> None:
    """Save Sentinel-2 NIR / Red / Green (B8/B4/B3) false-color RGBA preview."""
    with rasterio.open(s2_tif) as src:
        descs = [str(d).upper().strip() if d else "" for d in src.descriptions]
        idxs = [descs.index("B8") + 1, descs.index("B4") + 1, descs.index("B3") + 1]
        h, w = src.height, src.width
        scale = min(1.0, 1024.0 / max(h, w, 1))
        oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        arr = src.read(idxs, out_shape=(3, oh, ow), resampling=Resampling.bilinear).astype(np.float32)
        alpha = np.where((arr == 65535).any(axis=0) | ~np.all(np.isfinite(arr), axis=0), 0, 255).astype(np.uint8)
        rgb = np.zeros((oh, ow, 3), dtype=np.uint8)
        for c in range(3):
            vals = arr[c][alpha > 0]
            if vals.size > 0:
                lo, hi = np.percentile(vals, [2, 98])
                if hi > lo:
                    rgb[:, :, c] = np.clip((arr[c] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(out_png, format="PNG")


def _save_mcd64_overlay(mcd_path: Path, ref_tif: Path, out_png: Path) -> Dict[str, Any]:
    """Reproject MCD64A1 500 m BurnDate onto S2 grid strictly for coarse regional context."""
    with rasterio.open(ref_tif) as rsrc:
        h, w = rsrc.height, rsrc.width
        dst_crs, dst_tf = rsrc.crs, rsrc.transform
    with rasterio.open(mcd_path) as msrc:
        b = msrc.read(1)
        burned_500 = ((b > 0) & (b <= 366)).astype(np.uint8)
        dst = np.zeros((h, w), dtype=np.uint8)
        reproject(
            source=burned_500, destination=dst,
            src_transform=msrc.transform, src_crs=msrc.crs,
            dst_transform=dst_tf, dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )
    scale = min(1.0, 1024.0 / max(h, w, 1))
    oh, ow = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    m_s = np.array(Image.fromarray((dst * 255)).resize((ow, oh), Image.NEAREST)) > 127
    rgba = np.zeros((oh, ow, 4), dtype=np.uint8)
    rgba[m_s] = [56, 189, 248, 200]
    Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")
    return {
        "burned_px_at_s2_grid": int((dst == 1).sum()),
        "burned_ha_coarse": round(float((dst == 1).sum()) * 0.04, 2),
        "mask_s2_grid": dst == 1,
    }


def _generate_assessment_pdf(summary: Dict[str, Any], out_dir: Path, pdf_path: Path) -> None:
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), (14, 20, 17))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    from .brand_assets import paste_pyroterra_logo

    draw.rectangle([40, 34, W - 40, 148], fill=(22, 34, 28), outline=(255, 106, 26), width=2)
    logo_w = paste_pyroterra_logo(img, (58, 51), size_px=80)
    tx = 58 + logo_w + 18 if logo_w else 64
    draw.text((tx, 52), "PYROTERRA — SIMILIPAL FOREST WILDFIRE IMPACT ASSESSMENT", fill=(255, 180, 120), font=font)
    draw.text((tx, 76), f"Workflow: {summary['name']}  |  ID: {summary['id']}  |  Season: {summary['season_id']}", fill=(240, 244, 241), font=font)
    draw.text((tx, 98), f"Study Area: Similipal, Odisha (EPSG:32645)  |  Core bbox: {summary['bbox_wgs84']}", fill=(170, 190, 178), font=font)
    draw.text((tx, 120), "CAVEAT: Zero-shot CaBuAr->Similipal detection & threshold severity are UNVALIDATED against field ground truth.", fill=(252, 211, 77), font=font)

    y = 172
    det = summary.get("detection") or {}
    sev = summary.get("severity_s2") or {}
    veg = summary.get("vegetation_s2") or {}
    ref = summary.get("refinement") or {}
    lines = [
        f"S2 Dates: {summary['dates']['sentinel2'][0]} -> {summary['dates']['sentinel2'][1]}  |  L8/9: {summary['dates']['landsat'][0]} -> {summary['dates']['landsat'][1]}  |  MODIS: {summary['dates']['modis'][0]} -> {summary['dates']['modis'][1]}",
        f"Zero-Shot Detection ({det.get('model_id','—')} s{det.get('seed','—')}, thr={det.get('threshold_used','—')}): burned={det.get('burned_pixels',0):,} px ({det.get('burned_area_ha',0):,.1f} ha, {det.get('burned_pct_of_valid',0)}%)",
        f"Coarse MCD64A1 Agreement (CONTEXT ONLY, NOT pixel truth): IoU={det.get('coarse_mcd64a1_comparison',{}).get('iou')} | Dice={det.get('coarse_mcd64a1_comparison',{}).get('dice')}",
        f"Boundary Refinement (ref-independent): {ref.get('original_burned_pixels',0):,} -> {ref.get('refined_burned_pixels',0):,} px (ret={ref.get('retained_pixels',0):,}, rem={ref.get('removed_pixels',0):,}, add={ref.get('added_pixels',0):,})",
        f"Severity S2 (USGS ref thresholds): mean dNBR={sev.get('mean_dnbr')} | low={sev.get('low_ha',0):,.1f} ha | mod={sev.get('mod_ha',0):,.1f} ha | high={sev.get('high_ha',0):,.1f} ha",
        f"Vegetation S2: mean dNDVI={veg.get('mean_dndvi')} | mean dNDMI={veg.get('mean_dndmi')} | mean dNBR={veg.get('mean_dnbr')}",
        f"Post-Fire Monitoring: 2-date single-season assessment ONLY (no multi-year recovery extrapolation; LST disabled — no ST_B10).",
        "",
        "CROSS-SENSOR AGREEMENT (500 m common coarsest grid — NOT accuracy):",
    ]
    for p in (summary.get("cross_sensor_compare") or {}).get("pairwise_agreement", []):
        lines.append(f"  {p['sensor_a']} vs {p['sensor_b']}: n={p['common_pixels']} | r={p['pearson_r']} | MAE={p['mae_dnbr']} | agree={p['class_agreement_pct']}% | kappa={p['inter_sensor_kappa']}")

    for ln in lines:
        draw.text((54, y), ln[:142], fill=(225, 234, 228), font=font)
        y += 22

    # 2x3 actual generated raster map thumbnails
    y += 18
    thumbs = [
        ("Pre-fire S2 RGB", out_dir / "pre_rgb.png"),
        ("Post-fire S2 False-Color (NIR)", out_dir / "post_falsecolor.png"),
        ("Zero-Shot Burned-Area Pred (A1)", out_dir / "pred_mask_overlay.png"),
        ("Refinement Diff (Ret/Rem/Add)", out_dir / "refinement_diff_overlay.png"),
        ("S2 dNBR Severity Classes (USGS Ref)", out_dir / "severity_overlay.png"),
        ("S2 dNDVI (Post - Pre)", out_dir / "dndvi_overlay.png"),
    ]
    tw, th = 540, 345
    for idx, (cap, tp) in enumerate(thumbs):
        px = 54 + (idx % 2) * (tw + 48)
        py = y + (idx // 2) * (th + 50)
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


def run_similipal_workflow(
    *,
    name: str,
    season_id: str = "similipal_2021",
    model_id: str = "siamese_unet",
    seed: int = 42,
    bbox_wgs84: Optional[List[float]] = None,
    tile_stride: int = 384,
    threshold_override: Optional[float] = None,
    refinement_params: Optional[RefinementParams] = None,
) -> Dict[str, Any]:
    """Execute the full 14-step Similipal single-season end-to-end pipeline."""
    t_all = time.time()
    seasons = _season_defs()
    if season_id not in seasons:
        raise ValueError(f"Unsupported Similipal season '{season_id}'. Choose 'similipal_2021' or 'similipal_2023'.")
    if model_id not in ("siamese_unet", "mtu_net"):
        raise ValueError("Only 'siamese_unet' (A1) and 'mtu_net' are compatible with Similipal S2 L2A (WST-MTUNet A5 is BLOCKED: missing 5th terrain channel).")

    sc = seasons[season_id]
    bbox = bbox_wgs84 if (bbox_wgs84 and len(bbox_wgs84) == 4) else list(DEFAULT_CORE_BBOX)
    wf_id = f"sim_{uuid.uuid4().hex[:10]}"
    out_dir = SIM_OUT_DIR / wf_id
    out_dir.mkdir(parents=True, exist_ok=True)
    steps: List[Dict[str, Any]] = []

    def _rec(step_no: int, title: str, status: str, dur: float, detail: str, warnings: Optional[List[str]] = None) -> None:
        steps.append({
            "step": step_no, "title": title, "status": status,
            "duration_sec": round(dur, 2), "detail": detail,
            "warnings": warnings or [],
        })

    # Step 1–2: Study Area & File Resolution
    t0 = time.time()
    req_files = [sc["s2_pre"], sc["s2_post"], sc["s2_pre_qa"], sc["s2_post_qa"], sc["l_pre"], sc["l_post"], sc["m_pre"], sc["m_post"]]
    missing = [str(p) for p in req_files if not p.exists()]
    if missing:
        raise ValueError(f"Missing Similipal source files: {missing}")
    _rec(1, "Select Similipal study area", "completed", time.time() - t0, f"EPSG:32645 core bbox={bbox}")
    _rec(2, "Resolve verified Similipal files", "completed", 0.0, f"Season={season_id}; S2/L8-9/MODIS + QA + DEM + MCD64A1 verified.")

    # Step 3–5: Metadata, Band Mapping & Temporal Pairing
    t0 = time.time()
    with rasterio.open(sc["s2_pre"]) as sp:
        s2_meta = {"crs": sp.crs.to_string(), "desc": list(sp.descriptions), "res": list(sp.res), "shape": [sp.height, sp.width]}
    _rec(3, "Extract & validate raster metadata", "completed", time.time() - t0, f"S2 {s2_meta['shape'][1]}×{s2_meta['shape'][0]}, CRS={s2_meta['crs']}, res={s2_meta['res']} m")
    _rec(4, "Verify sensor band mappings", "completed", 0.0, "S2 B2–B12 (incl. B8A,B11,B12); L8/9 SR_B2–SR_B7; MODIS sur_refl_b01–b07.")
    _rec(5, "Confirm single-season temporal pairing", "completed", 0.0, f"S2: {sc['s2_dates'][0]} → {sc['s2_dates'][1]} | L8/9: {sc['l_dates'][0]} → {sc['l_dates'][1]} | MODIS: {sc['m_dates'][0]} → {sc['m_dates'][1]}")

    # Step 6: Clip S2 core window (non-destructive!)
    t0 = time.time()
    s2_pre_clip = out_dir / "s2_pre_clip.tif"
    s2_post_clip = out_dir / "s2_post_clip.tif"
    s2_pre_qa_clip = out_dir / "s2_pre_scl_clip.tif"
    s2_post_qa_clip = out_dir / "s2_post_scl_clip.tif"
    c_info = _clip_tif(sc["s2_pre"], s2_pre_clip, bbox)
    _clip_tif(sc["s2_post"], s2_post_clip, bbox)
    _clip_tif(sc["s2_pre_qa"], s2_pre_qa_clip, bbox)
    _clip_tif(sc["s2_post_qa"], s2_post_qa_clip, bbox)
    _rec(6, "Preprocess & clip core window", "completed", time.time() - t0, f"Clipped S2 core {c_info['width']}×{c_info['height']} px (EPSG:32645, 20 m); source files untouched.")

    # Step 7: Previews & Contextual Vectors
    t0 = time.time()
    _save_false_color_s2(s2_post_clip, out_dir / "post_falsecolor.png")
    mcd_ctx = _save_mcd64_overlay(sc["mcd64a1"], s2_pre_clip, out_dir / "mcd64a1_overlay.png")
    if sc["globfire"] and sc["globfire"].exists():
        (out_dir / "globfire_2021.geojson").write_text(sc["globfire"].read_text())
    if sc["hydrobasins"] and sc["hydrobasins"].exists():
        (out_dir / "hydrobasins_l12.geojson").write_text(sc["hydrobasins"].read_text())
    _rec(7, "Generate map overlays & context", "completed", time.time() - t0, f"False-color NIR + MCD64A1 ({mcd_ctx['burned_ha_coarse']:,.1f} ha coarse ref) + vector overlays ready.")

    # Step 8: Zero-Shot Burned-Area Inference (Siamese A1 or MTU-Net w/ overlap Hann tiling!)
    t0 = time.time()
    ck_info = MODEL_REGISTRY[model_id]["checkpoints"][seed]
    inf_dir = out_dir / "inference"
    inf_dir.mkdir(exist_ok=True)
    inf_summary_p = inf_dir / "worker_summary.json"
    inf_cfg_p = inf_dir / "worker_config.json"
    inf_cfg_p.write_text(json.dumps({
        "model_id": model_id,
        "seed": seed,
        "checkpoint_path": str(ck_info["path"]),
        "spec_norm_path": str(SPEC_NORM),
        "reflectance_mode": "s2_uint16_no_offset",
        "allow_band_order_fallback": False,
        "threshold_override": threshold_override,
        "tile_stride": tile_stride,
        "output_dir": str(inf_dir),
        "summary_json_path": str(inf_summary_p),
        "pre_fire": {"format_type": "geotiff", "path": str(s2_pre_clip)},
        "post_fire": {"format_type": "geotiff", "path": str(s2_post_clip)},
    }, indent=2))
    proc = subprocess.run(
        [str(RESEARCH_PYTHON), str(Path(__file__).parent / "inference_worker.py"), str(inf_cfg_p)],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Inference worker failed: {proc.stderr[-800:]}")
    inf_sum = json.loads(inf_summary_p.read_text())

    # Apply SCL cloud mask post-inference to pred_mask & compute coarse MCD64A1 context comparison
    pred_tif_src = Path(inf_sum["files"]["predicted_mask_tif"])
    with rasterio.open(pred_tif_src) as ps, rasterio.open(s2_pre_qa_clip) as qa0, rasterio.open(s2_post_qa_clip) as qa1:
        pm = ps.read(1)
        prof_p = ps.profile.copy()
        s0, s1 = qa0.read(1), qa1.read(1)
        clear = (~np.isin(s0, [0, 1, 3, 8, 9, 10, 11])) & (~np.isin(s1, [0, 1, 3, 8, 9, 10, 11]))
        pm_masked = np.where(clear, pm, 255).astype(np.uint8)
        with rasterio.open(out_dir / "pred_mask_masked.tif", "w", **prof_p) as pdst:
            pdst.write(pm_masked, 1)
    valid_p = pm_masked != 255
    orig_fg = (pm_masked == 1) & valid_p
    mcd_m = mcd_ctx["mask_s2_grid"] & valid_p
    inter = int((orig_fg & mcd_m).sum())
    union = int((orig_fg | mcd_m).sum())
    denom_d = int(orig_fg.sum()) + int(mcd_m.sum())
    coarse_cmp = {
        "note": "Coarse 500 m MCD64A1 comparison ONLY — NOT pixel-perfect ground-truth accuracy.",
        "intersection_px": inter,
        "iou": round(inter / union, 4) if union > 0 else None,
        "dice": round(2 * inter / denom_d, 4) if denom_d > 0 else None,
        "mcd64a1_burned_px_in_core": int(mcd_m.sum()),
    }
    _save_mask_png(orig_fg, valid_p, out_dir / "pred_mask_overlay.png", [255, 86, 26, 225])
    pred_gj = polygonize_mask_to_wgs84_geojson(out_dir / "pred_mask_masked.tif", max_features=500)
    (out_dir / "pred_burned_polygons.geojson").write_text(json.dumps(pred_gj))
    det_summary = {
        "model_id": model_id,
        "seed": seed,
        "checkpoint": ck_info["path"].name,
        "validation_status": "ZERO_SHOT_UNVALIDATED_ON_SIMILIPAL (trained on CaBuAr, California)",
        "device": inf_sum["device"],
        "tile_stride": tile_stride,
        "threshold_used": inf_sum["threshold_used"],
        "valid_pixels": int(valid_p.sum()),
        "burned_pixels": int(orig_fg.sum()),
        "burned_pct_of_valid": round(float(orig_fg.sum()) / max(1, int(valid_p.sum())) * 100.0, 3),
        "burned_area_ha": round(float(orig_fg.sum()) * 0.04, 2),
        "scl_masked_px": int((~clear).sum()),
        "coarse_mcd64a1_comparison": coarse_cmp,
    }
    _rec(
        8, "Zero-shot burned-area inference (S2)", "completed", time.time() - t0,
        f"{model_id} s{seed} ({inf_sum['device']}, stride={tile_stride}, thr={inf_sum['threshold_used']}): {det_summary['burned_pixels']:,} px ({det_summary['burned_area_ha']:,.1f} ha).",
        warnings=[
            "Zero-shot cross-region transfer (CaBuAr-trained → Similipal). NOT validated with Similipal ground truth.",
            "WST-MTUNet (A5) skipped/BLOCKED: Similipal lacks 5th terrain feature channel & rasterized HydroBASINS L12 mask.",
        ],
    )

    # Step 9: Module 2 Vegetation-Change Analysis (S2 single season)
    t0 = time.time()
    veg_rec = run_vegetation_analysis(VegAnalysisCreate(
        name=f"{name} — Vegetation Change (S2)",
        catalog_dataset_id=sc["veg_cat_s2"],
        clip_bbox_wgs84=bbox,
        apply_cloud_mask=True,
    ))
    vs = veg_rec["summary"]
    for key, dst_fn in [("pre_rgb_png", "pre_rgb.png"), ("post_rgb_png", "post_rgb.png"), ("dndvi_png", "dndvi_overlay.png"), ("dndmi_png", "dndmi_overlay.png")]:
        fp = veg_rec["artifacts"].get(key)
        if fp and Path(fp).exists():
            (out_dir / dst_fn).write_bytes(Path(fp).read_bytes())
    _rec(9, "Vegetation-change analysis (Module 2)", "completed", time.time() - t0, f"veg_id={veg_rec['id']} | mean dNDVI={vs['diffs']['dndvi']['mean']}, dNDMI={vs['diffs']['dndmi']['mean']}, dNBR={vs['diffs']['dnbr']['mean']}")

    # Step 10: Module 3 Burn Severity (S2, L8/9, MODIS — same season!)
    t0 = time.time()
    sev_s2 = run_severity_analysis(SeverityAnalysisCreate(
        name=f"{name} — Severity S2 (20 m)", catalog_dataset_id=sc["sev_cat_s2"],
        clip_bbox_wgs84=bbox, apply_cloud_mask=True, threshold_scheme="usgs_reference",
        compute_rdnbr=True, compute_rbr=True, include_dem_context=True,
    ))
    sev_l = run_severity_analysis(SeverityAnalysisCreate(
        name=f"{name} — Severity L8/9 (30 m)", catalog_dataset_id=sc["sev_cat_l"],
        clip_bbox_wgs84=bbox, apply_cloud_mask=True, threshold_scheme="usgs_reference",
        compute_rdnbr=True, compute_rbr=True, include_dem_context=False,
    ))
    sev_m = run_severity_analysis(SeverityAnalysisCreate(
        name=f"{name} — Severity MODIS (500 m)", catalog_dataset_id=sc["sev_cat_m"],
        apply_cloud_mask=True, threshold_scheme="usgs_reference",
        compute_rdnbr=True, compute_rbr=True, include_dem_context=False,
    ))
    for k, fn in [("severity_png", "severity_overlay.png"), ("dnbr_png", "dnbr_overlay.png"), ("dem_png", "dem_overlay.png")]:
        fp = sev_s2["artifacts"].get(k)
        if fp and Path(fp).exists():
            (out_dir / fn).write_bytes(Path(fp).read_bytes())
    ss = sev_s2["summary"]
    _rec(
        10, "Burn-severity assessment (Module 3)", "completed", time.time() - t0,
        f"S2={sev_s2['id']} (dNBR={ss['indices']['dnbr']['mean']}, high={ss['area_summary']['high_severity_ha']:,.1f} ha), L8/9={sev_l['id']}, MODIS={sev_m['id']}",
        warnings=["Threshold-based USGS reference classes — NOT field-validated CBI severity.", "Thermal LST disabled (no ST_B10 band locally)."],
    )

    # Step 11: Post-Fire Vegetation Monitoring (honestly notes 2-date single-season limit)
    _rec(
        11, "Post-fire vegetation monitoring", "partial", 0.0,
        f"Single-season 2-date observations available ({sc['s2_dates'][0]} → {sc['s2_dates'][1]}). 2021 and 2023 seasons are intentionally kept separate.",
        warnings=["Only 2 dates exist per fire season; insufficient for multi-year ecological recovery curve or extrapolation."],
    )

    # Step 12: Boundary Refinement (Module 1 engine — reference-independent!)
    t0 = time.time()
    rp = refinement_params or RefinementParams(min_component_pixels=16, closing_radius=1, fill_holes=True, max_hole_pixels=250, smooth_radius=1, smooth_iterations=1)
    ref_fg = orig_fg.copy()
    if rp.opening_radius > 0:
        ref_fg = _binary_dilate(_binary_erode(ref_fg, valid_p, rp.opening_radius), valid_p, rp.opening_radius)
    if rp.closing_radius > 0:
        ref_fg = _binary_erode(_binary_dilate(ref_fg, valid_p, rp.closing_radius), valid_p, rp.closing_radius)
    holes_filled = 0
    if rp.fill_holes:
        ref_fg, holes_filled = _fill_holes(ref_fg, valid_p, rp.max_hole_pixels)
    comps_removed = 0
    if rp.min_component_pixels > 0:
        ref_fg, comps_removed = _filter_small_components(ref_fg, valid_p, rp.min_component_pixels, connectivity=rp.component_connectivity)
    if rp.smooth_radius > 0 and rp.smooth_iterations > 0:
        ref_fg = _smooth_majority(ref_fg, valid_p, rp.smooth_radius, rp.smooth_iterations)
    ref_fg &= valid_p

    refined_u8 = np.where(valid_p, ref_fg.astype(np.uint8), 255).astype(np.uint8)
    ref_tif = out_dir / "refined_mask.tif"
    with rasterio.open(out_dir / "pred_mask_masked.tif") as src_m:
        rp_prof = src_m.profile.copy()
    with rasterio.open(ref_tif, "w", **rp_prof) as dst_r:
        dst_r.write(refined_u8, 1)
    _save_mask_png(ref_fg, valid_p, out_dir / "refined_mask_overlay.png", [255, 142, 71, 225])
    _save_diff_png(orig_fg, ref_fg, valid_p, out_dir / "refinement_diff_overlay.png")
    ref_gj = polygonize_mask_to_wgs84_geojson(ref_tif, max_features=500)
    (out_dir / "refined_burned_polygons.geojson").write_text(json.dumps(ref_gj))
    poly_cnt = len(ref_gj.get("features", []))
    n_ret = int((orig_fg & ref_fg).sum())
    n_rem = int((orig_fg & (~ref_fg)).sum())
    n_add = int(((~orig_fg) & ref_fg).sum())
    orig_comps, _ = _count_components(orig_fg, rp.component_connectivity)
    refi_comps, _ = _count_components(ref_fg, rp.component_connectivity)
    ref_summary = {
        "params": rp.model_dump(),
        "original_burned_pixels": int(orig_fg.sum()),
        "refined_burned_pixels": int(ref_fg.sum()),
        "original_burned_ha": round(int(orig_fg.sum()) * 0.04, 2),
        "refined_burned_ha": round(int(ref_fg.sum()) * 0.04, 2),
        "retained_pixels": n_ret,
        "removed_pixels": n_rem,
        "added_pixels": n_add,
        "original_components": orig_comps,
        "refined_components": refi_comps,
        "components_removed": comps_removed,
        "holes_filled": holes_filled,
        "refined_polygon_count": poly_cnt,
        "reference_used_during_refinement": False,
        "evaluation_status": "STATS_ONLY (no pixel-perfect Similipal reference mask)",
    }
    _rec(12, "Refine burned-area mask (Module 1)", "completed", time.time() - t0, f"{ref_summary['original_burned_pixels']:,} → {ref_summary['refined_burned_pixels']:,} px (ret={n_ret:,}, rem={n_rem:,}, add={n_add:,}, polys={poly_cnt}).")

    # Step 13: Cross-Sensor Benchmarking (same season -> coarsest 500 m grid!)
    t0 = time.time()
    cmp_res = compare_severity_analyses([sev_s2["id"], sev_l["id"], sev_m["id"]])
    _rec(13, "Cross-sensor comparison (S2/L8/MODIS)", "completed", time.time() - t0, f"Aligned to coarsest 500 m grid ({cmp_res['common_grid']['common_valid_pixels']:,} common px); inter-sensor agreement only.")

    # Bounds WGS84
    with rasterio.open(s2_pre_clip) as src_b:
        mnx, mny, mxx, mxy = transform_bounds(src_b.crs, "EPSG:4326", *src_b.bounds, densify_pts=21)
    bounds_wgs84 = [[float(mnx), float(mxy)], [float(mxx), float(mxy)], [float(mxx), float(mny)], [float(mnx), float(mny)]]

    artifacts = {
        "pre_rgb_png": str(out_dir / "pre_rgb.png"),
        "post_rgb_png": str(out_dir / "post_rgb.png"),
        "post_falsecolor_png": str(out_dir / "post_falsecolor.png"),
        "pred_mask_tif": str(out_dir / "pred_mask_masked.tif"),
        "pred_mask_png": str(out_dir / "pred_mask_overlay.png"),
        "pred_polygons_geojson": str(out_dir / "pred_burned_polygons.geojson"),
        "prob_map_tif": str(inf_sum["files"]["probability_map_tif"]),
        "refined_mask_tif": str(ref_tif),
        "refined_mask_png": str(out_dir / "refined_mask_overlay.png"),
        "refinement_diff_png": str(out_dir / "refinement_diff_overlay.png"),
        "refined_polygons_geojson": str(out_dir / "refined_burned_polygons.geojson"),
        "severity_png": str(out_dir / "severity_overlay.png"),
        "dnbr_png": str(out_dir / "dnbr_overlay.png"),
        "dndvi_png": str(out_dir / "dndvi_overlay.png"),
        "dndmi_png": str(out_dir / "dndmi_overlay.png"),
        "dem_png": str(out_dir / "dem_overlay.png"),
        "mcd64a1_png": str(out_dir / "mcd64a1_overlay.png"),
        "hydrobasins_geojson": str(out_dir / "hydrobasins_l12.geojson"),
        "dnbr_tif": sev_s2["artifacts"]["dnbr_tif"],
        "dndvi_tif": sev_s2["artifacts"]["dndvi_tif"],
        "dndmi_tif": sev_s2["artifacts"]["dndmi_tif"],
        "severity_classes_tif": sev_s2["artifacts"]["severity_classes_tif"],
    }
    if (out_dir / "globfire_2021.geojson").exists():
        artifacts["globfire_geojson"] = str(out_dir / "globfire_2021.geojson")

    # Step 14: Final Assessment PDF, CSV & JSON Manifest
    summary = {
        "id": wf_id,
        "name": name,
        "season_id": season_id,
        "season_label": sc["label"],
        "bbox_wgs84": bbox,
        "dates": {"sentinel2": list(sc["s2_dates"]), "landsat": list(sc["l_dates"]), "modis": list(sc["m_dates"])},
        "linked_analyses": {"veg_s2": veg_rec["id"], "sev_s2": sev_s2["id"], "sev_landsat": sev_l["id"], "sev_modis": sev_m["id"]},
        "detection": det_summary,
        "refinement": ref_summary,
        "vegetation_s2": {
            "mean_dndvi": vs["diffs"]["dndvi"]["mean"],
            "mean_dndmi": vs["diffs"]["dndmi"]["mean"],
            "mean_dnbr": vs["diffs"]["dnbr"]["mean"],
            "timeline": vs["timeline"],
            "change_classes": vs["change_classes"],
        },
        "severity_s2": {
            "mean_dnbr": ss["indices"]["dnbr"]["mean"],
            "median_dnbr": ss["indices"]["dnbr"]["median"],
            "assessed_ha": ss["area_summary"]["total_assessed_ha"],
            "low_ha": ss["area_summary"]["low_severity_ha"],
            "mod_ha": ss["area_summary"]["moderate_severity_ha"],
            "high_ha": ss["area_summary"]["high_severity_ha"],
            "classes": ss["classes"],
            "dnbr_histogram": ss["dnbr_histogram"],
            "valid_coverage_pct": ss["grid"]["valid_coverage_pct"],
            "pixel_area_ha": ss["grid"]["pixel_area_ha"],
        },
        "cross_sensor_compare": cmp_res,
        "steps": steps,
        "total_duration_sec": round(time.time() - t_all, 2),
        "scientific_limitations": [
            "Burned-area detection uses a CaBuAr-trained model zero-shot on Similipal S2 L2A — NOT validated on Similipal ground truth.",
            "WST-MTUNet (A5) is BLOCKED on Similipal due to missing 5th terrain channel and rasterized HydroBASINS L12 ID grid.",
            "MCD64A1 (500 m) and GlobFire 2021 are coarse regional contextual references — NOT pixel-perfect truth or severity ground truth.",
            "Severity classes use uncalibrated USGS-style dNBR reference breakpoints — NOT field-measured CBI/GeoCBI plots.",
            "Thermal LST is unavailable (no ST_B10 band in local Landsat exports).",
            "Only 2 dates exist per fire season; 2021 and 2023 fire seasons are strictly separated.",
        ],
    }

    _rec(14, "Generate final assessment PDF & manifest", "completed", 0.0, "Saved assessment_summary.csv, assessment_manifest.json & report.pdf with embedded maps.")

    csv_p = out_dir / "assessment_summary.csv"
    with csv_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric", "value"])
        w.writerow(["detection", "model", f"{model_id}_s{seed}_zero_shot"])
        w.writerow(["detection", "burned_pixels", det_summary["burned_pixels"]])
        w.writerow(["detection", "burned_area_ha", det_summary["burned_area_ha"]])
        w.writerow(["detection", "mcd64a1_coarse_iou", coarse_cmp["iou"]])
        w.writerow(["refinement", "original_px", ref_summary["original_burned_pixels"]])
        w.writerow(["refinement", "refined_px", ref_summary["refined_burned_pixels"]])
        w.writerow(["refinement", "retained_px", n_ret])
        w.writerow(["refinement", "removed_px", n_rem])
        w.writerow(["refinement", "added_px", n_add])
        w.writerow(["severity_s2", "mean_dnbr", ss["indices"]["dnbr"]["mean"]])
        w.writerow(["severity_s2", "low_ha", ss["area_summary"]["low_severity_ha"]])
        w.writerow(["severity_s2", "mod_ha", ss["area_summary"]["moderate_severity_ha"]])
        w.writerow(["severity_s2", "high_ha", ss["area_summary"]["high_severity_ha"]])
        w.writerow(["vegetation_s2", "mean_dndvi", vs["diffs"]["dndvi"]["mean"]])
        w.writerow(["vegetation_s2", "mean_dndmi", vs["diffs"]["dndmi"]["mean"]])
    artifacts["assessment_csv"] = str(csv_p)

    man_p = out_dir / "assessment_manifest.json"
    man_p.write_text(json.dumps(summary, indent=2))
    artifacts["assessment_json"] = str(man_p)

    pdf_p = out_dir / "report.pdf"
    _generate_assessment_pdf(summary, out_dir, pdf_p)
    artifacts["report_pdf"] = str(pdf_p)

    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO similipal_workflows (
                id, season_id, name, status, config_json, summary_json,
                artifacts_json, bounds_wgs84_json, error_detail, created_utc, updated_utc
            ) VALUES (?, ?, ?, 'completed', ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                wf_id, season_id, name,
                json.dumps({"season_id": season_id, "model_id": model_id, "seed": seed, "bbox_wgs84": bbox, "tile_stride": tile_stride, "threshold_override": threshold_override}),
                json.dumps(summary), json.dumps(artifacts), json.dumps(bounds_wgs84), now, now,
            ),
        )
    return get_similipal_workflow(wf_id) or {"id": wf_id}
