"""Dataset-aware read-only NPZ inspection, metadata recovery, preview & loading adapters.

Supports every verified NPZ schema discovered in the PyroTerra repository audit
(5,975 NPZ files total), NEVER assuming a single shared layout and NEVER inventing
missing CRS/transform metadata:

  1. cabuar_harmonized_v1_single   — float32 (9,512,512) + valid_mask + baseline/schema
  2. cabuar_raw_uint16_single      — uint16  (9,512,512) + valid_mask
  3. cabuar_binary_mask            — uint8   (512,512)   + valid_mask
  4. floga_s2_paired_patch         — float32 pre/post (9,256,256) + label + valid_mask + x0,y0
  5. similipal_s2_paired_patch     — float32 pre/post (9,256,256) + valid_mask + x0,y0 (unlabeled)
  6. similipal_landsat_paired_patch— float32 pre/post (6,256,256) SR_B2..SR_B7 (incompatible w/ 9-band S2)
  7. similipal_modis_paired_scene  — float32 pre/post (7,180,171) MODIS (incompatible w/ 9-band S2)
  8. similipal_terrain_ancillary   — elevation_m, slope_deg, aspect_sin, aspect_cos (no CRS/TPI/HYBAS)
  9. burn2scar_single_patch        — float32 post-only (9,256,256) L1C TOA + mask + age + epsg
 10. model_prediction_archive      — probs/targets/valid_masks (inspection only)
 11. unknown_npz                   — safe structural inspection without fake assumptions

Security: ALWAYS loads with `allow_pickle=False`.
"""

from __future__ import annotations

import csv
import functools
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

from .config import CANONICAL_S2_9, PROJECT_ROOT, V2_ROOT

CABUAR_META_CSV = V2_ROOT / "data/processed/cabuar_harmonized_v1/metadata/cabuar_split_manifest.csv"
PHASE5B_CSV = PROJECT_ROOT / "results/phase5b_patch_manifest.csv"
FLOGA_EXPANDED_CSV = V2_ROOT / "results/v22_data_expansion/expanded_event_manifest.csv"

_CABUAR_ID_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_\d+)", re.I)
_FLOGA_PATCH_RE = re.compile(r"(\d{4}_\d+_\d+)_(20m|60m)_y(\d+)_x(\d+)", re.I)
_SIM_S2_RE = re.compile(r"(similipal_\d{4})_s2_y(\d+)_x(\d+)", re.I)


def _corners_from_bounds(bounds_wgs84: List[float]) -> List[List[float]]:
    minx, miny, maxx, maxy = bounds_wgs84
    return [[minx, maxy], [maxx, maxy], [maxx, miny], [minx, miny]]


@functools.lru_cache(maxsize=1)
def _load_cabuar_index() -> Dict[str, Dict[str, str]]:
    idx: Dict[str, Dict[str, str]] = {}
    if not CABUAR_META_CSV.exists():
        return idx
    with CABUAR_META_CSV.open() as f:
        for r in csv.DictReader(f):
            idx[str(r["sample_id"])] = r
    return idx


@functools.lru_cache(maxsize=1)
def _load_floga_event_paths() -> Dict[str, Dict[str, str]]:
    idx: Dict[str, Dict[str, str]] = {}
    if not FLOGA_EXPANDED_CSV.exists():
        return idx
    with FLOGA_EXPANDED_CSV.open() as f:
        for r in csv.DictReader(f):
            idx[str(r["event_id"]).replace("/", "_")] = r
    return idx


def _recover_cabuar_geo(filename: str) -> Dict[str, Any]:
    m = _CABUAR_ID_RE.search(filename)
    if not m:
        return {"georef_recovered": False, "metadata_source": None}
    sid = m.group(1)
    row = _load_cabuar_index().get(sid)
    if not row:
        return {"georef_recovered": False, "sample_id": sid, "metadata_source": None}
    geo_ok = str(row.get("geo_available", "")).lower() == "true" and bool(row.get("crs"))
    out: Dict[str, Any] = {
        "sample_id": sid,
        "event_id": row.get("event_id"),
        "split": row.get("split"),
        "pre_baseline": row.get("pre_baseline"),
        "post_baseline": row.get("post_baseline"),
        "pre_timestamp": row.get("pre_timestamp"),
        "post_timestamp": row.get("post_timestamp"),
        "terrain_available": str(row.get("terrain_available", "")).lower() == "true",
        "terrain_rel_dir": row.get("terrain_rel_dir"),
        "georef_recovered": False,
        "metadata_source": str(CABUAR_META_CSV.relative_to(PROJECT_ROOT)),
    }
    if geo_ok:
        ulx = float(row["ulx"])
        uly = float(row["uly"])
        dx = float(row["dx"])
        dy = float(row["dy"])
        xmin, ymin, xmax, ymax = float(row["utm_xmin"]), float(row["utm_ymin"]), float(row["utm_xmax"]), float(row["utm_ymax"])
        wgs = [float(row["lon_min"]), float(row["lat_min"]), float(row["lon_max"]), float(row["lat_max"])]
        out.update({
            "georef_recovered": True,
            "crs": str(row["crs"]),
            "transform": [dx, 0.0, ulx, 0.0, dy, uly],
            "resolution": [abs(dx), abs(dy)],
            "bounds_native": [xmin, ymin, xmax, ymax],
            "bounds_wgs84": wgs,
            "corners_wgs84": _corners_from_bounds(wgs),
        })
    return out


def _recover_floga_patch_geo(filename: str, h: int, w: int, x0: Optional[int], y0: Optional[int]) -> Dict[str, Any]:
    m = _FLOGA_PATCH_RE.search(filename)
    if not m:
        return {"georef_recovered": False, "metadata_source": None}
    ev_key, res_lbl, y_s, x_s = m.group(1), m.group(2), m.group(3), m.group(4)
    ox = int(x0) if x0 is not None else int(x_s)
    oy = int(y0) if y0 is not None else int(y_s)
    ev = _load_floga_event_paths().get(ev_key)
    if not ev:
        return {"georef_recovered": False, "event_id": ev_key.replace("_", "/"), "metadata_source": None}
    lf = str(ev["local_folder"])
    folder = (PROJECT_ROOT.parent / lf).resolve() if lf.startswith("wildfire_project/") else (PROJECT_ROOT / lf).resolve()
    gsd = "20" if res_lbl.lower() == "20m" else "60"
    fid = str(ev["event_id"]).split("/")[1]
    tif_p = folder / f"{fid}_SEN2_2a_{gsd}_before.tiff"
    if not tif_p.exists():
        return {"georef_recovered": False, "event_id": ev["event_id"], "metadata_source": None}
    with rasterio.open(tif_p) as src:
        win_tf = src.transform * Affine.translation(ox, oy)
        crs = src.crs
        # Pixel bounds for window [ox..ox+w, oy..oy+h]
        x1, y1 = win_tf * (0, 0)
        x2, y2 = win_tf * (w, h)
        b_nat = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        wgs = list(transform_bounds(crs, "EPSG:4326", *b_nat, densify_pts=21))
        return {
            "georef_recovered": True,
            "event_id": ev["event_id"],
            "split": ev.get("split"),
            "resolution_label": res_lbl.lower(),
            "crs": crs.to_string() if crs else None,
            "transform": [float(win_tf.a), float(win_tf.b), float(win_tf.c), float(win_tf.d), float(win_tf.e), float(win_tf.f)],
            "resolution": [abs(float(win_tf.a)), abs(float(win_tf.e))],
            "bounds_native": [float(v) for v in b_nat],
            "bounds_wgs84": [float(v) for v in wgs],
            "corners_wgs84": _corners_from_bounds([float(v) for v in wgs]),
            "metadata_source": f"source GeoTIFF header ({tif_p.name}) + patch (x0={ox}, y0={oy})",
        }


_S2_BAND_ALIASES = {
    "B2": "B02", "B3": "B03", "B4": "B04", "B5": "B05", "B6": "B06", "B7": "B07",
    "B02": "B02", "B03": "B03", "B04": "B04", "B05": "B05", "B06": "B06", "B07": "B07",
    "B8A": "B8A", "B11": "B11", "B12": "B12",
}


def _norm_s2_band(b: str) -> str:
    return _S2_BAND_ALIASES.get(str(b).strip().upper(), str(b).strip().upper())


def detect_npz_format(keys: List[str], z: np.lib.npyio.NpzFile, filename: str) -> str:
    ks = set(keys)
    if "schema" in ks and "image" in ks:
        sc = str(z["schema"].item()) if z["schema"].ndim == 0 else str(z["schema"])
        if "cabuar_harmonized_v1" in sc:
            return "cabuar_harmonized_v1_single"
    if {"pre", "post", "label", "valid_mask", "band_names"} <= ks:
        return "floga_s2_paired_patch"
    if {"pre", "post", "valid_mask", "band_names"} <= ks:
        bnames = [_norm_s2_band(b) for b in z["band_names"].tolist()]
        if len(bnames) == 9 and all(b in CANONICAL_S2_9 for b in bnames):
            return "similipal_s2_paired_patch"
        if len(bnames) == 6 and any(b.startswith("SR_B") for b in bnames):
            return "similipal_landsat_paired_patch"
        if len(bnames) == 7:
            return "similipal_modis_paired_scene"
    if {"elevation_m", "slope_deg", "aspect_sin", "aspect_cos"} <= ks:
        return "similipal_terrain_ancillary"
    if {"image", "mask", "age", "epsg", "valid_mask"} <= ks:
        return "burn2scar_single_patch"
    if {"probs", "targets", "valid_masks"} <= ks:
        return "model_prediction_archive"
    if ks == {"image", "valid_mask"}:
        arr = z["image"]
        if np.issubdtype(arr.dtype, np.integer):
            return "cabuar_raw_uint16_single"
        return "cabuar_harmonized_v1_single" if "cabuar" in filename.lower() else "unknown_spectral_single"
    if ks == {"mask", "valid_mask"}:
        return "cabuar_binary_mask"
    return "unknown_npz"


def _render_rgb_preview(arr_chw: np.ndarray, valid_hw: Optional[np.ndarray], band_names: List[str], out_png: Path) -> None:
    _, h, w = arr_chw.shape
    bn_up = [b.upper() for b in band_names]
    if all(b in bn_up for b in ("B04", "B03", "B02")):
        idx = [bn_up.index("B04"), bn_up.index("B03"), bn_up.index("B02")]
    elif all(b in bn_up for b in ("SR_B4", "SR_B3", "SR_B2")):
        idx = [bn_up.index("SR_B4"), bn_up.index("SR_B3"), bn_up.index("SR_B2")]
    elif arr_chw.shape[0] >= 3:
        idx = [0, 1, 2]
    else:
        idx = [0, 0, 0]
    rgb_f = arr_chw[idx].astype(np.float32)
    mask = valid_hw.astype(bool) if valid_hw is not None else np.all(np.isfinite(rgb_f), axis=0)
    mask &= np.all(np.isfinite(rgb_f), axis=0)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        vals = rgb_f[c][mask]
        if vals.size > 0:
            lo, hi = np.percentile(vals, [2, 98])
            hi = max(hi, lo + 1e-6)
            rgb[:, :, c] = np.clip((rgb_f[c] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    alpha = np.where(mask, 255, 0).astype(np.uint8)
    im = Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
    im.thumbnail((1024, 1024))
    im.save(out_png, format="PNG")


def _render_gray_preview(arr_hw: np.ndarray, valid_hw: Optional[np.ndarray], out_png: Path, tint: Tuple[int, int, int] = (255, 110, 40)) -> None:
    h, w = arr_hw.shape
    m = valid_hw.astype(bool) if valid_hw is not None else np.isfinite(arr_hw)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if np.issubdtype(arr_hw.dtype, np.integer) and arr_hw.max() <= 7:
        burned = (arr_hw > 0) & m
        rgba[burned] = [tint[0], tint[1], tint[2], 235]
        bg = (arr_hw == 0) & m
        rgba[bg] = [28, 36, 32, 220]
    else:
        vals = arr_hw[m & np.isfinite(arr_hw)]
        if vals.size > 0:
            lo, hi = np.percentile(vals, [2, 98])
            hi = max(hi, lo + 1e-6)
            norm = np.clip((arr_hw - lo) / (hi - lo), 0.0, 1.0)
            valid_f = m & np.isfinite(arr_hw)
            for c in range(3):
                rgba[:, :, c] = np.where(valid_f, (norm * 255).astype(np.uint8), 0)
            rgba[:, :, 3] = np.where(valid_f, 255, 0).astype(np.uint8)
    im = Image.fromarray(rgba, mode="RGBA")
    im.thumbnail((1024, 1024))
    im.save(out_png, format="PNG")


def inspect_npz_upload(
    file_path: Path,
    original_filename: str,
    preview_dest: Path,
    role: str,
) -> Tuple[str, bool, Dict[str, Any], Dict[str, Any], Optional[Path]]:
    """Inspect any PyroTerra NPZ safely (allow_pickle=False), recover verified geo metadata, render preview."""
    warnings: List[str] = []
    errors: List[str] = []

    with np.load(file_path, allow_pickle=False) as z:
        keys = sorted(z.files)
        fmt = detect_npz_format(keys, z, original_filename)
        array_info = {
            k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)}
            for k in keys
        }

        # Extract core shape/band/temporal/nodata info by format
        band_names: List[str] = []
        temporal = "unknown"
        nodata_desc = "valid_mask boolean array (False=invalid)"
        h = w = 0
        band_count = 0
        dtype_primary = ""
        geo: Dict[str, Any] = {"georef_recovered": False, "metadata_source": None}
        suggested_role = role

        if fmt in ("cabuar_harmonized_v1_single", "cabuar_raw_uint16_single", "unknown_spectral_single"):
            arr = z["image"]
            vm = z["valid_mask"] if "valid_mask" in keys else None
            band_count, h, w = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
            dtype_primary = str(arr.dtype)
            band_names = list(CANONICAL_S2_9) if band_count == 9 else [f"B{i+1}" for i in range(band_count)]
            temporal = "single_image"
            geo = _recover_cabuar_geo(original_filename)
            if fmt == "cabuar_harmonized_v1_single":
                nodata_desc = "valid_mask==False; signed float32 BOA reflectance already harmonized (DO NOT subtract 1000 DN again)"
            elif fmt == "cabuar_raw_uint16_single":
                nodata_desc = "valid_mask==False (DN=0/65535); raw uint16 DN — check pre/post baseline for N0400 offset!"
                warnings.append("Raw uint16 CaBuAr NPZ detected. Prefer cabuar_harmonized_v1 float32 NPZ or apply baseline-aware N0400 offset.")
            _render_rgb_preview(arr, vm, band_names, preview_dest)
            if "pre_fire" in original_filename.lower():
                suggested_role = "pre_fire"
            elif "post_fire" in original_filename.lower():
                suggested_role = "post_fire"

        elif fmt == "cabuar_binary_mask":
            arr = z["mask"]
            vm = z["valid_mask"] if "valid_mask" in keys else None
            h, w, band_count = int(arr.shape[0]), int(arr.shape[1]), 1
            dtype_primary = str(arr.dtype)
            band_names = ["burn_mask"]
            temporal = "binary_mask"
            geo = _recover_cabuar_geo(original_filename)
            suggested_role = "reference_mask"
            _render_gray_preview(arr, vm, preview_dest, tint=(54, 181, 201))

        elif fmt in ("floga_s2_paired_patch", "similipal_s2_paired_patch", "similipal_landsat_paired_patch", "similipal_modis_paired_scene"):
            pre = z["pre"]
            vm = z["valid_mask"] if "valid_mask" in keys else None
            band_count, h, w = int(pre.shape[0]), int(pre.shape[1]), int(pre.shape[2])
            dtype_primary = str(pre.dtype)
            band_names = [_norm_s2_band(b) if "s2" in fmt else str(b) for b in z["band_names"].tolist()]
            temporal = "paired_pre_post_with_label" if "label" in keys else "paired_pre_post_unlabeled"
            x0 = int(z["x0"].item()) if "x0" in keys else None
            y0 = int(z["y0"].item()) if "y0" in keys else None
            if fmt == "floga_s2_paired_patch":
                geo = _recover_floga_patch_geo(original_filename, h, w, x0, y0)
                warnings.append("Phase 5B FLOGA S2 NPZ patches were generated unharmonized (DN/10000, retaining PB N0500 +0.1000 reflectance offset). Use FLOGA-Harmonized-V1 GeoTIFFs or subtract 0.1000 reflectance if running CaBuAr-trained checkpoints.")
                nodata_desc = "valid_mask==False; NaN in indices_pre/indices_post/dnbr"
            elif fmt == "similipal_s2_paired_patch":
                geo = {"georef_recovered": False, "crs": "EPSG:32645", "resolution": [20.0, 20.0], "metadata_source": "results/phase5b_patch_manifest.csv (CRS/res known; affine transform not embedded in NPZ)"}
                warnings.append("Unlabeled Similipal inference-only S2 patch (no ground-truth mask; evaluation metrics unavailable). Affine transform not embedded — map overlay skipped unless source GeoTIFF provided.")
            else:
                res_m = 30.0 if "landsat" in fmt else 500.0
                geo = {"georef_recovered": False, "crs": "EPSG:32645", "resolution": [res_m, res_m], "metadata_source": "results/phase5b_patch_manifest.csv"}
                warnings.append(f"Sensor mismatch: {fmt} ({band_count} bands: {','.join(band_names)}) is NOT compatible with 9-band Sentinel-2 L2A PyroTerra models.")
            _render_rgb_preview(z["post"], vm, band_names, preview_dest)

        elif fmt == "similipal_terrain_ancillary":
            el = z["elevation_m"]
            h, w, band_count = int(el.shape[0]), int(el.shape[1]), 4
            dtype_primary = str(el.dtype)
            band_names = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos"]
            temporal = "terrain_ancillary"
            nodata_desc = "non-finite / NaN"
            warnings.append("Ancillary terrain NPZ lacks embedded CRS/transform, lacks 5th channel (relative_elevation/TPI), and lacks HydroBASINS L12 IDs. Cannot satisfy WST-MTUNet directly.")
            suggested_role = "terrain_5band"
            _render_gray_preview(el, np.isfinite(el), preview_dest)

        elif fmt == "burn2scar_single_patch":
            arr = z["image"]
            vm = z["valid_mask"] if "valid_mask" in keys else None
            band_count, h, w = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
            dtype_primary = str(arr.dtype)
            band_names = [_norm_s2_band(b) if "s2" in fmt else str(b) for b in z["band_names"].tolist()]
            temporal = "post_only_l1c_scar_age"
            epsg_val = int(z["epsg"].item())
            geo = {"georef_recovered": False, "crs": f"EPSG:{epsg_val}", "resolution": [10.0, 10.0], "metadata_source": "embedded epsg scalar (affine transform absent in NPZ)"}
            warnings.append("burn2scar is post-fire-only L1C TOA with scar-age labels. Incompatible with paired pre/post L2A CaBuAr-trained checkpoints.")
            _render_rgb_preview(arr, vm, band_names, preview_dest)

        elif fmt == "model_prediction_archive":
            pr = z["probs"]
            h, w, band_count = int(pr.shape[1]), int(pr.shape[2]), int(pr.shape[0])
            dtype_primary = str(pr.dtype)
            band_names = ["probs_stack"]
            temporal = "prediction_archive"
            warnings.append("Stored prediction archive (not raw satellite imagery). Inspection preview only.")
            _render_gray_preview(pr[0].astype(np.float32), z["valid_masks"][0] if "valid_masks" in keys else None, preview_dest)

        else:
            errors.append("Unrecognized NPZ array structure. Inspect keys before attempting processing.")
            preview_ok = False
            meta = {
                "format_type": "npz", "detected_format": fmt, "array_keys": keys, "arrays": array_info,
                "width": 0, "height": 0, "band_count": 0, "band_names": [], "dtype": "unknown",
                "temporal_structure": "unknown", "nodata": None, "nodata_description": "unknown",
                "crs": None, "resolution": None, "bounds_native": None, "bounds_wgs84": None,
                "corners_wgs84": None, "transform": None, "georef_recovered": False, "metadata_source": None,
            }
            return "requires_preprocessing", False, meta, {"status": "requires_preprocessing", "is_analysis_ready": False, "warnings": warnings, "errors": errors}, None

    is_georef = bool(geo.get("georef_recovered", False) and geo.get("crs") and geo.get("transform"))
    if fmt in ("cabuar_harmonized_v1_single", "floga_s2_paired_patch", "similipal_s2_paired_patch", "cabuar_binary_mask"):
        classification = "georeferenced_analysis_ready" if is_georef else "requires_preprocessing"
    elif fmt in ("similipal_landsat_paired_patch", "similipal_modis_paired_scene", "burn2scar_single_patch", "similipal_terrain_ancillary", "model_prediction_archive"):
        classification = "visualization_only"
    else:
        classification = "requires_preprocessing"

    meta = {
        "format_type": "npz",
        "detected_format": fmt,
        "suggested_role": suggested_role,
        "temporal_structure": temporal,
        "array_keys": keys,
        "arrays": array_info,
        "width": w,
        "height": h,
        "band_count": band_count,
        "band_names": band_names,
        "dtype": dtype_primary,
        "nodata": None,
        "nodata_description": nodata_desc,
        "crs": geo.get("crs"),
        "resolution": geo.get("resolution"),
        "bounds_native": geo.get("bounds_native"),
        "bounds_wgs84": geo.get("bounds_wgs84"),
        "corners_wgs84": geo.get("corners_wgs84"),
        "transform": geo.get("transform"),
        "georef_recovered": is_georef,
        "metadata_source": geo.get("metadata_source"),
        "event_id": geo.get("event_id"),
        "sample_id": geo.get("sample_id"),
        "split": geo.get("split"),
        "pre_baseline": geo.get("pre_baseline"),
        "post_baseline": geo.get("post_baseline"),
        "terrain_available": geo.get("terrain_available"),
        "terrain_rel_dir": geo.get("terrain_rel_dir"),
    }
    val = {
        "status": classification,
        "is_analysis_ready": classification == "georeferenced_analysis_ready",
        "has_canonical_9_band_names": (len(band_names) == 9 and all(_norm_s2_band(b) in CANONICAL_S2_9 for b in band_names)),
        "warnings": warnings,
        "errors": errors,
    }
    return classification, is_georef, meta, val, (preview_dest if preview_dest.exists() else None)
