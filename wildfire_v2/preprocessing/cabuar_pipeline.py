"""PyroTerra V2.5A — CaBuAr Extraction, Terrain Alignment, Event Splitting & Normalization Pipeline.

Reuses verified V2.3 terrain math (`_compute_local_terrain_bands` Horn 1981 3x3 + masked 990 m TPI
summed-area table, `DEM_DATASET_ID`, `HYDRO_DATASET_ID`, `DEM_NODATA`, `HYDRO_NODATA`) without
modifying any V2.1–V2.4 or legacy files.

Key guarantees:
  - Extracts RAW 12-band uint16 arrays from HDF5 into canonical 9-band NPZ files
    ([B02, B03, B04, B05, B06, B07, B8A, B11, B12], indices [1,2,3,4,5,6,8,10,11]).
  - NEVER modifies raw HDF5 files.
  - Preserves exact binary mask (0=unburned, 1=burned) and separate valid_mask
    (excludes all-zero nodata pixels across the 9 canonical bands and non-finite values).
  - Reconstructs exact metric UTM affine transform (EPSG:32610 or EPSG:32611, 20 m pixel grid)
    directly from `metadata.parquet` coordinate arrays — NEVER invents missing coordinates.
  - Fetches 1-band 30 m COPERNICUS/DEM/GLO30_2024_1 elevation per unique patch (1,200 m buffer)
    in the patch's native UTM projection, computes Horn 3x3 slope/aspect & TPI locally in float64,
    and bilinearly aligns to the exact 512x512 20 m grid (explicitly preserving 30 m native provenance).
  - Downloads WWF/HydroSHEDS/v1/Basins/hybas_12 once per region/tile & rasterizes categorical
    uint32 HYBAS_IDs onto the exact 512x512 grid (NEVER normalized).
  - Enforces strict event-level (`uuid`) splitting with zero overlap across train/val/test
    (flags any conflict against upstream random folds 0-4 / chabud).
  - Computes float64 train-only normalization stats for both spectral 9-band and land-only terrain 5-band.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import hdf5plugin  # noqa: F401 — required to register BZip2 filter in h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from wildfire_v2.preprocessing.cabuar_io import (
    CABUAR_ALL_12_BANDS,
    CABUAR_TO_CANONICAL_9_INDICES,
    TERRAIN_5_BANDS,
)
from wildfire_v2.preprocessing.floga_io import CANONICAL_S2_9
from wildfire_v2.preprocessing.v23_terrain_pipeline import (
    DEM_DATASET_ID,
    DEM_NODATA,
    HYDRO_DATASET_ID,
    HYDRO_NODATA,
    NATIVE_DEM_RES_M,
    RAW_BUFFER_M,
    TPI_RADIUS_M,
    _bbox_from_geojson_geom,
    _boxes_overlap_ll,
    _compute_local_terrain_bands,
)

REFLECTANCE_SCALE = 0.0001
NODATA_U16 = 65535
MIN_FREE_BYTES = 15 * (1024 ** 3)


def _decode_fold(val) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def build_metadata_lookup(parquet_path: Path) -> Dict[Tuple[str, int, bool], Dict]:
    """Index metadata.parquet by (uuid, patch, is_post) with exact UTM grid transforms."""
    df = pd.read_parquet(parquet_path)
    lookup: Dict[Tuple[str, int, bool], Dict] = {}
    for row in df.itertuples(index=False):
        xs = np.asarray(row.x, dtype=np.float64)
        ys = np.asarray(row.y, dtype=np.float64)
        dx = float(xs[1] - xs[0])
        dy = float(ys[1] - ys[0])
        # Pixel-center convention in Sentinel-2/xarray -> upper-left corner shifts by -dx/2, -dy/2
        ulx = float(xs[0]) - 0.5 * dx
        uly = float(ys[0]) - 0.5 * dy
        xmin = float(xs.min()) - 0.5 * abs(dx)
        xmax = float(xs.max()) + 0.5 * abs(dx)
        ymin = float(ys.min()) - 0.5 * abs(dy)
        ymax = float(ys.max()) + 0.5 * abs(dy)
        lookup[(str(row.uuid), int(row.patch), bool(row.post))] = {
            "name": str(row.name),
            "crs_epsg": int(row.crs),
            "timestamp": str(row.timestamp),
            "dx": dx,
            "dy": dy,
            "ulx": ulx,
            "uly": uly,
            "utm_xmin": xmin,
            "utm_ymin": ymin,
            "utm_xmax": xmax,
            "utm_ymax": ymax,
            "n_x": int(xs.size),
            "n_y": int(ys.size),
        }
    return lookup


def extract_cabuar_hdf5_to_processed(
    raw_dir: Path,
    processed_root: Path,
    meta_lookup: Dict[Tuple[str, int, bool], Dict],
) -> pd.DataFrame:
    """Extract all samples from 512x512.hdf5 + chabud_test.h5 into canonical 9-band NPZ files.

    Never modifies raw HDF5 files. Preserves both paired and post-fire-only samples explicitly.
    """
    pre_dir = processed_root / "pre_fire"
    post_dir = processed_root / "post_fire"
    msk_dir = processed_root / "masks"
    meta_dir = processed_root / "metadata"
    for d in (pre_dir, post_dir, msk_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    sources = [
        (raw_dir / "512x512.hdf5", "512x512.hdf5"),
        (raw_dir / "chabud_test.h5", "chabud_test.h5"),
    ]
    idx9 = list(CABUAR_TO_CANONICAL_9_INDICES)
    records: List[Dict] = []

    for h5_path, h5_name in sources:
        with h5py.File(h5_path, "r") as f:
            keys = sorted(f.keys())
            for sid in keys:
                g = f[sid]
                orig_fold = _decode_fold(g.attrs["fold"])
                if "_" not in sid:
                    raise ValueError(f"Unexpected sample key format in {h5_name}: {sid!r}")
                uid, pstr = sid.rsplit("_", 1)
                patch_idx = int(pstr)

                has_pre = "pre_fire" in g
                has_post = "post_fire" in g
                has_mask = "mask" in g

                post_meta = meta_lookup.get((uid, patch_idx, True))
                pre_meta = meta_lookup.get((uid, patch_idx, False)) if has_pre else None
                geo_ok = post_meta is not None

                # Compute exact lon/lat bounds if spatial metadata exists
                lon_min = lat_min = lon_max = lat_max = None
                crs_str = ""
                if geo_ok:
                    crs_str = f"EPSG:{post_meta['crs_epsg']}"
                    lon_min, lat_min, lon_max, lat_max = transform_bounds(
                        crs_str, "EPSG:4326",
                        post_meta["utm_xmin"], post_meta["utm_ymin"],
                        post_meta["utm_xmax"], post_meta["utm_ymax"],
                        densify_pts=5,
                    )

                post_raw = g["post_fire"][:]  # [H, W, 12]
                if post_raw.ndim != 3 or post_raw.shape[2] != 12:
                    raise ValueError(f"{sid} post_fire unexpected shape {post_raw.shape}")
                H, W, _ = post_raw.shape
                post_9 = np.ascontiguousarray(post_raw[..., idx9].transpose(2, 0, 1))  # [9, H, W]
                post_valid = np.all(post_9 != NODATA_U16, axis=0) & (~np.all(post_9 == 0, axis=0))
                if np.issubdtype(post_9.dtype, np.floating):
                    post_valid &= np.all(np.isfinite(post_9), axis=0)

                post_rel = f"post_fire/{sid}.npz"
                post_p = processed_root / post_rel
                if not post_p.exists():
                    np.savez(post_p, image=post_9, valid_mask=post_valid)

                pre_rel = ""
                pre_valid = None
                shape_match = True
                if has_pre:
                    pre_raw = g["pre_fire"][:]
                    if pre_raw.shape != post_raw.shape:
                        shape_match = False
                    pre_9 = np.ascontiguousarray(pre_raw[..., idx9].transpose(2, 0, 1))
                    pre_valid = np.all(pre_9 != NODATA_U16, axis=0) & (~np.all(pre_9 == 0, axis=0))
                    if np.issubdtype(pre_9.dtype, np.floating):
                        pre_valid &= np.all(np.isfinite(pre_9), axis=0)
                    pre_rel = f"pre_fire/{sid}.npz"
                    pre_p = processed_root / pre_rel
                    if not pre_p.exists():
                        np.savez(pre_p, image=pre_9, valid_mask=pre_valid)

                # Mask verification (no automatic nonzero->burned assumption!)
                msk_raw = g["mask"][:]
                msk_2d = msk_raw.squeeze(-1) if msk_raw.ndim == 3 and msk_raw.shape[-1] == 1 else msk_raw
                uniq_vals = np.unique(msk_2d).tolist()
                unexpected_vals = [v for v in uniq_vals if v not in (0, 1, False, True)]
                if unexpected_vals:
                    raise ValueError(f"{sid} has unexpected mask values {unexpected_vals} (all={uniq_vals})")
                msk_u8 = msk_2d.astype(np.uint8)
                combined_valid = (post_valid & pre_valid) if (pre_valid is not None) else post_valid
                msk_rel = f"masks/{sid}.npz"
                msk_p = processed_root / msk_rel
                if not msk_p.exists():
                    np.savez(msk_p, mask=msk_u8, valid_mask=combined_valid)

                total_px = int(H * W)
                valid_px = int(combined_valid.sum())
                burned_px = int((combined_valid & (msk_u8 == 1)).sum())
                unburned_px = int((combined_valid & (msk_u8 == 0)).sum())
                invalid_px = total_px - valid_px

                # Compute quick dNBR check for paired patches (polarity sanity check!)
                dnbr_pos_mean = dnbr_neg_mean = None
                if has_pre and shape_match:
                    b8a_pre = pre_9[6].astype(np.float32) * REFLECTANCE_SCALE
                    b12_pre = pre_9[8].astype(np.float32) * REFLECTANCE_SCALE
                    b8a_post = post_9[6].astype(np.float32) * REFLECTANCE_SCALE
                    b12_post = post_9[8].astype(np.float32) * REFLECTANCE_SCALE
                    nbr_pre = (b8a_pre - b12_pre) / np.maximum(b8a_pre + b12_pre, 1e-6)
                    nbr_post = (b8a_post - b12_post) / np.maximum(b8a_post + b12_post, 1e-6)
                    dnbr = nbr_pre - nbr_post
                    if burned_px > 0:
                        dnbr_pos_mean = round(float(dnbr[combined_valid & (msk_u8 == 1)].mean()), 5)
                    if unburned_px > 0:
                        dnbr_neg_mean = round(float(dnbr[combined_valid & (msk_u8 == 0)].mean()), 5)

                # Lightweight hash of post B8A to detect exact duplicate patches
                post_b8a_md5 = hashlib.md5(post_9[6].tobytes()).hexdigest()[:16]

                records.append({
                    "sample_id": sid,
                    "event_id": uid,
                    "patch_idx": patch_idx,
                    "source_hdf5": h5_name,
                    "original_fold": orig_fold,
                    "has_pre_fire": has_pre,
                    "has_post_fire": has_post,
                    "has_mask": has_mask,
                    "shape_h": H,
                    "shape_w": W,
                    "raw_band_count": 12,
                    "canonical_band_count": 9,
                    "raw_dtype": str(post_raw.dtype),
                    "mask_dtype": str(msk_raw.dtype),
                    "shape_aligned": shape_match,
                    "total_px": total_px,
                    "valid_px": valid_px,
                    "valid_pct": round(100.0 * valid_px / max(1, total_px), 3),
                    "invalid_pct": round(100.0 * invalid_px / max(1, total_px), 3),
                    "burned_px": burned_px,
                    "unburned_px": unburned_px,
                    "burned_pct_of_valid": round(100.0 * burned_px / max(1, valid_px), 4),
                    "dnbr_burned_mean": dnbr_pos_mean,
                    "dnbr_unburned_mean": dnbr_neg_mean,
                    "post_b8a_md5": post_b8a_md5,
                    "geo_available": geo_ok,
                    "crs": crs_str,
                    "utm_xmin": post_meta["utm_xmin"] if geo_ok else None,
                    "utm_ymin": post_meta["utm_ymin"] if geo_ok else None,
                    "utm_xmax": post_meta["utm_xmax"] if geo_ok else None,
                    "utm_ymax": post_meta["utm_ymax"] if geo_ok else None,
                    "ulx": post_meta["ulx"] if geo_ok else None,
                    "uly": post_meta["uly"] if geo_ok else None,
                    "dx": post_meta["dx"] if geo_ok else None,
                    "dy": post_meta["dy"] if geo_ok else None,
                    "lon_min": round(lon_min, 6) if lon_min is not None else None,
                    "lat_min": round(lat_min, 6) if lat_min is not None else None,
                    "lon_max": round(lon_max, 6) if lon_max is not None else None,
                    "lat_max": round(lat_max, 6) if lat_max is not None else None,
                    "pre_timestamp": pre_meta["timestamp"] if pre_meta else "",
                    "post_timestamp": post_meta["timestamp"] if geo_ok else "",
                    "pre_scene_name": pre_meta["name"] if pre_meta else "",
                    "post_scene_name": post_meta["name"] if geo_ok else "",
                    "pre_rel_path": pre_rel,
                    "post_rel_path": post_rel,
                    "mask_rel_path": msk_rel,
                })

    return pd.DataFrame(records).sort_values("sample_id").reset_index(drop=True)


def apply_recovered_coords(sample_df: pd.DataFrame, recovered_csv: Path) -> pd.DataFrame:
    """Override naive metadata.parquet suffix join with verified GEE B12 sub-patch recovery.

    Any sample with coord_verified == False is strictly flagged geo_available=False so no
    guessed/misaligned DEM or watershed data is ever generated for it.
    """
    rec = pd.read_csv(recovered_csv)
    rmap = rec.set_index("sample_id")
    out = sample_df.copy()
    out["hdf5_patch_idx"] = out["patch_idx"]
    out["true_meta_patch_idx"] = -1
    out["coord_verified"] = False
    out["coord_pearson_r"] = np.nan
    out["coord_margin"] = np.nan

    for idx, row in out.iterrows():
        sid = row["sample_id"]
        if sid not in rmap.index:
            out.at[idx, "geo_available"] = False
            continue
        rr = rmap.loc[sid]
        ok = bool(rr["coord_verified"])
        out.at[idx, "coord_verified"] = ok
        out.at[idx, "true_meta_patch_idx"] = int(rr["true_meta_patch_idx"])
        out.at[idx, "coord_pearson_r"] = float(rr["pearson_r_best"])
        out.at[idx, "coord_margin"] = float(rr["pearson_r_margin"])
        if ok:
            out.at[idx, "geo_available"] = True
            for col in ("crs", "utm_xmin", "utm_ymin", "utm_xmax", "utm_ymax",
                        "ulx", "uly", "dx", "dy", "lon_min", "lat_min", "lon_max", "lat_max"):
                out.at[idx, col] = rr[col]
        else:
            out.at[idx, "geo_available"] = False
            for col in ("utm_xmin", "utm_ymin", "utm_xmax", "utm_ymax",
                        "ulx", "uly", "dx", "dy", "lon_min", "lat_min", "lon_max", "lat_max"):
                out.at[idx, col] = np.nan
    return out


def fetch_cabuar_hydrobasins_for_patches(
    df: pd.DataFrame,
    dst_geojson: Path,
    buffer_deg: float = 0.05,
) -> Dict:
    """Download WWF/HydroSHEDS/v1/Basins/hybas_12 once covering ONLY actual CaBuAr patch footprints."""
    dst_geojson.parent.mkdir(parents=True, exist_ok=True)
    if dst_geojson.exists() and dst_geojson.stat().st_size > 0:
        gj = json.loads(dst_geojson.read_text())
        return {"status": "skipped_exists", "n_features": len(gj.get("features", [])), "bytes": dst_geojson.stat().st_size}

    import ee
    geo_df = df[df["geo_available"].astype(bool)]
    # Group actual patches into unique 0.5-deg cells so GEE filterBounds is fast & exact (no 602-poly dissolve!)
    cells = sorted({
        (math.floor(float(r.lon_min) * 2.0) / 2.0, math.floor(float(r.lat_min) * 2.0) / 2.0,
         math.ceil(float(r.lon_max) * 2.0) / 2.0, math.ceil(float(r.lat_max) * 2.0) / 2.0)
        for r in geo_df.itertuples(index=False)
    })
    props = ["HYBAS_ID", "SUB_AREA", "UP_AREA", "MAIN_BAS", "NEXT_DOWN", "ORDER"]
    by_id: Dict[int, Dict] = {}
    for w, s, e, n in cells:
        geom = ee.Geometry.Rectangle([w - buffer_deg, s - buffer_deg, e + buffer_deg, n + buffer_deg])
        fc = ee.FeatureCollection(HYDRO_DATASET_ID).filterBounds(geom).select(props)
        gj = fc.getInfo()
        for feat in gj.get("features", []):
            hid = int(feat["properties"]["HYBAS_ID"])
            by_id[hid] = feat
    features = [by_id[k] for k in sorted(by_id.keys())]

    ids = [int(f["properties"]["HYBAS_ID"]) for f in features]
    if min(ids) <= 0 or max(ids) > np.iinfo(np.int64).max:
        raise ValueError(f"HYBAS_ID outside int64 range: [{min(ids)}, {max(ids)}]")

    out = {
        "type": "FeatureCollection",
        "name": "hydrobasins_l12_cabuar_patches",
        "metadata": {
            "source_dataset": HYDRO_DATASET_ID,
            "crs": "EPSG:4326",
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(features),
            "hybas_id_min": min(ids),
            "hybas_id_max": max(ids),
        },
        "features": features,
    }
    tmp = dst_geojson.with_suffix(".geojson.part")
    tmp.write_text(json.dumps(out))
    tmp.rename(dst_geojson)
    return {"status": "downloaded", "n_features": len(features), "bytes": dst_geojson.stat().st_size}


def prepare_one_patch_terrain(
    row_dict: Dict,
    terrain_root: Path,
    hydro_features: Sequence[Dict],
    hydro_bboxes: Sequence[Tuple[float, float, float, float]],
) -> Dict:
    """Fetch buffered 30 m DEM, compute Horn 3x3 slope/aspect + 990 m TPI, align to 512x512 20 m,
    and rasterize categorical uint32 HydroBASINS L12 IDs."""
    sid = row_dict["sample_id"]
    if not row_dict["geo_available"]:
        return {"sample_id": sid, "terrain_available": False, "terrain_rel_dir": "", "reason": "missing_geo_metadata"}

    ev_dir = terrain_root / sid
    t_tif = ev_dir / "terrain_features.tif"
    h_tif = ev_dir / "watershed_hybas_l12.tif"
    m_tif = ev_dir / "watershed_valid_mask.tif"
    meta_p = ev_dir / "metadata.json"

    if t_tif.exists() and h_tif.exists() and m_tif.exists() and meta_p.exists():
        return json.loads(meta_p.read_text())

    ev_dir.mkdir(parents=True, exist_ok=True)
    utm_crs = row_dict["crs"]
    H, W = int(row_dict["shape_h"]), int(row_dict["shape_w"])
    dx, dy = float(row_dict["dx"]), float(row_dict["dy"])
    dst_tf = from_origin(float(row_dict["ulx"]), float(row_dict["uly"]), abs(dx), abs(dy))

    # Buffered 30 m native UTM grid covering the 10.24x10.24 km patch + 1,200 m margin
    xmin_b = math.floor((float(row_dict["utm_xmin"]) - RAW_BUFFER_M) / NATIVE_DEM_RES_M) * NATIVE_DEM_RES_M
    ymin_b = math.floor((float(row_dict["utm_ymin"]) - RAW_BUFFER_M) / NATIVE_DEM_RES_M) * NATIVE_DEM_RES_M
    xmax_b = math.ceil((float(row_dict["utm_xmax"]) + RAW_BUFFER_M) / NATIVE_DEM_RES_M) * NATIVE_DEM_RES_M
    ymax_b = math.ceil((float(row_dict["utm_ymax"]) + RAW_BUFFER_M) / NATIVE_DEM_RES_M) * NATIVE_DEM_RES_M
    bw = int(round((xmax_b - xmin_b) / NATIVE_DEM_RES_M))
    bh = int(round((ymax_b - ymin_b) / NATIVE_DEM_RES_M))
    src_tf = from_origin(xmin_b, ymax_b, NATIVE_DEM_RES_M, NATIVE_DEM_RES_M)

    import ee
    ll_w, ll_s, ll_e, ll_n = float(row_dict["lon_min"]), float(row_dict["lat_min"]), float(row_dict["lon_max"]), float(row_dict["lat_max"])
    aoi = ee.Geometry.Rectangle([ll_w - 0.03, ll_s - 0.03, ll_e + 0.03, ll_n + 0.03])
    elev_img = (
        ee.ImageCollection(DEM_DATASET_ID)
        .filterBounds(aoi)
        .select("DEM")
        .mosaic()
        .setDefaultProjection("EPSG:4326", scale=NATIVE_DEM_RES_M)
        .reproject(utm_crs, scale=NATIVE_DEM_RES_M)
        .rename("elevation")
        .unmask(DEM_NODATA)
        .toFloat()
    )
    req = {
        "expression": elev_img,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": bw, "height": bh},
            "affineTransform": {
                "scaleX": NATIVE_DEM_RES_M, "shearX": 0.0, "translateX": xmin_b,
                "shearY": 0.0, "scaleY": -NATIVE_DEM_RES_M, "translateY": ymax_b,
            },
            "crsCode": utm_crs,
        },
    }
    last_err = None
    elev_arr = None
    for attempt in range(1, 5):
        try:
            raw = ee.data.computePixels(req)
            with rasterio.open(io.BytesIO(raw)) as src:
                elev_arr = src.read(1).astype(np.float32)
            break
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    if elev_arr is None:
        raise RuntimeError(f"GEE DEM fetch failed for {sid}: {last_err}")

    # Local Horn (1981) 3x3 slope/aspect + masked 990 m TPI in float64
    tpi_px = int(round(TPI_RADIUS_M / NATIVE_DEM_RES_M))
    raw_stack = _compute_local_terrain_bands(elev_arr, res_m=NATIVE_DEM_RES_M, tpi_radius_px=tpi_px)

    # Bilinear alignment from native 30 m UTM onto exact 512x512 20 m UTM patch grid
    dst_crs = CRS.from_string(utm_crs)
    dst_arr = np.full((len(TERRAIN_5_BANDS), H, W), DEM_NODATA, dtype=np.float32)
    for bi in range(len(TERRAIN_5_BANDS)):
        reproject(
            source=raw_stack[bi],
            destination=dst_arr[bi],
            src_transform=src_tf,
            src_crs=dst_crs,
            src_nodata=DEM_NODATA,
            dst_transform=dst_tf,
            dst_crs=dst_crs,
            dst_nodata=DEM_NODATA,
            resampling=Resampling.bilinear,
        )

    invalid = np.zeros((H, W), dtype=bool)
    for bi in range(len(TERRAIN_5_BANDS)):
        invalid |= (dst_arr[bi] == DEM_NODATA) | (~np.isfinite(dst_arr[bi]))
    valid = ~invalid
    if np.any(invalid):
        dst_arr[:, invalid] = DEM_NODATA
    if np.any(valid):
        dst_arr[1, valid] = np.clip(dst_arr[1, valid], 0.0, 90.0)
        dst_arr[2, valid] = np.clip(dst_arr[2, valid], -1.0, 1.0)
        dst_arr[3, valid] = np.clip(dst_arr[3, valid], -1.0, 1.0)

    t_prof = {
        "driver": "GTiff", "height": H, "width": W, "count": 5, "dtype": "float32",
        "crs": dst_crs, "transform": dst_tf, "nodata": DEM_NODATA,
        "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "DEFLATE", "predictor": 3,
    }
    tmp_t = t_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_t, "w", **t_prof) as out:
        out.descriptions = TERRAIN_5_BANDS
        out.update_tags(
            sample_id=sid,
            source_dataset=DEM_DATASET_ID,
            native_dem_res_m=str(NATIVE_DEM_RES_M),
            target_grid_res_m="20.0",
            resampling_note="bilinear from native 30 m UTM DEM; does NOT create genuine 20 m terrain detail",
            vertical_datum="EGM2008",
            slope_algorithm="Horn (1981) 3x3 on metric 30 m UTM grid",
            tpi_radius_m=str(TPI_RADIUS_M),
        )
        out.write(dst_arr)
    tmp_t.rename(t_tif)

    # Reproject intersecting HydroBASINS L12 GeoJSON polygons -> exact metric UTM for rasterize()
    # North America HYBAS_IDs (712xxxxxxx) exceed uint32 max; rasterize shifted local uint32 in memory
    # and restore exact lossless int64 HYBAS_ID immediately before writing native int64 GeoTIFF!
    from rasterio.warp import transform_geom
    pbox_ll = (ll_w, ll_s, ll_e, ll_n)
    local_to_hybas: Dict[int, int] = {}
    hit_shapes = []
    for feat, fbox in zip(hydro_features, hydro_bboxes):
        if _boxes_overlap_ll(pbox_ll, fbox):
            geom_utm = transform_geom("EPSG:4326", utm_crs, feat["geometry"], precision=6)
            hid_64 = int(feat["properties"]["HYBAS_ID"])
            local_code = len(local_to_hybas) + 1
            local_to_hybas[local_code] = hid_64
            hit_shapes.append((geom_utm, local_code))

    if hit_shapes:
        ws_local = rasterize(
            shapes=hit_shapes, out_shape=(H, W), transform=dst_tf,
            fill=0, all_touched=False, dtype="uint32",
        )
        lut = np.zeros(len(local_to_hybas) + 1, dtype=np.int64)
        for lc, hid_64 in local_to_hybas.items():
            lut[lc] = hid_64
        ws_arr = lut[ws_local]
    else:
        ws_arr = np.zeros((H, W), dtype=np.int64)
    wmask = (ws_arr > 0).astype(np.uint8)
    uniq_ids = [int(x) for x in np.unique(ws_arr[ws_arr > 0]).tolist()]

    w_prof = {
        "driver": "GTiff", "height": H, "width": W, "count": 1, "dtype": "int64",
        "crs": dst_crs, "transform": dst_tf, "nodata": HYDRO_NODATA,
        "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "DEFLATE", "predictor": 2,
    }
    tmp_h = h_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_h, "w", **w_prof) as out:
        out.descriptions = ("HYBAS_ID",)
        out.update_tags(
            sample_id=sid, source_dataset=HYDRO_DATASET_ID,
            categorical_do_not_normalize="true",
            dtype_note="native int64 preserves exact 10-digit North America HydroBASINS IDs (712xxxxxxx)",
            rasterization="exact UTM polygon center-in-pixel (all_touched=False)",
        )
        out.write(ws_arr[None, :, :])
    tmp_h.rename(h_tif)

    m_prof = {**w_prof, "dtype": "uint8", "nodata": None}
    tmp_m = m_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_m, "w", **m_prof) as out:
        out.descriptions = ("watershed_valid",)
        out.write(wmask[None, :, :])
    tmp_m.rename(m_tif)

    total_px = H * W
    dem_v = int(valid.sum())
    ws_v = int(wmask.sum())
    both_v = int((valid & (wmask == 1)).sum())
    meta = {
        "sample_id": sid,
        "event_id": row_dict["event_id"],
        "terrain_available": True,
        "terrain_rel_dir": f"terrain/{sid}",
        "crs": utm_crs,
        "height": H,
        "width": W,
        "dem_valid_px": dem_v,
        "dem_valid_pct": round(100.0 * dem_v / total_px, 3),
        "watershed_valid_px": ws_v,
        "watershed_valid_pct": round(100.0 * ws_v / total_px, 3),
        "land_both_valid_px": both_v,
        "n_rasterized_basins": len(uniq_ids),
        "elev_min_m": round(float(dst_arr[0, valid].min()), 2) if dem_v > 0 else None,
        "elev_max_m": round(float(dst_arr[0, valid].max()), 2) if dem_v > 0 else None,
        "slope_max_deg": round(float(dst_arr[1, valid].max()), 2) if dem_v > 0 else None,
        "aspect_in_unit_range": bool(
            np.all((dst_arr[2, valid] >= -1.0) & (dst_arr[2, valid] <= 1.0)
                   & (dst_arr[3, valid] >= -1.0) & (dst_arr[3, valid] <= 1.0))
        ) if dem_v > 0 else True,
        "total_bytes": int(t_tif.stat().st_size + h_tif.stat().st_size + m_tif.stat().st_size),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def assign_event_level_splits(
    sample_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, Dict]:
    """Deterministic, zero-leakage event-level (`uuid`) split.

    Also audits whether original CaBuAr folds (0-4, chabud) leak events across splits!
    Preserves `chabud` as locked `test` IF it shares zero `uuid`s with folds 0-4;
    otherwise assigns strict `uuid`-grouped splits deterministically.
    """
    ev_folds = sample_df.groupby("event_id")["original_fold"].agg(lambda s: sorted(set(s))).to_dict()
    multi_fold_events = {k: v for k, v in ev_folds.items() if len(v) > 1}
    chabud_uuids = set(sample_df.loc[sample_df["original_fold"] == "chabud", "event_id"])
    f04_uuids = set(sample_df.loc[sample_df["original_fold"] != "chabud", "event_id"])
    chabud_overlap = sorted(chabud_uuids & f04_uuids)

    # Check if official folds 0-4 share uuids (would indicate random patch splits!)
    fold_sets = {
        fl: set(sample_df.loc[sample_df["original_fold"] == fl, "event_id"])
        for fl in sorted(sample_df["original_fold"].unique())
    }
    cross_fold_pairs = []
    fls = list(fold_sets.keys())
    for i in range(len(fls)):
        for j in range(i + 1, len(fls)):
            inter = fold_sets[fls[i]] & fold_sets[fls[j]]
            if inter:
                cross_fold_pairs.append((fls[i], fls[j], len(inter)))

    # Group strictly by event_id (`uuid`) — stratify by has_pre_fire so paired events stay balanced
    ev_summary = sample_df.groupby("event_id").agg(
        has_pre=("has_pre_fire", "any"),
        n_patches=("sample_id", "count"),
        is_chabud=("original_fold", lambda s: (s == "chabud").all()),
    ).reset_index()

    split_map: Dict[str, str] = {}
    if chabud_uuids and not chabud_overlap:
        # Honor non-overlapping ChaBuD hold-out as test!
        for uid in chabud_uuids:
            split_map[uid] = "test"
        rem = ev_summary[~ev_summary["is_chabud"]].sort_values("event_id")
        rng = np.random.default_rng(seed)
        for has_pre_flag in (True, False):
            sub_ids = rem.loc[rem["has_pre"] == has_pre_flag, "event_id"].tolist()
            rng.shuffle(sub_ids)
            n_val = max(1, int(round(len(sub_ids) * (val_frac / (train_frac + val_frac)))))
            for uid in sub_ids[:n_val]:
                split_map[uid] = "val"
            for uid in sub_ids[n_val:]:
                split_map[uid] = "train"
        strategy = "event_grouped_honoring_chabud_test"
    else:
        rng = np.random.default_rng(seed)
        for has_pre_flag in (True, False):
            sub_ids = sorted(ev_summary.loc[ev_summary["has_pre"] == has_pre_flag, "event_id"].tolist())
            rng.shuffle(sub_ids)
            n_tr = int(round(len(sub_ids) * train_frac))
            n_va = int(round(len(sub_ids) * val_frac))
            for uid in sub_ids[:n_tr]:
                split_map[uid] = "train"
            for uid in sub_ids[n_tr:n_tr + n_va]:
                split_map[uid] = "val"
            for uid in sub_ids[n_tr + n_va:]:
                split_map[uid] = "test"
        strategy = "event_grouped_fresh_stratified_70_15_15"

    out_df = sample_df.copy()
    out_df["split"] = out_df["event_id"].map(split_map)
    assert out_df["split"].isna().sum() == 0

    # Assert zero event leakage across splits
    tr_ev = set(out_df.loc[out_df["split"] == "train", "event_id"])
    va_ev = set(out_df.loc[out_df["split"] == "val", "event_id"])
    te_ev = set(out_df.loc[out_df["split"] == "test", "event_id"])
    assert not (tr_ev & va_ev) and not (tr_ev & te_ev) and not (va_ev & te_ev)

    audit = {
        "strategy": strategy,
        "seed": seed,
        "multi_fold_events_in_original": len(multi_fold_events),
        "chabud_overlap_with_folds_0_4": len(chabud_overlap),
        "cross_fold_overlap_pairs_original": cross_fold_pairs,
        "split_events": {"train": len(tr_ev), "val": len(va_ev), "test": len(te_ev)},
        "split_patches": {k: int((out_df["split"] == k).sum()) for k in ("train", "val", "test")},
        "split_paired_patches": {
            k: int(((out_df["split"] == k) & out_df["has_pre_fire"] & out_df["has_post_fire"]).sum())
            for k in ("train", "val", "test")
        },
    }
    return out_df, audit


def compute_cabuar_train_only_norm_stats(
    split_df: pd.DataFrame,
    processed_root: Path,
    spectral_out_json: Path,
    terrain_out_json: Path,
) -> Tuple[Dict, Dict]:
    """Compute exact float64 train-only spectral (9-band) & terrain (5-band land-only) norm stats."""
    tr_df = split_df[split_df["split"] == "train"].copy()
    # Deduplicate exact duplicate post patches if any via post_b8a_md5
    tr_dedup = tr_df.drop_duplicates(subset=["post_b8a_md5"], keep="first")

    def _acc(c):
        return {"px": 0, "sum": np.zeros(c, np.float64), "sq": np.zeros(c, np.float64),
                "min": np.full(c, np.inf, np.float64), "max": np.full(c, -np.inf, np.float64)}

    def _upd(a, vals_cn):
        a["px"] += int(vals_cn.shape[1])
        a["sum"] += vals_cn.sum(axis=1)
        a["sq"] += np.einsum("ij,ij->i", vals_cn, vals_cn)
        a["min"] = np.minimum(a["min"], vals_cn.min(axis=1))
        a["max"] = np.maximum(a["max"], vals_cn.max(axis=1))

    def _fin(a, bands, desc, extra):
        n = a["px"]
        m = a["sum"] / n
        sd = np.sqrt(np.maximum(a["sq"] / n - m * m, 0.0))
        assert np.all(np.isfinite(m)) and np.all(np.isfinite(sd)) and np.all(sd > 0)
        return {
            "computed_from_split": "train_only",
            "uses_val_or_test_pixels": False,
            "description": desc,
            "bands": list(bands),
            "valid_pixels": int(n),
            "mean": [round(float(x), 6) for x in m],
            "std": [round(float(x), 6) for x in sd],
            "observed_min": [round(float(x), 6) for x in a["min"]],
            "observed_max": [round(float(x), 6) for x in a["max"]],
            **extra,
        }

    # Spectral 9-band (pre + post valid pixels on paired train samples; post only on post-only train samples)
    a_spec = _acc(9)
    n_pre_obs = n_post_obs = 0
    for r in tr_dedup.itertuples(index=False):
        with np.load(processed_root / r.post_rel_path) as pz:
            p_arr = pz["image"]
            p_vm = pz["valid_mask"].astype(bool)
        if np.any(p_vm):
            v = p_arr[:, p_vm].astype(np.float64) * REFLECTANCE_SCALE
            _upd(a_spec, v)
            n_post_obs += int(v.shape[1])
        if bool(r.has_pre_fire) and r.pre_rel_path:
            with np.load(processed_root / r.pre_rel_path) as bz:
                b_arr = bz["image"]
                b_vm = bz["valid_mask"].astype(bool)
            if np.any(b_vm):
                vb = b_arr[:, b_vm].astype(np.float64) * REFLECTANCE_SCALE
                _upd(a_spec, vb)
                n_pre_obs += int(vb.shape[1])

    spec_payload = {
        "cabuar_s2_l2a_9band": _fin(
            a_spec,
            CANONICAL_S2_9,
            "CaBuAr train-only canonical 9-band S2 L2A reflectance stats (pre+post valid pixels, zero val/test leakage)",
            {
                "train_events": int(tr_df["event_id"].nunique()),
                "train_patches_total": int(len(tr_df)),
                "train_patches_dedup": int(len(tr_dedup)),
                "pre_valid_pixels": n_pre_obs,
                "post_valid_pixels": n_post_obs,
                "reflectance_scale_factor": REFLECTANCE_SCALE,
                "nodata_rule": "all_zero_or_65535_across_9_canonical_bands",
                "invalid_fill_after_norm": 0.0,
                "source_indices_from_12band": list(CABUAR_TO_CANONICAL_9_INDICES),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    }
    spectral_out_json.parent.mkdir(parents=True, exist_ok=True)
    spectral_out_json.write_text(json.dumps(spec_payload, indent=2) + "\n")

    # Terrain 5-band land-only (dem_valid & watershed_valid == 1)
    a_ter = _acc(5)
    tr_ter = tr_dedup[tr_dedup["terrain_available"].astype(bool)]
    for r in tr_ter.itertuples(index=False):
        tdir = processed_root / r.terrain_rel_dir
        with rasterio.open(tdir / "terrain_features.tif") as ts, rasterio.open(tdir / "watershed_valid_mask.tif") as ms:
            arr = ts.read()
            wm = ms.read(1) == 1
        dv = np.all((arr != DEM_NODATA) & np.isfinite(arr), axis=0)
        lv = dv & wm
        if np.any(lv):
            _upd(a_ter, arr[:, lv].astype(np.float64))

    ter_payload = {
        "cabuar_terrain_5band_land_only": _fin(
            a_ter,
            TERRAIN_5_BANDS,
            "CaBuAr train-only terrain 5-band stats over land pixels (dem_valid & watershed_valid==1); HYBAS_ID excluded",
            {
                "train_terrain_patches": int(len(tr_ter)),
                "source_dem": DEM_DATASET_ID,
                "native_dem_res_m": NATIVE_DEM_RES_M,
                "tpi_radius_m": TPI_RADIUS_M,
                "hybas_id_normalized": False,
                "aspect_in_unit_range": bool(a_ter["min"][2] >= -1.0 and a_ter["max"][2] <= 1.0 and a_ter["min"][3] >= -1.0 and a_ter["max"][3] <= 1.0),
                "recommended_scaling": {
                    "elevation": "z_score_train_only",
                    "slope": "z_score_train_only",
                    "aspect_sin": "keep_raw_[-1,1]_default",
                    "aspect_cos": "keep_raw_[-1,1]_default",
                    "relative_elevation": "z_score_train_only",
                    "HYBAS_ID": "DO_NOT_NORMALIZE_categorical_id",
                },
                "created_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    }
    terrain_out_json.write_text(json.dumps(ter_payload, indent=2) + "\n")
    return spec_payload, ter_payload
