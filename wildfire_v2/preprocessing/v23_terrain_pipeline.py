"""V2.3 Copernicus DEM GLO-30 (2024_1) & HydroBASINS Level 12 Pipeline for FLOGA.

Design guarantees:
  - Uses COPERNICUS/DEM/GLO30_2024_1 (30 m native, EGM2008) — matching Similipal Phase 4B.
    Note: COPERNICUS/DEM/GLO30 is deprecated in GEE and superseded by GLO30_2024_1.
  - Computes slope (deg), aspect_sin, aspect_cos, and relative_elevation (1 km TPI) in a
    LOCAL METRIC UTM projection (EPSG:32634 for center_lon < 24.0, EPSG:32635 otherwise)
    with a 1,200 m buffer around each unique footprint to prevent edge artifacts.
    NEVER computes slope/aspect in geographic degrees.
  - Fetches HydroBASINS Level 12 (WWF/HydroSHEDS/v1/Basins/hybas_12) ONCE for the entire
    FLOGA bounding region and rasterizes exact HYBAS_ID polygons onto each event's
    Sentinel-2 reference grid as categorical uint32 (nodata=0).
  - Separates continuous terrain features (float32, nodata=-9999.0, bilinear aligned)
    from categorical watershed IDs (uint32, nodata=0, exact polygon rasterization)
    and binary watershed validity masks (uint8).
  - Explicitly documents that resampling 30 m DEM onto 20 m S2 grids does NOT increase
    native DEM resolution (remains 30 m).
  - NEVER reads locked test burned-area masks/labels (only S2 raster headers for alignment).
  - Computes terrain normalization stats strictly from TRAIN events only (deduplicated by
    exact unique S2 grid; land pixels where dem_valid & watershed_valid == 1).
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

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

TERRAIN_BANDS: Tuple[str, ...] = (
    "elevation",
    "slope",
    "aspect_sin",
    "aspect_cos",
    "relative_elevation",
)
DEM_DATASET_ID = "COPERNICUS/DEM/GLO30_2024_1"
HYDRO_DATASET_ID = "WWF/HydroSHEDS/v1/Basins/hybas_12"
DEM_NODATA: float = -9999.0
HYDRO_NODATA: int = 0
NATIVE_DEM_RES_M: float = 30.0
TPI_RADIUS_M: float = 990.0  # ~33 px circular radius on 30 m UTM DEM
RAW_BUFFER_M: float = 1200.0  # > TPI_RADIUS_M so edge pixels have complete neighborhoods
MIN_FREE_BYTES: int = 12 * (1024 ** 3)  # preserve >= 12 GiB free disk


def resolve_project_path(project_root: Path, local_folder: str) -> Path:
    if local_folder.startswith("wildfire_project/"):
        return project_root / local_folder[len("wildfire_project/"):]
    return project_root / local_folder


def event_s2_header_path(project_root: Path, row: pd.Series | Dict) -> Path:
    """Return path to the event's S2 `before` GeoTIFF for HEADER-ONLY alignment metadata."""
    d = resolve_project_path(project_root, str(row["local_folder"]))
    fid = str(row["event_id"]).split("/")[1]
    gsd = "20" if "20" in str(row["collection"]) else "60"
    p = d / f"{fid}_SEN2_2a_{gsd}_before.tiff"
    if not p.exists():
        raise FileNotFoundError(f"Missing S2 reference header file for {row['event_id']}: {p}")
    return p


def read_s2_grid_spec(s2_path: Path) -> Dict:
    """Read ONLY spatial grid metadata (no pixel values read!) from a GeoTIFF header."""
    with rasterio.open(s2_path) as src:
        b = src.bounds
        return {
            "crs": str(src.crs),
            "width": int(src.width),
            "height": int(src.height),
            "res_x": float(src.res[0]),
            "res_y": float(src.res[1]),
            "transform": tuple(float(v) for v in src.transform)[:6],
            "bounds_lonlat": (float(b.left), float(b.bottom), float(b.right), float(b.top)),
        }


def choose_utm_crs(center_lon: float, center_lat: float = 38.0) -> str:
    """Choose Northern-hemisphere UTM zone CRS for Greece/Aegean/W. Turkey footprints."""
    zone = int(math.floor((center_lon + 180.0) / 6.0)) + 1
    epsg = (32600 if center_lat >= 0.0 else 32700) + zone
    return f"EPSG:{epsg}"


def footprint_key_from_bounds(bounds_lonlat: Tuple[float, float, float, float]) -> str:
    """Stable key grouping events that share the same ~0.01-deg S2 tile footprint."""
    w, s, e, n = (round(x, 2) for x in bounds_lonlat)
    return f"fp_{w:.2f}_{s:.2f}_{e:.2f}_{n:.2f}".replace(".", "p")


def build_event_and_footprint_inventory(
    manifest_df: pd.DataFrame,
    project_root: Path,
) -> Tuple[List[Dict], List[Dict]]:
    """Build header-only spatial inventory for all 46 events and deduplicated ~1°×1° footprints."""
    events_inv: List[Dict] = []
    fp_map: Dict[str, Dict] = {}

    for _, row in manifest_df.iterrows():
        s2_p = event_s2_header_path(project_root, row)
        grid = read_s2_grid_spec(s2_p)
        b = grid["bounds_lonlat"]
        fk = footprint_key_from_bounds(b)
        ev_info = {
            "event_id": str(row["event_id"]),
            "year": int(row["year"]),
            "split": str(row["split"]),
            "collection": str(row["collection"]),
            "resolution_label": str(row["resolution_label"]),
            "origin": str(row["origin"]),
            "footprint_key": fk,
            **grid,
            "s2_header_path": str(s2_p),
            "grid_key": (
                grid["crs"],
                grid["height"],
                grid["width"],
                tuple(round(x, 8) for x in grid["transform"]),
            ),
        }
        events_inv.append(ev_info)

        if fk not in fp_map:
            clon = 0.5 * (b[0] + b[2])
            clat = 0.5 * (b[1] + b[3])
            fp_map[fk] = {
                "footprint_key": fk,
                "min_lon": b[0],
                "min_lat": b[1],
                "max_lon": b[2],
                "max_lat": b[3],
                "center_lon": clon,
                "center_lat": clat,
                "utm_crs": choose_utm_crs(clon, clat),
                "event_ids": [ev_info["event_id"]],
                "splits": sorted({ev_info["split"]}),
                "collections": sorted({ev_info["collection"]}),
            }
        else:
            fp = fp_map[fk]
            fp["min_lon"] = min(fp["min_lon"], b[0])
            fp["min_lat"] = min(fp["min_lat"], b[1])
            fp["max_lon"] = max(fp["max_lon"], b[2])
            fp["max_lat"] = max(fp["max_lat"], b[3])
            fp["center_lon"] = 0.5 * (fp["min_lon"] + fp["max_lon"])
            fp["center_lat"] = 0.5 * (fp["min_lat"] + fp["max_lat"])
            fp["event_ids"].append(ev_info["event_id"])
            fp["splits"] = sorted(set(fp["splits"]) | {ev_info["split"]})
            fp["collections"] = sorted(set(fp["collections"]) | {ev_info["collection"]})

    # Compute exact buffered metric UTM export grid for every unique footprint
    footprints = sorted(fp_map.values(), key=lambda x: x["footprint_key"])
    for fp in footprints:
        # Transform lon/lat box corners into fp["utm_crs"] using rasterio.warp.transform_bounds
        from rasterio.warp import transform_bounds
        xmin, ymin, xmax, ymax = transform_bounds(
            "EPSG:4326", fp["utm_crs"],
            fp["min_lon"], fp["min_lat"], fp["max_lon"], fp["max_lat"],
            densify_pts=21,
        )
        # Snap outward to 30 m grid + RAW_BUFFER_M margin for edge-artifact-free slope/aspect/TPI
        scale = NATIVE_DEM_RES_M
        xmin_s = math.floor((xmin - RAW_BUFFER_M) / scale) * scale
        ymin_s = math.floor((ymin - RAW_BUFFER_M) / scale) * scale
        xmax_s = math.ceil((xmax + RAW_BUFFER_M) / scale) * scale
        ymax_s = math.ceil((ymax + RAW_BUFFER_M) / scale) * scale
        fp["utm_bounds_buffered"] = (xmin_s, ymin_s, xmax_s, ymax_s)
        fp["width_30m"] = int(round((xmax_s - xmin_s) / scale))
        fp["height_30m"] = int(round((ymax_s - ymin_s) / scale))
        # Annotate events with their footprint's slope CRS
        for ev in events_inv:
            if ev["footprint_key"] == fp["footprint_key"]:
                ev["slope_crs"] = fp["utm_crs"]

    return events_inv, footprints


def fetch_hydrobasins_l12_region(
    bounds_lonlat: Tuple[float, float, float, float],
    dst_geojson: Path,
    buffer_deg: float = 0.05,
    page_size: int = 400,
) -> Dict:
    """Download WWF/HydroSHEDS/v1/Basins/hybas_12 once via GEE paginated getInfo()."""
    dst_geojson.parent.mkdir(parents=True, exist_ok=True)
    if dst_geojson.exists() and dst_geojson.stat().st_size > 0:
        gj = json.loads(dst_geojson.read_text())
        return {"status": "skipped_exists", "n_features": len(gj.get("features", [])), "bytes": dst_geojson.stat().st_size}

    import ee
    w, s, e, n = bounds_lonlat
    aoi = ee.Geometry.Rectangle([w - buffer_deg, s - buffer_deg, e + buffer_deg, n + buffer_deg])
    props = ["HYBAS_ID", "SUB_AREA", "UP_AREA", "MAIN_BAS", "NEXT_DOWN", "ORDER"]
    fc = ee.FeatureCollection(HYDRO_DATASET_ID).filterBounds(aoi).select(props)
    total = int(fc.size().getInfo())
    f_list = fc.toList(total)

    features: List[Dict] = []
    for offset in range(0, total, page_size):
        cnt = min(page_size, total - offset)
        batch = ee.FeatureCollection(f_list.slice(offset, offset + cnt)).getInfo()
        features.extend(batch.get("features", []))

    if len(features) != total:
        raise RuntimeError(f"HydroBASINS feature count mismatch: expected {total}, got {len(features)}")

    # Verify HYBAS_ID fits in uint32 losslessly
    ids = [int(f["properties"]["HYBAS_ID"]) for f in features]
    if min(ids) <= 0 or max(ids) > np.iinfo(np.uint32).max:
        raise ValueError(f"HYBAS_ID outside uint32 range: [{min(ids)}, {max(ids)}]")

    out_gj = {
        "type": "FeatureCollection",
        "name": "hydrobasins_l12_floga_region",
        "metadata": {
            "source_dataset": HYDRO_DATASET_ID,
            "crs": "EPSG:4326",
            "query_bounds_lonlat": [w - buffer_deg, s - buffer_deg, e + buffer_deg, n + buffer_deg],
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "feature_count": len(features),
            "hybas_id_min": min(ids),
            "hybas_id_max": max(ids),
        },
        "features": features,
    }
    tmp = dst_geojson.with_suffix(".geojson.part")
    tmp.write_text(json.dumps(out_gj))
    tmp.rename(dst_geojson)
    return {
        "status": "downloaded",
        "n_features": len(features),
        "bytes": dst_geojson.stat().st_size,
        "hybas_id_min": min(ids),
        "hybas_id_max": max(ids),
    }


def _compute_local_terrain_bands(
    elev: np.ndarray,
    res_m: float = NATIVE_DEM_RES_M,
    tpi_radius_px: int = 33,
) -> np.ndarray:
    """Compute exact Horn (1981) 3x3 slope (deg), aspect sin/cos, and masked TPI locally.

    Expects `elev` on a metric grid (meters) with DEM_NODATA for missing pixels.
    Returns float32 array of shape [5, H, W]:
      [elevation, slope, aspect_sin, aspect_cos, relative_elevation]
    """
    H, W = elev.shape
    valid = (elev != DEM_NODATA) & np.isfinite(elev)
    out = np.full((len(TERRAIN_BANDS), H, W), DEM_NODATA, dtype=np.float32)
    if not np.any(valid):
        return out

    out[0, valid] = elev[valid].astype(np.float32)

    # --- 1. Horn (1981) 3x3 slope & downslope aspect (clockwise from North=0 deg) ---
    z = np.where(valid, elev.astype(np.float64), 0.0)
    zp = np.pad(z, 1, mode="edge")
    vp = np.pad(valid, 1, mode="edge")
    # Valid 3x3 neighborhood check (prevents artificial cliffs across missing DEM tiles)
    nb_valid = (
        vp[:-2, :-2] & vp[:-2, 1:-1] & vp[:-2, 2:]
        & vp[1:-1, :-2] & vp[1:-1, 1:-1] & vp[1:-1, 2:]
        & vp[2:, :-2] & vp[2:, 1:-1] & vp[2:, 2:]
    )
    a, b, c = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    d, _, f = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    g, h, i = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]

    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * res_m)
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * res_m)  # + southward

    grad = np.hypot(dz_dx, dz_dy)
    slope_deg = np.rad2deg(np.arctan(grad))
    # Downslope direction vector: east = -dz_dx, north = +dz_dy (verified on N/S/E/W planes)
    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    flat = grad < 1e-12
    a_sin = np.where(flat, 0.0, np.sin(aspect_rad))
    a_cos = np.where(flat, 1.0, np.cos(aspect_rad))

    # --- 2. Exact masked local mean via O(1) float64 summed-area table (box radius=33 px=990 m) ---
    r = int(tpi_radius_px)
    vz = np.where(valid, elev.astype(np.float64), 0.0)
    vc = valid.astype(np.float64)
    # Pad with zeros of width r on all 4 sides and add leading 0 row/col for clean SAT indexing
    sz = np.pad(vz, ((r + 1, r), (r + 1, r)), mode="constant", constant_values=0.0)
    sc = np.pad(vc, ((r + 1, r), (r + 1, r)), mode="constant", constant_values=0.0)
    sat_z = sz.cumsum(axis=0).cumsum(axis=1)
    sat_c = sc.cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    win_sum = sat_z[k:, k:] - sat_z[:-k, k:] - sat_z[k:, :-k] + sat_z[:-k, :-k]
    win_cnt = sat_c[k:, k:] - sat_c[:-k, k:] - sat_c[k:, :-k] + sat_c[:-k, :-k]

    rel_elev = np.zeros((H, W), dtype=np.float64)
    ok_tpi = valid & (win_cnt > 0)
    rel_elev[ok_tpi] = vz[ok_tpi] - (win_sum[ok_tpi] / win_cnt[ok_tpi])

    # Keep only pixels valid across ALL 5 bands (center + 3x3 neighborhood)
    all_ok = valid & nb_valid & ok_tpi
    out[:, ~all_ok] = DEM_NODATA
    out[0, all_ok] = elev[all_ok].astype(np.float32)
    out[1, all_ok] = np.clip(slope_deg[all_ok], 0.0, 90.0).astype(np.float32)
    out[2, all_ok] = np.clip(a_sin[all_ok], -1.0, 1.0).astype(np.float32)
    out[3, all_ok] = np.clip(a_cos[all_ok], -1.0, 1.0).astype(np.float32)
    out[4, all_ok] = rel_elev[all_ok].astype(np.float32)
    return out


def _fetch_elev_chunk(
    image,
    crs_str: str,
    xmin: float,
    ymax: float,
    x0: int,
    y0: int,
    cw: int,
    ch: int,
    scale_m: float = NATIVE_DEM_RES_M,
) -> np.ndarray:
    """Fetch one float32 1-band elevation chunk [ch, cw] from GEE computePixels with retries."""
    import ee
    req = {
        "expression": image.select(["elevation"]),
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": cw, "height": ch},
            "affineTransform": {
                "scaleX": scale_m,
                "shearX": 0.0,
                "translateX": xmin + x0 * scale_m,
                "shearY": 0.0,
                "scaleY": -scale_m,
                "translateY": ymax - y0 * scale_m,
            },
            "crsCode": crs_str,
        },
    }
    last_err = None
    for attempt in range(1, 5):
        try:
            raw = ee.data.computePixels(req)
            with rasterio.open(io.BytesIO(raw)) as src:
                arr = src.read(1)
            if arr.shape != (ch, cw):
                raise ValueError(f"Elev chunk shape mismatch: got {arr.shape}, expected {(ch, cw)}")
            return arr.astype(np.float32, copy=False)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Elev chunk ({x0},{y0}) {cw}x{ch} failed after 4 attempts: {last_err}")


def export_raw_dem_30m_footprint(
    fp: Dict,
    dst_tif: Path,
    nx: int = 2,
    ny: int = 2,
) -> Dict:
    """Export one native 30 m UTM 5-band terrain GeoTIFF from COPERNICUS/DEM/GLO30_2024_1.

    Fetches ONLY 1-band elevation from GEE (fast & reliable), then computes Horn's 3x3 slope,
    aspect sin/cos, and masked 990 m radius TPI locally in float64 on the metric UTM grid.
    """
    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    if dst_tif.exists() and dst_tif.stat().st_size > 0:
        return {"footprint_key": fp["footprint_key"], "status": "skipped_exists", "bytes": dst_tif.stat().st_size}

    free = shutil.disk_usage(dst_tif.parent).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free disk below {MIN_FREE_BYTES / (1024**3):.1f} GiB safety floor: {free / (1024**3):.2f} GiB")

    import ee
    utm_crs = fp["utm_crs"]
    xmin, ymin, xmax, ymax = fp["utm_bounds_buffered"]
    W, H = fp["width_30m"], fp["height_30m"]
    aoi_buf = ee.Geometry.Rectangle(
        [fp["min_lon"] - 0.05, fp["min_lat"] - 0.05, fp["max_lon"] + 0.05, fp["max_lat"] + 0.05]
    )

    dem_col = ee.ImageCollection(DEM_DATASET_ID).filterBounds(aoi_buf).select("DEM")
    elev_img = (
        dem_col.mosaic()
        .setDefaultProjection("EPSG:4326", scale=NATIVE_DEM_RES_M)
        .reproject(utm_crs, scale=NATIVE_DEM_RES_M)
        .rename("elevation")
        .unmask(DEM_NODATA)
        .toFloat()
    )

    t0 = time.time()
    elev_full = np.full((H, W), DEM_NODATA, dtype=np.float32)
    cw_base = math.ceil(W / nx)
    ch_base = math.ceil(H / ny)
    for iy in range(ny):
        y0 = iy * ch_base
        ch = min(ch_base, H - y0)
        if ch <= 0:
            continue
        for ix in range(nx):
            x0 = ix * cw_base
            cw = min(cw_base, W - x0)
            if cw <= 0:
                continue
            elev_full[y0:y0 + ch, x0:x0 + cw] = _fetch_elev_chunk(
                elev_img, utm_crs, xmin, ymax, x0, y0, cw, ch
            )

    tpi_radius_px = int(round(TPI_RADIUS_M / NATIVE_DEM_RES_M))
    stack = _compute_local_terrain_bands(elev_full, res_m=NATIVE_DEM_RES_M, tpi_radius_px=tpi_radius_px)

    transform = from_origin(xmin, ymax, NATIVE_DEM_RES_M, NATIVE_DEM_RES_M)
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": len(TERRAIN_BANDS),
        "dtype": "float32",
        "crs": CRS.from_string(utm_crs),
        "transform": transform,
        "nodata": DEM_NODATA,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
        "BIGTIFF": "IF_SAFER",
    }
    tmp = dst_tif.with_suffix(".tif.part")
    try:
        with rasterio.open(tmp, "w", **profile) as out:
            out.descriptions = TERRAIN_BANDS
            out.update_tags(
                source_dataset=DEM_DATASET_ID,
                vertical_datum="EGM2008",
                native_res_m=str(NATIVE_DEM_RES_M),
                slope_crs=utm_crs,
                slope_algorithm="Horn (1981) 3x3 finite difference on metric 30 m UTM grid",
                tpi_radius_m=str(TPI_RADIUS_M),
                tpi_kernel="masked 67x67 box (~2010x2010 m) via float64 summed-area table",
                relative_elevation_formula="elev_30m - masked_box_mean_radius_990m(elev_30m)",
                flat_aspect_convention="slope==0 => sin=0, cos=1 (matches Similipal Phase 4B)",
                footprint_key=fp["footprint_key"],
            )
            out.write(stack)
        tmp.rename(dst_tif)
        return {
            "footprint_key": fp["footprint_key"],
            "status": "downloaded",
            "bytes": dst_tif.stat().st_size,
            "elapsed_s": round(time.time() - t0, 1),
            "shape_hw": [H, W],
            "utm_crs": utm_crs,
        }
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _bbox_from_geojson_geom(geom: Dict) -> Tuple[float, float, float, float]:
    """Fast pure-Python lon/lat bbox for GeoJSON Polygon/MultiPolygon."""
    gtype = geom["type"]
    coords = geom["coordinates"]
    xs, ys = [], []
    if gtype == "Polygon":
        for ring in coords[:1]:
            for pt in ring:
                xs.append(pt[0]); ys.append(pt[1])
    elif gtype == "MultiPolygon":
        for poly in coords:
            for pt in poly[0]:
                xs.append(pt[0]); ys.append(pt[1])
    return (min(xs), min(ys), max(xs), max(ys))


def _boxes_overlap_ll(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return (a[0] <= b[2]) and (b[0] <= a[2]) and (a[1] <= b[3]) and (b[1] <= a[3])


def align_event_terrain_and_watersheds(
    ev_info: Dict,
    raw_dem_path: Path,
    hydro_features: Sequence[Dict],
    hydro_bboxes: Sequence[Tuple[float, float, float, float]],
    out_root: Path,
) -> Dict:
    """Align raw 30 m UTM terrain + HydroBASINS L12 polygons onto one event's exact S2 grid."""
    eid = ev_info["event_id"]
    year, fid = eid.split("/")
    ev_dir = out_root / "events" / ev_info["collection"] / f"event_{year}_{fid}"
    ev_dir.mkdir(parents=True, exist_ok=True)

    terrain_tif = ev_dir / "terrain_features.tif"
    hydro_tif = ev_dir / "watershed_hybas_l12.tif"
    wmask_tif = ev_dir / "watershed_valid_mask.tif"
    meta_json = ev_dir / "metadata.json"

    if terrain_tif.exists() and hydro_tif.exists() and wmask_tif.exists() and meta_json.exists():
        return json.loads(meta_json.read_text())

    dst_crs = CRS.from_string(ev_info["crs"])
    dst_tf = rasterio.Affine(*ev_info["transform"])
    H, W = int(ev_info["height"]), int(ev_info["width"])
    res_label = ev_info["resolution_label"]

    # 1. Reproject + bilinear-align continuous 5-band terrain stack (explicitly preserving 30 m native provenance!)
    with rasterio.open(raw_dem_path) as src:
        src_crs = src.crs
        src_tf = src.transform
        slope_crs_tag = src.tags().get("slope_crs", str(src_crs))
        dst_arr = np.full((len(TERRAIN_BANDS), H, W), DEM_NODATA, dtype=np.float32)
        for bi in range(len(TERRAIN_BANDS)):
            src_band = src.read(bi + 1)
            reproject(
                source=src_band,
                destination=dst_arr[bi],
                src_transform=src_tf,
                src_crs=src_crs,
                src_nodata=DEM_NODATA,
                dst_transform=dst_tf,
                dst_crs=dst_crs,
                dst_nodata=DEM_NODATA,
                resampling=Resampling.bilinear,
            )

    # Consistent nodata propagation across ALL 5 bands + strict physical range clamps on float drift
    invalid = np.zeros((H, W), dtype=bool)
    for bi in range(len(TERRAIN_BANDS)):
        invalid |= (dst_arr[bi] == DEM_NODATA) | (~np.isfinite(dst_arr[bi]))
    valid = ~invalid
    if np.any(invalid):
        dst_arr[:, invalid] = DEM_NODATA
    if np.any(valid):
        dst_arr[1, valid] = np.clip(dst_arr[1, valid], 0.0, 90.0)
        dst_arr[2, valid] = np.clip(dst_arr[2, valid], -1.0, 1.0)
        dst_arr[3, valid] = np.clip(dst_arr[3, valid], -1.0, 1.0)

    t_profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": len(TERRAIN_BANDS),
        "dtype": "float32",
        "crs": dst_crs,
        "transform": dst_tf,
        "nodata": DEM_NODATA,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 3,
        "BIGTIFF": "IF_SAFER",
    }
    tmp_t = terrain_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_t, "w", **t_profile) as out:
        out.descriptions = TERRAIN_BANDS
        out.update_tags(
            event_id=eid,
            split=ev_info["split"],
            collection=ev_info["collection"],
            source_dataset=DEM_DATASET_ID,
            native_dem_resolution_m=str(NATIVE_DEM_RES_M),
            target_grid_label=res_label,
            resampling_note="bilinear from native 30 m UTM DEM; does NOT increase native DEM spatial resolution",
            slope_aspect_crs=slope_crs_tag,
            vertical_datum="EGM2008",
            tpi_radius_m=str(TPI_RADIUS_M),
            relative_elevation_definition="elevation - masked 67x67 box mean (radius 33 px = 990 m) computed on native 30 m UTM DEM",
            usage_role="static_contextual_input_ONLY_not_fire_label",
        )
        out.write(dst_arr)
    tmp_t.rename(terrain_tif)

    # 2. Exact polygon rasterization of HydroBASINS Level 12 (categorical uint32, nodata=0)
    ev_bbox = ev_info["bounds_lonlat"]
    hit_shapes: List[Tuple[Dict, int]] = []
    basin_props: List[Dict] = []
    for feat, fbox in zip(hydro_features, hydro_bboxes):
        if _boxes_overlap_ll(ev_bbox, fbox):
            geom = feat["geometry"]
            hid = int(feat["properties"]["HYBAS_ID"])
            hit_shapes.append((geom, hid))
            basin_props.append({k: feat["properties"].get(k) for k in ("HYBAS_ID", "SUB_AREA", "UP_AREA", "MAIN_BAS", "NEXT_DOWN", "ORDER")})

    if hit_shapes:
        ws_arr = rasterize(
            shapes=hit_shapes,
            out_shape=(H, W),
            transform=dst_tf,
            fill=HYDRO_NODATA,
            all_touched=False,
            dtype="uint32",
        )
        # Detect polygon overlap pixels by counting hits per pixel (fast uint8 sum)
        ov_count = np.zeros((H, W), dtype=np.uint16)
        for geom, _ in hit_shapes:
            m = ~geometry_mask([geom], out_shape=(H, W), transform=dst_tf, all_touched=False)
            if np.any(m):
                ov_count[m] += 1
        overlap_px = int((ov_count > 1).sum())
    else:
        ws_arr = np.zeros((H, W), dtype=np.uint32)
        overlap_px = 0

    wmask = (ws_arr > 0).astype(np.uint8)
    unique_ids = np.unique(ws_arr[ws_arr > 0]).tolist()
    basin_props_present = [bp for bp in basin_props if int(bp["HYBAS_ID"]) in set(unique_ids)]

    w_profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": "uint32",
        "crs": dst_crs,
        "transform": dst_tf,
        "nodata": HYDRO_NODATA,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "DEFLATE",
        "predictor": 2,
    }
    tmp_h = hydro_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_h, "w", **w_profile) as out:
        out.descriptions = ("HYBAS_ID",)
        out.update_tags(
            event_id=eid,
            split=ev_info["split"],
            source_dataset=HYDRO_DATASET_ID,
            rasterization="exact polygon center-in-pixel (all_touched=False), categorical uint32",
            categorical_do_not_normalize="true",
            usage_role="static_watershed_context_ONLY_not_fire_boundary_or_label",
        )
        out.write(ws_arr[None, :, :])
    tmp_h.rename(hydro_tif)

    m_profile = {**w_profile, "dtype": "uint8", "nodata": None}
    tmp_m = wmask_tif.with_suffix(".tif.part")
    with rasterio.open(tmp_m, "w", **m_profile) as out:
        out.descriptions = ("watershed_valid",)
        out.update_tags(
            event_id=eid,
            split=ev_info["split"],
            values="1=covered_by_HydroBASINS_L12, 0=uncovered_or_sea",
        )
        out.write(wmask[None, :, :])
    tmp_m.rename(wmask_tif)

    # Compact per-event provenance & summary stats
    dem_valid_px = int(valid.sum())
    land_valid_px = int((valid & (wmask == 1)).sum())
    total_px = int(H * W)

    def _bstat(arr2d, mask):
        vals = arr2d[mask]
        if vals.size == 0:
            return None
        return {
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
        }

    meta = {
        "event_id": eid,
        "year": ev_info["year"],
        "split": ev_info["split"],
        "collection": ev_info["collection"],
        "resolution_label": res_label,
        "footprint_key": ev_info["footprint_key"],
        "crs": ev_info["crs"],
        "slope_crs": slope_crs_tag,
        "width": W,
        "height": H,
        "res_x": ev_info["res_x"],
        "res_y": ev_info["res_y"],
        "transform": list(ev_info["transform"]),
        "total_px": total_px,
        "dem_source": DEM_DATASET_ID,
        "native_dem_res_m": NATIVE_DEM_RES_M,
        "dem_nodata": DEM_NODATA,
        "dem_valid_px": dem_valid_px,
        "dem_valid_pct": round(100.0 * dem_valid_px / max(1, total_px), 3),
        "elev_zero_px_in_dem_valid": int((valid & (dst_arr[0] == 0.0)).sum()),
        "land_both_valid_px": land_valid_px,
        "land_both_valid_pct": round(100.0 * land_valid_px / max(1, total_px), 3),
        "hydro_source": HYDRO_DATASET_ID,
        "hydro_nodata": HYDRO_NODATA,
        "watershed_valid_px": int(wmask.sum()),
        "watershed_valid_pct": round(100.0 * int(wmask.sum()) / max(1, total_px), 3),
        "watershed_polygon_overlap_px": overlap_px,
        "n_intersecting_basins_bbox": len(hit_shapes),
        "n_rasterized_basins": len(unique_ids),
        "hybas_ids": [int(x) for x in unique_ids],
        "basins_metadata": basin_props_present,
        "terrain_stats_land_only": {
            bname: _bstat(dst_arr[bi], valid & (wmask == 1))
            for bi, bname in enumerate(TERRAIN_BANDS)
        },
        "files": {
            "terrain_features": str(terrain_tif.relative_to(out_root)),
            "watershed_hybas_l12": str(hydro_tif.relative_to(out_root)),
            "watershed_valid_mask": str(wmask_tif.relative_to(out_root)),
        },
        "file_bytes": {
            "terrain_features": terrain_tif.stat().st_size,
            "watershed_hybas_l12": hydro_tif.stat().st_size,
            "watershed_valid_mask": wmask_tif.stat().st_size,
        },
        "test_labels_read": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def compute_train_only_terrain_norm_stats(
    events_inv: Sequence[Dict],
    terrain_root: Path,
    dst_json: Path,
) -> Dict:
    """Compute exact float64 train-only normalization stats for the 5 continuous terrain bands.

    Deduplicates byte-identical static terrain rasters by exact unique S2 grid_key.
    Primary stats use LAND-COVERED valid pixels (`dem_valid & watershed_valid == 1`) so open
    Mediterranean sea pixels (0 m, 0 deg slope) do not distort terrain mean/std.
    Categorical HYBAS_ID is NEVER normalized.
    """
    train_events = [e for e in events_inv if e["split"] == "train"]
    if len(train_events) != 34:
        raise ValueError(f"Expected 34 train events, got {len(train_events)}")

    seen_grids: Dict[Tuple, str] = {}
    unique_train_events: List[Dict] = []
    for e in sorted(train_events, key=lambda x: x["event_id"]):
        gk = e["grid_key"]
        if gk not in seen_grids:
            seen_grids[gk] = e["event_id"]
            unique_train_events.append(e)

    def _make_acc():
        return {
            "px": 0,
            "sum": np.zeros(len(TERRAIN_BANDS), dtype=np.float64),
            "sum_sq": np.zeros(len(TERRAIN_BANDS), dtype=np.float64),
            "min": np.full(len(TERRAIN_BANDS), np.inf, dtype=np.float64),
            "max": np.full(len(TERRAIN_BANDS), -np.inf, dtype=np.float64),
        }

    def _upd(acc, vals_5_n):
        acc["px"] += int(vals_5_n.shape[1])
        acc["sum"] += vals_5_n.sum(axis=1)
        acc["sum_sq"] += np.einsum("ij,ij->i", vals_5_n, vals_5_n)
        acc["min"] = np.minimum(acc["min"], vals_5_n.min(axis=1))
        acc["max"] = np.maximum(acc["max"], vals_5_n.max(axis=1))

    acc_land = _make_acc()
    acc_all = _make_acc()
    per_grid_log = []

    for e in unique_train_events:
        y, fid = e["event_id"].split("/")
        ev_dir = terrain_root / "events" / e["collection"] / f"event_{y}_{fid}"
        t_tif = ev_dir / "terrain_features.tif"
        m_tif = ev_dir / "watershed_valid_mask.tif"
        gp_land = 0
        gp_all = 0
        with rasterio.open(t_tif) as ts, rasterio.open(m_tif) as ms:
            if tuple(ts.descriptions) != TERRAIN_BANDS:
                raise ValueError(f"Unexpected band names in {t_tif}: {ts.descriptions}")
            H, W = ts.height, ts.width
            for y0 in range(0, H, 512):
                ch = min(512, H - y0)
                win = Window(0, y0, W, ch)
                arr = ts.read(window=win)
                wm = ms.read(1, window=win) == 1
                dv = np.all((arr != DEM_NODATA) & np.isfinite(arr), axis=0)
                if np.any(dv):
                    va = arr[:, dv].astype(np.float64)
                    _upd(acc_all, va)
                    gp_all += int(va.shape[1])
                lv = dv & wm
                if np.any(lv):
                    vl = arr[:, lv].astype(np.float64)
                    _upd(acc_land, vl)
                    gp_land += int(vl.shape[1])
        per_grid_log.append({
            "representative_event": e["event_id"],
            "collection": e["collection"],
            "land_valid_px": gp_land,
            "all_dem_valid_px": gp_all,
        })

    def _fin(acc, desc):
        n = acc["px"]
        mean = acc["sum"] / n
        var = np.maximum(acc["sum_sq"] / n - mean * mean, 0.0)
        std = np.sqrt(var)
        assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)
        return {
            "computed_from_split": "train_only",
            "uses_val_or_test_pixels": False,
            "description": desc,
            "bands": list(TERRAIN_BANDS),
            "valid_pixels": int(n),
            "mean": [round(float(x), 6) for x in mean],
            "std": [round(float(x), 6) for x in std],
            "observed_min": [round(float(x), 6) for x in acc["min"]],
            "observed_max": [round(float(x), 6) for x in acc["max"]],
        }

    payload = {
        "floga_v23_terrain_5band_land_only": {
            **_fin(
                acc_land,
                "Primary V2.3 train-only terrain stats over LAND pixels (dem_valid & watershed_valid==1), deduplicated by unique S2 grid",
            ),
            "total_train_events": len(train_events),
            "unique_train_grids": len(unique_train_events),
            "source_dem": DEM_DATASET_ID,
            "native_dem_res_m": NATIVE_DEM_RES_M,
            "tpi_radius_m": TPI_RADIUS_M,
            "recommended_scaling": {
                "elevation": "z_score_train_only",
                "slope": "z_score_train_only",
                "aspect_sin": "keep_raw_[-1,1]_or_z_score_optional",
                "aspect_cos": "keep_raw_[-1,1]_or_z_score_optional",
                "relative_elevation": "z_score_train_only",
                "HYBAS_ID": "DO_NOT_NORMALIZE_categorical_id",
            },
            "aspect_in_unit_range": bool(
                acc_land["min"][2] >= -1.0 and acc_land["max"][2] <= 1.0
                and acc_land["min"][3] >= -1.0 and acc_land["max"][3] <= 1.0
            ),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
        "comparison_only": {
            "all_dem_valid_including_sea": _fin(
                acc_all,
                "Comparison-only: all DEM-valid pixels INCLUDING open sea (~0 m, ~0 deg slope); NOT recommended for z-scoring land terrain",
            )
        },
        "unique_train_grids_audit": per_grid_log,
    }
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
