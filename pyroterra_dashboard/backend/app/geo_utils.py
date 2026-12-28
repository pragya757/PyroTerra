from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS, Geod, Transformer
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shapely_transform

from .config import CANONICAL_S2_9

_GEOD = Geod(ellps="WGS84")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_geometry_to_polygon_dict(geom_or_fc: Dict[str, Any]) -> Dict[str, Any]:
    """Accept a GeoJSON Geometry, Feature, or FeatureCollection and return a single Polygon/MultiPolygon."""
    gtype = geom_or_fc.get("type")
    if gtype == "FeatureCollection":
        feats = geom_or_fc.get("features") or []
        if not feats:
            raise ValueError("GeoJSON FeatureCollection contains no features.")
        geom = feats[0].get("geometry")
    elif gtype == "Feature":
        geom = geom_or_fc.get("geometry")
    else:
        geom = geom_or_fc

    if not isinstance(geom, dict) or geom.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"Expected Polygon or MultiPolygon GeoJSON geometry, got {geom.get('type') if isinstance(geom, dict) else type(geom)}.")

    shp = shape(geom)
    if shp.is_empty or not shp.is_valid:
        shp = shp.buffer(0)
    if shp.is_empty:
        raise ValueError("Supplied boundary geometry is empty or invalid.")
    return mapping(shp)


def compute_geometry_metrics_wgs84(geometry: Dict[str, Any]) -> Dict[str, Any]:
    shp = shape(geometry)
    area_m2, _ = _GEOD.geometry_area_perimeter(shp)
    area_m2 = abs(float(area_m2))
    minx, miny, maxx, maxy = shp.bounds
    return {
        "area_ha": round(area_m2 / 10_000.0, 2),
        "area_km2": round(area_m2 / 1_000_000.0, 4),
        "bbox": [round(float(minx), 6), round(float(miny), 6), round(float(maxx), 6), round(float(maxy), 6)],
        "crs": "EPSG:4326",
    }


def _compute_wgs84_bounds_and_corners(src: rasterio.DatasetReader) -> Tuple[Optional[List[float]], Optional[List[List[float]]]]:
    if not src.crs:
        return None, None
    try:
        minx, miny, maxx, maxy = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        bounds = [float(minx), float(miny), float(maxx), float(maxy)]
        # MapLibre image source expects [top-left, top-right, bottom-right, bottom-left]
        corners = [
            [bounds[0], bounds[3]],
            [bounds[2], bounds[3]],
            [bounds[2], bounds[1]],
            [bounds[0], bounds[1]],
        ]
        return bounds, corners
    except Exception:
        return None, None


def extract_upload_metadata_and_preview(
    file_path: Path,
    file_ext: str,
    preview_dest: Path,
    role: str,
) -> Tuple[str, bool, Dict[str, Any], Dict[str, Any], Optional[Path]]:
    """Inspect GeoTIFF or JPEG/PNG safely; return (classification, is_georef, metadata, validation, preview_path)."""
    ext = file_ext.lower()
    if ext == ".npz":
        from .npz_adapters import inspect_npz_upload
        return inspect_npz_upload(file_path, file_path.name, preview_dest, role)
    if ext in (".jpg", ".jpeg", ".png"):
        with Image.open(file_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            n_bands = len(im.getbands())
            mode = im.mode
            im_rgb.thumbnail((1200, 1200))
            im_rgb.save(preview_dest, format="PNG")
        meta = {
            "width": w,
            "height": h,
            "band_count": n_bands,
            "band_names": list(im.getbands()),
            "dtype": "uint8",
            "mode": mode,
            "crs": None,
            "resolution": None,
            "bounds_native": None,
            "bounds_wgs84": None,
            "corners_wgs84": None,
            "nodata": None,
            "transform": None,
        }
        val = {
            "status": "visualization_only",
            "is_analysis_ready": False,
            "warnings": [
                "Image has no geospatial CRS/transform; it can be previewed only and cannot be treated as georeferenced satellite data."
            ],
            "errors": [],
        }
        return "visualization_only", False, meta, val, preview_dest

    # GeoTIFF inspection via Rasterio
    with rasterio.open(file_path) as src:
        h, w = int(src.height), int(src.width)
        count = int(src.count)
        descs = [d if d else None for d in src.descriptions]
        crs_str = src.crs.to_string() if src.crs else None
        is_georef = bool(src.crs is not None and not src.transform.is_identity)
        res = [round(float(abs(src.res[0])), 6), round(float(abs(src.res[1])), 6)]
        bounds_native = [float(v) for v in src.bounds]
        bounds_wgs84, corners_wgs84 = _compute_wgs84_bounds_and_corners(src)
        nodata_vals = [float(v) if (v is not None and np.isfinite(v)) else None for v in src.nodatavals]
        meta = {
            "width": w,
            "height": h,
            "band_count": count,
            "band_names": descs,
            "dtype": str(src.dtypes[0]),
            "dtypes": list(src.dtypes),
            "crs": crs_str,
            "resolution": res,
            "bounds_native": bounds_native,
            "bounds_wgs84": bounds_wgs84,
            "corners_wgs84": corners_wgs84,
            "nodata": src.nodata,
            "nodatavals": nodata_vals,
            "transform": [float(v) for v in src.transform[:6]],
            "tags": dict(src.tags()),
        }

        # Render safe thumbnail preview (max 1024px)
        preview_written: Optional[Path] = None
        try:
            scale = min(1.0, 1024.0 / max(h, w, 1))
            out_h = max(1, int(round(h * scale)))
            out_w = max(1, int(round(w * scale)))
            if count >= 3:
                # Prefer B04/B03/B02 when named, otherwise bands 1,2,3
                named_upper = [str(d).upper() if d else "" for d in descs]
                if all(b in named_upper for b in ("B04", "B03", "B02")):
                    rgb_idx = [named_upper.index("B04") + 1, named_upper.index("B03") + 1, named_upper.index("B02") + 1]
                else:
                    rgb_idx = [1, 2, 3]
                arr = src.read(rgb_idx, out_shape=(3, out_h, out_w), resampling=Resampling.bilinear).astype(np.float32)
                nodata_mask = np.zeros((out_h, out_w), dtype=bool)
                if src.nodata is not None:
                    nodata_mask = np.any(arr == float(src.nodata), axis=0)
                rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                alpha = np.where(nodata_mask | ~np.all(np.isfinite(arr), axis=0), 0, 255).astype(np.uint8)
                for c in range(3):
                    vals = arr[c][alpha > 0]
                    if vals.size > 0:
                        lo, hi = np.percentile(vals, [2, 98])
                        hi = max(hi, lo + 1e-6)
                        rgb[:, :, c] = np.clip((arr[c] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
                Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(preview_dest, format="PNG")
            else:
                band1 = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.nearest).astype(np.float32)
                valid = np.isfinite(band1)
                if src.nodata is not None:
                    valid &= band1 != float(src.nodata)
                gray = np.zeros((out_h, out_w), dtype=np.uint8)
                if valid.any():
                    lo, hi = np.percentile(band1[valid], [2, 98])
                    if hi > lo:
                        gray[valid] = np.clip((band1[valid] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
                alpha = np.where(valid, 255, 0).astype(np.uint8)
                Image.fromarray(np.dstack([gray, gray, gray, alpha]), mode="RGBA").save(preview_dest, format="PNG")
            preview_written = preview_dest
        except Exception:
            preview_written = None

    # Validate classification
    warnings: List[str] = []
    errors: List[str] = []
    if not is_georef:
        warnings.append("GeoTIFF lacks CRS or uses an identity transform; cannot overlay accurately on the map.")
        classification = "requires_preprocessing"
    else:
        named_set = {str(d).upper() for d in descs if d}
        has_all_9 = all(b in named_set for b in CANONICAL_S2_9)
        if role in ("pre_fire", "post_fire", "single_scene"):
            if has_all_9:
                classification = "georeferenced_analysis_ready"
            elif count == 9:
                warnings.append("9 bands found without canonical header names (B02..B12); verify band order before inference.")
                classification = "requires_preprocessing"
            else:
                warnings.append(f"Found {count} bands; canonical PyroTerra models require all 9 Sentinel-2 L2A bands (B02,B03,B04,B05,B06,B07,B8A,B11,B12).")
                classification = "requires_preprocessing"
        else:
            classification = "georeferenced_analysis_ready"

    val = {
        "status": classification,
        "is_analysis_ready": classification == "georeferenced_analysis_ready",
        "has_canonical_9_band_names": all(b in {str(d).upper() for d in descs if d} for b in CANONICAL_S2_9),
        "warnings": warnings,
        "errors": errors,
    }
    return classification, is_georef, meta, val, preview_written


def check_raster_area_coverage(raster_bounds_wgs84: Optional[List[float]], area_geometry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not raster_bounds_wgs84 or not area_geometry:
        return None
    rbox = box(*raster_bounds_wgs84)
    ashp = shape(area_geometry)
    inter = rbox.intersection(ashp)
    area_a = ashp.area
    pct = (inter.area / area_a * 100.0) if area_a > 0 else 0.0
    return {
        "intersects": not inter.is_empty,
        "coverage_pct_of_study_area": round(min(100.0, float(pct)), 2),
    }


def preprocess_raster_file(
    src_path: Path,
    dest_path: Path,
    *,
    study_area_wgs84: Optional[Dict[str, Any]] = None,
    target_crs: Optional[str] = None,
    align_to_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Non-destructive clip / reproject / grid-align creating a separate GeoTIFF copy."""
    operations: List[str] = []
    with rasterio.open(src_path) as src:
        if not src.crs:
            raise ValueError("Cannot preprocess raster without a valid CRS.")

        descs = list(src.descriptions)
        src_nodata = src.nodata

        # 1. Optional reprojection or alignment target
        work_path = src_path
        tmp_reproj: Optional[Path] = None
        if align_to_path is not None:
            with rasterio.open(align_to_path) as ref:
                if not ref.crs:
                    raise ValueError("Alignment reference raster has no CRS.")
                dst_crs = ref.crs
                dst_transform = ref.transform
                dst_w, dst_h = ref.width, ref.height
                kwargs = src.meta.copy()
                kwargs.update({"crs": dst_crs, "transform": dst_transform, "width": dst_w, "height": dst_h})
                tmp_reproj = dest_path.with_suffix(".align_tmp.tif")
                with rasterio.open(tmp_reproj, "w", **kwargs) as dst:
                    for i in range(1, src.count + 1):
                        reproject(
                            source=rasterio.band(src, i),
                            destination=rasterio.band(dst, i),
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=dst_transform,
                            dst_crs=dst_crs,
                            resampling=Resampling.nearest if src.dtypes[0] in ("uint8", "int32", "int64") else Resampling.bilinear,
                        )
                        if descs[i - 1]:
                            dst.set_band_description(i, descs[i - 1])
                work_path = tmp_reproj
                operations.append(f"aligned_to_grid({dst_crs.to_string()},{dst_w}x{dst_h})")
        elif target_crs and CRS.from_user_input(target_crs) != src.crs:
            dst_crs = CRS.from_user_input(target_crs)
            dst_transform, dst_w, dst_h = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds
            )
            kwargs = src.meta.copy()
            kwargs.update({"crs": dst_crs, "transform": dst_transform, "width": dst_w, "height": dst_h})
            tmp_reproj = dest_path.with_suffix(".reproj_tmp.tif")
            with rasterio.open(tmp_reproj, "w", **kwargs) as dst:
                for i in range(1, src.count + 1):
                    reproject(
                        source=rasterio.band(src, i),
                        destination=rasterio.band(dst, i),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        resampling=Resampling.bilinear,
                    )
                    if descs[i - 1]:
                        dst.set_band_description(i, descs[i - 1])
            work_path = tmp_reproj
            operations.append(f"reprojected_to({dst_crs.to_string()})")

    # 2. Optional clip to study area polygon (WGS84 -> raster CRS)
    try:
        with rasterio.open(work_path) as wsrc:
            wdescs = list(wsrc.descriptions)
            if study_area_wgs84 is not None:
                transformer = Transformer.from_crs("EPSG:4326", wsrc.crs, always_xy=True)
                geom_proj = shapely_transform(transformer.transform, shape(study_area_wgs84))
                rbox = box(*wsrc.bounds)
                if not geom_proj.intersects(rbox):
                    raise ValueError("Selected study area does not overlap this raster's spatial extent.")
                out_img, out_transform = rio_mask(
                    wsrc, [mapping(geom_proj)], crop=True, filled=True, nodata=src_nodata if src_nodata is not None else 0
                )
                meta = wsrc.meta.copy()
                meta.update({
                    "height": int(out_img.shape[1]),
                    "width": int(out_img.shape[2]),
                    "transform": out_transform,
                })
                if src_nodata is not None:
                    meta["nodata"] = src_nodata
                with rasterio.open(dest_path, "w", **meta) as dst:
                    dst.write(out_img)
                    for i, d in enumerate(wdescs, start=1):
                        if d:
                            dst.set_band_description(i, d)
                operations.append("clipped_to_study_area")
            else:
                meta = wsrc.meta.copy()
                data = wsrc.read()
                with rasterio.open(dest_path, "w", **meta) as dst:
                    dst.write(data)
                    for i, d in enumerate(wdescs, start=1):
                        if d:
                            dst.set_band_description(i, d)
                if not operations:
                    operations.append("validated_copy_preserved")
    finally:
        if tmp_reproj and tmp_reproj.exists():
            tmp_reproj.unlink(missing_ok=True)

    return {"operations": operations, "output_path": str(dest_path)}


def polygonize_mask_to_wgs84_geojson(mask_path: Path, max_features: int = 500) -> Dict[str, Any]:
    """Convert binary burned-area GeoTIFF (value==1) to WGS84 GeoJSON FeatureCollection."""
    features: List[Dict[str, Any]] = []
    with rasterio.open(mask_path) as src:
        arr = src.read(1)
        crs = src.crs
        tf = src.transform
        tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True) if crs and crs.to_string() != "EPSG:4326" else None
        for geom, val in shapes(arr.astype(np.uint8), mask=(arr == 1), transform=tf):
            if int(val) != 1:
                continue
            shp = shape(geom)
            if tr is not None:
                shp = shapely_transform(tr.transform, shp)
            features.append({
                "type": "Feature",
                "properties": {"class": "predicted_burned", "value": 1},
                "geometry": mapping(shp),
            })
            if len(features) >= max_features:
                break
    return {"type": "FeatureCollection", "features": features}
