"""Phase 4B: Actual Google Earth Engine data export & local download for Similipal (2021 & 2023).

Uses ee.data.computePixels with exact EPSG:32645 affine grids so every sensor
shares the EXACT same corner extent [390000, 2371500, 475500, 2461500]:
  - 20 m (Sentinel-2 L2A):   4275 x 4500 px
  - 30 m (Landsat 8/9, DEM): 2850 x 3000 px
  - 500 m (MODIS, MCD64A1):   171 x  180 px

Applies approved Phase 4A decisions:
  - Events: similipal_2021 & similipal_2023 (2024 excluded; offline GlobFire 2023 not required).
  - Excludes questionable 2021 eastern Landsat fringe scene (1_LC08_139045_20210126 & post-ignition 2021-02-11).
  - Reflectance exported as uint16 scaled x10,000 (nodata=65535); scale factors stored in TIFF metadata.
  - Derived indices (NDVI, NBR, dNBR) and DEM layers exported as float32 (nodata=-9999.0).
  - QA masks exported separately with native integer dtypes (uint8 / uint16).
  - Atomic .part writes, per-chunk retries, skips already completed files.
  - Records every output (and any error) in results/phase4b_export_manifest.csv.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import io
import json
import math
import shutil
import sys
import time
import ee
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window

PROJECT_ID = "sonic-platform-458519-a6"
PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
OUT_ROOT = PROJ / "datasets" / "similipal_gee"
MANIFEST_CSV = PROJ / "results" / "phase4b_export_manifest.csv"

TARGET_CRS = "EPSG:32645"
# Exact LCM(20, 30, 500)=1500 m snapped extent covering [85.95, 21.45, 86.75, 22.25]
XMIN, YMIN, XMAX, YMAX = 390000.0, 2371500.0, 475500.0, 2461500.0
WIDTH_M = XMAX - XMIN   # 85,500 m
HEIGHT_M = YMAX - YMIN  # 90,000 m

MIN_FREE_BYTES = 15 * 1024**3


def grid_dims(scale_m: float):
    w = int(round(WIDTH_M / scale_m))
    h = int(round(HEIGHT_M / scale_m))
    assert abs(w * scale_m - WIDTH_M) < 1e-6 and abs(h * scale_m - HEIGHT_M) < 1e-6
    return w, h


def append_manifest(row: dict):
    fieldnames = [
        "item_id", "event", "sensor", "role", "dataset_id", "acquisition_dates",
        "scene_ids", "bands", "native_res_m", "export_scale_m", "crs", "dtype",
        "nodata", "scale_factor", "offset", "local_path", "file_size_bytes",
        "status", "error", "timestamp",
    ]
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    exists = MANIFEST_CSV.exists() and MANIFEST_CSV.stat().st_size > 0
    with open(MANIFEST_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def fetch_chunk_array(image: ee.Image, bands: list[str], scale_m: float, x0: int, y0: int, cw: int, ch: int, dtype_str: str):
    tx = XMIN + x0 * scale_m
    ty = YMAX - y0 * scale_m
    req = {
        "expression": image.select(bands),
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": cw, "height": ch},
            "affineTransform": {
                "scaleX": scale_m,
                "shearX": 0.0,
                "translateX": tx,
                "shearY": 0.0,
                "scaleY": -scale_m,
                "translateY": ty,
            },
            "crsCode": TARGET_CRS,
        },
    }
    last_err = None
    for attempt in range(1, 5):
        try:
            raw = ee.data.computePixels(req)
            with rasterio.open(io.BytesIO(raw)) as src:
                arr = src.read()
            if arr.shape != (len(bands), ch, cw):
                raise ValueError(f"Chunk shape mismatch: got {arr.shape}, expected {(len(bands), ch, cw)}")
            return arr.astype(dtype_str, copy=False)
        except Exception as exc:
            last_err = exc
            wait = 2.5 * attempt
            print(f"    retry {attempt}/4 chunk ({x0},{y0}) {cw}x{ch}: {exc}")
            time.sleep(wait)
    raise RuntimeError(f"Chunk ({x0},{y0}) failed after 4 retries: {last_err}")


def export_raster(
    meta: dict,
    image: ee.Image,
    bands: list[str],
    scale_m: float,
    dtype_str: str,
    nodata_val,
    nx: int,
    ny: int,
    dst: Path,
    tags: dict,
):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        sz = dst.stat().st_size
        print(f"  SKIP existing {dst.relative_to(OUT_ROOT)} ({sz/1e6:.2f} MB)")
        append_manifest({
            **meta, "bands": ";".join(bands), "export_scale_m": scale_m, "crs": TARGET_CRS,
            "dtype": dtype_str, "nodata": nodata_val, "local_path": str(dst),
            "file_size_bytes": sz, "status": "already_present", "error": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return

    free = shutil.disk_usage(PROJ).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Low disk space: {free/1e9:.2f} GB free")

    W, H = grid_dims(scale_m)
    cw_base = math.ceil(W / nx)
    ch_base = math.ceil(H / ny)
    tmp = dst.with_suffix(dst.suffix + ".part")
    transform = from_origin(XMIN, YMAX, scale_m, scale_m)
    print(f"  EXPORT {dst.relative_to(OUT_ROOT)} | {W}x{H}x{len(bands)} {dtype_str} | tiles={nx}x{ny}")

    try:
        profile = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "count": len(bands),
            "dtype": dtype_str,
            "crs": CRS.from_string(TARGET_CRS),
            "transform": transform,
            "nodata": nodata_val,
            "tiled": True,
            "blockxsize": 256 if min(W, H) >= 256 else 128,
            "blockysize": 256 if min(W, H) >= 256 else 128,
            "compress": "DEFLATE",
            "predictor": 2 if "int" in dtype_str else 3,
            "BIGTIFF": "IF_SAFER",
        }
        t0 = time.time()
        with rasterio.open(tmp, "w", **profile) as out:
            out.descriptions = tuple(bands)
            out.update_tags(**{k: str(v) for k, v in tags.items()})
            done = 0
            tot = nx * ny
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
                    arr = fetch_chunk_array(image, bands, scale_m, x0, y0, cw, ch, dtype_str)
                    out.write(arr, window=Window(x0, y0, cw, ch))
                    done += 1
                    if tot > 4 and done % 5 == 0:
                        print(f"    chunks {done}/{tot} ({time.time()-t0:.1f}s)")
        tmp.rename(dst)
        sz = dst.stat().st_size
        print(f"  OK {dst.relative_to(OUT_ROOT)} ({sz/1e6:.2f} MB in {time.time()-t0:.1f}s)")
        append_manifest({
            **meta, "bands": ";".join(bands), "export_scale_m": scale_m, "crs": TARGET_CRS,
            "dtype": dtype_str, "nodata": nodata_val, "local_path": str(dst),
            "file_size_bytes": sz, "status": "ok", "error": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as exc:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        print(f"  FAIL {dst.relative_to(OUT_ROOT)}: {exc}")
        append_manifest({
            **meta, "bands": ";".join(bands), "export_scale_m": scale_m, "crs": TARGET_CRS,
            "dtype": dtype_str, "nodata": nodata_val, "local_path": str(dst),
            "file_size_bytes": 0, "status": "failed", "error": repr(exc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })


def export_geojson(meta: dict, fc: ee.FeatureCollection, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        sz = dst.stat().st_size
        print(f"  SKIP existing {dst.relative_to(OUT_ROOT)} ({sz/1e6:.2f} MB)")
        append_manifest({
            **meta, "local_path": str(dst), "file_size_bytes": sz,
            "status": "already_present", "error": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return
    try:
        print(f"  EXPORT vector {dst.relative_to(OUT_ROOT)}...")
        gj = fc.getInfo()
        dst.write_text(json.dumps(gj))
        sz = dst.stat().st_size
        n_feat = len(gj.get("features", []))
        print(f"  OK {dst.relative_to(OUT_ROOT)} ({n_feat} features, {sz/1e6:.2f} MB)")
        append_manifest({
            **meta, "local_path": str(dst), "file_size_bytes": sz,
            "status": "ok", "error": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as exc:
        print(f"  FAIL vector {dst.relative_to(OUT_ROOT)}: {exc}")
        append_manifest({
            **meta, "local_path": str(dst), "file_size_bytes": 0,
            "status": "failed", "error": repr(exc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })


def build_s2_mosaic(scene_ids: list[str]):
    """Load exact S2 SR Harmonized scenes, keep native uint16 x10,000 + SCL + unmasked float32 NDVI/NBR."""
    spec_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    imgs = [ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{sid}") for sid in scene_ids]
    mos = ee.ImageCollection(imgs).mosaic()
    scl = mos.select("SCL").unmask(0).toUint8()
    # Cloud/shadow mask ONLY for derived indices (retain raw unmasked SR + SCL separately for full auditability!)
    clear = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    sr_u16 = mos.select(spec_bands).clamp(0, 65534).unmask(65535).toUint16()
    sr_f32 = mos.select(spec_bands).multiply(0.0001).updateMask(clear)
    ndvi = sr_f32.normalizedDifference(["B8A", "B4"]).rename("NDVI")
    nbr = sr_f32.normalizedDifference(["B8A", "B12"]).rename("NBR")
    indices = ndvi.addBands(nbr).unmask(-9999.0).toFloat()
    return sr_u16, scl, indices, nbr


def build_landsat_mosaic(scene_specs: list[tuple[str, str]]):
    """scene_specs = list of (collection_id, system_index). Scales SR to uint16 x10,000 (nodata=65535)."""
    opt = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
    imgs = [ee.Image(f"{coll}/{sid}") for coll, sid in scene_specs]
    mos = ee.ImageCollection(imgs).mosaic()
    qa = mos.select("QA_PIXEL").unmask(1).toUint16()
    clear = (
        qa.bitwiseAnd(1 << 0).eq(0)
        .And(qa.bitwiseAnd(1 << 1).eq(0))
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
    )
    sr_phys = mos.select(opt).multiply(0.0000275).add(-0.2)
    sr_u16 = sr_phys.multiply(10000.0).round().clamp(0, 65534).unmask(65535).toUint16()
    sr_clean = sr_phys.updateMask(clear)
    ndvi = sr_clean.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
    nbr = sr_clean.normalizedDifference(["SR_B5", "SR_B7"]).rename("NBR")
    indices = ndvi.addBands(nbr).unmask(-9999.0).toFloat()
    return sr_u16, qa, indices, nbr


def build_modis_median(aoi, start: str, end: str):
    spec = ["sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04", "sur_refl_b05", "sur_refl_b06", "sur_refl_b07"]
    col = ee.ImageCollection("MODIS/061/MOD09GA").filterBounds(aoi).filterDate(start, end)

    def mask_mod(img):
        st = img.select("state_1km")
        clear = st.bitwiseAnd(3).eq(0).And(st.bitwiseAnd(1 << 2).eq(0))
        return img.select(spec).updateMask(clear).addBands(st.toUint16())

    masked = col.map(mask_mod)
    med_raw = masked.select(spec).median()
    qa_mode = masked.select("state_1km").reduce(ee.Reducer.mode()).rename("state_1km").unmask(65535).toUint16()
    sr_phys = med_raw.multiply(0.0001)
    sr_u16 = med_raw.round().clamp(0, 65534).unmask(65535).toUint16()
    ndvi = sr_phys.normalizedDifference(["sur_refl_b02", "sur_refl_b01"]).rename("NDVI")
    nbr = sr_phys.normalizedDifference(["sur_refl_b02", "sur_refl_b07"]).rename("NBR")
    indices = ndvi.addBands(nbr).unmask(-9999.0).toFloat()
    return sr_u16, qa_mode, indices, nbr


def run_ancillary(aoi):
    print("\n=== ANCILLARY: DEM GLO-30 (2024), HydroBASINS L12 ===")
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").filterBounds(aoi).select("DEM")
    # Reproject to metric EPSG:32645 BEFORE computing slope & aspect!
    elev = dem_col.mosaic().setDefaultProjection("EPSG:4326", scale=30).reproject(TARGET_CRS, scale=30).rename("elevation")
    slope = ee.Terrain.slope(elev).rename("slope")
    aspect_rad = ee.Terrain.aspect(elev).multiply(math.pi / 180.0)
    aspect_sin = aspect_rad.sin().rename("aspect_sin")
    aspect_cos = aspect_rad.cos().rename("aspect_cos")
    dem_stack = elev.addBands([slope, aspect_sin, aspect_cos]).unmask(-9999.0).toFloat()

    export_raster(
        meta={
            "item_id": "DEM_2024", "event": "static_terrain", "sensor": "Copernicus DEM GLO-30 2024",
            "role": "elevation_slope_aspect", "dataset_id": "COPERNICUS/DEM/GLO30_2024_1",
            "acquisition_dates": "static_2024_release", "scene_ids": "4_tiles_mosaic",
            "native_res_m": "30", "scale_factor": "1.0", "offset": "0.0",
        },
        image=dem_stack,
        bands=["elevation", "slope", "aspect_sin", "aspect_cos"],
        scale_m=30.0, dtype_str="float32", nodata_val=-9999.0, nx=3, ny=3,
        dst=OUT_ROOT / "ancillary" / "copernicus_dem_glo30_2024_similipal_30m.tif",
        tags={"source_dataset": "COPERNICUS/DEM/GLO30_2024_1", "vertical_datum": "EGM2008", "slope_crs": TARGET_CRS},
    )

    # HydroBASINS Level 12 (76 polygons, saved in RFC7946 EPSG:4326 GeoJSON + UTM45N area attr)
    hy = ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_12").filterBounds(aoi).map(
        lambda f: f.select(["HYBAS_ID", "SUB_AREA", "UP_AREA", "MAIN_BAS", "NEXT_DOWN", "ORDER"])
    )
    export_geojson(
        meta={
            "item_id": "HYDRO_L12", "event": "static_hydro", "sensor": "HydroBASINS Level 12",
            "role": "watershed_polygons", "dataset_id": "WWF/HydroSHEDS/v1/Basins/hybas_12",
            "acquisition_dates": "static", "scene_ids": "76_polygons", "bands": "vector",
            "native_res_m": "500", "export_scale_m": "vector", "crs": "EPSG:4326",
            "dtype": "geojson", "nodata": "", "scale_factor": "", "offset": "",
        },
        fc=hy,
        dst=OUT_ROOT / "ancillary" / "hydrobasins_l12_similipal.geojson",
    )


def run_event(aoi, event_name: str, cfg: dict):
    print(f"\n=== EVENT: {event_name} ===")
    ev_dir = OUT_ROOT / event_name

    # --- Sentinel-2 L2A (20 m) ---
    s2_pre_sr, s2_pre_scl, s2_pre_idx, s2_pre_nbr = build_s2_mosaic(cfg["s2_pre_ids"])
    s2_post_sr, s2_post_scl, s2_post_idx, s2_post_nbr = build_s2_mosaic(cfg["s2_post_ids"])
    s2_dnbr = s2_pre_nbr.subtract(s2_post_nbr).rename("dNBR").unmask(-9999.0).toFloat()
    s2_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

    for lbl, img, bds, dt, nd, nx, ny, sf, fn, dates, sids in [
        ("PRE_SR", s2_pre_sr, s2_bands, "uint16", 65535, 5, 5, "0.0001", "s2_pre_sr_20m.tif", cfg["s2_pre_date"], ";".join(cfg["s2_pre_ids"])),
        ("PRE_SCL", s2_pre_scl, ["SCL"], "uint8", 0, 1, 1, "1.0", "s2_pre_scl_20m.tif", cfg["s2_pre_date"], ";".join(cfg["s2_pre_ids"])),
        ("PRE_IDX", s2_pre_idx, ["NDVI", "NBR"], "float32", -9999.0, 3, 3, "1.0", "s2_pre_indices_20m.tif", cfg["s2_pre_date"], ";".join(cfg["s2_pre_ids"])),
        ("POST_SR", s2_post_sr, s2_bands, "uint16", 65535, 5, 5, "0.0001", "s2_post_sr_20m.tif", cfg["s2_post_date"], ";".join(cfg["s2_post_ids"])),
        ("POST_SCL", s2_post_scl, ["SCL"], "uint8", 0, 1, 1, "1.0", "s2_post_scl_20m.tif", cfg["s2_post_date"], ";".join(cfg["s2_post_ids"])),
        ("POST_IDX", s2_post_idx, ["NDVI", "NBR"], "float32", -9999.0, 3, 3, "1.0", "s2_post_indices_20m.tif", cfg["s2_post_date"], ";".join(cfg["s2_post_ids"])),
        ("DNBR", s2_dnbr, ["dNBR"], "float32", -9999.0, 2, 2, "1.0", "s2_dnbr_20m.tif", f"{cfg['s2_pre_date']}_to_{cfg['s2_post_date']}", "derived"),
    ]:
        export_raster(
            meta={
                "item_id": f"S2_{event_name[-4:]}_{lbl}", "event": event_name,
                "sensor": "Sentinel-2 L2A", "role": lbl.lower(),
                "dataset_id": "COPERNICUS/S2_SR_HARMONIZED", "acquisition_dates": dates,
                "scene_ids": sids, "native_res_m": "10/20", "scale_factor": sf, "offset": "0.0",
            },
            image=img, bands=bds, scale_m=20.0, dtype_str=dt, nodata_val=nd,
            nx=nx, ny=ny, dst=ev_dir / "sentinel2" / fn,
            tags={"source_dataset": "COPERNICUS/S2_SR_HARMONIZED", "scale_factor": sf, "offset": "0.0", "dates": dates},
        )

    # --- Landsat 8/9 C2 L2 (30 m) ---
    l_pre_sr, l_pre_qa, l_pre_idx, l_pre_nbr = build_landsat_mosaic(cfg["l_pre_specs"])
    l_post_sr, l_post_qa, l_post_idx, l_post_nbr = build_landsat_mosaic(cfg["l_post_specs"])
    l_dnbr = l_pre_nbr.subtract(l_post_nbr).rename("dNBR").unmask(-9999.0).toFloat()
    l_bands = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
    l_dir = ev_dir / cfg["l_subdir"]

    for lbl, img, bds, dt, nd, nx, ny, sf, fn, dates, sids in [
        ("PRE_SR", l_pre_sr, l_bands, "uint16", 65535, 3, 3, "0.0001", f"{cfg['l_prefix']}_pre_sr_30m.tif", cfg["l_pre_date"], ";".join(s for _, s in cfg["l_pre_specs"])),
        ("PRE_QA", l_pre_qa, ["QA_PIXEL"], "uint16", 1, 1, 1, "1.0", f"{cfg['l_prefix']}_pre_qa_30m.tif", cfg["l_pre_date"], ";".join(s for _, s in cfg["l_pre_specs"])),
        ("PRE_IDX", l_pre_idx, ["NDVI", "NBR"], "float32", -9999.0, 2, 2, "1.0", f"{cfg['l_prefix']}_pre_indices_30m.tif", cfg["l_pre_date"], ";".join(s for _, s in cfg["l_pre_specs"])),
        ("POST_SR", l_post_sr, l_bands, "uint16", 65535, 3, 3, "0.0001", f"{cfg['l_prefix']}_post_sr_30m.tif", cfg["l_post_date"], ";".join(s for _, s in cfg["l_post_specs"])),
        ("POST_QA", l_post_qa, ["QA_PIXEL"], "uint16", 1, 1, 1, "1.0", f"{cfg['l_prefix']}_post_qa_30m.tif", cfg["l_post_date"], ";".join(s for _, s in cfg["l_post_specs"])),
        ("POST_IDX", l_post_idx, ["NDVI", "NBR"], "float32", -9999.0, 2, 2, "1.0", f"{cfg['l_prefix']}_post_indices_30m.tif", cfg["l_post_date"], ";".join(s for _, s in cfg["l_post_specs"])),
        ("DNBR", l_dnbr, ["dNBR"], "float32", -9999.0, 1, 1, "1.0", f"{cfg['l_prefix']}_dnbr_30m.tif", f"{cfg['l_pre_date']}_to_{cfg['l_post_date']}", "derived"),
    ]:
        export_raster(
            meta={
                "item_id": f"{cfg['l_prefix'].upper()}_{event_name[-4:]}_{lbl}", "event": event_name,
                "sensor": cfg["l_sensor_name"], "role": lbl.lower(),
                "dataset_id": cfg["l_dataset_ids"], "acquisition_dates": dates,
                "scene_ids": sids, "native_res_m": "30", "scale_factor": sf, "offset": "0.0",
            },
            image=img, bands=bds, scale_m=30.0, dtype_str=dt, nodata_val=nd,
            nx=nx, ny=ny, dst=l_dir / fn,
            tags={"source_dataset": cfg["l_dataset_ids"], "scale_factor": sf, "offset": "0.0", "original_c2_formula": "0.0000275*DN-0.2", "dates": dates},
        )

    # --- MODIS MOD09GA (500 m) ---
    m_pre_sr, m_pre_qa, m_pre_idx, m_pre_nbr = build_modis_median(aoi, *cfg["mod_pre_range"])
    m_post_sr, m_post_qa, m_post_idx, m_post_nbr = build_modis_median(aoi, *cfg["mod_post_range"])
    m_dnbr = m_pre_nbr.subtract(m_post_nbr).rename("dNBR").unmask(-9999.0).toFloat()
    m_bands = ["sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04", "sur_refl_b05", "sur_refl_b06", "sur_refl_b07"]

    for lbl, img, bds, dt, nd, sf, fn, dates in [
        ("PRE_SR", m_pre_sr, m_bands, "uint16", 65535, "0.0001", "modis_pre_sr_500m.tif", f"{cfg['mod_pre_range'][0]}_to_{cfg['mod_pre_range'][1]}"),
        ("PRE_QA", m_pre_qa, ["state_1km"], "uint16", 65535, "1.0", "modis_pre_qa_500m.tif", f"{cfg['mod_pre_range'][0]}_to_{cfg['mod_pre_range'][1]}"),
        ("PRE_IDX", m_pre_idx, ["NDVI", "NBR"], "float32", -9999.0, "1.0", "modis_pre_indices_500m.tif", f"{cfg['mod_pre_range'][0]}_to_{cfg['mod_pre_range'][1]}"),
        ("POST_SR", m_post_sr, m_bands, "uint16", 65535, "0.0001", "modis_post_sr_500m.tif", f"{cfg['mod_post_range'][0]}_to_{cfg['mod_post_range'][1]}"),
        ("POST_QA", m_post_qa, ["state_1km"], "uint16", 65535, "1.0", "modis_post_qa_500m.tif", f"{cfg['mod_post_range'][0]}_to_{cfg['mod_post_range'][1]}"),
        ("POST_IDX", m_post_idx, ["NDVI", "NBR"], "float32", -9999.0, "1.0", "modis_post_indices_500m.tif", f"{cfg['mod_post_range'][0]}_to_{cfg['mod_post_range'][1]}"),
        ("DNBR", m_dnbr, ["dNBR"], "float32", -9999.0, "1.0", "modis_dnbr_500m.tif", f"{cfg['mod_pre_range'][0]}_to_{cfg['mod_post_range'][1]}"),
    ]:
        export_raster(
            meta={
                "item_id": f"MOD_{event_name[-4:]}_{lbl}", "event": event_name,
                "sensor": "MODIS MOD09GA", "role": lbl.lower(),
                "dataset_id": "MODIS/061/MOD09GA", "acquisition_dates": dates,
                "scene_ids": "clear_sky_median_composite", "native_res_m": "500", "scale_factor": sf, "offset": "0.0",
            },
            image=img, bands=bds, scale_m=500.0, dtype_str=dt, nodata_val=nd,
            nx=1, ny=1, dst=ev_dir / "modis" / fn,
            tags={"source_dataset": "MODIS/061/MOD09GA", "scale_factor": sf, "offset": "0.0", "dates": dates},
        )

    # --- Reference: MODIS MCD64A1 monthly burned area (500 m, coarse validation only!) ---
    for ym in cfg["mcd_months"]:
        y, mo = int(ym.split("-")[0]), int(ym.split("-")[1])
        ny_m, nm_m = (y + 1, 1) if mo == 12 else (y, mo + 1)
        mcd_img = (
            ee.ImageCollection("MODIS/061/MCD64A1")
            .filterBounds(aoi)
            .filterDate(f"{y}-{mo:02d}-01", f"{ny_m}-{nm_m:02d}-01")
            .first()
            .select(["BurnDate", "Uncertainty", "QA"])
            .unmask(-32768)
            .toInt16()
        )
        export_raster(
            meta={
                "item_id": f"MCD64_{ym.replace('-','_')}", "event": event_name,
                "sensor": "MODIS MCD64A1", "role": "coarse_ref_ba_only",
                "dataset_id": "MODIS/061/MCD64A1", "acquisition_dates": ym,
                "scene_ids": f"monthly_{ym}", "native_res_m": "500", "scale_factor": "1.0", "offset": "0.0",
            },
            image=mcd_img, bands=["BurnDate", "Uncertainty", "QA"], scale_m=500.0,
            dtype_str="int16", nodata_val=-32768, nx=1, ny=1,
            dst=ev_dir / "reference" / f"mcd64a1_{ym.replace('-','_')}_500m.tif",
            tags={"source_dataset": "MODIS/061/MCD64A1", "usage": "coarse_validation_only_NOT_10_30m_GT", "month": ym},
        )

    # --- Reference: GlobFire v2 (2021 only in GEE; filter out invalid geometries!) ---
    if cfg.get("export_globfire_2021"):
        y_start = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        y_end = int(datetime(2021, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
        gf = (
            ee.FeatureCollection("JRC/GWIS/GlobFire/v2/FinalPerimeters")
            .filterBounds(aoi)
            .filter(ee.Filter.And(ee.Filter.gte("IDate", y_start), ee.Filter.lte("IDate", y_end)))
            .map(lambda f: f.set("area_km2_utm45n", f.geometry().area(maxError=100).divide(1e6)))
            .filter(ee.Filter.lt("area_km2_utm45n", 1e6))  # excludes the 3 invalid/unbounded geometries
        )
        export_geojson(
            meta={
                "item_id": "GLOBFIRE_2021", "event": event_name, "sensor": "GlobFire v2",
                "role": "coarse_ref_perimeter_only", "dataset_id": "JRC/GWIS/GlobFire/v2/FinalPerimeters",
                "acquisition_dates": "2021", "scene_ids": "filtered_valid_geometries",
                "bands": "vector", "native_res_m": "500", "export_scale_m": "vector",
                "crs": "EPSG:4326", "dtype": "geojson", "nodata": "", "scale_factor": "", "offset": "",
            },
            fc=gf,
            dst=ev_dir / "reference" / "globfire_2021_valid.geojson",
        )


EVENT_CONFIGS = {
    "similipal_2021": {
        "s2_pre_date": "2021-02-06",
        "s2_pre_ids": [
            "20210206T044951_20210206T050209_T45QUD",
            "20210206T044951_20210206T050209_T45QUE",
            "20210206T044951_20210206T050209_T45QVD",
            "20210206T044951_20210206T050209_T45QVE",
        ],
        "s2_post_date": "2021-03-28",
        "s2_post_ids": [
            "20210328T044701_20210328T045450_T45QUD",
            "20210328T044701_20210328T045450_T45QUE",
            "20210328T044701_20210328T045450_T45QVD",
            "20210328T044701_20210328T045450_T45QVE",
        ],
        # EXCLUDED questionable eastern fringe P139R045 (2021-01-26 24.56% cloud & 2021-02-11 post-ignition!)
        "l_pre_date": "2021-02-02",
        "l_pre_specs": [
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140044_20210202"),
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140045_20210202"),
        ],
        "l_post_date": "2021-03-22;2021-03-15",
        "l_post_specs": [
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140044_20210322"),
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140045_20210322"),
            ("LANDSAT/LC08/C02/T1_L2", "LC08_139045_20210315"),
        ],
        "l_subdir": "landsat8",
        "l_prefix": "l8",
        "l_sensor_name": "Landsat 8 C2 L2",
        "l_dataset_ids": "LANDSAT/LC08/C02/T1_L2",
        "mod_pre_range": ("2021-01-28", "2021-02-08"),
        "mod_post_range": ("2021-03-14", "2021-03-28"),
        "mcd_months": ["2021-02", "2021-03"],
        "export_globfire_2021": True,
    },
    "similipal_2023": {
        "s2_pre_date": "2023-01-27",
        "s2_pre_ids": [
            "20230127T045051_20230127T045956_T45QUD",
            "20230127T045051_20230127T045956_T45QUE",
            "20230127T045051_20230127T045956_T45QVD",
            "20230127T045051_20230127T045956_T45QVE",
        ],
        "s2_post_date": "2023-03-13",
        "s2_post_ids": [
            "20230313T044709_20230313T045258_T45QUD",
            "20230313T044709_20230313T045258_T45QUE",
            "20230313T044709_20230313T045258_T45QVD",
            "20230313T044709_20230313T045258_T45QVE",
        ],
        "l_pre_date": "2023-01-23;2023-01-24",
        "l_pre_specs": [
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140044_20230123"),
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140045_20230123"),
            ("LANDSAT/LC09/C02/T1_L2", "LC09_139045_20230124"),
        ],
        "l_post_date": "2023-03-12;2023-03-13",
        "l_post_specs": [
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140044_20230312"),
            ("LANDSAT/LC08/C02/T1_L2", "LC08_140045_20230312"),
            ("LANDSAT/LC09/C02/T1_L2", "LC09_139045_20230313"),
        ],
        "l_subdir": "landsat89",
        "l_prefix": "l89",
        "l_sensor_name": "Landsat 8/9 C2 L2",
        "l_dataset_ids": "LANDSAT/LC08/C02/T1_L2;LANDSAT/LC09/C02/T1_L2",
        "mod_pre_range": ("2023-01-20", "2023-02-04"),
        "mod_post_range": ("2023-03-09", "2023-03-19"),
        "mcd_months": ["2023-02", "2023-03"],
        "export_globfire_2021": False,
    },
}


def main():
    modes = sys.argv[1:] or ["ancillary", "similipal_2021", "similipal_2023"]
    ee.Initialize(project=PROJECT_ID)
    aoi = ee.Geometry.Rectangle([85.95, 21.45, 86.75, 22.25])
    if "ancillary" in modes:
        run_ancillary(aoi)
    for ev in ("similipal_2021", "similipal_2023"):
        if ev in modes:
            run_event(aoi, ev, EVENT_CONFIGS[ev])
    print("\nPhase 4B batch finished! Check manifest:", MANIFEST_CSV)


if __name__ == "__main__":
    main()
