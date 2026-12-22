"""Phase 3 READ-ONLY Google Earth Engine availability check for Similipal, Odisha.

Reuses configuration directly from preprocessing/phase2_gee_workflow_template.py.
STRICTLY READ-ONLY:
  - No ee.batch.Export.* calls.
  - No geemap downloads or getDownloadURL calls.
  - No Google Drive / Cloud Storage usage.
  - Only lightweight metadata (.size, .getInfo, .reduceRegion) is queried.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import sys
import ee

PROJ = Path("/Users/pragya/Downloads/Papers major/wildfire_project")
sys.path.insert(0, str(PROJ / "preprocessing"))
import phase2_gee_workflow_template as p2  # noqa: E402

RESULTS_DIR = PROJ / "results"
OUT_JSON = RESULTS_DIR / "phase3_gee_availability.json"
OUT_CSV = RESULTS_DIR / "phase3_gee_scene_manifest.csv"


def ms_to_date(ms):
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def inspect_globfire(aoi):
    gf_all = ee.FeatureCollection("JRC/GWIS/GlobFire/v2/FinalPerimeters")
    # Global min/max IDate to verify temporal coverage honestly
    props = gf_all.first().propertyNames().getInfo()
    idate_stats = gf_all.aggregate_stats("IDate").getInfo()
    fdate_stats = gf_all.aggregate_stats("FDate").getInfo()
    # Filter to Similipal AOI
    gf_aoi = gf_all.filterBounds(aoi)
    total_aoi = gf_aoi.size().getInfo()
    summary = {
        "asset": "JRC/GWIS/GlobFire/v2/FinalPerimeters",
        "properties": props,
        "global_IDate_min": ms_to_date(idate_stats.get("min")),
        "global_IDate_max": ms_to_date(idate_stats.get("max")),
        "global_FDate_min": ms_to_date(fdate_stats.get("min")),
        "global_FDate_max": ms_to_date(fdate_stats.get("max")),
        "similipal_total_all_years": total_aoi,
        "by_year": {},
    }
    for yr in (2021, 2023, 2024):
        y_start = int(datetime(yr, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
        y_end = int(datetime(yr, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
        sub = gf_aoi.filter(ee.Filter.And(ee.Filter.gte("IDate", y_start), ee.Filter.lte("IDate", y_end)))
        cnt = sub.size().getInfo()
        feats = []
        if cnt > 0:
            # Retrieve lightweight metadata (no geometry!)
            fc_list = sub.limit(100).toList(100)
            info = ee.FeatureCollection(fc_list).map(
                lambda f: ee.Feature(None, {
                    "Id": f.get("Id"),
                    "IDate": f.get("IDate"),
                    "FDate": f.get("FDate"),
                    "area_km2": f.geometry().area(maxError=100).divide(1e6),
                })
            ).getInfo()["features"]
            for f in info:
                p = f["properties"]
                raw_area = float(p.get("area_km2", 0.0) or 0.0)
                if raw_area != raw_area or raw_area > 1e9:
                    raw_area = -1.0  # flag invalid/unbounded geometry
                feats.append({
                    "Id": p.get("Id"),
                    "initial_date": ms_to_date(p.get("IDate")),
                    "final_date": ms_to_date(p.get("FDate")),
                    "area_km2": round(raw_area, 3),
                })
            feats.sort(key=lambda x: x["area_km2"], reverse=True)
        valid_areas = [x["area_km2"] for x in feats if x["area_km2"] >= 0]
        invalid_geom_cnt = sum(1 for x in feats if x["area_km2"] < 0)
        summary["by_year"][str(yr)] = {
            "count": cnt,
            "invalid_geom_count_in_top100": invalid_geom_cnt,
            "top_events_by_area": feats[:15],
            "all_initial_min": min((x["initial_date"] for x in feats), default=None),
            "all_final_max": max((x["final_date"] for x in feats), default=None),
            "total_area_km2_top100_valid": round(sum(valid_areas), 3),
        }
    return summary


def inspect_mcd64a1(aoi):
    col = ee.ImageCollection("MODIS/061/MCD64A1").filterBounds(aoi)
    # Check latest available image globally
    latest_ms = col.aggregate_max("system:time_start").getInfo()
    earliest_ms = col.aggregate_min("system:time_start").getInfo()
    res = {
        "asset": "MODIS/061/MCD64A1",
        "earliest": ms_to_date(earliest_ms),
        "latest": ms_to_date(latest_ms),
        "by_year": {},
    }
    for yr in (2021, 2023, 2024):
        sub = col.filterDate(f"{yr}-01-01", f"{yr+1}-01-01").sort("system:time_start")
        n = sub.size().getInfo()
        monthly = []
        if n > 0:
            def calc_m(img):
                bd = img.select("BurnDate")
                burned = bd.gt(0)
                cnt = burned.reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=aoi,
                    scale=500,
                    maxPixels=1e8,
                ).get("BurnDate")
                dmin = bd.updateMask(burned).reduceRegion(
                    reducer=ee.Reducer.min(),
                    geometry=aoi,
                    scale=500,
                    maxPixels=1e8,
                ).get("BurnDate")
                dmax = bd.updateMask(burned).reduceRegion(
                    reducer=ee.Reducer.max(),
                    geometry=aoi,
                    scale=500,
                    maxPixels=1e8,
                ).get("BurnDate")
                return ee.Feature(None, {
                    "date": img.date().format("YYYY-MM"),
                    "burned_px": cnt,
                    "doy_min": dmin,
                    "doy_max": dmax,
                })
            fc = ee.FeatureCollection(sub.map(calc_m)).getInfo()["features"]
            for f in fc:
                p = f["properties"]
                px = p.get("burned_px") or 0
                if px and px > 0:
                    monthly.append({
                        "month": p["date"],
                        "burned_px_500m": int(round(px)),
                        "approx_area_km2": round(float(px) * 0.25, 2),
                        "doy_min": p.get("doy_min"),
                        "doy_max": p.get("doy_max"),
                    })
        res["by_year"][str(yr)] = {
            "months_available": n,
            "months_with_burns": monthly,
            "total_burned_px_500m": sum(m["burned_px_500m"] for m in monthly),
        }
    return res


def inspect_s2_window(aoi, event_name, phase_name, start, end):
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .sort("system:time_start")
    )
    rows = col.map(lambda img: ee.Feature(None, {
        "id": img.get("system:index"),
        "date": img.date().format("YYYY-MM-dd"),
        "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE"),
        "tile": img.get("MGRS_TILE"),
        "platform": img.get("SPACECRAFT_NAME"),
        "baseline": img.get("PROCESSING_BASELINE"),
    }))
    feats = ee.FeatureCollection(rows).getInfo()["features"]
    scenes = []
    manifest = []
    for f in feats:
        p = f["properties"]
        cc = round(float(p["cloud_pct"]), 2) if p.get("cloud_pct") is not None else None
        rec = {
            "event": event_name,
            "phase": phase_name,
            "sensor": "Sentinel-2 L2A",
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
            "scene_id": p["id"],
            "date": p["date"],
            "cloud_pct": cc,
            "tile_or_pathrow": p.get("tile", ""),
            "platform": p.get("platform", ""),
            "extra": f"baseline={p.get('baseline', '')}",
        }
        scenes.append(rec)
        manifest.append(rec)
    clouds = [s["cloud_pct"] for s in scenes if s["cloud_pct"] is not None]
    # Unique dates where at least one tile has <20% or <40% cloud
    lt20 = sorted({s["date"] for s in scenes if s["cloud_pct"] is not None and s["cloud_pct"] < 20})
    lt40 = sorted({s["date"] for s in scenes if s["cloud_pct"] is not None and s["cloud_pct"] < 40})
    return {
        "window": [start, end],
        "scene_count": len(scenes),
        "unique_dates": len({s["date"] for s in scenes}),
        "tiles": sorted({s["tile_or_pathrow"] for s in scenes}),
        "cloud_min": min(clouds) if clouds else None,
        "cloud_median": sorted(clouds)[len(clouds)//2] if clouds else None,
        "cloud_max": max(clouds) if clouds else None,
        "scenes_lt20_cloud": sum(1 for c in clouds if c < 20),
        "scenes_lt40_cloud": sum(1 for c in clouds if c < 40),
        "dates_lt20_cloud": lt20,
        "dates_lt40_cloud": lt40,
        "all_dates": sorted({s["date"] for s in scenes}),
    }, manifest


def inspect_landsat_window(aoi, event_name, phase_name, start, end):
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(aoi).filterDate(start, end)
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(aoi).filterDate(start, end)
    col = l8.merge(l9).sort("system:time_start")
    rows = col.map(lambda img: ee.Feature(None, {
        "id": img.get("system:index"),
        "date": img.date().format("YYYY-MM-dd"),
        "cloud_pct": img.get("CLOUD_COVER"),
        "path": img.get("WRS_PATH"),
        "row": img.get("WRS_ROW"),
        "platform": img.get("SPACECRAFT_ID"),
    }))
    feats = ee.FeatureCollection(rows).getInfo()["features"]
    scenes = []
    manifest = []
    for f in feats:
        p = f["properties"]
        cc = round(float(p["cloud_pct"]), 2) if p.get("cloud_pct") is not None else None
        pr = f"P{int(p['path']):03d}R{int(p['row']):03d}" if p.get("path") is not None else ""
        plat = p.get("platform", "")
        coll_name = "LANDSAT/LC09/C02/T1_L2" if "9" in str(plat) else "LANDSAT/LC08/C02/T1_L2"
        rec = {
            "event": event_name,
            "phase": phase_name,
            "sensor": "Landsat 8/9 C2 L2",
            "collection": coll_name,
            "scene_id": p["id"],
            "date": p["date"],
            "cloud_pct": cc,
            "tile_or_pathrow": pr,
            "platform": plat,
            "extra": "",
        }
        scenes.append(rec)
        manifest.append(rec)
    clouds = [s["cloud_pct"] for s in scenes if s["cloud_pct"] is not None]
    return {
        "window": [start, end],
        "scene_count": len(scenes),
        "l8_count": sum(1 for s in scenes if "8" in str(s["platform"])),
        "l9_count": sum(1 for s in scenes if "9" in str(s["platform"])),
        "path_rows": sorted({s["tile_or_pathrow"] for s in scenes}),
        "cloud_min": min(clouds) if clouds else None,
        "cloud_median": sorted(clouds)[len(clouds)//2] if clouds else None,
        "cloud_max": max(clouds) if clouds else None,
        "scenes_lt20_cloud": sum(1 for c in clouds if c < 20),
        "scenes_lt40_cloud": sum(1 for c in clouds if c < 40),
        "dates_lt20_cloud": sorted({s["date"] for s in scenes if s["cloud_pct"] is not None and s["cloud_pct"] < 20}),
        "dates_lt40_cloud": sorted({s["date"] for s in scenes if s["cloud_pct"] is not None and s["cloud_pct"] < 40}),
        "all_dates": sorted({s["date"] for s in scenes}),
    }, manifest


def inspect_modis_window(aoi, event_name, phase_name, start, end):
    col = ee.ImageCollection("MODIS/061/MOD09GA").filterBounds(aoi).filterDate(start, end).sort("system:time_start")
    cnt = col.size().getInfo()
    dates = col.aggregate_array("system:time_start").getInfo()
    d_strs = sorted({ms_to_date(d) for d in dates if d is not None})
    return {
        "window": [start, end],
        "scene_count": cnt,
        "unique_dates": len(d_strs),
        "first_date": d_strs[0] if d_strs else None,
        "last_date": d_strs[-1] if d_strs else None,
    }


def inspect_terrain_and_hydro(aoi):
    # Copernicus DEM GLO-30 (current superseding asset: COPERNICUS/DEM/GLO30_2024_1)
    cop_asset = "COPERNICUS/DEM/GLO30_2024_1"
    cop_col = ee.ImageCollection(cop_asset).filterBounds(aoi)
    cop_cnt = cop_col.size().getInfo()
    cop_img = cop_col.select("DEM").mosaic()
    cop_stats = cop_img.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True),
        geometry=aoi,
        scale=90,
        maxPixels=1e8,
    ).getInfo()
    # SRTM backup
    srtm = ee.Image("USGS/SRTMGL1_003").clip(aoi)
    srtm_stats = srtm.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True),
        geometry=aoi,
        scale=90,
        maxPixels=1e8,
    ).getInfo()
    # HydroBASINS levels check (try both HydroSHEDS v1 and HydroATLAS)
    hy = {}
    for key, asset in [
        ("hybas_08", "WWF/HydroSHEDS/v1/Basins/hybas_08"),
        ("hybas_10", "WWF/HydroSHEDS/v1/Basins/hybas_10"),
        ("hybas_12", "WWF/HydroSHEDS/v1/Basins/hybas_12"),
        ("hydroatlas_l12", "WWF/HydroATLAS/v1/Basins/level12"),
    ]:
        try:
            fc = ee.FeatureCollection(asset).filterBounds(aoi)
            cnt = fc.size().getInfo()
            sample_props = fc.first().toDictionary(["HYBAS_ID", "SUB_AREA", "UP_AREA", "MAIN_BAS"]).getInfo() if cnt > 0 else {}
            hy[key] = {"asset": asset, "available": True, "polygon_count": cnt, "sample": sample_props}
        except Exception as exc:
            hy[key] = {"asset": asset, "available": False, "error": str(exc)[:200]}
    # Flow accumulation & conditioned DEM raster check
    acc_info = ee.Image("WWF/HydroSHEDS/15ACC").bandNames().getInfo()
    condem_info = ee.Image("WWF/HydroSHEDS/03CONDEM").bandNames().getInfo()
    return {
        "copernicus_dem_glo30": {
            "asset": cop_asset,
            "note": "COPERNICUS/DEM/GLO30 is deprecated in GEE; superseded by COPERNICUS/DEM/GLO30_2024_1",
            "tiles_intersecting_aoi": cop_cnt,
            "elev_stats_m_at_90m_check": {k: round(float(v), 2) if v is not None else None for k, v in cop_stats.items()},
        },
        "srtm_gl1_003": {
            "asset": "USGS/SRTMGL1_003",
            "elev_stats_m_at_90m_check": {k: round(float(v), 2) if v is not None else None for k, v in srtm_stats.items()},
        },
        "hydrobasins": hy,
        "hydrosheds_15acc_bands": acc_info,
        "hydrosheds_03condem_bands": condem_info,
    }


def main():
    print(f"Initializing GEE read-only check with project: {p2.GEE_PROJECT_ID}")
    ee.Initialize(project=p2.GEE_PROJECT_ID)
    aoi = ee.Geometry.Rectangle(p2.SIMILIPAL_BBOX)
    print(f"Reusing Phase 2 SIMILIPAL_BBOX={p2.SIMILIPAL_BBOX}, TARGET_CRS={p2.TARGET_CRS}")

    report = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "gcp_project": p2.GEE_PROJECT_ID,
        "aoi_bbox": p2.SIMILIPAL_BBOX,
        "target_crs": p2.TARGET_CRS,
        "event_windows_reused": p2.EVENT_WINDOWS,
        "exports_started": False,
        "downloads_started": False,
    }

    print("\n[1/5] Checking GlobFire v2 FinalPerimeters...")
    report["globfire"] = inspect_globfire(aoi)
    print("  Global range:", report["globfire"]["global_IDate_min"], "to", report["globfire"]["global_FDate_max"])
    for yr, info in report["globfire"]["by_year"].items():
        print(f"  {yr}: {info['count']} perimeters | dates {info['all_initial_min']} -> {info['all_final_max']} | top100 valid area={info['total_area_km2_top100_valid']} km2 (invalid geoms: {info['invalid_geom_count_in_top100']})")

    print("\n[2/5] Checking MODIS/061/MCD64A1 monthly burned area...")
    report["mcd64a1"] = inspect_mcd64a1(aoi)
    print("  Coverage:", report["mcd64a1"]["earliest"], "to", report["mcd64a1"]["latest"])
    for yr, info in report["mcd64a1"]["by_year"].items():
        print(f"  {yr}: total={info['total_burned_px_500m']} px | months={[(m['month'], m['burned_px_500m']) for m in info['months_with_burns']]}")

    print("\n[3/5] Checking Sentinel-2, Landsat 8/9, and MODIS MOD09GA windows...")
    manifest_rows = []
    report["imagery"] = {}
    for ev_name, cfg in p2.EVENT_WINDOWS.items():
        ev_res = {}
        for ph in ("pre", "fire", "post"):
            s, e = cfg[ph]
            s2_info, s2_rows = inspect_s2_window(aoi, ev_name, ph, s, e)
            l_info, l_rows = inspect_landsat_window(aoi, ev_name, ph, s, e)
            m_info = inspect_modis_window(aoi, ev_name, ph, s, e)
            ev_res[ph] = {"s2": s2_info, "landsat89": l_info, "modis": m_info}
            manifest_rows.extend(s2_rows)
            manifest_rows.extend(l_rows)
            print(f"  {ev_name:15s} {ph:4s} ({s}..{e}) | S2={s2_info['scene_count']:2d} (<20%:{s2_info['scenes_lt20_cloud']:2d}) | L89={l_info['scene_count']:2d} (L8:{l_info['l8_count']}, L9:{l_info['l9_count']}, <20%:{l_info['scenes_lt20_cloud']:2d}) | MOD={m_info['scene_count']:2d}")
        report["imagery"][ev_name] = ev_res

    print("\n[4/5] Checking Copernicus DEM GLO-30, SRTM, and HydroSHEDS...")
    report["terrain_hydro"] = inspect_terrain_and_hydro(aoi)
    print("  Copernicus DEM tiles:", report["terrain_hydro"]["copernicus_dem_glo30"]["tiles_intersecting_aoi"], "stats:", report["terrain_hydro"]["copernicus_dem_glo30"]["elev_stats_m_at_90m_check"])
    print("  HydroBASINS:", {k: v.get("polygon_count", "NOT_FOUND") for k, v in report["terrain_hydro"]["hydrobasins"].items()})

    print("\n[5/5] Saving JSON summary and CSV scene manifest...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    fieldnames = ["event", "phase", "sensor", "collection", "scene_id", "date", "cloud_pct", "tile_or_pathrow", "platform", "extra"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Saved {OUT_JSON}")
    print(f"Saved {OUT_CSV} ({len(manifest_rows)} scene rows)")
    print("CONFIRMED: ZERO export tasks created, ZERO imagery downloaded, ZERO Drive/GCS space used.")


if __name__ == "__main__":
    main()
