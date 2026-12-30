"""Earth Engine export script for the 12 missing low-cloud Similipal S2 L2A dates (Phase 2 Task 1).

APPROVED CONFIG:
  - Cloud Project ID: sonic-platform-458519-a6
  - Target Grid: EPSG:32645, 20 m, 1660x1667 exact
  - crsTransform: [20.0, 0.0, 417260.0, 0.0, -20.0, 2435260.0]
  - Exact UTM region: [417260.0, 2401920.0, 450460.0, 2435260.0] (geodesic=False)
  - Both `scale` and `dimensions` omitted (unambiguous grid lock verified against sim_9dfa10d473/s2_pre_clip.tif).
  - Exports 24 core-clipped GeoTIFFs (12 SR uint16 COG + 12 SCL uint8, ~492 MB total) to Google Drive.
  - Does NOT touch or overwrite existing `datasets/similipal_gee/` scenes.

Run with:
  /Users/pragya/earthengine-env/venv/bin/python export_s2_similipal_phase2.py
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import ee

PROJECT_ID = "sonic-platform-458519-a6"
TARGET_CRS = "EPSG:32645"
CRS_TRANSFORM = [20.0, 0.0, 417260.0, 0.0, -20.0, 2435260.0]
UTM_BOUNDS = [417260.0, 2401920.0, 450460.0, 2435260.0]  # 1660x1667 @ 20 m
DRIVE_FOLDER = "PyroTerra_Similipal_Phase2_S2_Core20m"
BANDS_SR = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# Only the 12 MISSING low-cloud dates (the 4 existing dates remain untouched in datasets/similipal_gee/).
DATES_TO_EXPORT = {
    "similipal_2021": [
        ("2021-01-17", "early_pre"),
        ("2021-02-01", "pre"),
        ("2021-02-21", "early_fire"),
        ("2021-03-03", "peak_fire"),
        ("2021-04-17", "mid_post"),
        ("2021-05-12", "late_post"),
    ],
    "similipal_2023": [
        ("2023-01-12", "early_pre"),
        ("2023-02-11", "late_pre"),
        ("2023-02-21", "early_fire"),
        ("2023-03-03", "peak_fire"),
        ("2023-04-12", "mid_post"),
        ("2023-05-07", "late_post"),
    ],
}


def main() -> None:
    print(f"Python: {sys.executable}")
    print(f"earthengine-api: {ee.__version__}")
    ee.Initialize(project=PROJECT_ID)
    state = ee.data._get_state()
    print(f"Initialized project: {state.cloud_api_user_project}")

    region_utm = ee.Geometry.Rectangle(UTM_BOUNDS, proj=TARGET_CRS, geodesic=False)
    tasks_log = []

    for season, items in DATES_TO_EXPORT.items():
        for date_str, stage in items:
            d0 = ee.Date(date_str)
            d1 = d0.advance(1, "day")
            col = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterBounds(region_utm)
                .filterDate(d0, d1)
            )
            img = col.mosaic()
            tag = date_str.replace("-", "")

            sr_name = f"{season}_{tag}_{stage}_s2_sr_20m"
            t_sr = ee.batch.Export.image.toDrive(
                image=img.select(BANDS_SR).unmask(65535).toUint16(),
                description=sr_name,
                folder=DRIVE_FOLDER,
                fileNamePrefix=sr_name,
                region=region_utm,
                crs=TARGET_CRS,
                crsTransform=CRS_TRANSFORM,
                maxPixels=1e9,
                fileFormat="GeoTIFF",
                formatOptions={"cloudOptimized": True, "noData": 65535},
            )
            t_sr.start()
            st_sr = t_sr.status()
            tasks_log.append({
                "task_id": t_sr.id,
                "description": sr_name,
                "season": season,
                "date": date_str,
                "stage": stage,
                "kind": "SR_10band_uint16",
                "state": st_sr.get("state"),
            })
            print(f"Queued [{t_sr.id}] {sr_name} ({st_sr.get('state')})")

            scl_name = f"{season}_{tag}_{stage}_s2_scl_20m"
            t_scl = ee.batch.Export.image.toDrive(
                image=img.select(["SCL"]).unmask(0).toUint8(),
                description=scl_name,
                folder=DRIVE_FOLDER,
                fileNamePrefix=scl_name,
                region=region_utm,
                crs=TARGET_CRS,
                crsTransform=CRS_TRANSFORM,
                maxPixels=1e9,
                fileFormat="GeoTIFF",
                formatOptions={"noData": 0},
            )
            t_scl.start()
            st_scl = t_scl.status()
            tasks_log.append({
                "task_id": t_scl.id,
                "description": scl_name,
                "season": season,
                "date": date_str,
                "stage": stage,
                "kind": "SCL_1band_uint8",
                "state": st_scl.get("state"),
            })
            print(f"Queued [{t_scl.id}] {scl_name} ({st_scl.get('state')})")

    log_path = Path(__file__).with_name("s2_export_tasks_log.json")
    log_path.write_text(json.dumps({
        "project_id": PROJECT_ID,
        "drive_folder": DRIVE_FOLDER,
        "crs": TARGET_CRS,
        "crs_transform": CRS_TRANSFORM,
        "utm_bounds": UTM_BOUNDS,
        "expected_shape_wh": [1660, 1667],
        "submitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_tasks": len(tasks_log),
        "tasks": tasks_log,
    }, indent=2))
    print(f"\nSubmitted {len(tasks_log)} tasks. Log saved to {log_path}")


if __name__ == "__main__":
    main()
