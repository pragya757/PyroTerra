# Phase 2D — Similipal Data Harmonisation & Validation-Ready Preparation Plan

**Date:** 2026-12-29  
**Mode:** Planning & reproducible configuration only (zero dataset modification, zero model integration, zero training)  
**Machine-readable config:** `phase2d_preparation_config.json`

---

## 1. Standardised Target Grid & Protection Rules

- **Canonical CRS:** `EPSG:32645` (UTM Zone 45N — matches all 49 existing Similipal GEE rasters).
- **Full-tile extent (m):** `(390000.0, 2371500.0, 475500.0, 2461500.0)` (`85.5 × 90.0 km`).
- **Core Similipal window (WGS84):** `[86.20, 21.72, 86.52, 22.02]` (`1660 × 1667` px @ `20 m`; exact pixel snap to full tile).
- **Strict versioning:** Write ALL future prepared artifacts into a **new** versioned directory (e.g., `datasets/similipal_harmonized_v1/`). Never modify `datasets/similipal_gee/`, `datasets/phase5_patches/`, or `wildfire_v2/`.

---

## 2. Sensor-by-Sensor Harmonisation Rules

| Sensor | Native Res | Band Order | Radiometric Scaling | QA / Cloud Masking | NoData |
|---|---:|---|---|---|---|
| **Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`)** | `20 m` (grid) | Model 9-band: `B02, B03, B04, B05, B06, B07, B8A, B11, B12` (alias `B2→B02..B7→B07`; drop `B8` for models, keep `B8` for `NDVI` cross-check!) | `DN / 10000.0` (**NO `-1000` offset!** Verified: `88.8%–98.9%` `B2 < 1000 DN` on existing 2021/2023 GEE exports; check new GEE PB0400/0500 exports individually!) | `SCL` exclude `[0, 1, 3, 8, 9, 10, 11]` | `65535` / all-zero (`uint16`), `NaN` / `-9999.0` (`float32`) |
| **Landsat 8/9 C2 L2 (`LC08/LC09/C02/T1_L2`)** | `30 m` | `SR_B2, SR_B3, SR_B4, SR_B5, SR_B6, SR_B7` | Check export convention! Existing GEE exports are **`uint16` `DN / 10000.0`** (already GEE-scaled, NOT raw C2 `0.0000275*DN - 0.2`!). Verify every new export before scaling. | `QA_PIXEL` bits: `0` fill, `1` dilated cloud, `2` cirrus, `3` cloud, `4` shadow, `5` snow | `65535` (`uint16`), `1` (`QA_PIXEL`) |
| **MODIS `MOD09GA` v6.1** | `500 m` | `sur_refl_b01..b07` (`b01`=Red, `b02`=NIR, `b03`=Blue, `b04`=Green, `b06`=SWIR1, `b07`=SWIR2) | `DN / 10000.0` (verify signed/unsigned on export; existing GEE exports are `uint16`) | `state_1km` bits `0–1` cloud (`!= 0`), bit `2` shadow, bit `10` internal cloud | `65535` (`uint16`), `-9999.0` (`float32`) |
| **Coarse Refs (`MCD64A1`, `VNP64A1`, `FireCCIS311`)** | `500 / 500 / 300 m` | `BurnDate` (DOY `1..366`), `Uncertainty`, `QA` | Categorical / DOY (never z-score or bilinear-resample!) | Keep `QA` valid land pixels | `-32768` / `0` unburned |
| **NASA FIRMS (`VNP14IMGTDL`)** | Point (`375 m`) | `latitude, longitude, acq_date, acq_time, confidence, frp, daynight` | Retain raw attributes; filter `confidence != 'l'` for core checks (sensitivity-test all!) | Exclude persistent industrial thermal anomalies if inside bbox | N/A |

### Specific Existing Data Fixes to Apply in New Versioned Exports
1. **2021 Landsat 8 pre-fire (`45.17%` swath gap):** Export a 2-pass mosaic pairing `2021-01-17` (path 140/044–045) or `2021-02-02` + `2021-01-24/26` (documented composite date range, never silently mislabeled single-date!).
2. **2023 MODIS post-fire (`40.95%` cloud-masked):** Widen composite slightly (e.g., `2023-03-09..2023-03-25`, clear-sky median) only in a versioned dataset, documenting the window change.
3. **Common temporal-matching tolerance:** Keep S2 ↔ L8/9 pairing within **`±7 days`** (2023 post is already `1` day!) and MODIS composite window overlapping the S2 date.

---

## 3. Locally Derivable Terrain & Watershed Preparation (Zero Downloads!)

Verified from the Model Compatibility Audit to unlock `A2`, `A3`, `A4`, `A5`, and `A7` without downloading any external data:

### Step A — 5-Band `30 m → 20 m` Terrain GeoTIFF (`elevation, slope, aspect_sin, aspect_cos, relative_elevation`)
1. **Input:** `datasets/similipal_gee/ancillary/copernicus_dem_glo30_2024_similipal_30m.tif` (`2850×3000`, `30 m`, `EPSG:32645`, `0.0%` NoData).
2. **Compute TPI on the FULL `2850×3000` `30 m` DEM first** (never on the cropped core window — avoids border edge effects!):
   - Reuse `_compute_local_terrain_bands(elev, res_m=30.0, tpi_radius_px=33)` from `wildfire_v2/preprocessing/v23_terrain_pipeline.py` (exact Horn 1981 3×3 slope/downslope aspect + float64 summed-area-table masked mean over `67×67` = `2,010 m` box, `r = 990 m`).
   - Cross-check computed bands 2/3/4 against existing GEE DEM bands 2/3/4 (already verified `corr >= 0.989`).
3. **Resample to `20 m` target S2 grid (`4275×4500` or core `1660×1667`):**
   - `rasterio.warp.reproject(..., resampling=Resampling.bilinear)` matching `v23_terrain_pipeline.py` line 540.
   - Verify whether `v23_terrain_pipeline.py` re-normalizes `(aspect_sin, aspect_cos)` after bilinear resampling; document exact choice so California/Similipal parity holds identically!
   - Write LZW-compressed `float32` GeoTIFF (`nodata=-9999.0`), band descriptions `('elevation','slope','aspect_sin','aspect_cos','relative_elevation')`.
4. **Normalization at inference time (NOT baked into raster!):** Use frozen CaBuAr `cabuar_terrain_norm_stats.json` (`elevation`, `slope`, `relative_elevation` z-scored; `aspect_sin`, `aspect_cos` kept raw in `[-1, 1]`).

### Step B — Rasterized HydroBASINS L12 `HYBAS_ID` Grid (`20 m`)
1. **Input:** `datasets/similipal_gee/ancillary/hydrobasins_l12_similipal.geojson` (`76` valid polygons, `HYBAS_ID` in `4,120,998,750..4,121,545,920`, `100.0000%` coverage of core bbox).
2. **Reproject vector polygons:** `EPSG:4326 → EPSG:32645`.
3. **Rasterize** onto the exact `20 m` S2 target transform & shape using `rasterio.features.rasterize(..., dtype="uint32", fill=0, all_touched=False)` (note: `uint32` holds up to `4,294,967,295` losslessly; `inference_worker.py` reads `.astype(np.int64)`!).
4. **Generate `watershed_valid_mask.tif`:** `(hybas_id > 0).astype(np.uint8)`.
5. **Strict rule:** Categorical `HYBAS_ID` is **NEVER normalized**.

---

## 4. Reference-Mask Alignment Rules (Phase 2B/2C Prep)

- **Manual stratified reference points/polygons (`20 m`):** Store in `EPSG:32645` (and WGS84 GeoJSON copy), with fields `sample_id, season, label (0/1/255), confidence, interpreter_id, evidence_dates, notes`. Never include model prediction layers in the labeling package!
- **Coarse products (`MCD64A1`, `VNP64A1`, `FireCCIS311`, `FireCCI51`):** Always keep at native resolution (`500 m` / `300 m` / `250 m`). Evaluate by **aggregating `20 m` predictions UP to the coarse grid**, NOT by downsampling coarse masks as pixel truth!
- **Estimated disk footprint for Phase 2D preparation (when approved):**
  - Local 5-band `20 m` terrain + `HYBAS_ID` GeoTIFF (core window `1660×1667`): **`~55 MB`** total!
  - Optional 6 new S2 dates × 2 seasons (clipped to core window `1660×1667`): **`~0.5 GB`** (vs `~3.0 GB` full `4275×4500` tiles).
  - NASA FIRMS 2021 + 2023 CSVs (Odisha/Similipal bbox): **`< 5 MB`**.
  - **Approval required before any multi-GB GEE export.**
