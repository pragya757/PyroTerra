# Phase 2A — Complete Similipal Scientific Data Inventory & Quality Audit

**Date:** 2026-12-29  
**Mode:** Read-only audit (zero modifications to existing datasets, rasters, manifests, checkpoints, or splits)  
**Machine-readable outputs:** `phase2a_data_inventory.csv` (49 GEE records) & `phase2a_data_inventory.json` (GEE + Phase 5 NPZ patch dirs + Phase 3/4B/5A manifests)

---

## 1. Executive Summary

- **Primary GEE archive (`datasets/similipal_gee/`):** **49 files** (`EPSG:32645`, snapped to identical tile bounds `(390000, 2371500, 475500, 2461500)`, `85.5 × 90.0 km`), split across `similipal_2021`, `similipal_2023`, and `ancillary`.
- **Phase 5 pre-tiled NPZ inference patches (`datasets/phase5_patches/similipal_inference/`):** **1,410 `.npz` files** (`~4.21 GB` total across 2021 & 2023 S2/L8-9/MODIS).
- **Critical missing local datasets:**
  - **0 NASA FIRMS hotspot CSV/SHP files** under `datasets/`.
  - **0 GlobFire 2023 perimeters** (only `globfire_2021_valid.geojson` exists).
  - **0 pixel-level (`≤ 20 m`) independent burned-area reference masks.**
  - **0 field-measured CBI/GeoCBI burn-severity plots.**
  - **0 official Similipal Tiger Reserve / Biosphere Reserve boundary polygon** (only rectangular core bbox used in dashboard workflows).
  - **0 Landsat thermal (`ST_B10`) bands** (surface reflectance `SR_B2–SR_B7` only).
  - **Missing 5th terrain band (`relative_elevation`, TPI `r = 990 m`)** and **unrasterized HydroBASINS L12 `HYBAS_ID` grid**.
- **Critical temporal gap:** Only **2 temporal epochs (1 pre + 1 early post)** are exported per sensor per fire season (`2021` & `2023`). **0 during-fire**, **0 late-post (April–May)**, and **0 multi-year recovery** optical rasters are exported locally — even though `results/phase3_gee_scene_manifest.csv` confirms **43 (2021)** and **39 (2023)** low-cloud (`≤ 20%`) Sentinel-2 dates exist in GEE.

---

## 2. Structured Inventory — Primary Surface Reflectance & QA Masks

| Dataset (File) | Provider / Collection | Acquisition Date(s) | Res (m) | Grid (`W×H`) | CRS | Bands | NoData % | QA Cloud/Mask % | Quality Issues | Allowed Scientific Role |
|---|---|---|---:|---:|---|---:|---:|---:|---|---|
| **2021 S2 Pre** (`s2_pre_sr_20m.tif` + `_scl_`) | `COPERNICUS/S2_SR_HARMONIZED` | `2021-02-06` (4 tiles: T45QUD/QUE/QVD/QVE) | `20` | `4275×4500` | `EPSG:32645` | `10` (`B2–B8, B8A, B11, B12`) | `4.43%` | `4.44%` | `B01`, `B09` omitted; no PB `+1000` offset (`98.9%` `B2 < 1000`) | Zero-shot inference (unvalidated), M2/M3 spectral analysis |
| **2021 S2 Post** (`s2_post_sr_20m.tif` + `_scl_`) | `COPERNICUS/S2_SR_HARMONIZED` | `2021-03-28` (4 tiles) | `20` | `4275×4500` | `EPSG:32645` | `10` | `3.46%` | `3.93%` | `15` days post-GlobFire end (`2021-03-13`); localized east-side clouds | Zero-shot inference (unvalidated), M2/M3 spectral analysis |
| **2021 L8 Pre** (`l8_pre_sr_30m.tif` + `_qa_`) | `LANDSAT/LC08/C02/T1_L2` | `2021-02-02` (P140/R044–045) | `30` | `2850×3000` | `EPSG:32645` | `6` (`SR_B2–SR_B7`) | **`45.17%`** | **`45.17%`** | **MAJOR:** Nearly half the tile is missing/fill swath! No `ST_B10` thermal. | Cross-sensor check on valid overlap only (NOT full-tile area!) |
| **2021 L8 Post** (`l8_post_sr_30m.tif` + `_qa_`) | `LANDSAT/LC08/C02/T1_L2` | `2021-03-15; 2021-03-22` | `30` | `2850×3000` | `EPSG:32645` | `6` | `0.00%` | `0.56%` | Two-date mosaic (`7`-day span) | Cross-sensor check (M2/M3) |
| **2021 MODIS Pre** (`modis_pre_sr_500m.tif` + `_qa_`) | `MODIS/061/MOD09GA` | `2021-01-28` to `2021-02-08` (median) | `500` | `171×180` | `EPSG:32645` | `7` (`b01–b07`) | `0.00%` | **`28.67%`** | Moderate `state_1km` cloud/shadow masking; mixed pixels | Coarse regional context & `500 m` cross-sensor check |
| **2021 MODIS Post** (`modis_post_sr_500m.tif` + `_qa_`) | `MODIS/061/MOD09GA` | `2021-03-14` to `2021-03-28` (median) | `500` | `171×180` | `EPSG:32645` | `7` | `0.00%` | `0.74%` | `14`-day composite window vs single S2 date | Coarse regional context & `500 m` cross-sensor check |
| **2023 S2 Pre** (`s2_pre_sr_20m.tif` + `_scl_`) | `COPERNICUS/S2_SR_HARMONIZED` | `2023-01-27` (4 tiles) | `20` | `4275×4500` | `EPSG:32645` | `10` | `3.52%` | `3.52%` | No PB `+1000` offset (`88.8%` `B2 < 1000`) | Zero-shot inference (unvalidated), M2/M3 |
| **2023 S2 Post** (`s2_post_sr_20m.tif` + `_scl_`) | `COPERNICUS/S2_SR_HARMONIZED` | `2023-03-13` (4 tiles) | `20` | `4275×4500` | `EPSG:32645` | `10` | `4.53%` | `4.82%` | No PB `+1000` offset (`94.4%` `B2 < 1000`) | Zero-shot inference (unvalidated), M2/M3 |
| **2023 L8/9 Pre** (`l89_pre_sr_30m.tif` + `_qa_`) | `LC08` + `LC09` C02 T1 L2 | `2023-01-23; 2023-01-24` | `30` | `2850×3000` | `EPSG:32645` | `6` | `0.00%` | `0.18%` | Excellent coverage; no `ST_B10` | Cross-sensor check (M2/M3) |
| **2023 L8/9 Post** (`l89_post_sr_30m.tif` + `_qa_`) | `LC08` + `LC09` C02 T1 L2 | `2023-03-12; 2023-03-13` | `30` | `2850×3000` | `EPSG:32645` | `6` | `0.00%` | `0.04%` | Excellent coverage; near-coincident with S2 `2023-03-13` (`r=0.9788`!) | Cross-sensor check (M2/M3) |
| **2023 MODIS Pre** (`modis_pre_sr_500m.tif` + `_qa_`) | `MODIS/061/MOD09GA` | `2023-01-20` to `2023-02-04` (median) | `500` | `171×180` | `EPSG:32645` | `7` | `0.00%` | `10.68%` | `15`-day composite | Coarse regional context & `500 m` check |
| **2023 MODIS Post** (`modis_post_sr_500m.tif` + `_qa_`) | `MODIS/061/MOD09GA` | `2023-03-09` to `2023-03-19` (median) | `500` | `171×180` | `EPSG:32645` | `7` | `0.00%` | **`40.95%`** | **MAJOR:** `40.95%` masked by `state_1km` cloud/shadow! | Coarse context (reduced valid overlap) |

---

## 3. Ancillary, Reference & Derived Products

| Dataset | Provider / Version | Temporal | Res (m) | CRS | Schema / Contents | Data Quality / Notes | Role |
|---|---|---|---|---|---|---|---|
| `copernicus_dem_glo30_2024_similipal_30m.tif` | `COPERNICUS/DEM/GLO30_2024_1` | Static (`2024`) | `30` | `EPSG:32645` | `4` bands (`float32`): `elevation, slope, aspect_sin, aspect_cos` (`0.0%` NoData) | Exact Horn (1981) downslope convention matching CaBuAr (`corr >= 0.989`). **Missing band 5 (`relative_elevation` TPI `r=990 m`).** | Terrain context (4/5 bands; derive band 5 locally) |
| `hydrobasins_l12_similipal.geojson` | `WWF/HydroSHEDS/v1/Basins/hybas_12` | Static | Vector (~`500 m` source) | `EPSG:4326` | `76` polygons, `0` invalid, `HYBAS_ID` (`4120998750..4121545920`) | `100.0000%` coverage of core bbox `[86.20, 21.72, 86.52, 22.02]`. Not yet rasterized to `20 m`. | Ancillary watershed boundaries |
| `globfire_2021_valid.geojson` | `JRC/GWIS/GlobFire/v2/FinalPerimeters` | `2021-02-09`..`2021-03-13` | Vector from `500 m` | `EPSG:4326` | `137` polygons, `553.82 km²` total (`0.215..168.72 km²`) | Derived from `MCD64A1` (`500 m`), NOT independent of coarse MODIS; unclipped full tile | **Event-level contextual reference only** |
| `mcd64a1_2021_{02,03}_500m.tif` | `MODIS/061/MCD64A1` | `2021-02`, `2021-03` | `500` | `EPSG:32645` | `3` bands (`BurnDate, Uncertainty, QA`), `int16` (`-32768` NoData) | `0.82%` burned (`02`), `4.17%` burned (`03`) across full tile | **Coarse contextual ref ONLY (never pixel truth)** |
| `mcd64a1_2023_{02,03}_500m.tif` | `MODIS/061/MCD64A1` | `2023-02`, `2023-03` | `500` | `EPSG:32645` | `3` bands (`BurnDate, Uncertainty, QA`), `int16` | `0.11%` burned (`02`), `0.87%` burned (`03`) — misses smaller/fragmented 2023 understory burns | **Coarse contextual ref ONLY (never pixel truth)** |
| Pre-derived GEE indices (`18` files) | GEE export (`*_indices_*.tif`, `*_dnbr_*.tif`) | Same as SR | `20 / 30 / 500` | `EPSG:32645` | `NDVI, NBR` (`2`-band) and `dNBR` (`1`-band) | `l8_dnbr_30m.tif` inherits **`45.43%` NoData** from 2021 L8 pre swath gap | Cross-check only (recomputed independently in M2/M3) |
| **NASA FIRMS Hotspots** | *Not locally present* | — | — | — | **`0` files** under `datasets/` | Must acquire externally (CSV/GeoJSON) for active-fire chronology | Missing (point reference only) |
| **GlobFire 2023** | *Not locally present* | — | — | — | **`0` files** | Check GWIS/JRC release for 2023 | Missing (event-level ref only) |

---

## 4. Phase 5 NPZ Patches & Normalization Configs

| Directory (`datasets/phase5_patches/similipal_inference/`) | NPZ Count | Size (MB) | Notes |
|---|---:|---:|---|
| `similipal_2021/s2_20m` | `515` | `1,643.80` | Unlabeled inference-only `256×256` S2 patches (NOT aligned with V2.9 `512×512` CaBuAr patch size) |
| `similipal_2021/l8_30m` | `139` | `331.36` | Landsat `6`-band patches (incompatible with 9-band S2 models) |
| `similipal_2021/modis_500m` | `1` | `1.26` | MODIS `7`-band scene (incompatible with 9-band S2 models) |
| `similipal_2023/s2_20m` | `514` | `1,634.82` | Unlabeled inference-only `256×256` S2 patches |
| `similipal_2023/l89_30m` | `240` | `598.86` | Landsat `6`-band patches |
| `similipal_2023/modis_500m` | `1` | `1.25` | MODIS `7`-band scene |
| `ancillary/terrain_conditioning_30m.npz` | `1` | `174.60` | `4` bands + pre-normalized arrays; lacks `relative_elevation` TPI & CRS/transform |

**Normalization configs (read-only, frozen from CaBuAr `train` split):**
- `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` — `9`-band S2 L2A reflectance (`train`-only).
- `wildfire_v2/configs/cabuar_terrain_norm_stats.json` — `5`-band terrain (`elevation, slope, aspect_sin, aspect_cos, relative_elevation`; `train`-only California distribution: `elev mean=916.2 m`, `slope mean=13.7°` vs Similipal `elev mean=362.2 m`, `slope mean=7.0°`).

---

## 5. Missing Temporal Observations Summary

- **2021 (`similipal_2021`):** Missing **during-fire** (`Feb 16 – Mar 10`), **late-post** (`Apr – May`), **monsoon** (`Jun – Sep`), and **1-year post-fire** (`2022 dry season`) exports. GEE catalog already lists **`43` low-cloud (`≤ 20%`) S2 dates** (`2021-01-02..2021-05-17`) and **`15` low-cloud L8 dates**.
- **2023 (`similipal_2023`):** Missing **during-fire** (`Feb 16 – Mar 05`), **late-post** (`Mar 23 – May 09`), **monsoon**, and **1-year post-fire** (`2024 dry season`) exports. GEE catalog already lists **`39` low-cloud (`≤ 20%`) S2 dates** (`2023-01-04..2023-05-09`) and **`21` low-cloud L8/9 dates**.
