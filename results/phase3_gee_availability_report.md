# Phase 3: Read-Only Google Earth Engine Availability Report

**Date:** 2026-12-20
**Google Cloud Project:** `sonic-platform-458519-a6`
**Study Area (Reused from Phase 2):** Similipal Biosphere Reserve, Mayurbhanj, Odisha — `SIMILIPAL_BBOX = [85.95, 21.45, 86.75, 22.25]`, `TARGET_CRS = EPSG:32645`
**Read-Only Script:** [phase3_gee_availability_check.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase3_gee_availability_check.py)
**Scene Metadata CSV (563 scenes):** [phase3_gee_scene_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase3_gee_scene_manifest.csv)
**Full JSON Summary:** [phase3_gee_availability.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase3_gee_availability.json)

> [!IMPORTANT]
> **STRICT READ-ONLY CONFIRMATION:**
> - **0 Earth Engine export tasks created** (`ee.batch.Export.*` was never called).
> - **0 satellite images or datasets downloaded** (metadata `.size()`, `.getInfo()`, and lightweight `reduceRegion` only).
> - **0 bytes written to Google Drive or Cloud Storage.**
> - **0 existing Phase 1/2 scripts, datasets, or reports modified or overwritten.**
> - **0 model training started.**

---

## 1. Availability Summary by Dataset & Year

| Dataset (GEE Asset ID) | 2021 | 2023 | 2024 | Verified Coverage / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **GlobFire v2 Perimeters** (`JRC/GWIS/GlobFire/v2/FinalPerimeters`) | **140** perimeters | **0** *(missing)* | **0** *(missing)* | Global asset ends **`2021-12-15`** (`2000-03-04`–`2021-12-15`) |
| **MODIS Burned Area** (`MODIS/061/MCD64A1`, 500 m) | **1,450 px** (~362.5 km²) | **258 px** (~64.5 km²) | **9 px** (~2.25 km²) | **`2000-11-01` – `2026-10-01`** (fully up to date!) |
| **Sentinel-2 L2A** (`COPERNICUS/S2_SR_HARMONIZED`) | **184** scenes (`133` <20% cld) | **166** scenes (`118` <20% cld) | **111** scenes (`67` <20% cld) | 4 MGRS tiles: `45QUD, 45QUE, 45QVD, 45QVE` |
| **Landsat 8/9 C2 L2** (`LANDSAT/LC08` & `LC09/C02/T1_L2`) | **27** (`27` L8, **`0` L9**) | **46** (`23` L8, `23` L9) | **29** (`12` L8, `17` L9) | 3 WRS-2 frames: `P139R045, P140R044, P140R045` |
| **MODIS Surface Reflectance** (`MODIS/061/MOD09GA`, 500 m) | **148** scenes | **132** scenes | **89** scenes | Near-daily coverage across all 3 windows |
| **Copernicus DEM GLO-30** (`COPERNICUS/DEM/GLO30_2024_1`) | **4** tiles | *(static)* | *(static)* | Elev: **14.0 – 1,182.3 m** (mean **369.2 m**). *Supersedes deprecated `GLO30`!* |
| **SRTM GL1 v003** (`USGS/SRTMGL1_003`) | Available | *(static)* | *(static)* | Elev: **14.0 – 1,178.0 m** (mean **370.5 m**) |
| **HydroBASINS Level 10 / 12** (`WWF/HydroSHEDS/v1/Basins/hybas_10`, `hybas_12`) | **72** / **76** polygons | *(static)* | *(static)* | `hybas_08` **NOT FOUND** in GEE. `HydroATLAS level12`: **76** polygons |
| **HydroSHEDS Rasters** (`15ACC`, `03CONDEM`) | Available (`b1`) | *(static)* | *(static)* | Flow accumulation (15 arc-sec) & conditioned DEM (3 arc-sec) |

---

## 2. Fire Perimeter Counts & Verified Event Dates

### 2.1 `JRC/GWIS/GlobFire/v2/FinalPerimeters` (500 m MODIS-derived vector polygons)
- **Global temporal range verified:** `2000-03-04` to **`2021-12-15`** → **does NOT cover 2023 or 2024 in GEE.**
- **2021 Similipal (`140` perimeters, `2021-01-09` → `2021-08-26`, top-100 valid area = `350.12 km²`, `3` invalid geometries flagged!):**
  - Top largest events:
    - `Id 24999363`: **`2021-02-14` → `2021-03-09`** (`168.721 km²`)
    - `Id 25059404`: **`2021-03-02` → `2021-03-09`** (`30.696 km²`)
    - `Id 25002423`: **`2021-02-25` → `2021-03-09`** (`19.963 km²`)
    - `Id 25059389`: **`2021-03-02` → `2021-03-11`** (`15.026 km²`)
    - `Id 25002586`: **`2021-02-26` → `2021-03-06`** (`13.953 km²`)
    - `Id 25059440`: **`2021-03-02` → `2021-03-11`** (`11.377 km²`)
    - `Id 25059462`: **`2021-03-02` → `2021-03-09`** (`8.372 km²`)
    - `Id 25059497`: **`2021-03-02` → `2021-03-09`** (`6.869 km²`)
- **2023 & 2024:** **`0` perimeters** in GEE GlobFire v2 (for offline 2023/2024 polygons, download `Globfire 2023.gpkg` [165 MB] / `Globfire 2024.gpkg` [175 MB] from GWIS directly, **only if approved**).

### 2.2 `MODIS/061/MCD64A1` Monthly Burned-Area Verification (2021, 2023, 2024)

| Year | Burned Months | Burned 500 m Pixels | Approx. Area (km²) | Verified DOY Range | Verified Calendar Dates |
| :---: | :--- | ---: | ---: | :---: | :--- |
| **2021** | `2021-02` (219 px), `2021-03` (1,231 px) | **1,450** | **~362.5** | `DOY 40–72` | **`2021-02-09` – `2021-03-13`** |
| **2023** | `2023-02` (22 px), `2023-03` (236 px) | **258** | **~64.5** | `DOY 36–67` | **`2023-02-05` – `2023-03-08`** |
| **2024** | `2024-04` (9 px) | **9** | **~2.25** | `DOY 108–117` | **`2024-04-17` – `2024-04-26`** |

> [!TIP]
> **Critical Date Correction Caught vs. Phase 2 Assumed Windows:** Both 2021 and 2023 **ended by mid-March** (`Mar 13` and `Mar 8`), **not late April/May**. Pulling **May** post-fire composites introduces higher cloud cover (`16–80%`) and green-up/regrowth, softening burn scars! Post-fire acquisitions should be shifted right after verified burn end dates (mid-March for 2021 & 2023; late Apr / May 1 for 2024).

---

## 3. Satellite Imagery & Cloud-Cover Breakdown

| Event & Window | Dates Queried | Sentinel-2 L2A (Total / `<20%` cld / Med cld%) | Landsat 8/9 (Total: L8+L9 / `<20%` cld / Med cld%) | MODIS `MOD09GA` |
| :--- | :--- | :---: | :---: | :---: |
| **`2021` pre** | `2021-01-01`–`2021-02-05` | 42 / **32** / **0.70%** | 8 (8+0) / **7** / **0.93%** | 35 |
| **`2021` fire** | `2021-02-06`–`2021-04-30` | 104 / **79** / **0.06%** | 15 (15+0) / **12** / **1.28%** | 83 |
| **`2021` post** | `2021-05-01`–`2021-05-31` | 38 / **22** / 16.47% | 4 (4+0) / **4** / 17.14% | 30 |
| **`2023` pre** | `2023-01-01`–`2023-02-15` | 54 / **41** / **0.28%** | 15 (8+7) / **11** / **0.05%** | 45 |
| **`2023` fire** | `2023-02-16`–`2023-04-15` | 72 / **59** / **2.16%** | 24 (12+12) / **21** / **0.28%** | 58 |
| **`2023` post** | `2023-04-16`–`2023-05-15` | 40 / **18** / 36.52% | 7 (3+4) / **2** / 53.16% | 29 |
| **`2024` pre** | `2024-03-01`–`2024-04-15` | 57 / **40** / **2.94%** | 14 (6+8) / **8** / 11.42% | 45 |
| **`2024` fire** | `2024-04-16`–`2024-05-05` | 24 / **21** / **3.10%** | 7 (3+4) / **5** / 15.03% | 19 |
| **`2024` post** | `2024-05-06`–`2024-05-31` | 30 / **6** / **79.64%** | 8 (3+5) / **0** / **46.60%** | 25 |

---

## 4. Recommended Pre-Fire / Post-Fire Image Pairs (Verified From CSV Manifest)

| Event | Sentinel-2 L2A (4-tile `45QUD/E, 45QVD/E`) | Landsat 8/9 C2 L2 | MODIS `MOD09GA` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`similipal_2021`** *(Primary #1)* | **Pre:** **`2021-02-01`** (≤0.17% cld, all 4 tiles) or **`2021-02-06`** (≤0.01%)<br>**Post:** **15-day clear composite `2021-03-14`–`2021-03-28`** (`2021-03-15` has `45QVD/E` at **0.19–0.25% cld**!) | **Pre:** **`2021-02-02`** (0.93% med)<br>**Post:** **`2021-03-15` / `2021-03-22`** | **Pre:** `2021-01-25`–`2021-02-05` med<br>**Post:** `2021-03-14`–`2021-03-28` med | Largest fire (**~362.5 km²**), near-zero cloud, GlobFire + MCD64A1 aligned |
| **`similipal_2023`** *(Primary #2)* | **Pre:** **`2023-01-27`** (≤0.01% cld, all 4 tiles)<br>**Post:** **`2023-03-13`** (≤0.36% cld, all 4 tiles!) | **Pre:** **`2023-01-23` / `2023-01-24`**<br>**Post:** **`2023-03-12` / `2023-03-13`** | **Pre:** `2023-01-20`–`2023-02-04` med<br>**Post:** `2023-03-09`–`2023-03-20` med | **Exact same-day S2 + L8/9 pair on `2023-03-13`!** |
| **`similipal_2024`** *(Secondary / Small-fire)* | **Pre:** **`2024-04-01`** (≤0.08%) or **`2024-04-16`** (≤3.27%, all 4 tiles)<br>**Post:** **`2024-05-01`** (≤7.16%, all 4 tiles) | **Pre:** **`2024-04-16`**<br>**Post:** **`2024-05-01` / `2024-05-02`** | **Pre:** `2024-04-01`–`2024-04-16` med<br>**Post:** `2024-04-27`–`2024-05-04` med | Same-day S2 + L8/9, **but only 9 MCD64A1 px (~2.25 km²)**; avoid late May (79.6% cloud!) |

---

## 5. Missing Data & Limitations Caught

1. **`JRC/GWIS/GlobFire/v2/FinalPerimeters` stops at `2021-12-15`** in GEE — `2023` and `2024` polygons are missing from GEE (must pull offline GWIS `.gpkg` files for 2023/2024 if vector perimeters are required).
2. **`3` invalid geometries** exist inside the top-100 GlobFire 2021 features over Similipal (sanitize/filter geometries before area calculations or export).
3. **`Landsat 9` = `0` scenes in early 2021** (launched Sep 2021; available only for 2023 & 2024).
4. **Severe May cloud buildup in 2023–2024** (2024 post-May 6 has **0 Landsat scenes <20% cloud** and **79.6% median S2 cloud**).
5. **`similipal_2024` is very small** in `MCD64A1` (`9` pixels ≈ `2.25 km²`), so it is better for testing **false-positive rejection / small-scar sensitivity** than as a primary large-fire benchmark.
6. **GEE asset deprecations / missing IDs:** `COPERNICUS/DEM/GLO30` is deprecated (**use `COPERNICUS/DEM/GLO30_2024_1`**), and `WWF/HydroSHEDS/v1/Basins/hybas_08` does not exist in GEE (**use `hybas_10` [72] / `hybas_12` [76]**).
7. **No field-verified Indian pixel-level ground truth** is provided by any of these GEE collections — `MCD64A1` and `GlobFire` remain **500 m MODIS-derived reference layers**, not 10–30 m ground truth.

---

## 6. Recommended Events for Phase 4 (Export Phase — Awaiting Approval)

1. **`similipal_2021` (MUST INCLUDE — Primary Benchmark):** Largest Similipal fire (~362.5 km²), spotless cloud-free S2 + L8 + MODIS, and **both** `GlobFire` v2 + `MCD64A1` available inside GEE.
2. **`similipal_2023` (MUST INCLUDE — Multi-Sensor L8/L9 Benchmark):** Strong burn (~64.5 km²), **0.01%–0.36% cloud all-4-tile S2**, **exact same-day S2 + L8/L9 post-fire pair (`2023-03-13`)**.
3. **`similipal_2024` (OPTIONAL — Small-Fire / Stress Test):** Keep only if testing small-fire / heatwave detection sensitivity (use `2024-04-16` → `2024-05-01`, **not** late May).
4. **Update `phase2_gee_workflow_template.py` (in a new Phase 4 script):** Switch DEM asset to `COPERNICUS/DEM/GLO30_2024_1`, tighten post-fire windows to **mid-March (2021/2023)** and **May 1 (2024)**, and fetch offline `Globfire 2023.gpkg` (165 MB) if 2023 vector perimeters are wanted.

---

## 7. Final Confirmation

**Confirmed:** This phase executed **read-only metadata checks only**. **No imagery was exported, no datasets were downloaded, no Earth Engine batch tasks were created, no Google Drive/Cloud Storage space was consumed, no existing scripts/data/reports were modified, and no model training was started.**
