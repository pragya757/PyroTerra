# Phase 4A: Satellite Dataset Export Plan (Similipal, Odisha — Planning Only)

**Date:** 2026-12-20
**Google Cloud Project:** `sonic-platform-458519-a6`
**Study Area (Reused from Phase 2):** `SIMILIPAL_BBOX = [85.95, 21.45, 86.75, 22.25]` (~**82.65 km × 88.58 km** ≈ **7,321 km²**)
**Target CRS (Reused from Phase 2):** **`EPSG:32645`** (UTM Zone 45N — metric grid)
**Companion Files:**
- Export manifest CSV: [phase4a_export_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4a_export_manifest.csv)
- Quality checklist: [phase4a_data_quality_checklist.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4a_data_quality_checklist.md)

> [!IMPORTANT]
> **PLANNING ONLY — ZERO EXECUTION:** No Earth Engine export tasks were created, no imagery was downloaded, no Phase 1/2/3 files were modified, and no model training was started.

---

## 1. Selected Best Scenes (Verified From `phase3_gee_scene_manifest.csv`)

### 1.1 Primary Event 1: `similipal_2021`
*Verified `MCD64A1` burn window: `2021-02-09` – `2021-03-13` (`DOY 40–72`, **1,450 px ≈ 362.5 km²**) · `GlobFire v2`: **140** perimeters (largest `Id 24999363`: `168.72 km²`).*

| Sensor / Role | Date(s) | Frames / Tiles | Scene Cloud % | Platform / Exact Scene IDs |
| :--- | :--- | :--- | :---: | :--- |
| **Sentinel-2 L2A — Pre** | **`2021-02-06`** | `45QUD, 45QUE, 45QVD, 45QVE` | **`0.00%–0.01%`** | S2A (`20210206T044951_..._T45QUD/E, V D/E`) — 3 d pre-burn |
| **Sentinel-2 L2A — Post** | **`2021-03-28`** | `45QUD, 45QUE, 45QVD, 45QVE` | **`0.00%–0.24%`** | S2A (`20210328T044701_..._T45QUD/E, V D/E`) — 15 d post-burn |
| **Landsat 8 C2 L2 — Pre** | **`2021-02-02`** (+ `2021-01-26`) | `P140R044, P140R045` (+ `P139R045`)* | **`0.00%–0.01%`** (`24.56%` east) | `1_LC08_140044_20210202`, `1_LC08_140045_20210202`, `1_LC08_139045_20210126` |
| **Landsat 8 C2 L2 — Post** | **`2021-03-22`** + **`2021-03-15`** | `P140R044, P140R045` + `P139R045` | **`0.29%–2.49%`** | `1_LC08_140044_20210322`, `1_LC08_140045_20210322`, `1_LC08_139045_20210315` |
| **MODIS `MOD09GA` — Pre** | `2021-01-28`–`2021-02-08` | Full AOI median composite | QC-masked | Daily Terra SR (`state_1km` clear-sky median) |
| **MODIS `MOD09GA` — Post** | `2021-03-14`–`2021-03-28` | Full AOI median composite | QC-masked | Daily Terra SR (`state_1km` clear-sky median) |

*\*`P139R045` covers only the far-eastern fringe of the bbox. `2021-02-11` (`12.96%` cloud) is 2 d after `DOY 40`, so `2021-01-26` (`24.56%`) is strictly pre-fire. Landsat 9 is unavailable (`0` scenes; launched Sep 2021).*

### 1.2 Primary Event 2: `similipal_2023`
*Verified `MCD64A1` burn window: `2023-02-05` – `2023-03-08` (`DOY 36–67`, **258 px ≈ 64.5 km²**) · `GlobFire v2` in GEE: **0** (ends `2021-12-15`).*

| Sensor / Role | Date(s) | Frames / Tiles | Scene Cloud % | Platform / Exact Scene IDs |
| :--- | :--- | :--- | :---: | :--- |
| **Sentinel-2 L2A — Pre** | **`2023-01-27`** | `45QUD, 45QUE, 45QVD, 45QVE` | **`0.00%–0.01%`** | S2A (`20230127T045051_..._T45QUD/E, V D/E`) — 9 d pre-burn |
| **Sentinel-2 L2A — Post** | **`2023-03-13`** | `45QUD, 45QUE, 45QVD, 45QVE` | **`0.06%–0.36%`** | S2B (`20230313T044709_..._T45QUD/E, V D/E`) — 5 d post-burn |
| **Landsat 8/9 C2 L2 — Pre** | **`2023-01-23`** + **`2023-01-24`** | `P140R044/045` + `P139R045` | **`0.03%–0.04%`** (`16.58%` east) | `1_LC08_140044/045_20230123`, `2_LC09_139045_20230124` |
| **Landsat 8/9 C2 L2 — Post** | **`2023-03-12`** + **`2023-03-13`** | `P140R044/045` + `P139R045` | **`0.02%–0.04%`** | `1_LC08_140044/045_20230312`, `2_LC09_139045_20230313` |
| **MODIS `MOD09GA` — Pre** | `2023-01-20`–`2023-02-04` | Full AOI median composite | QC-masked | Daily Terra SR (`state_1km` clear-sky median) |
| **MODIS `MOD09GA` — Post** | `2023-03-09`–`2023-03-19` | Full AOI median composite | QC-masked | Daily Terra SR (`state_1km` clear-sky median) |

*Highlight: **Exact same-day / ±1-day S2 + Landsat 8/9 post-fire pairing (`2023-03-12`/`13`)** with **0.02%–0.36%** cloud cover!*

---

## 2. Required Bands & Native Resolutions

| Dataset | Exported Bands | Native Resolution | Export Resolution & Dtype | Scale / Offset |
| :--- | :--- | :--- | :--- | :--- |
| **Sentinel-2 L2A** (`COPERNICUS/S2_SR_HARMONIZED`) | `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, SCL` (10 spectral + 1 QA) + derived `NDVI, NBR` | 10 m (`B2–B4, B8`), 20 m (`B5–B7, B8A, B11, B12, SCL`) | **20 m** (`float32` scaled SR or `uint16` ×10,000 + `float32` indices) | `× 0.0001` (surface refl.) |
| **Landsat 8/9 C2 L2** (`LANDSAT/LC08/C02/T1_L2`, `LC09`) | `SR_B2, SR_B3, SR_B4, SR_B5, SR_B6, SR_B7, QA_PIXEL` (6 optical + 1 QA) + derived `NDVI, NBR` | **30 m** | **30 m** (`uint16` / `float32`) | `× 0.0000275 − 0.2` |
| **MODIS `MOD09GA`** (`MODIS/061/MOD09GA`) | `sur_refl_b01`–`b07`, `state_1km` + derived `NDVI, NBR` | **500 m** (`state_1km`: 1 km) | **500 m** (`int16` / `float32`) | `× 0.0001` |
| **`dNBR` Products** (per event & sensor) | `dNBR = NBR_pre − NBR_post` (separate GeoTIFF per sensor: S2 20 m, L8/9 30 m, MODIS 500 m) | Matches sensor | Native sensor grid, `float32` | Unitless (`~−1.0` to `+1.5`) |
| **Copernicus DEM GLO-30** (`COPERNICUS/DEM/GLO30_2024_1`) | `elevation` (m), `slope` (deg), `aspect_sin`, `aspect_cos` | **30 m** (EGM2008) | **30 m** (`EPSG:32645`), `float32` | Physical units |
| **HydroBASINS Level 12** (`WWF/HydroSHEDS/v1/Basins/hybas_12`) | Vector polygons (76 sub-basins): `HYBAS_ID, SUB_AREA, UP_AREA, MAIN_BAS` | ~500 m (15 arc-sec SRTM) | Vector GeoJSON / `.gpkg` | N/A |
| **Reference: `GlobFire v2`** (2021 only in GEE) | Vector polygons (140 in 2021): `Id, IDate, FDate, geometry` | 500 m MODIS-derived | Vector GeoJSON / `.gpkg` | N/A |
| **Reference: `MCD64A1`** (`MODIS/061/MCD64A1`) | `BurnDate, Uncertainty, QA` (2021-02/03 & 2023-02/03) | **500 m** | **500 m**, `int16` | Day of year (`1–366`) |

---

## 3. Legitimate Use of Reference Data (Supervision vs. Validation)

| Reference Source | Can Supervise 10–30 m Segmentation Training? | Legitimate Role | Why |
| :--- | :---: | :--- | :--- |
| **`GlobFire v2` (2021 GEE; 2023 offline `.gpkg`)** | **NO** | **Coarse perimeter cross-check & event discovery** | Derived from 500 m MODIS `MCD64A1` — misses unburned islands, small fires, and exact 20–30 m boundaries; **3 invalid geoms** in 2021. |
| **`MODIS MCD64A1` (2021 & 2023)** | **NO** *(except coarse 500 m baseline checks)* | **Coarse temporal verification & area comparison** | 500 m resolution (1 pixel = 25 ha) — 625× coarser than S2 20 m! |
| **FSI / Bhuvan Fire Hotspots** | **NO** | **Supporting ignition/active-fire date evidence only** | Thermal anomaly **points** (375 m–1 km), affected by smoke/cloud/overpass timing; NOT burned-area masks! |
| **Derived `dNBR` Threshold Maps** | **NO (circular!)** | **Exploratory visualization / unlabelled baseline** | Using `dNBR` to train a model fed the same NIR/SWIR bands is circular leakage — never call it independent ground truth! |
| **`burn2scar` / `FLOGA` (Phase 1)** | **YES** *(European benchmarks only)* | **Supervised DL training & benchmark eval** | Pixel-level EFFIS / Hellenic Fire Service masks (keep L1C TOA & L2A BOA separate!). |

> [!WARNING]
> **Similipal Evaluation Honesty:** Zero independent, field-surveyed 10–30 m pixel-level ground-truth masks exist publicly for Similipal 2021 or 2023. Treat Similipal exports as **unlabelled target-region inference, cross-sensor comparison, and coarse MODIS/GlobFire agreement tests**, **not** as proof of pixel-level Indian ground-truth accuracy!

---

## 4. Preprocessing & Spatial Alignment Workflow

1. **Cloud & Shadow Masking (before compositing/indices):**
   - **Sentinel-2:** Mask `SCL` codes `0` (nodata), `1` (saturated), `3` (cloud shadow), `8/9` (cloud med/high), `10` (thin cirrus).
   - **Landsat 8/9:** Mask `QA_PIXEL` bits `0` (fill), `1` (dilated cloud), `2` (cirrus), `3` (cloud), `4` (cloud shadow).
   - **MODIS `MOD09GA`:** Mask `state_1km` bits `0–1 != 0` (cloud/mixed) and bit `2 == 1` (shadow).
2. **Band Harmonisation (6 Common Optical Channels):** Map equivalent wavelengths cleanly when comparing across sensors: `Blue` (S2 `B2` / L89 `SR_B2` / MOD `b03`), `Green` (`B3`/`SR_B3`/`b04`), `Red` (`B4`/`SR_B4`/`b01`), `NIR` (`B8A`/`SR_B5`/`b02`), `SWIR1` (`B11`/`SR_B6`/`b06`), `SWIR2` (`B12`/`SR_B7`/`b07`). *Keep S2's extra red-edge bands (`B5–B7`) only for S2-specific models.*
3. **Spectral Indices (computed at each sensor's native scale from unmasked SR):**
   - `NDVI = (NIR − Red) / (NIR + Red)`
   - `NBR = (NIR − SWIR2) / (NIR + SWIR2)`
   - `dNBR = NBR_pre − NBR_post`
4. **Spatial Alignment:** Target projected CRS **`EPSG:32645`** (UTM 45N). Keep **each sensor at its own native pixel size** (`20 m`, `30 m`, `500 m`) during export! If a downstream model needs aligned patches, snap grids explicitly and document the resampling method (bilinear for continuous reflectance, nearest-neighbor for QA/categorical masks) — **never** claim upsampled MODIS is 20 m detail.
5. **DEM & Slope Preparation:** Reproject **`COPERNICUS/DEM/GLO30_2024_1`** to **`EPSG:32645` at 30 m first**, then compute `slope` (degrees) and `aspect` (`sin`, `cos`) using Horn's 3×3 operator in metric meters. Aggregate (mean/std) for 500 m MODIS; bilinearly sample only as auxiliary context for 20 m S2.
6. **Watershed Feature Preparation:** Keep **HydroBASINS Level 12** (76 polygons) as vector `.gpkg` in `EPSG:32645` for zonal post-fire statistics (mean/p90 `dNBR`, high-`dNBR` fraction, mean slope, fire-to-outlet drainage context).

---

## 5. Export Size Estimates (Per Event & Sensor — `EPSG:32645`, `7,321 km²`)

*Dimensions: **20 m** = `4,133×4,429 px` (`18.30M px/band`) · **30 m** = `2,755×2,953 px` (`8.14M px/band`) · **500 m** = `165×177 px` (`29.2k px/band`). Realistic **Deflate/LZW GeoTIFF** assumes ~55% of uncompressed size (upper bound = uncompressed).*

| Output Product | Resolution | Bands & Dtype | Uncompressed | Est. Compressed GeoTIFF |
| :--- | :---: | :--- | ---: | ---: |
| `2021` S2 Pre (`2021-02-06`) | 20 m | 10 `uint16` + 1 `uint8` + 2 `float32` | 531 MB | **~290 MB** |
| `2021` S2 Post (`2021-03-28`) | 20 m | 10 `uint16` + 1 `uint8` + 2 `float32` | 531 MB | **~290 MB** |
| `2021` S2 `dNBR` | 20 m | 1 `float32` | 73 MB | **~40 MB** |
| `2021` L8 Pre (`2021-02-02` + `01-26`) | 30 m | 6 `uint16` + 1 `uint16` + 2 `float32` | 179 MB | **~98 MB** |
| `2021` L8 Post (`2021-03-22` + `03-15`) | 30 m | 6 `uint16` + 1 `uint16` + 2 `float32` | 179 MB | **~98 MB** |
| `2021` L8 `dNBR` | 30 m | 1 `float32` | 33 MB | **~18 MB** |
| `2021` MODIS Pre + Post + `dNBR` | 500 m | 7 `int16` + 1 `uint16` + 2 `float32` (×2) + `dNBR` | 1.5 MB | **~1 MB** |
| `2021` `MCD64A1` (`02` + `03`) | 500 m | 3 `int16` × 2 months | 0.4 MB | **<0.5 MB** |
| `2021` `GlobFire v2` (140 polygons) | Vector | GeoJSON / GPKG | <1 MB | **<1 MB** |
| **`similipal_2021` Subtotal** | — | — | **~1,528 MB** | **~836 MB** |
| `2023` S2 Pre (`2023-01-27`) | 20 m | 10 `uint16` + 1 `uint8` + 2 `float32` | 531 MB | **~290 MB** |
| `2023` S2 Post (`2023-03-13`) | 20 m | 10 `uint16` + 1 `uint8` + 2 `float32` | 531 MB | **~290 MB** |
| `2023` S2 `dNBR` | 20 m | 1 `float32` | 73 MB | **~40 MB** |
| `2023` L8/9 Pre (`2023-01-23`/`24`) | 30 m | 6 `uint16` + 1 `uint16` + 2 `float32` | 179 MB | **~98 MB** |
| `2023` L8/9 Post (`2023-03-12`/`13`) | 30 m | 6 `uint16` + 1 `uint16` + 2 `float32` | 179 MB | **~98 MB** |
| `2023` L8/9 `dNBR` | 30 m | 1 `float32` | 33 MB | **~18 MB** |
| `2023` MODIS Pre + Post + `dNBR` | 500 m | Same as 2021 | 1.5 MB | **~1 MB** |
| `2023` `MCD64A1` (`02` + `03`) | 500 m | 3 `int16` × 2 months | 0.4 MB | **<0.5 MB** |
| **`similipal_2023` Subtotal** | — | — | **~1,527 MB** | **~835 MB** |
| **Copernicus DEM GLO-30 (2024)** | 30 m | `elevation, slope, aspect_sin, aspect_cos` (`float32`) | 130 MB | **~72 MB** |
| **HydroBASINS Level 12 (76 polygons)** | Vector | GeoJSON / GPKG | <2 MB | **<2 MB** |
| **GRAND TOTAL (Phase 4B Export)** | — | **23 items** | **~3.19 GB** | **~1.75 GB** *(well within ~84 GB free!)* |

*(Note: Optional offline `Globfire 2023.gpkg` from GWIS would add **`165 MB`** if 2023 vector perimeters are wanted.)*

---

## 6. Can All Proposed Outputs Be Used Together for Model Training? (Task 10)

**Short answer: NO — not as a single naive pixel-stacked supervised training set.**

1. **No Similipal pixel-level ground truth:** Combining Similipal imagery with `MCD64A1`/`GlobFire` or `dNBR` masks as "training labels" would introduce severe coarse-label noise or circular leakage. Keep Similipal strictly as **unlabelled target-region inference & cross-sensor evaluation**.
2. **Sensor resolution & band mismatch:** S2 (`20 m`, 10 spectral bands), Landsat 8/9 (`30 m`, 6 optical bands), and MODIS (`500 m`, 7 bands) must be trained/evaluated either **per sensor** (for honest comparative DL) or via explicit **multi-scale fusion** (never naive upsampling of MODIS to 20 m!).
3. **Recommended Clean Architecture Split:**
   - **Supervised training/validation/benchmarking (Phase 1):** `burn2scar` (mono-temporal S2 L1C TOA, 10 m) and `FLOGA` (bitemporal S2 L2A + MODIS 500 m, Greek expert GT) — kept **separate** due to L1C vs. L2A processing levels.
   - **Cross-sensor & regional impact evaluation (Phase 4B):** Apply trained models & comparative `dNBR` baselines to **Similipal 2021 & 2023** (S2 20 m, Landsat 8/9 30 m, MODIS 500 m), stratified by **DEM slope** and aggregated per **HydroBASINS Level 12** sub-watershed, cross-checked against `MCD64A1` and `GlobFire 2021`.

---

## 7. Unresolved Issues Before Phase 4B Approval

1. **`GlobFire 2023` polygons missing from GEE:** Confirm whether to also download `Globfire 2023.gpkg` (`165 MB`) offline from GWIS.
2. **3 invalid geometries in `GlobFire 2021`:** Must filter/fix with `.buffer(0)` or `ee.Geometry.isValid()` before export/area stats.
3. **`2021` eastern Landsat fringe (`P139R045`):** `2021-01-26` has `24.56%` cloud (pre-fire), whereas `2021-02-11` has `12.96%` (2 d after `DOY 40`). Confirm using `2021-01-26` for strict pre-fire integrity.
4. **No independent Indian field ground truth:** Confirm reporting Similipal maps strictly as cross-sensor/remote-sensing assessments unless official Odisha Forest Dept. polygon surveys become available.
5. **Confirm `float32` vs. scaled `uint16` export** (`uint16` ×10,000 saves ~40% disk; `float32` avoids manual rescaling) — both easily fit inside **~1.75–3.19 GB**!
