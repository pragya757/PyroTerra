# Phase 4B: Google Earth Engine Export & Verification Report

**Date:** 2026-12-20
**Google Cloud Project:** `sonic-platform-458519-a6` *(no new GCP project created)*
**Local Output Root:** [datasets/similipal_gee/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/similipal_gee/)
**Export Script:** [phase4b_export_similipal.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase4b_export_similipal.py)
**Verification Script:** [phase4b_verify_exports.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase4b_verify_exports.py)
**Manifest CSV (49 items):** [phase4b_export_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4b_export_manifest.csv)
**Quality Report JSON:** [phase4b_quality_report.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4b_quality_report.json)

> [!NOTE]
> **Direct Local Export (Zero Google Drive Clutter):** All 49 items were exported directly to local DEFLATE-compressed GeoTIFFs / GeoJSONs using chunked `ee.data.computePixels` calls with exact affine grids — **0 failed exports, 0 corrupted files, 0 NaN/Inf values, 49/49 verified `OK`**. Remaining free disk space: **`77 GiB`**. No model training was started, and no Phase 1/2/3 files were modified.

---

## 1. Exact Shared Grid & Research Decisions Applied

- **Target CRS:** **`EPSG:32645`** (UTM Zone 45N)
- **Snapped Extent (`LCM(20, 30, 500) = 1,500 m`):** `[390000.0, 2371500.0, 475500.0, 2461500.0]` (`85.5 km × 90.0 km` = **7,695 km²**, fully containing `[85.95, 21.45, 86.75, 22.25]`)
  - **20 m grid (Sentinel-2 L2A):** exact **`4,275 × 4,500 px`**, origin `(390000.0, 2461500.0)`
  - **30 m grid (Landsat 8/9 & DEM):** exact **`2,850 × 3,000 px`**, origin `(390000.0, 2461500.0)`
  - **500 m grid (MODIS & `MCD64A1`):** exact **`171 × 180 px`**, origin `(390000.0, 2461500.0)`
- **Applied Phase 4B decisions:**
  - Primary events: **`similipal_2021`** and **`similipal_2023`** (`2024` excluded; offline `GlobFire 2023` not required).
  - **Excluded questionable 2021 eastern Landsat fringe (`P139R045`):** `L8_2021_PRE` uses **only** `LC08_140044_20210202` and `LC08_140045_20210202` (excludes `2021-01-26` at `24.56%` cloud and post-ignition `2021-02-11`).
  - **Scaled `uint16` reflectance** (`× 10,000`, nodata `65535`, `scale_factor=0.0001` & `offset=0.0` preserved in TIFF tags); **`float32`** for `NDVI`, `NBR`, `dNBR`, `elevation`, `slope`, `aspect_sin`, `aspect_cos` (nodata `-9999.0`); QA masks saved in separate native integer GeoTIFFs (`uint8` `SCL`, `uint16` `QA_PIXEL`/`state_1km`, `int16` `MCD64A1`).

---

## 2. Actual Exported Files, Sizes & Verification Summary (`49 / 49 OK`, **`2.2828 GB`**)

| Group | Files | Actual Disk Size | Key Valid Coverage |
| :--- | :---: | ---: | :--- |
| **`ancillary/`** (`DEM GLO-30 2024` + `HydroBASINS L12`) | 2 | **113.93 MB** | DEM **`100.00%`** · HydroBASINS **76 polygons** |
| **`similipal_2021/sentinel2/`** (20 m, Pre/Post SR, SCL, IDX, dNBR) | 7 | **839.21 MB** | `95.08% – 96.53%` valid |
| **`similipal_2021/landsat8/`** (30 m, Pre/Post SR, QA, IDX, dNBR) | 7 | **215.59 MB** | Pre **`54.81%`** *(P139R045 excluded)* · Post **`100.00%`** |
| **`similipal_2021/modis/`** (500 m, Pre/Post SR, QA, IDX, dNBR) | 7 | **1.13 MB** | **`100.00%`** valid |
| **`similipal_2021/reference/`** (`MCD64A1` 02/03 + `GlobFire 2021`) | 3 | **0.17 MB** | **137 valid polygons** (3 invalid excluded) |
| **`similipal_2023/sentinel2/`** (20 m, Pre/Post SR, SCL, IDX, dNBR) | 7 | **828.34 MB** | `95.17% – 96.47%` valid |
| **`similipal_2023/landsat89/`** (30 m, Pre/Post SR, QA, IDX, dNBR) | 7 | **283.31 MB** | Pre **`99.82%–100%`** · Post **`99.96%–100%`** |
| **`similipal_2023/modis/`** (500 m, Pre/Post SR, QA, IDX, dNBR) | 7 | **1.14 MB** | **`100.00%`** valid |
| **`similipal_2023/reference/`** (`MCD64A1` 02/03) | 2 | **<0.01 MB** | Coarse 500 m validation only |
| **TOTAL (Actual Verified On Disk)** | **49** | **`2.2828 GB`** | **`49 / 49 OK`, `0` failed** |

### Complete File-Level Inventory

| Item ID | Shape `[B, H, W]` | Dtype | Valid % | Size (MB) | Status |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `DEM_2024` | `[4, 3000, 2850]` | `float32` | 100.00% | 113.69 | OK |
| `HYDRO_L12` | 76 polygons | `geojson` | — | 0.24 | OK |
| `S2_2021_PRE_SR` | `[10, 4500, 4275]` | `uint16` | 95.55% | 263.02 | OK |
| `S2_2021_PRE_SCL` | `[1, 4500, 4275]` | `uint8` | 95.55% | 0.96 | OK |
| `S2_2021_PRE_IDX` | `[2, 4500, 4275]` | `float32` | 95.55% | 118.14 | OK |
| `S2_2021_POST_SR` | `[10, 4500, 4275]` | `uint16` | 96.53% | 271.49 | OK |
| `S2_2021_POST_SCL` | `[1, 4500, 4275]` | `uint8` | 96.53% | 0.80 | OK |
| `S2_2021_POST_IDX` | `[2, 4500, 4275]` | `float32` | 96.06% | 121.49 | OK |
| `S2_2021_DNBR` | `[1, 4500, 4275]` | `float32` | 95.08% | 63.31 | OK |
| `L8_2021_PRE_SR` | `[6, 3000, 2850]` | `uint16` | 54.81% | 40.12 | OK |
| `L8_2021_PRE_QA` | `[1, 3000, 2850]` | `uint16` | 54.81% | 0.10 | OK |
| `L8_2021_PRE_IDX` | `[2, 3000, 2850]` | `float32` | 54.80% | 30.28 | OK |
| `L8_2021_POST_SR` | `[6, 3000, 2850]` | `uint16` | 100.00% | 73.36 | OK |
| `L8_2021_POST_QA` | `[1, 3000, 2850]` | `uint16` | 100.00% | 0.13 | OK |
| `L8_2021_POST_IDX` | `[2, 3000, 2850]` | `float32` | 99.44% | 55.68 | OK |
| `L8_2021_DNBR` | `[1, 3000, 2850]` | `float32` | 54.55% | 15.92 | OK |
| `MOD_2021_PRE_SR` / `QA` / `IDX` | `[7/1/2, 180, 171]` | `u16/u16/f32` | 100.00% | 0.51 | OK |
| `MOD_2021_POST_SR` / `QA` / `IDX` | `[7/1/2, 180, 171]` | `u16/u16/f32` | 100.00% | 0.51 | OK |
| `MOD_2021_DNBR` | `[1, 180, 171]` | `float32` | 100.00% | 0.11 | OK |
| `MCD64_2021_02` / `03` | `[3, 180, 171]` | `int16` | 0.82% / 4.17%* | 0.01 | OK |
| `GLOBFIRE_2021` | 137 polygons | `geojson` | — | 0.16 | OK |
| `S2_2023_PRE_SR` | `[10, 4500, 4275]` | `uint16` | 96.47% | 263.59 | OK |
| `S2_2023_PRE_SCL` | `[1, 4500, 4275]` | `uint8` | 96.47% | 0.63 | OK |
| `S2_2023_PRE_IDX` | `[2, 4500, 4275]` | `float32` | 96.47% | 118.03 | OK |
| `S2_2023_POST_SR` | `[10, 4500, 4275]` | `uint16` | 95.46% | 265.50 | OK |
| `S2_2023_POST_SCL` | `[1, 4500, 4275]` | `uint8` | 95.46% | 0.72 | OK |
| `S2_2023_POST_IDX` | `[2, 4500, 4275]` | `float32` | 95.17% | 119.55 | OK |
| `S2_2023_DNBR` | `[1, 4500, 4275]` | `float32` | 95.17% | 60.35 | OK |
| `L89_2023_PRE_SR` | `[6, 3000, 2850]` | `uint16` | 100.00% | 72.65 | OK |
| `L89_2023_PRE_QA` | `[1, 3000, 2850]` | `uint16` | 100.00% | 0.18 | OK |
| `L89_2023_PRE_IDX` | `[2, 3000, 2850]` | `float32` | 99.82% | 54.11 | OK |
| `L89_2023_POST_SR` | `[6, 3000, 2850]` | `uint16` | 100.00% | 72.37 | OK |
| `L89_2023_POST_QA` | `[1, 3000, 2850]` | `uint16` | 100.00% | 0.14 | OK |
| `L89_2023_POST_IDX` | `[2, 3000, 2850]` | `float32` | 99.96% | 55.59 | OK |
| `L89_2023_DNBR` | `[1, 3000, 2850]` | `float32` | 99.78% | 28.27 | OK |
| `MOD_2023_PRE_SR` / `QA` / `IDX` | `[7/1/2, 180, 171]` | `u16/u16/f32` | 100.00% | 0.53 | OK |
| `MOD_2023_POST_SR` / `QA` / `IDX` | `[7/1/2, 180, 171]` | `u16/u16/f32` | 100.00% | 0.51 | OK |
| `MOD_2023_DNBR` | `[1, 180, 171]` | `float32` | 100.00% | 0.11 | OK |
| `MCD64_2023_02` / `03` | `[3, 180, 171]` | `int16` | 0.11% / 0.87%* | 0.004 | OK |

*\*For `MCD64A1`, `BurnDate` & `Uncertainty` are masked except on burned pixels (`QA` is `100%` valid across all `30,780` pixels!).*

---

## 3. Data Quality, Cloud Integrity & Cross-Sensor Sanity

### 3.1 Cloud & Shadow Mask Integrity
- **Sentinel-2 `SCL` (19,237,500 px total):**
  - `2021` Pre: **`774 px` (`0.00%`)** cloud+shadow · `2021` Post: **`90,116 px` (`0.47%`)**
  - `2023` Pre: **`665 px` (`0.00%`)** cloud+shadow · `2023` Post: **`55,573 px` (`0.29%`)**
- **Landsat 8/9 `QA_PIXEL` (8,550,000 px total):**
  - `2021` Pre: `fill=3,864,122` *(excluded eastern frame `P139R045`)*, `cloud=103`, `shadow=0`
  - `2021` Post: `fill=0`, `cloud=12,145`, `shadow=24,778`
  - `2023` Pre: `fill=0`, `cloud=2,440`, `shadow=7,865`
  - `2023` Post: `fill=0`, `cloud=711`, `shadow=1,689`

### 3.2 `dNBR` Cross-Sensor Physical Agreement

| Event | Sensor | Valid Pixels | `dNBR` Min | `dNBR` Max | `dNBR` Mean |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`similipal_2021`** | Sentinel-2 L2A (20 m) | 18,290,934 | −0.952 | **1.349** | 0.095 |
| **`similipal_2021`** | Landsat 8 C2 L2 (30 m, west 54.6%) | 4,663,733 | −0.783 | **1.341** | 0.138 |
| **`similipal_2021`** | MODIS `MOD09GA` (500 m) | 30,780 | −0.232 | **0.519** | 0.133 |
| **`similipal_2023`** | Sentinel-2 L2A (20 m) | 18,308,531 | −0.875 | **1.414** | **0.147** |
| **`similipal_2023`** | Landsat 8/9 C2 L2 (30 m, 99.8%) | 8,531,421 | −0.811 | **1.394** | **0.145** |
| **`similipal_2023`** | MODIS `MOD09GA` (500 m) | 30,780 | −0.301 | **0.503** | 0.118 |

*Notice the remarkably tight agreement between Sentinel-2 and Landsat 8/9 in **2023** (`mean 0.147 vs 0.145`, `max 1.414 vs 1.394`) and peak attenuation in 500 m MODIS (`~0.50–0.52`), illustrating classic mixed-pixel dilution!*

### 3.3 Ancillary & Reference Layer Checks
- **Copernicus DEM GLO-30 (2024, 30 m, `EPSG:32645`):** `100.00%` valid (`8,550,000` px) — elevation **`13.5 – 1,186.3 m`** (mean **`362.2 m`**), metric slope **`0.0 – 67.0°`** (mean **`7.02°`**), `aspect_sin/cos` **`[-1.0, +1.0]`**.
- **HydroBASINS Level 12:** **76 valid polygons** (`0.24 MB`).
- **MODIS `MCD64A1` (snapped `EPSG:32645` extent):**
  - `2021-02`: **253 px** (`DOY 45–59` = `Feb 14–28`) · `2021-03`: **1,285 px** (`DOY 60–72` = `Mar 1–13`) → **1,538 px** total!
  - `2023-02`: **33 px** (`DOY 33–59` = `Feb 2–28`) · `2023-03`: **267 px** (`DOY 60–67` = `Mar 1–8`) → **300 px** total!
  - *Note:* `DOY 33 = 2023-02-02` confirms why choosing **`S2 2023-01-27`** and **`L89 2023-01-23/24`** (instead of `2023-02-06`) preserved strictly pre-fire integrity!
- **GlobFire 2021 (`globfire_2021_valid.geojson`):** **137 valid polygons** (total area **`553.82 km²`**, largest single fire **`168.72 km²`**; exact **3 invalid/unbounded geometries** excluded).

---

## 4. Honest Limitations & Scientific Notes

1. **`L8_2021_PRE` & `L8_2021_DNBR` cover `54.8%` / `54.6%` of the bbox** — intentional result of excluding the cloudy/post-ignition eastern fringe (`P139R045`). For 2021 full-bbox Landsat comparison, restrict pixel-wise metrics to the **common valid mask** (never fabricate fill!).
2. **`S2` edge nodata (`~3.5%–4.9%`):** Comes from tiny tile-edge / `SCL==0` gaps inside the snapped `EPSG:32645` extent (`85.5×90.0 km`, slightly larger than the original WGS84 bbox).
3. **No Indian pixel-level ground truth:** `MCD64A1` and `GlobFire 2021` remain **coarse 500 m validation references**, and Similipal imagery is strictly for **target-region inference, cross-sensor comparison, and watershed impact analysis** — **not** supervised pixel-level DL training.
4. **No model training started** in this phase. All Phase 1/2/3 files remain untouched.
