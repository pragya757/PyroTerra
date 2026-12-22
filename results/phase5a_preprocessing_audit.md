# Phase 5A: Comprehensive Preprocessing Audit

**Date:** 2026-12-20
**Status:** **AUDIT & PLANNING ONLY** — Zero Phase 1–4 files modified, zero patches generated, zero model training started.
**Sources Inspected:** [phase4b_export_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4b_export_report.md), [phase4b_export_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4b_export_manifest.csv), [phase4b_quality_report.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase4b_quality_report.json), [burn2scar_phase1_quality.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/burn2scar_phase1_quality.json), [floga_phase1_quality.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/floga_phase1_quality.json), and direct read-only GeoTIFF header/window checks.

---

## 1. Master Audit of All Local Satellite & Ancillary Datasets

| Dataset / Subset | Processing Level | Shape `[B, H, W]` | CRS | Pixel Size (Export / Native) | Dtype | Scale / Offset | Nodata | Files / Valid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`burn2scar`** (Phase 1, 300 fires) | S2 **L1C (TOA)** | `[13, 256, 256]` | `EPSG:32628–32635` (local UTM) | `10.0 m` (`20/60 m` bicubic-upsampled) | `uint16` | `×0.0001` / `0` | `0` | `600` tiles (`597` valid, `3` empty) |
| **`burn2scar` masks / age** | EFFIS + OmniCloudMask | `[1, 256, 256]` | Matches image | `10.0 m` | `uint8` / `uint16` | `1.0` / `0` | `255` / `0` | `600` mask + `600` age |
| **`FLOGA sen2_20_mod_500`** (3 events) | S2 **L2A (BOA)** | `[10, 4831–4991, 6214–6462]` | `EPSG:4326` | `~0.000204–0.000209°` (~20 m) | `uint16` | `×0.0001` / `0` | `65535` | `3` events (6 S2 rasters), OK |
| **`FLOGA sen2_60_mod_500`** (13 events) | S2 **L2A (BOA)** | `[11, 544–1674, 2040–2154]` | `EPSG:4326` | `~0.000609–0.000634°` (~60 m) | `uint16` | `×0.0001` / `0` | `65535` | `13` events (26 S2 rasters), OK |
| **`FLOGA MODIS MOD09GA`** (16 events) | MODIS **C6 SR** | `[7, H, W]` (on S2 grid!) | `EPSG:4326` | **Pre-resampled** to ~20/60 m (native **500 m**) | `int16` | `×0.0001` / `0` | `-28672` | `14/16` label-aligned (`2` 2017 height bug) |
| **`FLOGA` cloud/sea/CLC masks** | SCL / water / CLC | `[1, H, W]` | `EPSG:4326` | Matches S2 grid | `uint8` | `1.0` / `0` | `255` | `cloud_mask` = **S2 SCL `0–11`**, NOT binary! |
| **Similipal S2 L2A** (2021 & 2023) | S2 **L2A (BOA)** | `[10, 4500, 4275]` | `EPSG:32645` | `20.0 m` (`10/20 m` native) | `uint16` | `×0.0001` / `0` | `65535` | `4` SR + `4` SCL (`uint8`, nd `0`) + `6` idx/dNBR |
| **Similipal Landsat 8/9** (2021 & 2023) | **C2 L2 SR** | `[6, 3000, 2850]` | `EPSG:32645` | `30.0 m` | `uint16` | `×0.0001` / `0` *(from C2 `0.0000275*DN-0.2`)* | `65535` | `4` SR + `4` QA (`uint16`, nd `1`) + `6` idx/dNBR |
| **Similipal MODIS `MOD09GA`** (2021 & 2023) | **C6.1 SR** median | `[7, 180, 171]` | `EPSG:32645` | `500.0 m` | `uint16` | `×0.0001` / `0` | `65535` | `4` SR + `4` QA (`uint16`, nd `65535`) + `6` idx/dNBR |
| **Similipal `MCD64A1`** (2021 & 2023) | **500 m BA Ref** | `[3, 180, 171]` | `EPSG:32645` | `500.0 m` | `int16` | `1.0` / `0` | `-32768` | `4` monthly GeoTIFFs (validation only!) |
| **Copernicus DEM GLO-30 (2024)** | DSM (EGM2008) | `[4, 3000, 2850]` | `EPSG:32645` | `30.0 m` | `float32` | `1.0` / `0` | `-9999.0` | `100.00%` valid (`elev, slope, sin/cos asp`) |
| **HydroBASINS Level 12** | Vector polygons | `76` features | `EPSG:4326` | ~500 m SRTM-derived | GeoJSON | N/A | N/A | `SUB_AREA`: `1.7–260.2 km²` (med `141.4 km²`) |
| **GlobFire v2 (2021)** | Vector polygons | `137` features | `EPSG:4326` | 500 m MODIS-derived | GeoJSON | N/A | N/A | `3` invalid geoms already excluded |

**Critical exact band-order audit (verified directly from actual GeoTIFF headers across 100% of FLOGA 20 m and 60 m files — see [phase5a_band_mapping.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5a_band_mapping.csv)):**
- **Consistency check:** `1` unique band tuple across **all** `FLOGA sen2_20` files; `1` unique band tuple across **all** `FLOGA sen2_60` files (including original `2021/881961_635`).
- **`burn2scar` (13 bands):** `B01(0), B02(1), B03(2), B04(3), B05(4), B06(5), B07(6), B08(7), B8A(8), B09(9), B10(10), B11(11), B12(12)`
- **`FLOGA sen2_60` (11 bands):** `B01(0), B02(1), B03(2), B04(3), B05(4), B06(5), B07(6), B09(7), B11(8), B12(9), B8A(10)` *(no `B08`/`B10`; **`B8A` is strictly 0-based `idx 10`**!)*
- **`FLOGA sen2_20` (10 bands):** `B01(0), B02(1), B03(2), B04(3), B05(4), B06(5), B07(6), B11(7), B12(8), B8A(9)` *(no `B08`/`B09`/`B10`; **`B8A` is strictly 0-based `idx 9`**!)*
- **`FLOGA MODIS` (7 bands, `int16`, nodata `-28672`):** `Band 1(0)..Band 7(6)` = `500m Surface Reflectance Band 1–7 - first layer`
- **Similipal S2 L2A (10 bands):** `B2(0), B3(1), B4(2), B5(3), B6(4), B7(5), B8(6), B8A(7), B11(8), B12(9)` *(no `B01`/`B09`/`B10`; **`B8A` is strictly 0-based `idx 7`**!)*
- **Similipal Landsat 8/9 C2 L2 (6 bands):** `SR_B2(0), SR_B3(1), SR_B4(2), SR_B5(3), SR_B6(4), SR_B7(5)` *(NIR `SR_B5` = `idx 3`)*
- **Similipal MODIS `MOD09GA` (7 bands):** `sur_refl_b01(0)..sur_refl_b07(6)` *(NIR `b02` = `idx 1`)*
- **Safe common S2 spectral intersection across `burn2scar` + `FLOGA` + Similipal (9 bands):** `Blue (B02/B2), Green (B03/B3), Red (B04/B4), RE1 (B05/B5), RE2 (B06/B6), RE3 (B07/B7), NIR_narrow (B8A), SWIR1 (B11), SWIR2 (B12)`.
- **Safe cross-sensor S2 + Landsat 8/9 + MODIS intersection (6 channels):** `Blue, Green, Red, NIR, SWIR1, SWIR2`.
- **Mandatory loader rule (Phase 5B):** **Resolve every band by name (`src.descriptions.index(name)`), never by hardcoded positional index**, and emit a consistent boolean `valid_mask` from nodata + cloud/shadow rules alongside every tensor.

---

## 2. Cloud, Shadow & Nodata Masking Design

| Source | Invalid / Excluded Pixel Rule | Keep Valid | Notes |
| :--- | :--- | :--- | :--- |
| **`burn2scar`** | Mask values `4` (cloud), `5` (shadow), `255` (nodata); image `== 0` | `0, 2, 3, 6, 7` (optionally exclude `6` water from loss) | Drop 3 empty tiles (`effis_19794`, `effis_207480`, `effis_289770`). |
| **`FLOGA`** | `cloud_mask` (= S2 **SCL**) in `{0, 1, 3, 8, 9, 10}`; `label == 2` (other same-year fires); `sea_mask != 0`; S2 `== 65535` or `all==0`; MODIS `== -28672` | `SCL` clear classes (`2,4,5,6,7,11` excl. sea); `label` in `{0, 1}` | **Never** treat `cloud_mask != 0` as cloud! MODIS before Band 7 has partial nodata (`-28672`). |
| **Similipal S2 L2A** | `SCL` in `{0, 1, 3, 8, 9, 10}`; SR `== 65535` | Clear land/water | `0.00%–0.47%` cloud+shadow verified! |
| **Similipal L8/9** | `QA_PIXEL` bits `0` (fill), `1` (dilated cloud), `2` (cirrus), `3` (cloud), `4` (shadow); SR `== 65535` | Clear land/water | `L8_2021_PRE` has `3,864,122` fill px (east fringe `P139R045` excluded). |
| **Similipal MODIS** | `state_1km` bits `0–1 != 0` (cloud/mixed) or bit `2 == 1` (shadow); SR `== 65535` | Clear composite | `100.00%` valid across both events. |

*Unified valid-pixel contract:* Every preprocessed patch will emit an explicit boolean `valid_mask` alongside imagery and labels so loss functions use `ignore_index` / masked reduction instead of fabricating zeros.

---

## 3. Empirical Verification of `NDVI`, `NBR`, and `dNBR` Formulas (Task 4)

Direct read-only recomputation from exported `uint16 × 10,000` reflectance bands (on `512×512` windows for S2/L89 and full `180×171` grid for MODIS):

| Event & Sensor (Bands Used) | Valid Pixels Checked | `max \|NDVI − recomp\|` (med) | `max \|NBR − recomp\|` (med) | `max \|dNBR − (NBR_pre − NBR_post)\|` |
| :--- | ---: | :---: | :---: | :---: |
| **`S2_2023`** (`B8A, B4, B12`) | `262,144` | **`0.000000`** (`0.000000`) | **`0.000000`** (`0.000000`) | **`0.0000001`** |
| **`L89_2023`** (`SR_B5, SR_B4, SR_B7`) | `262,144` | `0.001307` (`0.000165`) | `0.001445` (`0.000130`) | **`0.0000001`** |
| **`MOD_2023`** (`b02, b01, b07`) | `30,780` | `0.000607` (`0.000000`) | `0.001045` (`0.000000`) | **`0.0000001`** |

*Confirmed:* All formulas are exact (`NDVI = (NIR − Red)/(NIR + Red)`, `NBR = (NIR − SWIR2)/(NIR + SWIR2)`, `dNBR = NBR_pre − NBR_post`). Tiny `~0.0001–0.0014` residuals on L89/MODIS come solely from `uint16 × 10,000` quantization + `[0, 65534]` clamp on rare negative physical reflectance — **indices were computed from unclipped physical reflectance in GEE before clamping**, which is strictly more accurate!

---

## 4. Terrain & Watershed Feature Preparation (Tasks 5–6)

- **Terrain (`copernicus_dem_glo30_2024_similipal_30m.tif`, `EPSG:32645`, `100%` valid):**
  - Already computed in metric coordinates (`elev: 13.5–1,186.3 m`, `slope: 0.0–67.0°`, `aspect_sin/cos: [-1, 1]`).
  - **Normalization plan (for optional conditioning):** `elev_norm = elev / 1200.0` (or train-set z-score), `slope_norm = slope / 90.0`, keep `aspect_sin/cos` natively in `[-1, 1]`.
  - **Alignment:** Native `30 m` match to Landsat 8/9; bilinearly resample to `20 m` S2 *only as auxiliary input channels* (explicitly documented as 30 m native!); block-average (`mean`/`std`) to `500 m` MODIS.
  - **Important:** Phase 1 `burn2scar`/`FLOGA` do **not** currently include DEM rasters — **keep terrain features strictly for Similipal post-fire analysis / terrain-stratified evaluation** unless DEM is later acquired for European training tiles.
- **HydroBASINS Level 12 (`76` polygons, `SUB_AREA: 1.7–260.2 km²`, median `141.4 km²`):**
  - Reproject polygons to `EPSG:32645` in memory/derived GeoPackage during Phase 5B.
  - **DO NOT treat watershed boundaries as fire labels or burn-scar masks!** Use strictly for **post-fire zonal impact aggregation**: burned-area fraction per sub-basin, mean/p90 `dNBR`, slope-weighted high-severity exposure, and `NEXT_DOWN` / `ORDER` downstream risk tracing.

---

## 5. Valid Labels vs. Unsupervised Outputs (Task 11)

| Output / Target | Valid Supervised Labels Available? | Dataset & Class Scheme | Can Train Pixel-Level DL? |
| :--- | :---: | :--- | :---: |
| **Mono-temporal burn-scar age / segmentation** | **YES** | `burn2scar` (`0` clear, `2` fresh, `3` old, `7` older; `4/5/255` ignore) | **YES** (S2 L1C TOA) |
| **Bitemporal burn-scar change detection** | **YES** | `FLOGA` (`0` non-burnt, `1` burnt; `2` + sea/cloud ignore) | **YES** (S2 L2A + MODIS; small positive count!) |
| **Binary burnt vs. unburnt (European transfer)** | **YES** | Collapse `burn2scar` `2` (or `2+3`) vs `0`, or `FLOGA` `1` vs `0` — **evaluate L1C/L2A separately!** | **YES** |
| **Similipal 2021/2023 burn severity (CBI / field class)** | **NO** | No field-surveyed CBI/severity plots exist publicly | **NO** (unsupervised `dNBR` bands only!) |
| **Similipal 2021/2023 pixel-level burned-area GT** | **NO** | Only 500 m `MCD64A1` & 2021 `GlobFire` polygons | **NO** (inference & coarse validation only!) |
| **FSI / Bhuvan hotspot points** | **NO (points ≠ masks)** | Thermal anomalies | **NO** (date/location check only!) |
| **HydroBASINS watershed boundaries** | **NO (hydrology ≠ fire)** | Sub-basin polygons | **NO** (zonal impact aggregation only!) |
