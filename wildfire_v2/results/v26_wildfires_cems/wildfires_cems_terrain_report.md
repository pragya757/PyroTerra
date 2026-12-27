# Wildfires-CEMS Terrain & HydroBASINS Report (PyroTerra V2.6A)

**DEM Source:** `COPERNICUS/DEM/GLO30_2024_1` (`30.0 m` native resolution, EGM2008)  
**Watershed Source:** `WWF/HydroSHEDS/v1/Basins/hybas_12` (HydroBASINS Level 12)  
**Pipeline:** Reuses `_compute_local_terrain_bands` & `choose_utm_crs` verbatim from `wildfire_v2/preprocessing/v23_terrain_pipeline.py`  
**Terrain Norm Config:** `wildfire_v2/configs/wildfires_cems_terrain_norm_stats.json`

## 1. Execution & Coverage Summary

- **AOIs processed:** **`244 / 244`** unique AOIs (`ok = 244`, `fail = 0`, `341.07 s`).  
  *(Note: `2` of the `246` total AOIs held only the excluded `del_nonbinary` train scenes `EMSR306_AOI01_01` and `EMSR571_AOI02_01`.)*
- **Usable scenes aligned:** **`431 / 431` (`100.0%`)**.
- **DEM valid coverage:** Median **`100.0%`**.
- **HydroBASINS Level 12 valid coverage:** Median **`100.0%`** (up to `16` distinct basins per scene).
- **Physical range across all `431` scenes:**
  - `elevation`: **`[-8.53, 3,574.78] m`**
  - `slope`: **`[0.00, 77.77]°`** (Horn 1981 `3×3`, computed in local metric UTM — **never** in `EPSG:4326` degrees!)
  - `aspect_sin`, `aspect_cos`: **`100%` within `[-1.0, 1.0]`** (`aspect_all_in_unit_range = True`).
  - `relative_elevation`: masked `990 m` radius TPI via float64 summed-area table.

## 2. Categorical Integrity & Resampling Honesty

- **Continuous terrain stack (`terrain_features.tif`):** `5` bands `float32`, `nodata = -9999.0`, bilinear-reprojected from buffered local metric UTM `30 m` grid onto each scene's exact `EPSG:4326` `~10 m` grid.  
  *Resolution note:* Bilinear resampling does **not** increase native DEM resolution — physical terrain detail remains `30 m`.
- **Watershed IDs (`watershed_hybas_l12.tif`):** Rasterized losslessly as **native categorical `int64` GeoTIFF** (`nodata = 0`) using shifted local `int32` rasterization + `int64` lookup-table restoration so global `HYBAS_ID` values outside `uint32` never overflow. **Never normalized or treated as continuous floats.**
- **Watershed validity mask (`watershed_valid_mask.tif`):** Binary `uint8` (`0`/`1`).
- **Context-only rule:** HydroBASINS boundaries provide hydrological context only — never treated as fire perimeters or damage labels.

## 3. Train-Only Land-Only Terrain Normalization Statistics

Computed in `float64` strictly across **`279` usable `train` scenes** (`464,782,539` land pixels where `DEM` valid & `watershed_valid_mask == 1`, **`0` `val`/`test` pixels**, **`HYBAS_ID` excluded**):

| Terrain Band | Mean | Std | Observed Min | Observed Max |
|---|---:|---:|---:|---:|
| `elevation` (m) | `492.420976` | `435.603371` | `-2.3375` | `3574.7788` |
| `slope` (deg) | `11.412192` | `9.426164` | `0.0000` | `77.7698` |
| `aspect_sin` | `-0.009883` | `0.659409` | `-1.0000` | `1.0000` |
| `aspect_cos` | `0.005568` | `0.680956` | `-1.0000` | `1.0000` |
| `relative_elevation` (m) | `0.102182` | `45.178742` | `-426.1845` | `595.1367` |

*(In `WildfiresCEMSDataset`, `scale_aspect_trig=False` by default so `aspect_sin`/`aspect_cos` remain in their natural `[-1, 1]` range.)*

## 4. Storage Usage

- `wildfire_v2/data/processed/wildfires_cems/` (`terrain_raw_30m/` + `terrain_aligned/` + `metadata/`): **`~12 GiB`**.
- `wildfire_v2/data/raw/wildfires_cems/` (`archives/` + `extracted/`): **`~37 GiB`**.
- Remaining free disk space: **`100 GiB`**.
