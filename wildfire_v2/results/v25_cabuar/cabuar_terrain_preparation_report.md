# CaBuAr Terrain & HydroBASINS Preparation Report (V2.5A)

**Sources (Reusing V2.3 Methodology):**
- **DEM:** `COPERNICUS/DEM/GLO30_2024_1` (`30 m` native, EGM2008 vertical datum)
- **Watersheds:** `WWF/HydroSHEDS/v1/Basins/hybas_12` (`2,827` polygons covering verified CaBuAr patch footprints; `9.44 MB` GeoJSON)

## Important Technical Note — North America `HYBAS_ID` `int64` Storage

Unlike Europe (`212...`) and Asia (`412...`), California `HydroBASINS Level 12` IDs (`7120012740–7121140100`) exceed `uint32` max (`4,294,967,295`). `cabuar_pipeline.py` therefore rasterizes local integer codes in memory and restores exact lossless **`int64` `HYBAS_ID` GeoTIFFs** (`nodata=0`, **never normalized**).

## Feature Stack & Alignment (`600 / 602` Verified Patches)

- **Continuous terrain stack (`terrain_features.tif`, `5` bands, `float32`, `nodata=-9999.0`):**
  1. `elevation` (m, EGM2008)
  2. `slope` (degrees, Horn 1981 `3×3` on metric UTM `30 m` grid with `1,200 m` buffer)
  3. `aspect_sin` (`[-1, 1]`, flat → `0.0`)
  4. `aspect_cos` (`[-1, 1]`, flat → `1.0`)
  5. `relative_elevation` (m, `TPI_1km` = `elev_30m - masked 67×67 box mean, radius 990 m`, `float64` summed-area table)
- **Alignment:** Bilinearly resampled from native `30 m` metric UTM onto each patch's exact `512 × 512` `20 m` UTM grid (`EPSG:32610` or `EPSG:32611`). **Resampling does NOT create genuine `20 m` terrain resolution.**
- **Watersheds (separate):** `watershed_hybas_l12.tif` (`int64`, exact UTM polygon center-in-pixel rasterization) + `watershed_valid_mask.tif` (`uint8`).
- **Missing / imagery-only (`2` patches):** `ee31cbad..._1` and `ee31cbad..._13` marked `terrain_available=False` (no guessed coordinates).

## Coverage Summary (`600` Terrain-Ready Patches)

- **`dem_valid_pct`:** min = **`100.00%`**, median = **`100.00%`**, max = **`100.00%`**
- **`watershed_valid_pct`:** min = **`0.462%`** (coastal patch), median = **`100.00%`**, max = **`100.00%`**
- Per-patch summary saved in `cabuar_terrain_coverage.csv`; visual QA in `cabuar_terrain_aligned_qa.png`.
