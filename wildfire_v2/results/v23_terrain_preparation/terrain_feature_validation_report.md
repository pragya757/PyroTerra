# V2.3 Terrain & HydroBASINS Feature Validation Report

**Validation Status:** **`46 / 46 PASS`** (verified in `wildfire_v2/notebooks/12_v23_terrain_validation.ipynb` and `wildfire_v2/tests/test_v23_terrain.py`)  
**Coverage CSVs:** `dem_coverage_report.csv`, `hydrobasins_coverage_report.csv`  
**Verification JSON:** `v23_verification.json`

---

## 1. Per-Event Alignment & Integrity Checks (All `46` Events)

| Check | Result |
|---|---|
| All `4` files exist per event (`terrain_features.tif`, `watershed_hybas_l12.tif`, `watershed_valid_mask.tif`, `metadata.json`) | **`46 / 46 PASS`** |
| Exact CRS match against event S2 `before` header (`EPSG:4326`) | **`46 / 46 PASS`** |
| Exact `(height, width)` and affine transform match (`max diff < 1e-8`) | **`46 / 46 PASS`** |
| Continuous terrain band order `('elevation', 'slope', 'aspect_sin', 'aspect_cos', 'relative_elevation')`, `float32`, `nodata=-9999.0` | **`46 / 46 PASS`** |
| Consistent nodata propagation across all `5` terrain bands | **`46 / 46 PASS`** |
| Zero `NaN` or `Inf` in valid terrain pixels | **`46 / 46 PASS`** |
| `slope ∈ [0.0, 90.0]` degrees (`observed max = 75.56°`) | **`46 / 46 PASS`** |
| `aspect_sin`, `aspect_cos ∈ [-1.0, 1.0]` | **`46 / 46 PASS`** |
| Categorical `HYBAS_ID` stored as `uint32` (`nodata=0`), NOT normalized | **`46 / 46 PASS`** |
| `watershed_valid_mask` (`uint8`) equals `(HYBAS_ID > 0)` identically | **`46 / 46 PASS`** |
| HydroBASINS overlapping polygon pixels across all `46` events | **`0` px** |
| Locked `test` burned-area masks/labels read | **`False` (`0` reads)** |

---

## 2. Coverage Summary Across All `46` Events

- **DEM Tile Coverage (`dem_valid_pct`):** min = **`84.56%`**, median = **`100.00%`**, max = **`100.00%`**
  - Elevation range (valid pixels across all `46` events): **`[-10.41 m, 2615.80 m]`**; max slope: **`75.56°`**.
  - `6` coastal/island events have `< 99.9%` DEM tile coverage solely where open-ocean 1°×1° tiles have no GLO-30 file:
    - `2019/662350_98`, `2021/893637_821`, `2021/893697_825` (`84.560%` DEM; `7.741%` land basins)
    - `2017/517631_378` (`87.910%` DEM; `17.912%` land basins)
    - `2018/569630_92` (`93.256%` DEM; `6.350%` land basins)
    - `2020/786775_345` (`96.782%` DEM; `54.112%` land basins)
- **HydroBASINS Level 12 Coverage (`watershed_valid_pct`):** min = **`1.765%`**, median = **`28.821%`**, max = **`100.00%`**
  - Lowest `5` (all island/open-sea tiles): `2020/794018_404` (`1.765%`, `4` basins), `2018/569630_92` (`6.350%`, `4` basins), `2019/662350_98` / `2021/893637_821` / `2021/893697_825` (`7.741%`, `6` basins).
- **Locked `test` Events (Header-Only Alignment Verified):**
  - `2019/637342_48` (`sen2_60`, `EPSG:32635` slope CRS, `1631×2154`): `dem_valid = 100.0%`, `land_both_valid = 81.113%`, `98` basins, `elev ∈ [-1.29, 2211.62] m`, `slope_max = 62.49°` — **`PASS`**.
  - `2021/887929_754` (`sen2_20`, `EPSG:32635` slope CRS, `4894×6462`): `dem_valid = 100.0%`, `land_both_valid = 81.103%`, `98` basins, `elev ∈ [-3.76, 2220.56] m`, `slope_max = 68.39°` — **`PASS`**.

---

## 3. Visualizations Produced

- `v23_footprint_audit_map.png` — `46` events across `25` unique footprints & UTM 34N/35N boundary (`24°E`).
- `v23_dem_coverage_map.png` — DEM & HydroBASINS L12 coverage percentages across all `46` events.
- `v23_example_terrain_elevation_slope.png` — Elevation, slope (deg), and `relative_elevation` (`TPI_1km`) for `2019/662850_102`.
- `v23_example_aspect_and_watersheds.png` — `aspect_sin`, cyclic aspect angle, and HydroBASINS L12 borders for `2019/662850_102`.
- `v23_aligned_feature_stack.png` — Zoomed `600×600` S2 20 m aligned 5-band terrain stack + categorical `HYBAS_ID`.

---

## 4. Automated Test Results

- `wildfire_v2/tests/test_v21_pipeline.py`: **`7 / 7 PASS`**
- `wildfire_v2/tests/test_v22_quality_review.py`: **`8 / 8 PASS`**
- `wildfire_v2/tests/test_v23_terrain.py`: **`7 / 7 PASS`** (includes analytic Horn 1981 N/S/E/W plane test!)
- **Combined total:** **`22 / 22 PASS` (`0.516 s`)**
- All `5` protected legacy & V2.2 SHA-256 baseline checksums match verbatim.
