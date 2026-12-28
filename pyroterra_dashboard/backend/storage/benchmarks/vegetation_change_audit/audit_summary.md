# PyroTerra Module 2 — Independent Scientific Verification Audit Summary

**Scope:** Read-only independent verification of Module 2 (`Multi-Temporal Vegetation Change Analysis`) inside `wildfire_project/pyroterra_dashboard/`. Zero imports from `app.vegetation_change_service`; zero edits to original datasets, checkpoints, NB27–NB30, or Module 1 results.

## 1. Headline Verdicts

| Component | Status | Evidence |
|---|---|---|
| **NDVI, NDMI, NBR formulas** | **PASS** | `54 / 54` full-raster comparisons vs persisted GeoTIFFs: **`max_abs_err = 0.0`**, `mask_mismatch_px = 0`, `val_mismatch_gt_1e5 = 0` |
| **dNDVI, dNDMI, dNBR sign conventions** | **PASS** | `dNDVI = post − pre`, `dNDMI = post − pre`, `dNBR = pre − post` verified exact across all 4 persisted runs |
| **Change-class raster (`change_class.tif`)** | **PASS** | `24 / 24` class/NoData pixel counts matched exactly (`<= -0.25`, `(-0.25,-0.10]`, `(-0.10,+0.10)`, `[+0.10,+0.25)`, `>= +0.25`) |
| **Spatial alignment (CRS/shape/transform)** | **PASS** | Exact match to source grids & clip windows for MODIS (`180×171`), CaBuAr `val` (`512×512`), Landsat (`1107×1111`), Sentinel-2 (`1660×1667`) |
| **Sentinel-2 `SCL` cloud mask** | **PASS** | Excludes `{0, 1, 3, 8, 9, 10, 11}`; class `2` (dark area/topo shadow) retained & documented |
| **Landsat `QA_PIXEL` mask** | **WARNING** *(Defect fixed in Phase 2)* | Excluded bits `0–4`, omitted **bit 5 (`snow`)** (`0` px affected in tropical Similipal, but unsafe for snowy scenes) |
| **MODIS `state_1km` mask** | **FAIL** *(Defect fixed in Phase 2)* | Omitted **bit 10 (`internal_cloud`)**, **bit 12 (`snow`)**, and **bit 13 (`adj_cloud`)** — missed `368` internal-cloud pixels across 4 Similipal dates (`8 / 116 / 235 / 9`) |
| **Similipal 2021–2023 temporal labeling** | **FAIL** *(Defect fixed in Phase 2)* | `2023-03-13` (post-fire of the **2023** fire!) was labeled `"long_term_post_fire"` relative to `2021-02-06`; recovery extrapolation mixed two separate fire events |
| **CaBuAr `val` QA transparency** | **WARNING (Expected)** | No QA band available; warning emitted explicitly |

## 2. Similipal Sentinel-2 Disaggregated Temporal Comparisons (Core Clip, Common 4-Date Valid Mask)

| Comparison | Dates | Mean `dNDVI` | Mean `dNDMI` | Mean `dNBR` | Scientific Meaning |
|---|---|---:|---:|---:|---|
| **A. Immediate 2021 fire** | `2021-02-06 → 2021-03-28` | `-0.1233` | `-0.0823` | `+0.1362` | Immediate 50-day 2021 fire-season change |
| **B. Winter-to-winter (2 yr)** | `2021-02-06 → 2023-01-27` | `+0.0086` | `+0.0105` | `-0.0217` | Pre-2023 winter baseline already ≈ Feb 2021 |
| **C. Conflated (2021 pre → 2023 post)** | `2021-02-06 → 2023-03-13` | `-0.1300` | `-0.1046` | `+0.1613` | **Conflates 2021 fire + 2-yr change + 2023 fire** |
| **D1. Post-2021 → Pre-2023** | `2021-03-28 → 2023-01-27` | `+0.1319` | `+0.0928` | `-0.1580` | Greenness rebound + seasonal difference |
| **D2. Immediate 2023 fire** | `2023-01-27 → 2023-03-13` | `-0.1386` | `-0.1152` | `+0.1830` | Separate 45-day 2023 fire-season change |

## 3. Conclusion

The **spectral math, sign conventions, NoData masking, change classification, and spatial alignment are 100% mathematically sound** (`0.0` max error across all 54 full-raster comparisons). However, **two real defects required correction before research use**: (1) MODIS `state_1km` bit 10/12 (+ Landsat bit 5 snow) QA omissions, and (2) multi-fire conflation in Similipal 2021–2023 temporal/recovery labels. After applying the Phase 2 fixes, Module 2 is **READY for controlled exploratory/research use** with documented cross-sensor and spectral-vs-ecological caveats.
