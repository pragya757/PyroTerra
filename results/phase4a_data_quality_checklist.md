# Phase 4A: Data Quality & Validation Checklist (Pre-Export)

**Applies to:** Phase 4B planned Similipal exports (`phase4a_export_manifest.csv`, 23 items, **~1.75 GB compressed / ~3.19 GB uncompressed**).

## 1. Pre-Export Checks (Before Starting Any GEE Export)
- [ ] **No Phase 1/2/3 overwrites:** Export destinations point exclusively to a new folder (e.g., `wildfire_project/datasets/similipal_gee/`).
- [ ] **Exact project ID:** Uses `sonic-platform-458519-a6` (no new GCP project created).
- [ ] **Deprecated assets replaced:** Uses `COPERNICUS/DEM/GLO30_2024_1` (NOT deprecated `GLO30`) and `hybas_12` (NOT missing `hybas_08`).
- [ ] **Strict pre-fire integrity:** Verify `2021-02-06` (S2) & `2021-02-02`/`2021-01-26` (L8) precede `DOY 40 = 2021-02-09`; verify `2023-01-27` (S2) & `2023-01-23`/`24` (L8/9) precede `DOY 36 = 2023-02-05`.
- [ ] **Invalid geometry filter:** Sanitize/exclude the **3 invalid geometries** inside `GlobFire 2021` before exporting/calculating areas.
- [ ] **Disk & Drive quota check:** Confirm target storage (Drive or local) has **≥10 GB free** (local disk had **~84 GB free** in Phase 1).

## 2. Post-Export Raster Integrity Checks (Immediately After Download)
- [ ] **File count & readability:** All **23 manifest items** exist, non-zero byte size, open cleanly in `rasterio` / `geopandas` with **0 corruption**.
- [ ] **CRS & transform:** Every raster matches **`EPSG:32645`**, exact bbox `[85.95, 21.45, 86.75, 22.25]`, and native export pixel size (`20 m` S2, `30 m` L8/9 & DEM, `500 m` MODIS & `MCD64A1`).
- [ ] **Band names & order:** Confirm explicit band names are preserved (avoid Phase 1 `FLOGA` index-mismatch traps!).
- [ ] **Scale & reflectance range:** S2 SR (`~0.0–1.0`, outliers >1.0 flagged), Landsat SR (`~0.0–1.0`, negative fill checked), MODIS SR (`~−0.01–1.0`), `NDVI`/`NBR` strictly within **`[−1.0, +1.0]`**, `dNBR` finite and realistic (`~−1.0` to `+1.5`).
- [ ] **Nodata & NaN/Inf audit:** Count nodata/masked/NaN pixels separately per band and per event; confirm no sensor frame seam drops Similipal core burn zones.
- [ ] **Cloud/shadow QA verification:** Visually inspect `SCL` (S2), `QA_PIXEL` (L8/9), and `state_1km` (MODIS) overlays over Similipal core to verify smoke plumes are not mislabelled as unburned or clear.

## 3. Terrain & Watershed Alignment Checks
- [ ] **Metric slope calculation:** Verify `slope` (degrees) was computed in **`EPSG:32645` (meters)**, **NOT** `EPSG:4326` (degrees).
- [ ] **Elevation sanity:** Compare against Phase 3 check (`14.0 – 1,182.3 m`, mean `~369.2 m`).
- [ ] **HydroBASINS Level 12:** Confirm **76 polygons** with valid `HYBAS_ID`, zero self-intersections, and clean overlap with `EPSG:32645` burn rasters.

## 4. Scientific Integrity & Label-Separation Checklist
- [ ] **Label separation:** Never merge `FSI hotspots` (points), `GlobFire`/`MCD64A1` (500 m), and `dNBR` thresholds into a single "ground-truth" mask.
- [ ] **No circular supervision:** Never train a model on `dNBR`-derived masks built from the same NIR/SWIR bands and call it independent evaluation.
- [ ] **Resolution honesty:** Document native GSD (`20 m` S2, `30 m` L8/9 & DEM, `500 m` MODIS & HydroBASINS) in every figure, table, and thesis claim.
- [ ] **L1C vs. L2A separation:** Keep Phase 1 `burn2scar` (**L1C TOA**) separate from Phase 4 Similipal **S2 L2A (BOA)** unless cross-level normalization/correction is explicitly performed.
- [ ] **Indian generalization claim guardrail:** State explicitly that pixel-level Indian generalization requires **independent field/expert-mapped Indian polygons** (not available in public GEE/FSI/Bhuvan catalogs).
