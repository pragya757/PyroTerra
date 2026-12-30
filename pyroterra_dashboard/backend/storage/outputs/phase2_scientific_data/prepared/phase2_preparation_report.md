# PyroTerra — Phase 2 Implementation: Scientific Data Preparation Report

**Date:** 2026-12-29  
**Output directory:** `backend/storage/outputs/phase2_scientific_data/prepared/`  
**Protection verified:** Zero model training, zero architecture/threshold/split edits, zero overwrites of existing datasets or workflows. All **22/22** original Similipal workflow artifact SHA-256 hashes verified **UNCHANGED**. `git diff --stat wildfire_v2/ datasets/ results/` is empty.

---

## Executive Task Status

| Task | Description | Status | Summary |
|---|---|---|---|
| **Task 1** | Sentinel-2 temporal expansion (`8` dates/season) | **Manifest & script READY; Export PENDING GEE Auth** | `4` dates already verified locally; `12` missing low-cloud dates (`≤ 2.22%` cloud, **`~492 MB` core** / **`~3,060 MB` full tile**) cataloged in `s2_temporal_expansion_manifest.csv` + ready script `export_s2_similipal_phase2.py`. Blocked on missing `~/.config/earthengine/credentials`. |
| **Task 2** | Independent references (`GABAM 30 m`, `GlobFire 2023`, `FIRMS VIIRS 375 m`) | **BLOCKED on external credentials / download approval** | Reported exact requirements honestly below — zero substitutions, zero silent large downloads. |
| **Task 3** | `5`-band `20 m` terrain GeoTIFF + HydroBASINS L12 `HYBAS_ID` raster | **COMPLETED & QA PASSED** | `terrain_5band_core_20m.tif` (`41.80 MB`), `watershed_hybas_l12_core_20m.tif` (`0.05 MB`), `watershed_valid_mask_core_20m.tif` (`0.02 MB`), and visually inspected 5-panel QA map (`qa_terrain_and_watershed_20m.png`). |
| **Task 4** | Blinded, stratified manual reference annotation protocol | **COMPLETED (UNLABELED — ZERO synthetic labels)** | `phase2_reference_annotation_protocol.md` + `450`-point blinded, checkerboard-split, `UNLABELED` sampling frames for BOTH `2021` & `2023` (`225` `spatial_cal` / `225` `spatial_eval_holdout`, `90` tagged for `20%` dual review). |
| **Task 5** | Full automated QA & hashes | **PASSED (`22/22` orig hashes intact)** | Exact CRS/transform/shape/resolution alignment verified against both `2021` & `2023` S2 core clips. Recorded in `phase2_quality_assurance.json` & `phase2_prepared_data_inventory.csv`. |

---

## Task 1 — Sentinel-2 L2A Temporal Expansion (`s2_temporal_expansion/`)

- **Verified from `results/phase3_gee_scene_manifest.csv`:**
  - **2021 (`8` dates, `0.00%–0.33%` mean cloud):** `2021-01-17`, `2021-02-01`, **`2021-02-06` (local)**, `2021-02-21`, `2021-03-03`, **`2021-03-28` (local)**, `2021-04-17`, `2021-05-12`.
  - **2023 (`8` dates, `0.00%–2.22%` mean cloud):** `2023-01-12`, **`2023-01-27` (local)**, `2023-02-11`, `2023-02-21`, `2023-03-03`, **`2023-03-13` (local)**, `2023-04-12`, `2023-05-07`.
- **Bands / Format:** `COPERNICUS/S2_SR_HARMONIZED` (L2A), `B2–B8, B8A, B11, B12` (`uint16`, `DN / 10000`, `NoData = 65535`) + `SCL` (`uint8`, `NoData = 0`).
- **Storage requirement:** **`~492 MB`** (12 core-clipped `1660×1667` scenes) vs **`~3,060 MB`** (full `4275×4500` tiles).
- **Exact blocker:** `earthengine-api 1.7.57` is installed, but `~/.config/earthengine/credentials` does **not** exist. Run `earthengine authenticate` locally and confirm whether to export core-clipped (`~492 MB`) or full tiles (`~3.06 GB`) before executing `export_s2_similipal_phase2.py`.

---

## Task 2 — Independent Reference Datasets Status (No Silent Substitutions)

| Dataset | Verified Availability & Source | Exact Requirement / Blocker | Status |
|---|---|---|---|
| **NASA FIRMS `VIIRS 375 m` (`VNP14IMGTDL`)** | Global `2012–present`, NASA Open Data (`https://firms.modaps.eosdis.nasa.gov/`) | **`FIRMS_MAP_KEY` environment variable not set**; expected Similipal bbox CSV size `< 5 MB` | **PENDING CREDENTIAL** |
| **GlobFire 2023 (`CC BY 4.0`)** | JRC GWIS Data Downloads (`https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads`, *Globfire 2023* GeoPackage) | **`~165 MB` global GeoPackage**; outbound HTTPS blocked in sandbox — awaiting download approval / manual download | **PENDING APPROVAL** |
| **GABAM `30 m` (2021 & 2023)** | Extended Landsat-derived annual maps (`1985–2024` excl. select 1980s–90s years) on Zenodo & GEE Community Catalog (`projects/sat-io/open-datasets/GABAM`) | **Multi-GB global annual archives** on Zenodo (or GEE auth for tile-only export via `projects/sat-io/open-datasets/GABAM`) — awaiting approval | **PENDING APPROVAL** |

*(Reminder: `MCD64A1 500 m`, `GlobFire 2021`, and `FIRMS` points are strictly contextual/event-level/timing references — never `20 m` pixel-level ground truth.)*

---

## Task 3 — Prepared Terrain & HydroBASINS L12 Rasters (`terrain_watershed/`)

Exact parity with `wildfire_v2/preprocessing/v23_terrain_pipeline.py` (Horn 1981 3×3 downslope aspect + masked `67×67` = `990 m` radius TPI computed on the **FULL `2850×3000` `30 m` DEM before clipping**, then bilinear-resampled to `20 m` `EPSG:32645`, snapped pixel-for-pixel to `1660 × 1667` Similipal S2 core grid; **zero aspect re-normalization**, matching V2.3 exactly):

| Prepared Raster | Shape / Res / CRS | Dtype / NoData | Size (MB) | Alignment vs S2 `20 m` | Key Verified Stats |
|---|---|---|---:|---|---|
| `terrain_5band_core_20m.tif` | `1660×1667` / `20 m` / `EPSG:32645` | `float32` / `-9999.0` (`0.0%` NoData) | `41.804` | **EXACT MATCH** | `elev`: `114.5..1155.5 m` (mean `746.5`, std `191.7`); `slope`: `0.14..63.62°` (mean `12.75°`, std `7.23°`); `aspect_sin`: `[-1, 1]` (mean `0.010`); `aspect_cos`: `[-1, 1]` (mean `0.053`); `TPI`: `-271.2..279.2 m` (mean `0.85`, std `47.89`) |
| `watershed_hybas_l12_core_20m.tif` | `1660×1667` / `20 m` / `EPSG:32645` | `uint32` / `0` (`0.0%` NoData) | `0.053` | **EXACT MATCH** | **`13` unique basins** in core (`100.0000%` valid, **`overlap_px = 0`**; categorical — NEVER normalize) |
| `watershed_valid_mask_core_20m.tif` | `1660×1667` / `20 m` / `EPSG:32645` | `uint8` / none | `0.015` | **EXACT MATCH** | `100.0000%` valid (`1`) |

- **Parity vs GEE DEM (`slope > 2°`, `n = 5,935,964`):** `slope r = 0.99295`, `aspect_sin r = 0.98289`, `aspect_cos r = 0.98427`.
- **Aspect vector norm post-bilinear:** `mean = 0.96055`, `p5 = 0.80513`, `min = 0.00028` (documented cleanly; matches V2.3 California behavior).
- **Notable empirical discovery:** Inside the forested Similipal **core plateau**, mean elevation (`746.5 m`) and mean slope (`12.75°`) are **much closer to CaBuAr (`916.2 m / 13.71°`)** than the full `85.5 × 90.0 km` tile (`362.2 m / 7.0°`)!
- **Visual QA:** `qa_terrain_and_watershed_20m.png` (`2.533 MB`) inspected — zero edge artifacts, crisp ridge/valley TPI, clean basin divides.
- *Unlocks (for Phase 3 wiring — NOT yet wired into UI/registry):* `A2`, `A3`, `A4`, `A5`, and `A7` now have valid, aligned `20 m` local terrain & watershed rasters ready on disk!

---

## Task 4 — Blinded Reference Sample Frames (`reference_annotation/`)

- Protocol: `phase2_reference_annotation_protocol.md`
- **`blinded_sample_frame_2021_UNLABELED.csv` / `.geojson`:** `450` points (`225` `spatial_cal`, `225` `spatial_eval_holdout`, `90` tagged `dual_review_subset = True`), **`0` labels filled**, **`model_predictions_used = false`**.
- **`blinded_sample_frame_2023_UNLABELED.csv` / `.geojson`:** `450` points (`225` `spatial_cal`, `225` `spatial_eval_holdout`, `90` tagged `dual_review_subset = True`), **`0` labels filled**, **`model_predictions_used = false`**.
- **Important:** Do **NOT** claim independent validation accuracy until human interpreters complete these blinded labels (plus dual-reviewer Cohen's κ on the `20%` QA subset).

---

## Deliverables Index
- `phase2_preparation_report.md` (this file)
- `phase2_prepared_data_inventory.csv` (`14` prepared files with SHA-256 hashes)
- `phase2_quality_assurance.json` (full machine-readable QA verification)
- `phase2_reference_annotation_protocol.md`
- `terrain_watershed/` (`terrain_5band_core_20m.tif`, `watershed_hybas_l12_core_20m.tif`, `watershed_valid_mask_core_20m.tif`, `qa_terrain_and_watershed_20m.png`, `terrain_watershed_meta.json`)
- `s2_temporal_expansion/` (`s2_temporal_expansion_manifest.csv`, `export_s2_similipal_phase2.py`)
- `reference_annotation/` (`blinded_sample_frame_2021_UNLABELED.{csv,geojson}`, `blinded_sample_frame_2023_UNLABELED.{csv,geojson}`, `sample_frame_summary.json`)
