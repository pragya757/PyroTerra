# PyroTerra — Phase 2 Scientific Data Improvement Report

**Date:** 2026-12-29  
**Study Area:** Similipal Forest, Odisha, India (`2021` & `2023` fire seasons — kept strictly separate)  
**Mode:** Audit, literature/source assessment & reproducible preparation planning (**zero** modifications to existing datasets, checkpoints, models, thresholds, splits, or workflows; **zero** large downloads executed)

**Deliverables generated under `backend/storage/outputs/phase2_scientific_data/`:**
- `phase2a_scientific_data_inventory.md` + `phase2a_data_inventory.csv` + `phase2a_data_inventory.json`
- `phase2b_burned_area_reference_assessment.md`
- `phase2c_severity_and_vegetation_data.md`
- `phase2d_data_harmonisation_plan.md` + `phase2d_preparation_config.json`
- `phase2_scientific_data_improvement_report.md` (this file)

---

## 1. Existing Verified Data vs. Gaps (Evidence Classification)

| Category | Datasets |
|---|---|
| **Verified existing local data** | `49` Similipal GEE files (`EPSG:32645`, snapped `(390000, 2371500, 475500, 2461500)`): `2021` & `2023` S2 L2A (`20 m`, `2` dates/season, no PB `+1000` offset), L8/9 C2 L2 (`30 m`), MODIS `MOD09GA` (`500 m`), `MCD64A1` v6.1 (`2021-02/03`, `2023-02/03`), `GlobFire 2021` (`137` polys, `2021-02-09..03-13`, `553.82 km²`), `COPERNICUS/DEM/GLO30_2024_1` (`30 m`, `4/5` bands, exact Horn 1981 downslope aspect), `HydroBASINS L12` (`76` valid polygons, `100%` core bbox coverage), `18` pre-derived GEE index files, `1,410` Phase-5 NPZ patches (`~4.21 GB`), and `results/phase3_gee_scene_manifest.csv` (`563` candidate GEE scenes). |
| **Data that can be prepared locally (zero downloads)** | (1) `5`-band `20 m` Similipal terrain GeoTIFF (compute `relative_elevation` TPI `r=33 px=990 m` on full `2850×3000` DEM, bilinear resample to `20 m`, `~55 MB` core); (2) Rasterized HydroBASINS L12 `HYBAS_ID` (`uint32`/`int64`) + `watershed_valid_mask` (`20 m`); (3) Blinded manual stratified validation sampling frame (requires human interpreter review — zero fabricated labels!). |
| **Newly discovered / externally acquirable data** | (1) **12 additional low-cloud S2 L2A scenes** (`6` for 2021 + `6` for 2023, `≤ 2.2%` cloud; `~0.5 GB` core / `~3.0 GB` full tile); (2) **NASA FIRMS** `VIIRS 375 m` (`VNP14IMGTDL`) + MODIS `1 km` CSVs (`< 5 MB`, NASA Open Data); (3) **GlobFire 2023** (`CC BY 4.0`, GWIS); (4) **Global Fire Atlas** (`500 m`, `CC BY 4.0`, `2002–2024/2025`); (5) **ESA `FireCCIS311`** (`300 m`, `2019–2024`, `CC BY`) & **`VNP64A1 v2`** (`500 m`, NASA Open Data); (6) **`GABAM 30 m`** (Landsat, check 2021 Similipal tile quality); (7) **`2021` L8 pre-fire gap-fill mosaic** & **`2023` MODIS wider clear-sky composite**. |
| **Data that remains unavailable** | **No Copernicus EMS Rapid Mapping activation** for Similipal 2021/2023; **no open pixel-perfect `≤ 20 m` Similipal burned-area reference mask** (`FireCCISFD20` is Africa 2019 only; `FireCCIS2` global 2021/2023 India tile unconfirmed); **no open field CBI/GeoCBI burn-severity plots** for Indian dry deciduous Sal forests; **no Landsat `ST_B10` thermal band** locally; **no official Similipal Tiger Reserve / Biosphere Reserve boundary polygon** locally. |

---

## 2. Top Data Quality Problems Identified

1. **`l8_pre_sr_30m.tif` (2021) has `45.17%` missing/NoData swath gap** (propagating `45.43%` NoData to `l8_dnbr_30m.tif`).
2. **`modis_post_qa_500m.tif` (2023) masks `40.95%`** of the tile; **`modis_pre_qa_500m.tif` (2021) masks `28.67%`**.
3. **Only 2 optical dates per season** (`2021-02-06 → 2021-03-28`, `2023-01-27 → 2023-03-13`) — zero during-fire, late-post, or multi-year recovery coverage.
4. **Dry-season deciduous phenology confounding:** Feb–Apr *Shorea robusta* (Sal) leaf-drop overlaps fire season, so uncalibrated USGS `dNBR` breakpoints can inflate Low-severity area.
5. **Cross-region terrain domain shift:** CaBuAr training mean elevation/slope (`916.2 m / 13.7°`) substantially exceeds Similipal (`362.2 m / 7.0°`).
6. **Sub-canopy understory fire omission:** Coarse `500 m` `MCD64A1` detects only `0.87%` of the 2023 tile (`03/2023`) vs `4.17%` in 2021 (`03/2021`).

---

## 3. Recommended Datasets per Research Experiment

| Experiment / Task | Recommended Datasets | Evaluation / Validation Rule |
|---|---|---|
| **Zero-shot burned-area detection (`MTU-Net, A1, A6, A2, A3, A4, A5, A7`)** | Existing `20 m` S2 L2A + **locally prepared `5`-band `20 m` terrain & `HYBAS_ID`** (for A2–A5, A7) | Compare side-by-side at frozen `τ*` **and** `τ = 0.50`; validate with **blinded manual S2/L8/VIIRS stratified reference sample** (not `MCD64A1`!) |
| **Event-level fire timing & perimeter context** | Local `GlobFire 2021` + external `GlobFire 2023` + **`NASA FIRMS VIIRS 375 m`** + `Global Fire Atlas` | Event detection rate & active-fire temporal/spatial containment (`375 m` buffer), NOT pixel F1 |
| **Coarse-grid inter-product comparison** | Local `MCD64A1 500 m` + optional `VNP64A1 500 m` + `FireCCIS311 300 m` | Aggregate `20 m` predictions **UP** to `300/500 m` fraction burned |
| **Spectral burn-severity assessment (M3)** | `S2 20 m` + `L8/9 30 m` (gap-filled 2021 pre) + `MODIS 500 m` + unburned control pixels | **Spectral surface-change only** + cross-sensor consistency (`r = 0.9788` in 2023!) + phenology offset; **no CBI claims** |
| **Post-fire vegetation monitoring (M2)** | Expanded **`8`-date/season S2 L2A** (`2021` & `2023` strictly separate!) + `MODIS` phenology baseline | Label as **spectral greenness trend**, never complete ecological recovery |

---

## 4. Prioritised Action Plan for Phase 3 (Awaiting Approval Before Any Downloads/Changes)

1. **Priority 1 — Local zero-download preparation (`~55 MB`):** Build `datasets/similipal_harmonized_v1/` with the `5`-band `20 m` terrain GeoTIFF (full-tile TPI `r = 990 m` → bilinear `20 m`) and rasterized HydroBASINS L12 `HYBAS_ID` (`uint32`/`int64`) + `watershed_valid_mask`. Unlocks `A2, A3, A4, A5, A7` for Phase 3 model integration.
2. **Priority 2 — Small high-impact external downloads (`< 10 MB`):** Download **NASA FIRMS `VIIRS 375 m` + MODIS `1 km` CSVs** (2021 & 2023 Similipal bbox) and **GlobFire 2023** (`CC BY 4.0`).
3. **Priority 3 — Independent blinded validation sample (no fabrication):** Create a `400–600`-point stratified manual interpretation package per season using S2 RGB/SWIR/NIR + L8/9 + FIRMS timing (**models hidden**), dual-label `20%` for Cohen's κ.
4. **Priority 4 — Time-series expansion (`~0.5 GB` core-clipped, approval required):** Export the `6` missing low-cloud S2 L2A dates per season (`2021` & `2023`) plus `1` gap-filled `2021` L8 pre-fire mosaic from GEE.
5. **Priority 5 — Optional medium/coarse cross-check (`~50–200 MB`):** Acquire `GABAM 30 m` (2021 check), `VNP64A1 v2 500 m`, and `FireCCIS311 300 m`.
6. **Priority 6 — Long-term field validation (external collaboration):** Seek `30–60` modified CBI/GeoCBI plots in Similipal/Sal forest to calibrate local `dNBR` breakpoints and enable supervised Similipal model fine-tuning.

---

## 5. Remaining Scientific Limitations & Sources

- **Limitations:** Zero local field CBI; zero open `≤ 20 m` Similipal burn mask; zero Similipal-trained model weights; Sal leaf-drop phenology confounding; cross-biome elevation/slope shift (`California → Odisha`); no thermal `ST_B10` LST; `2`-date seasonal snapshot until Priority 4 executes.
- **Primary Sources & Licenses:**
  - ESA FireCCI (`FireCCI51`, `FireCCIS311`, `FireCCISFD20`, `FireCCIS2`): https://climate.esa.int/en/projects/fire/ (`CC BY`)
  - NASA LP DAAC (`MCD64A1`, `VNP64A1`, `HLSL30`): https://lpdaac.usgs.gov/ (NASA Open Data)
  - NASA FIRMS (`VNP14IMGTDL`, MODIS): https://firms.modaps.eosdis.nasa.gov/ (NASA Open Data)
  - JRC GWIS GlobFire v2: https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads (`CC BY 4.0`)
  - Global Fire Atlas: https://daac.ornl.gov/ (`CC BY 4.0`)
  - GABAM: https://gee-community-catalog.org/projects/gabam/ (Open)
  - Forest Survey of India / ISRO Bhuvan: https://fsiforestfire.gov.in/, https://bhuvan.nrsc.gov.in/
  - Literature: Guria et al. (2024) *Remote Sensing Applications: Society and Environment*; Guria et al. (2025) *Environmental Science and Pollution Research*.
