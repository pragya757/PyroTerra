# Phase 2 Data Source Report: Additional Geospatial & Satellite Data Acquisition

**Date:** 2026-12-20
**Status:** **Inspection & Planning Only — No Phase 2 datasets downloaded yet.** Phase 1 data (`burn2scar` 300 fires / `FLOGA` 16 events) remains untouched; no model training has started.
**Prepared Template Script:** [phase2_gee_workflow_template.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase2_gee_workflow_template.py) *(dry-run only; `EXECUTE_EXPORTS = False`)*

> [!IMPORTANT]
> **Methodological Integrity Guardrails:**
> - **Keep label types strictly separate:** (1) **Active fire hotspot detections** (thermal points) ≠ (2) **Vector fire perimeters** (500 m MODIS-derived polygons) ≠ (3) **Pixel-level burned-area labels** (high-resolution validated masks).
> - **Indian geographic generalization is NOT established** until evaluated against **independent Indian reference labels** (not European `burn2scar`/`FLOGA` masks, and not unvalidated circular dNBR thresholds).
> - **Native resolution honesty:** Never upsample MODIS (500 m) or HydroBASINS (derived from ~500 m SRTM) and present them as native 10–30 m detail.

---

## 1. Master Comparison of Phase 2 Sources

| Source | Official Link / Asset ID | Coverage (Spatial & Temporal) | Native Resolution | Data / Label Type | Access / Auth | License | Recommended Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GWIS Burned Area CSV** | [gwis.jrc.ec.europa.eu/apps/country.profile/downloads](https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads) (`MCD64A1_burned_area_full_dataset_2002_2025.zip`) | Global incl. **India (GADM L0) & Odisha (GADM L1)**; **2002–2025** | Tabular (aggregated from 500 m MCD64A1) | Monthly burned area (ha) by land-cover class | Open direct download (no login) | **CC BY 4.0** (EU JRC GWIS / NASA) | Regional trend statistics & seasonal context (`11.8 MB`) |
| **GWIS GlobFire Perimeters** | [Downloads](https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads) (`Globfire YYYY.gpkg`) **or GEE:** `JRC/GWIS/GlobFire/v2/FinalPerimeters` | Global incl. **India / Odisha / Similipal**; **2002–2025** | Derived from **500 m** MODIS `MCD64A1` | **Vector fire perimeters** (`Id`, `IDate`/`initial_date`, `FDate`/`final_date`, geometry) | Open download (or free GEE account to filter Odisha server-side!) | **CC BY 4.0** | Coarse event-date discovery & 500 m cross-check (**NOT** 10–30 m GT!) |
| **FSI Forest Fire Alerts (`Van Agni`)** | [fsiforestfire.gov.in](https://fsiforestfire.gov.in/) | **All India**, beat-level admin hierarchy (incl. **Mayurbhanj / Similipal**); ongoing NRT + archive | **1 km** (MODIS) & **375 m** (SNPP-VIIRS) | **Active fire hotspot points** (thermal anomalies) — CSV/KML/WMS | Web portal / registration for alerts; no bulk API ML archive | Govt. of India / MoEFCC public portal (credit FSI/NRSC) | Confirm active fire dates & locations (**NOT** burned-area masks!) |
| **ISRO Bhuvan** | [bhuvan.nrsc.gov.in](https://bhuvan.nrsc.gov.in/) (Disaster Services & NOEDA) | **All India**; archive + NRT | MODIS/VIIRS points; **5 km × 5 km** regime grid; LISS-III **23.5 m**, AWiFS **56 m** | **Active fire points** (WMS), coarse fire-regime grids, Indian sensor imagery *(no standardized ML burn masks)* | Free **CAS/SSO login** required for downloads | NRSC/ISRO Open Data policy (academic/research use in India, attribution) | Supplemental active fire context & optional Indian-sensor comparison |
| **GEE Sentinel-2 L2A** | `COPERNICUS/S2_SR_HARMONIZED` | Global incl. **Odisha / Similipal**; **2017–present** | **10 m / 20 m** (optical) | Satellite **surface reflectance** (`×0.0001`), `SCL` cloud/QA | Free **GEE account + Cloud Project ID** | Copernicus Open Access (free, attribution) | Primary high-res pre/post test imagery for Similipal |
| **GEE Landsat 8/9 C2 L2** | `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2` | Global incl. **Odisha / Similipal**; L8 **2013–**, L9 **2021–** | **30 m** (optical), 100 m (thermal resampled to 30 m) | Satellite **surface reflectance** (`×0.0000275 − 0.2`), `QA_PIXEL` | Free **GEE account + Cloud Project ID** | **Public Domain** (USGS/NASA) | Closes the **Landsat 8/9 gap** for comparative thesis! |
| **GEE MODIS SR & BA** | `MODIS/061/MOD09GA`, `MODIS/061/MCD64A1` | Global incl. **Odisha / Similipal**; **2000/2001–present** | **500 m** daily (`MOD09GA`) / monthly (`MCD64A1`) | SR (`×0.0001`, `state_1km` QC) / automated `BurnDate` | Free **GEE account + Cloud Project ID** | **CC BY 4.0** (NASA LP DAAC) | Coarse-scale sensor comparison & event cross-check |
| **Copernicus DEM GLO-30** | `COPERNICUS/DEM/GLO30` *(also AWS S3 / OpenTopography)* | Global; static DSM (~2011–2015 TanDEM-X) | **~30 m** (1 arc-sec; **EGM2008** vertical datum) | Continuous **elevation** → derive slope & aspect | Free GEE account (or open AWS GeoTIFFs) | **Free & open** (Copernicus / DLR–Airbus; attribution) | **Preferred** terrain input (elevation, slope, aspect) |
| **SRTM GL1 v003** | `USGS/SRTMGL1_003` | 60°N–56°S (covers Odisha); static 2000 | **~30 m** (1 arc-sec; **EGM96** vertical datum) | Continuous **elevation** (void-filled DSM) | Free GEE account / USGS | **Public Domain** (NASA/USGS) | Backup / cross-check DEM |
| **HydroSHEDS / HydroBASINS** | `WWF/HydroSHEDS/v1/Basins/hybas_12` *(levels 1–12)*, `15ACC`, `03CONDEM` | Global; derived from SRTM | **15 arc-sec (~500 m)** (HydroBASINS); **3 arc-sec (~90 m)** (`03CONDEM`) | **Vector watershed polygons** (Pfafstetter levels 1–12) & flow rasters | Free GEE account (or [hydrosheds.org](https://www.hydrosheds.org/)) | Free for scientific, educational & commercial use (cite Lehner et al. / WWF) | Post-fire **watershed-level impact** aggregation (burn % per sub-basin) |

---

## 2. GWIS Detailed Assessment (Task 1)

- **Source:** [GWIS Country Profile Downloads](https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads) (EU JRC, **CC BY 4.0**).
- **Available products (NO downloads executed yet):**
  1. **Monthly burned-area CSV (`MCD64A1_burned_area_full_dataset_2002_2025.zip`, `11.8 MB`):** Covers **India (`GADM L0`)** and **Odisha (`GADM L1`)** monthly from **2002 to 2025** broken down by land-cover class (hectares). *Useful and tiny — zero need to avoid once approved.*
  2. **GlobFire individual fire perimeters (`Globfire YYYY.gpkg`, 2002–2025):** Global yearly GeoPackages are **`147–207 MB/year`** (`~4.34 GB` for all 24 years). Target Similipal years:
     - `2021`: **162 MB** · `2023`: **165 MB** · `2024`: **175 MB** (`502 MB` combined for all 3 global files).
     - Schema: unique fire ID (`Id`), **`initial_date` (`IDate`)**, **`final_date` (`FDate`)**, and final perimeter geometry.
- **Recommended smarter access (avoid unnecessary global `.gpkg` downloads!):**
  - Query **`JRC/GWIS/GlobFire/v2/FinalPerimeters`** directly inside **Google Earth Engine** filtered to Odisha / Similipal bbox (`[85.95, 21.45, 86.75, 22.25]`), exporting **only** the Odisha/Similipal vector features (**<1 MB** GeoJSON/GeoPackage!). Only fall back to downloading the 2021/2023/2024 `.gpkg` files (`~502 MB` total) if GEE access is delayed or if you want full offline 2024/2025 parity.

---

## 3. Indian Reference Data: FSI & ISRO Bhuvan (Task 2)

| Source | Hotspot Detections? (Points) | Fire Perimeters? (Polygons) | Pixel-Level Burned-Area Labels? (Masks) | Access / Format |
| :--- | :---: | :---: | :---: | :--- |
| **FSI (`fsiforestfire.gov.in` / Van Agni)** | **YES** — MODIS (1 km) & SNPP-VIIRS (375 m) thermal anomalies, beat-level filtered | **NO** (not a standard public ML download) | **NO** | Web visualization, KML/tabular email alerts, SMS registration |
| **ISRO Bhuvan (Disaster Services / NOEDA)** | **YES** — NRT & archived MODIS/VIIRS active fire points via WMS | **Ad-hoc only** (occasional state rapid-response maps for major fires; not standardized for Similipal ML) | **NO** (5 km × 5 km fire regime grid ≠ burn mask) | Free **CAS/SSO login** required for store/archive downloads; WMS for viewing |

> [!WARNING]
> **Critical Label-Separation Rule:**
> - Active fire points (**FSI / Bhuvan**) only tell you **when and approximately where heat was detected** (affected by clouds, overpass timing, repeat counts, and false alarms).
> - They **cannot** be rasterized into ground-truth burned-area masks for pixel-wise IoU/F1 training or evaluation.
> - **Honest gap:** No publicly downloadable, field-surveyed pixel-level burned-area segmentation ground-truth dataset exists for Similipal/Odisha in FSI or Bhuvan. Any Similipal evaluation labels created later via dNBR thresholding or manual photo-interpretation **must be explicitly reported as remote-sensing reference labels**, NOT independent field ground truth.

---

## 4. Google Earth Engine Setup & Odisha Test Events (Task 3)

### 4.1 Local Python API Status (Checked Read-Only)
- `earthengine-api` (`ee`): **MISSING** (not yet installed in `wildfire_project/.venv`)
- `geemap`: **MISSING**
- `~/.config/earthengine/credentials`: **`False`** (not authenticated)
- `GOOGLE_APPLICATION_CREDENTIALS`: **`False`**
- `earthengine` CLI: **Not found**
- `rasterio` `1.5.2`: Installed (ready to inspect exported GeoTIFFs)

### 4.2 Setup Steps Required (User Action)
1. Register a free **Google Earth Engine** non-commercial research account and create a **Google Cloud Project** with the Earth Engine API enabled.
2. Run in terminal (manual browser OAuth — do **not** bypass):
   ```bash
   "/Users/pragya/Downloads/Papers major/wildfire_project/.venv/bin/pip" install earthengine-api geemap
   "/Users/pragya/Downloads/Papers major/wildfire_project/.venv/bin/earthengine" authenticate
   ```
3. Set `GEE_PROJECT_ID` inside [phase2_gee_workflow_template.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase2_gee_workflow_template.py), run it first with `EXECUTE_EXPORTS = False` (or scene-count query only), and approve estimated export sizes before setting `EXECUTE_EXPORTS = True`.

### 4.3 Candidate Odisha / Similipal Test Events (Verify Exact IDs via GWIS/FSI)

| Event Candidate | District / Protected Area | Documented Peak Dates | Recommended Pre / Post Windows | Why Selected |
| :--- | :--- | :--- | :--- | :--- |
| **`similipal_2021`** *(Primary)* | Mayurbhanj — **Similipal Biosphere / Tiger Reserve** (`[85.95, 21.45, 86.75, 22.25]`) | Early Feb – Apr 2021 (**peak Mar 1–5, 2021**) | Pre: `2021-01-01`–`2021-02-05` · Post: `2021-05-01`–`2021-05-31` | Major well-documented outbreak; ideal primary multi-sensor (S2 + L8 + MODIS) test |
| **`similipal_2023`** *(Primary)* | Mayurbhanj — **Similipal TR** (North & South divisions) | Jan – Apr 2023 (**peak Mar 2–15, 2023**) | Pre: `2023-01-01`–`2023-02-15` · Post: `2023-04-16`–`2023-05-15` | Tests **Landsat 9** availability (launched 2021) + temporal generalization |
| **`similipal_2024`** *(Primary)* | Mayurbhanj — **Similipal TR** (heatwave outbreak) | **Apr 19–22, 2024** (late Apr containment) | Pre: `2024-03-01`–`2024-04-15` · Post: `2024-05-06`–`2024-05-31` | Recent severe heatwave fire; tests Landsat 8/9 + S2 + MODIS |
| *Backup Odisha test sites* | **Karlapat WLS** (Kalahandi, 2021–2022), **Satkosia** (Angul/Nayagarh), **Kuldiha** (Balasore), **Sunabeda** (Nuapada) | Peak dry season Feb–Apr | Verify exact dates in GWIS GlobFire first | Spatial transfer check **within Odisha** outside Similipal |

### 4.4 Estimated Export Storage (Similipal BBox ≈ `82 km × 89 km` ≈ `7,300 km²`)
- **Sentinel-2 L2A** (10 bands, `float32`/`uint16`, pre+post composite per event @ 20 m): `~4,100×4,450 px × 10 bands` ≈ **`~365 MB/image`** (`uint16`) → **`~0.73 GB/event`** (`~2.2 GB` for 3 events; @ 10 m would be `~4×` larger ≈ **`~8.8 GB`** for 3 events!).
- **Landsat 8/9 C2 L2** (6 optical bands + NBR, pre+post @ 30 m): `~2,730×2,970 px` ≈ **`~115 MB/image`** → **`~0.23 GB/event`** (`~0.7 GB` for 3 events).
- **MODIS `MOD09GA`** (7 bands + NBR, pre+post @ 500 m): `~164×178 px` → **`<2 MB/event`**!
- **Copernicus DEM GLO-30** (`elevation + slope + aspect` @ 30 m): **`~75–100 MB`**.
- **HydroSHEDS `hybas_12` + GWIS GlobFire Odisha subset:** **`<5 MB`** (GeoJSON/GeoPackage).
- **Total estimated Phase 2 Similipal pack (at 20 m S2, 30 m L8/9, 500 m MODIS, 3 events):** **`~3.0 GB`** total! *(Wait for user approval before exporting!)*

---

## 5. Terrain & Watershed Alignment Strategy (Task 4)

- **Recommended target CRS for Similipal, Odisha:** **`EPSG:32645` (UTM Zone 45N)** — metric grid in meters (essential for accurate slope/area math!).
- **Preferred DEM:** **`COPERNICUS/DEM/GLO30` (~30 m, EGM2008)** over `USGS/SRTMGL1_003` (~30 m, EGM96, year 2000) because GLO-30 is newer, higher vertical fidelity, and handles steep forest relief cleanly.
- **Exact alignment rules:**
  1. **Reproject DEM to `EPSG:32645` FIRST** (bilinear resampling to 30 m), **then compute `slope` (degrees) and `aspect` (sin/cos components)** using Horn's `3×3` operator in metric coordinates. *Never compute slope in `EPSG:4326` degrees!*
  2. **Aligning with Sentinel-2 (10–20 m):** Bilinearly resample elevation/slope to the S2 target grid **only as auxiliary conditioning features** — explicitly document that the underlying terrain resolution remains **30 m**.
  3. **Aligning with Landsat 8/9 (30 m):** Native resolution match (`30 m → 30 m`), snap pixel origin to the Landsat transform.
  4. **Aligning with MODIS (500 m):** Aggregate DEM using **mean / std elevation & slope** (do NOT pick a single nearest pixel inside a 500 m MODIS cell!).
  5. **HydroSHEDS / HydroBASINS Level 12 (~500 m SRTM-derived polygons):** Keep in **vector format** (`.gpkg` in `EPSG:32645`) for **zonal post-fire impact statistics** (burned area %, mean dNBR, slope-weighted erosion risk per sub-watershed). If rasterized for ML masking, use **nearest-neighbor (`all_touched=False`)** to preserve exact integer `HYBAS_ID` values.

---

## 6. Recommended Next Steps (Awaiting Your Approval)

1. **GWIS data:** Approve either (a) querying `JRC/GWIS/GlobFire/v2/FinalPerimeters` via GEE (**<1 MB** filtered to Odisha) + downloading `MCD64A1_burned_area_full_dataset_2002_2025.zip` (**11.8 MB**), **or** (b) direct download of `Globfire 2021, 2023, 2024 .gpkg` (**502 MB** total) + `11.8 MB` CSV offline.
2. **GEE account & authentication:** Confirm whether you already have a Google Earth Engine account + Cloud Project ID and are ready to install `earthengine-api` and authenticate locally.
3. **Similipal Phase 2 imagery export (~3.0 GB est.):** Confirm approval for exporting **2021, 2023, and 2024** pre/post composites for **S2 L2A (20 m), Landsat 8/9 (30 m), MODIS (500 m), Copernicus DEM GLO-30 (30 m), and HydroBASINS Level 12** — and confirm whether to keep S2 at **20 m (~3.0 GB total)** or **10 m (~9.6 GB total)**.
4. **Independent Indian validation:** Decide whether to request official **Odisha Forest Department / FSI** beat-level fire incident records (still point/table-level unless polygon surveys exist) or document Similipal reference maps honestly as remote-sensing dNBR/photo-interpreted labels.
