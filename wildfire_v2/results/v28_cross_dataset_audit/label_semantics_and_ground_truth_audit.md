# Label Semantics & Ground-Truth Audit (PyroTerra V2.8)

## 1. Strict Warning Against Label Conflation

Similar mask filenames across wildfire datasets **do NOT imply equivalent physical or semantic labels**. The table below documents the exact ground-truth source, encoding, and valid scientific interpretation for every dataset in PyroTerra:

| Dataset | Mask Name | Source / Generation | Encoding & Ignore Rule | What It **IS** | What It Is **NOT** |
|---|---|---|---|---|---|
| **FLOGA** | `label.tiff` | Expert/semi-auto post-fire delineation (`sen2_20`/`60`) | `0`=unburned, `1`=target burn, `2`=other fire (ignore) | Binary burned-area mask for the target event | **NOT** burn severity; **NOT** all historical fires |
| **CaBuAr** | `mask` | Rasterized CAL FIRE perimeters | `0`=unburned, `1`=burned | Binary fire perimeter mask | **NOT** burn severity; may contain unburned islands inside perimeters |
| **Wildfires-CEMS** | `DEL.tif` | Rasterized Copernicus EMS Rapid Mapping delineation | `0`=unburned, `1`=burned (`2` train scenes have `255`=invalid) | Binary burned-area delineation | **NOT** burn severity |
| **Wildfires-CEMS** | **`GRA.tif`** | Rasterized Copernicus EMS Rapid Mapping grading (`312/433` scenes) | `0`=No visible damage, `1`=Negligible–slight, `2`=Moderate, `3`=High, `4`=Destroyed | **Satellite-interpreted 5-level damage grading** | **NOT** field-measured CBI/RdNBR ground plots; rapid-response visual/spectral grading |
| **FireSR** | `mask/post`, `mask/pre` | Rasterized Canadian NBAC polygons (>2,000 ha) | `0`=unburned, `1`=burned (`pre` = prior-year NBAC inside same bbox) | Binary annual burned-area composite mask | **NOT** burn severity; `mask/pre` is **historical burn**, not cloud mask |
| **burn2scar** | `_mask.tif` + `_age.tif` | EFFIS perimeters + OmniCloudMask + NDWI water rule | `0`=clear, `2`=fresh (`0–90 d`), `3`=old (`91–365 d`), `7`=older (`>365 d`), `4/5/6/255`=ignore | **Multi-class burn scar-age** (time since fire) | **NOT** burn severity! **NOT** vegetation recovery ground truth! |

## 2. Independent Reference Data vs. Calculated Spectral Indices

| Quantity | Status | Permissible Scientific Use |
|---|---|---|
| `FLOGA` / `CaBuAr` / `CEMS DEL` / `FireSR NBAC` | Direct perimeter/delineation labels | Supervised binary burned-area segmentation (Track A / B / C) |
| `Wildfires-CEMS GRA (0–4)` | Direct EMS rapid-mapping damage grading | Separate post-fire damage-grading task (with rapid-mapping caveat) |
| `burn2scar` scar-age (`0,2,3,7`) | Direct EFFIS temporal-age label | Separate post-fire scar-age classification task (never called severity) |
| **NDVI, NBR, dNBR** | **Calculated spectral indices (NOT GT)** | Input sanity checks, polarity verification, observable-event tiering (`dNBR` Cohen's `d`!), or baseline spectral comparison ONLY |
| **FSI hotspots / GlobFire / MODIS MCD64A1** | Active-fire points or coarse burned-area products | Target-region (`Similipal`) qualitative/cross-sensor comparison ONLY — **never** high-resolution pixel-level ground truth |
| **HydroBASINS L12 (`HYBAS_ID`)** | Categorical hydrological sub-basin ID | Contextual region pooling (`WST-MTUNet`); **never** fire labels or normalized floats |

## 3. Severity & Recovery Validation Feasibility

- **Independent burn-severity validation:** **Partially possible ONLY via `Wildfires-CEMS GRA` (`99/99 test` scenes, rapid-mapping satellite grading)** — **NOT** independently field-validated (e.g., no CBI/GeoCBI plots exist in PyroTerra).
- **Independent vegetation-recovery validation:** **NOT currently possible.** `burn2scar` provides two post-fire snapshots (`5–60 d` and `120–300 d`), which show *phenological/spectral change over time* without ground-truth biomass, canopy-cover, or field regeneration plots. Increasing NDVI alone **must never** be reported as validated recovery.
