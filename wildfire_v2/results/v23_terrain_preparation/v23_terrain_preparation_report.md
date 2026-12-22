# V2.3 — DEM and HydroBASINS Preparation Report (FLOGA)

**Status:** `COMPLETE_PASS` (`46 / 46` FLOGA events processed, aligned, and validated)  
**Total Storage Added:** **`4.797 GiB`** (`2.424 GiB` raw 30 m UTM DEMs + `0.006 GiB` HydroBASINS L12 GeoJSON + `2.367 GiB` aligned 46-event stacks; **`~59.8 GiB` free disk remaining**)  
**Notebooks Executed End-to-End:**
- `wildfire_v2/notebooks/10_v23_dem_hydrobasins_audit.ipynb`
- `wildfire_v2/notebooks/11_v23_dem_hydrobasins_preprocessing.ipynb`
- `wildfire_v2/notebooks/12_v23_terrain_validation.ipynb`

> **Strict Scientific & Isolation Attestation:** Zero neural networks implemented or trained, zero changes to the V2.2 FLOGA event manifest or split assignments, **zero locked `test` burned-area masks/labels read** (S2 `before` GeoTIFF headers only for alignment), zero modifications to V2.2 or legacy Phase 1–6B.4 files, and zero synthetic/fabricated terrain or watershed data.

---

## 1. Source Datasets & Reuse Audit

- **Reuse check:** Only Similipal ancillary files (`datasets/similipal_gee/ancillary/`, Odisha `85.95–86.75°E, 21.45–22.25°N`) existed locally — zero overlap with FLOGA (Greece/Aegean/W. Turkey `19.80–28.23°E, 34.23–41.55°N`). Reused existing GEE project (`sonic-platform-458519-a6`) and dataset contract from `preprocessing/phase4b_export_similipal.py`.
- **DEM Source:** **`COPERNICUS/DEM/GLO30_2024_1`** (`30 m` native / `1 arc-second`, EGM2008 vertical datum; `65` tiles covering FLOGA). *(Note: `COPERNICUS/DEM/GLO30` is deprecated in GEE and superseded by `GLO30_2024_1`.)*
- **Watershed Source:** **`WWF/HydroSHEDS/v1/Basins/hybas_12`** (HydroBASINS Level 12, static vector polygons derived from ~500 m / 15 arc-second hydrography; `1,842` polygons covering FLOGA region, `HYBAS_ID ∈ [2120002420, 2121267090]`, lossless `uint32`).

---

## 2. Deduplicated Architecture (`46` Events → `25` Raw Footprints)

| Stage | Count | Output Path | Format / Compression |
|---|---:|---|---|
| Regional HydroBASINS L12 vector | `1` file (`1,842` polygons) | `wildfire_v2/data/terrain/raw_hydrobasins/hydrobasins_l12_floga_region.geojson` | RFC7946 GeoJSON (`6.1 MiB`) |
| Native 30 m metric UTM DEMs (`EPSG:32634`: `12`, `EPSG:32635`: `13`) | `25` unique footprints | `wildfire_v2/data/terrain/raw_dem_30m/<footprint_key>_dem30m.tif` | `5`-band `float32`, DEFLATE, `nodata=-9999.0` (`2.424 GiB`) |
| Event-aligned continuous terrain stacks | `46` events (`34 train / 10 val / 2 test`) | `wildfire_v2/data/terrain/events/<collection>/event_<YYYY>_<ID>/terrain_features.tif` | `5`-band `float32`, bilinear, `nodata=-9999.0` |
| Event-aligned categorical watershed IDs | `46` events | `.../watershed_hybas_l12.tif` | `1`-band `uint32`, exact rasterize, `nodata=0` |
| Event watershed validity masks | `46` events | `.../watershed_valid_mask.tif` | `1`-band `uint8` (`1`=covered, `0`=uncovered/sea) |
| Event metadata & provenance JSON | `46` events | `.../metadata.json` | JSON (`2.367 GiB` total across all 46 event folders) |

---

## 3. Derived Terrain Features (Metric UTM 30 m — Never Computed in Degrees)

1. `elevation` (m, EGM2008): native `COPERNICUS/DEM/GLO30_2024_1` reprojected onto local UTM 30 m (`1,200 m` buffer).
2. `slope` (degrees, `[0, 90]`): Horn (1981) 3×3 finite difference on metric 30 m UTM grid.
3. `aspect_sin` (`[-1, 1]`): `sin(aspect_rad)` where downslope azimuth is clockwise from North (`0°`). Flat (`slope == 0`) → `0.0`.
4. `aspect_cos` (`[-1, 1]`): `cos(aspect_rad)`. Flat (`slope == 0`) → `1.0` (matching Similipal Phase 4B / `ee.Terrain.aspect`).
5. `relative_elevation` (m, `TPI_1km`): `elev_30m - masked_box_mean(radius=33 px = 990 m, 67×67 px)` computed via `float64` summed-area table (ignores nodata cleanly; ridges `> 0`, valleys `< 0`).

*Implementation optimization:* An initial attempt calling `ee.Image.focalMean(radius=990m)` inside GEE `computePixels` timed out server-side. Switching to 1-band GEE `elevation` fetch (`2×2` chunks, `~5.5 s/chunk`, `299.5 s` total for all `25` footprints) plus local `float64` Horn (1981) + summed-area-table `TPI` was ~100× faster, analytically verified on N/S/E/W synthetic planes, and fully auditable.

---

## 4. Scientific Limitations & Caveats

- **Resolution honesty:** Resampling native `30 m` GLO-30 DEM bilinearly onto `20 m` Sentinel-2 grids (`7` `sen2_20` events) aligns pixels for tensor stacking but **does NOT increase native DEM spatial resolution** (still `30 m`).
- **Coastal ocean values in GLO-30:** Within coastal 1°×1° tiles, `COPERNICUS/DEM/GLO30_2024_1` sets sea pixels to `~0 m` (whereas open-ocean areas outside tile coverage are masked `-9999.0`). Terrain normalization therefore restricts to land basins (`dem_valid & watershed_valid == 1`).
- **Watershed coverage:** `HydroBASINS Level 12` represents ~`500 m` static watershed context — **NOT** fire boundaries or burned-area labels. Small offshore islands/coastal tiles legitimately show low `watershed_valid_pct` (minimum `1.765%` on island tile `2020/794018_404`).
- **No model claims:** Whether terrain conditioning improves burned-area segmentation cannot be claimed until controlled V2.4/V2.5 experiments against spectral-only baselines.
