# CaBuAr Geospatial Coverage & Coordinate Recovery Report

**Critical Upstream Discovery:** `DarthReca/california_burned_areas` `metadata.parquet` indexes the full `11 × 11 = 121` sub-tile grid (`patch ∈ 0..120`), whereas `raw/patched/{512x512.hdf5,chabud_test.h5}` renumber kept burned patches sequentially (`<uuid>_0, <uuid>_1, ..., <uuid>_k`, `k ≤ 14`).

Joining HDF5 suffix `_k` directly to `metadata.parquet.patch` **silently misaligns `99.0%` (`594 / 600`) of patches** — including mapping vegetated California burn scars onto open Pacific Ocean (`66a920e0..._0` and `8fef12fe..._0`).

## Exact Sub-Patch Coordinate Recovery (`cabuar_recover_patch_coords.py`)

For every one of the `318` unique post-fire Sentinel-2 scenes, a `320 m` `B12` thumbnail was fetched from `COPERNICUS/S2_SR_HARMONIZED` and matched against each patch's `16×` mean-pooled `32 × 32` `B12` array using offset-invariant Pearson correlation `r`.

- **Strict acceptance gate:** `r_best >= 0.90`, `margin (r_best - r_second) >= 0.05`, and unique `true_meta_patch_idx` per `uuid`.
- **Total patches audited:** `602`
- **Verified exact coordinates recovered:** **`600 / 602` (`99.7%`)**
  - Matched original suffix (`_k == patch`): **`6`** (`1.0%`)
  - **Rescued from wrong upstream suffix:** **`594`** (`99.0%`!)
  - Pearson `r_best`: `min = 0.9114`, **`median = 0.9974`**, `max = 1.0000`
- **Honest unverified exclusions (`geo_available = False, terrain_available = False`, imagery-only):** `2`
  - `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1` (`r_best = 0.86835`, `margin = 0.502`)
  - `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13` (`r_best = 0.77984`, `margin = 0.536`)

## Independent Post-Recovery Coastline Cross-Check (`600` Patches)

| Metric | BEFORE Recovery (Naive Suffix) | AFTER Recovery (GEE `B12`) |
|---|---:|---:|
| Patches with `|opt_land − ws_land| > 0.50` | **`32`** | **`0`** |
| Patches with `|opt_land − ws_land| > 0.20` | `67` | `36` *(dark burns/lakes)* |
| Mean `|opt_land − ws_land|` | `0.0879` | **`0.0429`** |

Full per-patch coordinates, CRS (`EPSG:32610` / `EPSG:32611`), affine origins (`ulx, uly, dx=20, dy=-20`), timestamps, and Pearson `r` scores are saved in `cabuar_geospatial_metadata.csv` and `cabuar_recovered_patch_coords.csv`.
