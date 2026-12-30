# GWIS GlobFire 2023 — Similipal Subset Derivation & QA Report

**Derivation Date:** 2026-12-29  
**Status:** **PASS — ALL QA CHECKS, VALIDITY ASSERTIONS, AND INTEGRITY HASHES VERIFIED**  
**Reference Role:** **Event-level contextual reference only (MODIS `MCD64A1` ~463 m lineage; NOT 20 m pixel-level ground truth)**

---

## 1. Source & Reference Integrity

| Item | Path | SHA-256 | Status |
|---|---|---|---|
| Source Archive (`.gpkg.gz`) | `/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz` | `1bee76870ac449d783a174edcd2a2da499679dded67e110a59649524ca81ed8b` | **Unchanged** (pre = post) |
| Uncompressed Source Copy (temp read-only, removed) | `globfire_2023_derive_ro.gpkg` (layer `ba`, `EPSG:4326`) | `46f7eff76fdd01c50e7688c9f32c2e16162fdb682294ef416605d9d9c325be8d` | Verified |
| Existing GlobFire 2021 Reference | `datasets/similipal_gee/similipal_2021/reference/globfire_2021_valid.geojson` | `7e04c5c639627e446b9c6a5457af94386536b66d324ffff88bf46100cdfd5ba3` | **Unchanged** (pre = post) |
| Original 22 Similipal Workflow Artifacts | `similipal_phase1_stabilisation/original_artifact_hashes.json` (`sim_9dfa10d473` + `sim_a814822679`) | All `22 / 22` matched | **PASS (0 mismatches)** |
| Exact Core Clip Reference Raster | `prepared/terrain_watershed/terrain_5band_core_20m.tif` | `EPSG:32645`, `1660 × 1667` @ `20 m`, bounds `[417260.0, 2401920.0, 450460.0, 2435260.0]`, transform `[20, 0, 417260, 0, -20, 2435260]` | Read-only |

---

## 2. Derived Outputs & SHA-256 Hashes

Both derived files are saved under:
`wildfire_project/pyroterra_dashboard/backend/storage/outputs/phase2_scientific_data/prepared/globfire_2023/`

| Output File | Features | Geometry | Clipped? | Size (bytes) | SHA-256 |
|---|---:|---|:---:|---:|---|
| `globfire_2023_similipal_tile_22_events.geojson` | 22 | `MultiPolygon` (`EPSG:4326`) | No (full event perimeters) | `102,118` | `0917d93127606de45b784bb490be430dfaf1ec7bbc00d7d0ca82a387b9f08dcd` |
| `globfire_2023_similipal_core_3_events.geojson` | 3 | `MultiPolygon` (`EPSG:4326`) | Yes (exact `EPSG:32645` core raster extent) | `41,339` | `d04a973f547361492415df7e02fbcc046ecade1c182134efb5a04bdba9004e94` |
| `derive_globfire_2023_subsets.py` | — | Reproducible derivation script | — | — | See `phase2_prepared_data_inventory.csv` |
| `globfire_2023_subset_derivation_qa.json` | — | Machine-readable QA summary | — | — | See `phase2_prepared_data_inventory.csv` |

---

## 3. Attribute Preservation & Added Area Fields

All original source attributes are preserved verbatim:
- `id` (`INTEGER`)
- `initialdate` (`ISO-8601 datetime string`)
- `finaldate` (`ISO-8601 datetime string`)
- `area_ha` (`INTEGER`, reported hectares)

Added provenance & area fields (hectares):
- **Both files:** `original_area_ha_attr`, `original_area_ha_utm45n`, `original_area_ha_geod`, `clipped_area_ha_utm45n`, `clipped_area_ha_geod`, `is_clipped`, `clip_extent_name`, `source_dataset`, `source_layer`, `source_crs`, `reference_role`
- **Tile file extras:** `tile_bbox_overlap_area_ha_utm45n`, `core_raster_overlap_area_ha_utm45n`, `within_tile_bbox`, `intersects_core_raster`, `within_core_raster` (`clipped_area_ha_*` are `null` because geometries are unclipped)
- **Core file extras:** `clipped_area_ha_utm45n_direct`, `clipped_retained_pct`, `clip_bounds_epsg32645`, `within_core_raster_original`, `initialdate_iso`, `finaldate_iso`

---

## 4. Reloaded QA Verification Summary

| Check | `tile_22_events.geojson` | `core_3_events.geojson` |
|---|---|---|
| Feature count | **22 / 22** (`PASS`) | **3 / 3** (`PASS`) |
| Unique event IDs | **22** | **3** |
| CRS | `urn:ogc:def:crs:EPSG::4326` | `urn:ogc:def:crs:EPSG::4326` |
| Geometry types | `["MultiPolygon"]` | `["MultiPolygon"]` |
| All geometries OGC-valid (`shapely.is_valid`) | **True** (`22/22`) | **True** (`3/3`) |
| Any empty geometries | **False** | **False** |
| `initialdate` range | `2023-02-02 .. 2023-03-06` | `2023-02-27 .. 2023-03-04` |
| `finaldate` range | `2023-02-08 .. 2023-03-08` | `2023-03-04 .. 2023-03-08` |
| Bounds (`EPSG:4326`) | `[85.915425, 21.5125, 86.773309, 22.2875]` | `[86.198345, 22.0, 86.452182, 22.021053]` |
| Sum original `area_ha` (attr) | `7,794 ha` | `1,349 ha` |
| Sum original area (`EPSG:32645`) | `7,788.4136 ha` | `1,347.9111 ha` |
| Sum original area (WGS84 geodesic) | `7,793.3912 ha` | `1,348.8433 ha` |
| Sum reloaded geometry area (`EPSG:32645`) | `7,788.4137 ha` | **`516.7962 ha`** |
| Sum reloaded geometry area (WGS84 geodesic) | `7,793.3910 ha` | **`517.1359 ha`** |
| Dissolved union area (`EPSG:32645`) | `7,788.4137 ha` | `516.7962 ha` |
| Inter-polygon overlap (`EPSG:32645`) | **`0.0 ha`** | **`0.0 ha`** |
| Max clip-roundtrip area diff (`UTM → 4326 → UTM`) | N/A (unclipped) | **`0.0 ha`** |
| Max core-raster-bounds overshoot | N/A (unclipped) | **`0.0 m`** |

### Core 3 Clipped Events Detail

| Event `id` | `initialdate` | `finaldate` | Original `area_ha` (attr) | Original UTM 45N (ha) | Clipped UTM 45N (ha) | Clipped Geodesic (ha) | Retained (%) | Clipped? |
|---:|---|---|---:|---:|---:|---:|---:|:---:|
| `19381601` | 2023-02-27 | 2023-03-04 | 450 | 449.3276 | **386.3262** | 386.5723 | 85.98% | Yes |
| `19385735` | 2023-03-02 | 2023-03-06 | 128 | 128.3688 | **128.3688** | 128.4609 | 100.00% | No |
| `19385301` | 2023-03-04 | 2023-03-08 | 771 | 770.2147 | **2.1012** | 2.1027 | 0.27% | Yes |
| **Total** | — | — | **1,349** | **1,347.9111** | **516.7962** | **517.1359** | — | — |

### Technical Notes Captured During QA
1. **Why exact core clipped area is `516.80 ha` vs. `531.23 ha` in the earlier audit:**
   The availability audit used an axis-aligned approximate WGS84 bounding box (`86.19832–86.52100 E, 21.71883–22.02128 N`). Here, geometries were clipped **directly in `EPSG:32645`** against the exact `1660 × 1667` `20 m` core raster rectangle (`[417260.0, 2401920.0, 450460.0, 2435260.0]`), accounting for the UTM meridian convergence tilt along the northern edge (`14.43 ha` difference on boundary-crossing events `19381601` and `19385301`). Clip edges were segmentized at `50 m` before reprojecting back to `EPSG:4326`, yielding `0.0 m` overshoot and `0.0 ha` round-trip area discrepancy.
2. **Coordinate precision catch fixed before final output:**
   An initial draft rounded GeoJSON coordinates to 7 decimal places, which collapsed diagonal pixel-corner vertices of vectorized MODIS `MCD64A1` polygons into ring self-intersections (`all_valid = False`). Removing coordinate rounding (writing full IEEE float64 precision) restored **`22/22` and `3/3` OGC-valid geometries**; `assert entry["all_valid"]` now enforces validity on reload.

---

## 5. Inventory Update & Constraints

- `prepared/phase2_prepared_data_inventory.csv` updated non-destructively: all **51** pre-existing rows preserved identically; new `globfire_2023` entries appended (including this report).
- Original `.gpkg.gz` archive, GlobFire 2021 reference files, model checkpoints, training data, thresholds, splits, and original 22 Similipal workflow artifacts: **untouched**.
- No model training or Git operations performed.
