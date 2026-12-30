# GWIS GlobFire 2023 — Read-Only Availability & Schema Audit

**Audit Date:** 2026-12-29  
**Mode:** Strictly **READ-ONLY** (original archive was neither clipped, reprojected, overwritten, moved, nor modified; inspected via a temporary decompressed copy in scratch storage)  
**Overall Status:** **PASS — VALID GLOBAL DATASET WITH CONFIRMED SIMILIPAL 2023 COVERAGE (LIMITED CORE-AREA FOOTPRINT; CONTEXTUAL EVENT REFERENCE ONLY)**

---

## 1. Executive Summary

- The downloaded official GWIS GlobFire 2023 archive (`/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz`, **166 MiB** compressed / **440 MiB** uncompressed) is a valid, uncorrupted **OGC GeoPackage** (`SQLite 3.x`, user version `10200`, `PRAGMA quick_check = ok`).
- It contains **475,558** unique global burned-area `MultiPolygon` events spanning all **365 days** of `2023` (`initialdate`: `2023-01-01` to `2023-12-31`; `finaldate`: `2023-01-01` to `2024-02-19`), with **0** nulls, **0** inverted dates, **0** non-positive areas, and a synchronized R-tree spatial index (`rtree_ba_geom`: `475,558` rows).
- **Similipal 2023 DOES exist in GlobFire 2023:**
  - **Full tile bbox** (`85.93244–86.76355 E, 21.44255–22.25887 N`): **22** valid `MultiPolygon` events (**0** invalid, **0** empty, **0** bbox-only misses). **100% (22/22)** overlap both `January–May 2023` and the approved study period (`2023-01-12` to `2023-05-07`). Total full-polygon area: **7,794 ha** (reported `area_ha`) / **7,788.41 ha** (`EPSG:32645`), or **6,996.46 ha** clipped inside the full tile bbox.
  - **Core bbox** (`86.19832–86.52100 E, 21.71883–22.02128 N`, matching exact `1660 × 1667` `20 m` `EPSG:32645` raster grid): **3** valid `MultiPolygon` events (`19381601`, `19385735`, `19385301`). Total full-polygon area: **1,349 ha** (reported) / **1,347.91 ha** (`EPSG:32645`), or **531.23 ha** clipped inside the core bbox (note: `19385301` contributes only `4.59 ha` along the northern core boundary).
- **Important scientific limitation (do NOT treat as 20 m pixel ground truth):**
  - Core coverage is **much smaller than 2021** (`3` core-intersecting events / `531.23 ha` clipped in 2023 vs. `17` events / `4,126.76 ha` clipped in the existing `globfire_2021_valid.geojson` reference).
  - Cross-checking against our verified **NASA FIRMS VIIRS 375 m SP 2023** detections shows only **34 / 707 (4.8%)** core-bbox hotspots (and **341 / 4,643, 7.3%** full-tile hotspots) fall inside the 22 GlobFire 2023 polygons, and **0** GlobFire events appear in **April 2023** despite **166** core-bbox FIRMS detections (peak `2023-04-13`: `43` detections). GlobFire's global minimum `area_ha` is `43 ha` (discrete spikes at `64`, `85–86`, `107–108`, `128–129 ha`), reflecting ~463 m MODIS `MCD64A1` pixel quantization and omission of smaller/understory fires.

---

## 2. File Integrity & Provenance

| Field | Value |
|---|---|
| Source Archive Path | `/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz` |
| Outer Format | `gzip compressed data, was "globfire_2023.gpkg", last modified: Fri Oct 2 08:39:05 2026, from Unix` |
| Inner Format | `SQLite 3.x database (OGC GeoPackage file), user version 10200, SQLite 3.45.1, UTF-8` |
| Compressed Size | `173,553,984` bytes (`166 MiB`) |
| Uncompressed Size | `461,201,408` bytes (`440 MiB`, ratio `62.3%`) |
| Archive SHA-256 (`.gpkg.gz`) | `1bee76870ac449d783a174edcd2a2da499679dded67e110a59649524ca81ed8b` |
| Uncompressed SHA-256 (`.gpkg`) | `46f7eff76fdd01c50e7688c9f32c2e16162fdb682294ef416605d9d9c325be8d` |
| `PRAGMA quick_check` | `ok` |
| GeoPackage `last_change` | `2026-10-02T08:39:05.652Z` |
| Post-Audit Original Archive SHA-256 | `1bee76870ac449d783a174edcd2a2da499679dded67e110a59649524ca81ed8b` (unchanged) |

---

## 3. GeoPackage Layers, CRS & Schema

### Layer Registry (`gpkg_contents` & `gpkg_geometry_columns`)
- **Single feature layer:** `ba` (`data_type = features`, `feature_count = 475,558` in both `COUNT(*)` and `gpkg_ogr_contents`)
- **Spatial Index:** `gpkg_rtree_index` (`rtree_ba_geom`, `475,558` rows — synchronized 1:1 with `ba`)
- **Geometry Column:** `geom`, type `MULTIPOLYGON`, `z = 0`, `m = 0`
- **CRS:** `EPSG:4326` (`WGS 84 geodetic`, longitude/latitude in decimal degrees)
- **Global Layer Bounds (`gpkg_contents`):** `min_x = -179.99774`, `min_y = -52.90417`, `max_x = 179.99455`, `max_y = 69.92917`

### Attribute Schema (`PRAGMA table_info("ba")`)

| cid | Column | Declared Type | NOT NULL | PK | Role |
|---:|---|---|---:|---:|---|
| 0 | `fid` | `INTEGER` | 1 | 1 | GeoPackage row primary key |
| 1 | `geom` | `MULTIPOLYGON` | 0 | 0 | Burned-area event perimeter (`EPSG:4326`) |
| 2 | `id` | `INTEGER` | 1 | 0 | Unique GlobFire fire event ID (`19253754..20115718`) |
| 3 | `initialdate` | `DATETIME` | 1 | 0 | Event start date (ISO-8601 string `YYYY-MM-DDT00:00:00.000`) |
| 4 | `finaldate` | `DATETIME` | 0 | 0 | Event end date (ISO-8601 string `YYYY-MM-DDT00:00:00.000`) |
| 5 | `area_ha` | `MEDIUMINT` | 0 | 0 | Reported integer event burned area in hectares (ha) |

> **Schema difference vs. local `globfire_2021_valid.geojson`:** GlobFire 2023 uses lowercase column names (`id`, `initialdate`, `finaldate`, `area_ha`) with ISO-8601 string dates, whereas the pre-exported 2021 GeoJSON uses (`Id`, `IDate`, `FDate`) with epoch-millisecond timestamps and a locally added `area_km2_utm45n` field.

---

## 4. Global & Regional Integrity / Coverage Gaps

### Global Attribute & Geometry Checks (`n = 475,558`)
- `distinct_ids`: **475,558** (0 duplicate IDs)
- `null_geom`: **0**, `null_id`: **0**, `null_idate`: **0**, `null_fdate`: **0**, `null_area`: **0**
- `nonpos_area` (`area_ha <= 0`): **0**
- `inverted_dates` (`finaldate < initialdate`): **0**
- `initialdate` range: `2023-01-01` to `2023-12-31` (**0** outside 2023; **365 / 365** distinct calendar days populated)
- `finaldate` range: `2023-01-01` to `2024-02-19` (**4,520** multi-month events extending into Jan–Feb 2024)
- `area_ha` range: **43 ha** to **12,118,675 ha**; global sum = **368,626,440 ha** (~3.69M km²)

### Spatial Hemisphere / Macro-Region Counts (R-tree bbox candidates)
- Africa (`-20..55 E, -36..37 N`): `337,437`
- Asia/Oceania (`45..180 E, -55..75 N`): `71,927`
- South America (`-85..-30 E, -56..15 N`): `50,910`
- North America (`-170..-50 E, 15..75 N`): `17,055`
- Europe (`-15..45 E, 35..72 N`): `6,847`
- India approx. (`68..98 E, 6..38 N`): `11,715`
- Odisha approx. (`81.3..87.5 E, 17.8..22.6 N`): `405`
- Similipal regional buffer (`85.0..87.5 E, 20.5..23.0 N`): `227` (`MultiPolygon`: `227`, **0** invalid)

No global spatial or temporal truncation gaps were detected.

### Monthly Distribution (`initialdate` YYYY-MM)

| Month | Global Events | Global Area (ha) | India Bbox | Odisha Bbox | Regional Buffer (`85–87.5E, 20.5–23N`) | Similipal Full Tile | Similipal Core |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023-01 | 36,844 | 22,294,486 | 468 | 18 | 10 | 0 | 0 |
| 2023-02 | 40,967 | 18,841,132 | 3,128 | 187 | 134 | **6** | **1** |
| 2023-03 | 23,686 | 12,052,232 | 2,033 | 97 | 43 | **16** | **2** |
| 2023-04 | 24,010 | 14,578,993 | 2,006 | 26 | 11 | 0 | 0 |
| 2023-05 | 29,432 | 20,161,032 | 1,025 | 37 | 9 | 0 | 0 |
| 2023-06 | 41,949 | 28,383,886 | 106 | 4 | 0 | 0 | 0 |
| 2023-07 | 63,277 | 40,621,800 | 16 | 0 | 0 | 0 | 0 |
| 2023-08 | 61,395 | 67,031,160 | 48 | 0 | 0 | 0 | 0 |
| 2023-09 | 48,679 | 40,443,685 | 64 | 0 | 0 | 0 | 0 |
| 2023-10 | 40,162 | 35,763,025 | 1,243 | 1 | 1 | 0 | 0 |
| 2023-11 | 29,006 | 30,129,931 | 1,358 | 13 | 7 | 0 | 0 |
| 2023-12 | 36,151 | 38,325,078 | 220 | 22 | 12 | 0 | 0 |
| **Total** | **475,558** | **368,626,440** | **11,715** | **405** | **227** | **22** | **3** |

*Note:* Odisha's zero-event months (`2023-07..09`) match the Indian southwest monsoon lull; India still has events in every single month (`min = 16` in July), confirming continuous global ingestion rather than a missing-month archive gap.

### Minimum Mappable Unit Evidence (`area_ha` Quantization)
Globally, the smallest `area_ha` values cluster at discrete multiples of ~21.4 ha (one ~463 m MODIS `MCD64A1` pixel):
- `43 ha`: `7` events (~2 pixels)
- `64–65 ha`: `76,239` events (~3 pixels)
- `85–86 ha`: `57,073` events (~4 pixels)
- `107–108 ha`: `38,256` events (~5 pixels)
- `128–129 ha`: `32,370` events (~6 pixels)

This directly explains why small, fragmented, or understory fires detected by VIIRS (`375 m`) and Sentinel-2 (`20 m`) can be omitted by GlobFire.

---

## 5. Similipal 2023 Intersections (All 22 Full-Tile Events)

**Spatial query regions tested:**
- **Core approximate bbox:** `86.19832–86.52100 E, 21.71883–22.02128 N` (matches exact `EPSG:32645` core raster extent `[417260, 2401920, 450460, 2435260]`, `1660 × 1667` @ `20 m` — verified identical 3 hits: `[19385735, 19381601, 19385301]`).
- **Full tile approximate bbox:** `85.93244–86.76355 E, 21.44255–22.25887 N`.

**Summary:**
- R-tree candidates in full tile bbox: **22** (all `MultiPolygon`, **0** empty, **0** invalid, **0** bbox-only misses)
- Polygon-intersecting full tile bbox: **22** (all **22** overlap `2023-01-01..2023-05-31` and `2023-01-12..2023-05-07`)
- Polygon-intersecting core bbox: **3** (`0` bbox-only misses)
- Self-overlap among the 22 polygons: **None** (sum of individual `EPSG:32645` areas = dissolved union = **7,788.41 ha**)
- Reported `area_ha` vs. WGS84 geodesic area difference: **-0.36% to +0.42%** (pure integer-hectare rounding)

| Event `id` | `initialdate` | `finaldate` | `area_ha` (attr) | Area UTM 45N (ha) | Area Geod (ha) | Diff (%) | Parts | Verts | Valid | Core? | Within Tile? | Bounds `[minx, miny, maxx, maxy]` |
|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|
| `19330713` | 2023-02-02 | 2023-02-08 | 278 | 278.11 | 278.33 | -0.12 | 1 | 38 | True | No | No* | `[86.74246, 21.87917, 86.77331, 21.9]` |
| `19372505` | 2023-02-22 | 2023-03-01 | 236 | 235.33 | 235.52 | 0.21 | 1 | 30 | True | No | Yes | `[86.71187, 22.10833, 86.73373, 22.125]` |
| `19375200` | 2023-02-24 | 2023-03-03 | 385 | 385.12 | 385.39 | -0.10 | 1 | 39 | True | No | Yes | `[86.42704, 22.17917, 86.4611, 22.20417]` |
| `19374372` | 2023-02-25 | 2023-03-05 | 450 | 449.30 | 449.63 | 0.08 | 1 | 38 | True | No | No* | `[86.47201, 22.25833, 86.49837, 22.2875]` |
| `19377123` | 2023-02-25 | 2023-03-01 | 214 | 213.97 | 214.10 | -0.05 | 2 | 28 | True | No | Yes | `[86.10639, 21.98333, 86.13138, 22.0]` |
| **`19381601`** | **2023-02-27** | **2023-03-04** | **450** | **449.33** | **449.61** | **0.09** | **1** | **43** | **True** | **Yes*** | **Yes** | `[86.18898, 22.0, 86.22747, 22.02083]` |
| `19379823` | 2023-03-01 | 2023-03-06 | 1,327 | 1,326.77 | 1,327.47 | -0.04 | 2 | 77 | True | No | Yes | `[85.95124, 22.17917, 86.01035, 22.225]` |
| `19380801` | 2023-03-01 | 2023-03-06 | 1,028 | 1,027.18 | 1,027.70 | 0.03 | 1 | 74 | True | No | No* | `[85.91542, 22.08333, 85.9717, 22.12917]` |
| `19382349` | 2023-03-01 | 2023-03-02 | 86 | 85.59 | 85.64 | 0.42 | 2 | 18 | True | No | Yes | `[86.16873, 21.975, 86.19373, 21.97917]` |
| `19385458` | 2023-03-01 | 2023-03-07 | 878 | 877.15 | 877.81 | 0.02 | 1 | 68 | True | No | Yes | `[86.55691, 21.9625, 86.6071, 22.0125]` |
| `19386065` | 2023-03-01 | 2023-03-04 | 64 | 64.19 | 64.23 | -0.36 | 1 | 11 | True | No | Yes | `[86.16627, 22.0375, 86.1778, 22.04583]` |
| `19381840` | 2023-03-02 | 2023-03-02 | 107 | 106.98 | 107.05 | -0.05 | 1 | 15 | True | No | Yes | `[86.36398, 22.22083, 86.38068, 22.23333]` |
| `19385644` | 2023-03-02 | 2023-03-05 | 171 | 171.16 | 171.27 | -0.16 | 3 | 33 | True | No | Yes | `[86.24604, 21.5125, 86.28234, 21.52917]` |
| **`19385735`** | **2023-03-02** | **2023-03-06** | **128** | **128.37** | **128.46** | **-0.36** | **1** | **20** | **True** | **Yes** | **Yes** | `[86.43166, 22.00417, 86.45218, 22.01667]` |
| `19387031` | 2023-03-02 | 2023-03-05 | 107 | 107.00 | 107.05 | -0.05 | 1 | 15 | True | No | Yes | `[86.00452, 22.22917, 86.01863, 22.24167]` |
| `19387267` | 2023-03-02 | 2023-03-05 | 64 | 64.19 | 64.23 | -0.36 | 2 | 14 | True | No | Yes | `[86.17407, 21.95, 86.19204, 21.95833]` |
| `19385304` | 2023-03-03 | 2023-03-06 | 343 | 342.33 | 342.56 | 0.13 | 2 | 36 | True | No | Yes | `[86.32165, 22.03333, 86.3459, 22.06667]` |
| `19385040` | 2023-03-04 | 2023-03-06 | 107 | 106.98 | 107.05 | -0.05 | 1 | 16 | True | No | Yes | `[86.3399, 22.10417, 86.354, 22.11667]` |
| `19385195` | 2023-03-04 | 2023-03-08 | 364 | 363.79 | 363.98 | 0.01 | 1 | 28 | True | No | Yes | `[85.94647, 22.1375, 85.9766, 22.15833]` |
| **`19385301`** | **2023-03-04** | **2023-03-08** | **771** | **770.21** | **770.77** | **0.03** | **3** | **72** | **True** | **Yes*** | **Yes** | `[86.41291, 22.02083, 86.47059, 22.05833]` |
| `19385302` | 2023-03-04 | 2023-03-06 | 150 | 149.77 | 149.87 | 0.09 | 1 | 23 | True | No | Yes | `[86.3537, 22.04167, 86.37169, 22.05833]` |
| `19388554` | 2023-03-06 | 2023-03-06 | 86 | 85.59 | 85.64 | 0.42 | 2 | 18 | True | No | Yes | `[86.15301, 21.94167, 86.16761, 21.95833]` |

### Boundary-Crossing Events (`*`)
| Event `id` | Full UTM Area (ha) | Inside Full Tile (ha) | Inside Core Bbox (ha) | Note |
|---:|---:|---:|---:|---|
| `19374372` | 449.30 | 2.76 | 0.00 | Northern tile edge graze |
| `19330713` | 278.11 | 194.14 | 0.00 | Eastern tile edge |
| `19380801` | 1,027.18 | 765.75 | 0.00 | Western tile edge |
| `19381601` | 449.33 | 449.33 | **398.27** | Crosses western/northern core edge |
| `19385301` | 770.21 | 770.21 | **4.59** | Northern core edge graze |

*Wholly inside core:* `19385735` (**128.37 ha**). Total clipped inside core = **531.23 ha**.  
*Nearest non-core tile events:* `19382349` (`0.47 km`), `19387267` (`0.65 km`), `19385304` (`1.33 km`), `19385302` (`2.25 km`), `19386065` (`2.98 km`).

---

## 6. Cross-Comparison: GlobFire 2021 & FIRMS VIIRS 2023 (Contextual Only)

### GlobFire 2021 vs. GlobFire 2023 (Similipal)
| Metric | GlobFire 2021 (`globfire_2021_valid.geojson`) | GlobFire 2023 (this audit) |
|---|---:|---:|
| Date Range (`initialdate` / `finaldate`) | `2021-02-09 .. 2021-03-13` | `2023-02-02 .. 2023-03-08` |
| Events Intersecting Full Tile | 137 | 22 |
| Full-Polygon Sum Area (UTM 45N) | 55,203.44 ha | 7,788.41 ha |
| Events Intersecting Core Bbox | 17 | 3 |
| Clipped Area Inside Core Bbox (UTM 45N) | 4,126.76 ha | 531.23 ha |

### FIRMS VIIRS 375 m SP 2023 Proximity to the 22 GlobFire 2023 Polygons
| Metric | Full Tile (`4,643` pts) | Core Bbox (`707` pts) |
|---|---:|---:|
| Inside polygon (`0 m`) | 341 (`7.3%`) | 34 (`4.8%`) |
| Within `<= 500 m` | 721 (`15.5%`) | 68 (`9.6%`) |
| Within `<= 1,000 m` | 954 (`20.5%`) | 92 (`13.0%`) |
| Within `<= 2,000 m` | 1,359 (`29.3%`) | 156 (`22.1%`) |
| Median distance | `5,480 m` | `8,172 m` |
| Max distance | `43,368 m` | `27,896 m` |

- **Temporal mismatch / omission signal:** Core FIRMS 2023 recorded detections in **Jan (`3`)**, **Feb (`21`)**, **Mar (`517`)**, and **Apr (`166`, peak `2023-04-13` = `43`)**, whereas GlobFire 2023 has **0** polygons in the entire tile in Jan and Apr (`April 2023` core FIRMS `min dist = 702 m`, `median = 12,176 m`).
- This confirms substantial complementarity between `375 m` VIIRS active-fire detections and `~500 m` `MCD64A1`-derived GlobFire perimeters — and reinforces that **GlobFire 2023 must only be used as an event-level contextual reference, never as 20 m pixel-level ground truth.**

---

## 7. Audit Constraints Verification

- Original `/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz`: **NOT clipped, reprojected, overwritten, moved, or modified** (SHA-256 identical before and after audit).
- Temporary scratch copy (`globfire_2023_readonly.gpkg`): opened strictly with SQLite URI `?mode=ro` and removed after audit completion.
- Model checkpoints, training data, thresholds, splits, and existing workflow outputs: **untouched**.
- No Git operations performed.

---

## 8. Recommended Next Step (Awaiting Approval)

If you want to integrate GlobFire 2023 into the Phase 2 Similipal reference set:
1. Export a **separate, read-only derived subset** (e.g., `globfire_2023_similipal_tile.geojson` with all `22` events and `globfire_2023_similipal_core.geojson` with the `3` core-intersecting events, preserving original IDs/dates/`area_ha` plus `EPSG:32645` computed areas) while keeping `/Users/pragya/Downloads/Papers major/GlobFire_2023/globfire_2023.gpkg.gz` intact.
2. Tag it strictly as **event-level contextual reference (MODIS ~500 m lineage; NOT 20 m pixel ground truth)** in `phase2_prepared_data_inventory.csv`.
3. Optionally pair it visually with the verified **FIRMS VIIRS 2023** detections and **Sentinel-2 20 m** imagery — especially noting the unmapped **April 2023** core FIRMS cluster and northern-edge March 2023 events.
