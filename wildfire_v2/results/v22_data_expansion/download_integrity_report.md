# V2.2 Stage 4 — Download Integrity, Alignment & Spatial Leakage Report

**Date:** 2026-12-22  
**Destination Directory:** [wildfire_v2/data/floga_expansion_tier_b/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/data/floga_expansion_tier_b/) *(isolated from legacy `datasets/floga/`!)*  
**Execution Log:** [download_execution_log.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/download_execution_log.csv) (`330` file records = `30` events × `11` core GeoTIFFs)  
**Machine-Readable Report:** [_v22_integrity_report.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/_v22_integrity_report.json)

---

## 1. File, Checksum & GeoTIFF Integrity Summary

| Integrity Check | Result | Status |
|---|---|---|
| Events downloaded / integrity validated | **`30 / 30`** (`25` `train` + `5` `val`) | **PASS** |
| Total GeoTIFF files downloaded & logged | **`330 / 330`** (`11` core files × `30` events) | **PASS** |
| Missing or empty SHA-256 checksums | **`0`** (`330` computed; `270` unique — identical same-tile `sea_mask`/`clc_mask` account for shared hashes) | **PASS** |
| Exact file size vs. tar header size mismatches | **`0`** | **PASS** |
| Corrupted / unreadable GeoTIFFs (`rasterio.open`) | **`0`** | **PASS** |
| Canonical 9 S2 bands (`B02..B07,B8A,B11,B12`) present by header name | **`30 / 30`** | **PASS** |
| S2 before/after/label/cloud/sea/clc spatial shape, CRS & transform aligned | **`30 / 30`** | **PASS** |
| `MODIS_500_before/after/label` shape aligned | **`30 / 30`** *(zero 2017 height mismatches!)* | **PASS** |
| `NaN` / `Inf` values in raw reflectance rasters | **`0 / 30`** | **PASS** |
| Duplicate `(Year, ID)` fire keys across all `46` local events (`16` legacy + `30` new) | **`0`** (`46 / 46` unique) | **PASS** |
| Total extracted size (`sum(file_size_bytes)`) | **`15.8715 GB`** (`15,871,541,091` bytes; `15 GiB` `du -sh`) | **PASS (< `16.77 GB` cap)** |
| Remaining free disk space | **`66.43 GiB`** *(well above `10 GiB` safety floor!)* | **PASS** |

*Note on network transfer accounting:* Stage 1 tar-header scan (`7.40 MB`) + mask pre-gate (`1.41 GB`) + `task-1000` (`6.90 GB` + 1 partial timeout chunk) + `task-1010` (`8.97 GB`, skipping the 26 already-complete events) = **`~17.3 GB` total network transfer** (within the approved `~17.57 GB` estimate!).

---

## 2. Actual Post-Download Raster Bounding-Box Leakage Audit

Using **actual GeoTIFF raster bounds** (much wider than fire polygons because Sentinel-2 tiles span `~110×110 km`!):
- **`val` vs. locked `test`:** **`max IoU = 0.000000`** (`0` overlapping pairs!).
- **Burned-area (`label == 1`) pixel overlap across ALL splits:** **`0` pixels** (`pos = 0` inside every single corner-touch intersection checked!).
- **Minor background tile-corner overlaps detected (`13` pairs, `IoU = 0.0042–0.0538`):**

| Pair Type | Event A | Event B | Tile-Box IoU | Intersection `pos` (`label==1`) | Intersection Unburned Land px |
|---|---|---|---:|---:|---:|
| `train_vs_test` | `2020/766939_86` | `2019/637342_48` *(locked test)* | `0.0407` | **`0` / `0`** | `229,936` / `271,222` (`0.108°` east edge) |
| `train_vs_val` | `2021/880695_614` | `2017/517401_373` | `0.0538` | **`0` / `0`** | `200,203` / `188,502` |
| `train_vs_val` | `2017/517631_378` | `2020/786775_345` | `0.0490` | **`0` / `0`** | `1,814,028` / `205,924` |
| `train_vs_val` | `2021/877515_493` | `2021/871351_293` | `0.0043` | **`0` / `0`** | `255,200` / `8,267` |

*(Plus 9 smaller corner pairs with `IoU = 0.0042–0.0058`.)*

### Non-Destructive Mitigation Required for V2.4/V2.5 Training
**Do NOT delete events or modify the locked `test` split.** Instead, when building the V2.4 training negative-crop sampler:
1. Exclude training **negative background crop anchors** falling inside any `val` or locked `test` raster bounding box (prevents reusing any corner unburned land patch across splits!).
2. Keep `2020/766939_86` transparently flagged in the manifest (`overlap_note`).

---

## 3. Legacy Preservation Verification
- `datasets/floga/` remains **`9.7G`** (unchanged!).
- Existing `train` (`9`), `val` (`5`), and locked `test` (`2`) splits and `norm_stats.json` were **NOT modified**.
- All Phase 1–6B.4 reports, checkpoints, and V2.1 scripts/notebooks remain completely untouched.
