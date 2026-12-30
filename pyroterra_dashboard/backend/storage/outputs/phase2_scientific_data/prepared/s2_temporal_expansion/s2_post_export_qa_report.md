# Phase 2 — Sentinel-2 L2A Post-Export QA Report

**Date:** 2026-12-29  
**Downloads folder:** `backend/storage/outputs/phase2_scientific_data/prepared/s2_temporal_expansion/downloads/PyroTerra_Similipal_Phase2_S2_Core20m/`  
**Task log verified against:** `s2_export_tasks_log.json` (`24` submitted tasks under project `sonic-platform-458519-a6`)  
**Overall QA Status:** **`PASS` (with 3 non-critical radiometric warnings; `0` failures, `0` missing files)**

**Protection verified:** Zero files repaired, renamed, or overwritten. Zero model training or threshold/split changes. All **`22/22`** original Similipal workflow artifact SHA-256 hashes remain **UNCHANGED**.

---

## 1. Completeness & Grid Alignment Summary

| Check | Expected | Observed | Status |
|---|---|---|---:|
| Expected `.tif` exports (`12` SR + `12` SCL) | `24` | `24` (`0` missing, `0` unexpected `.tif`) | **PASS** |
| Extra non-`.tif` files in `downloads/` | `0` | `1` (macOS Finder metadata outside TIFF subfolder) | **NOTE** |
| Unique SHA-256 hashes | `24` | `24/24` unique, readable by `rasterio` | **PASS** |
| CRS (all 24 files) | `EPSG:32645` | `EPSG:32645` (`24/24`) | **PASS** |
| Dimensions (all 24 files) | `1660 × 1667` | `1660 × 1667` (`24/24`) | **PASS** |
| Transform (all 24 files) | `(20, 0, 417260, 0, -20, 2435260)` | Exact match vs `sim_9dfa10d473/s2_pre_clip.tif`, `terrain_5band_core_20m.tif`, `watershed_hybas_l12_core_20m.tif` | **PASS** |
| Bounds (all 24 files) | `(417260, 2401920, 450460, 2435260)` | Exact match (`24/24`) | **PASS** |
| SR bands / order / dtype / NoData | `10` (`B2–B8,B8A,B11,B12`), `uint16`, `65535` | Exact match (`12/12`), all tiled COGs | **PASS** |
| SCL bands / dtype / NoData / classes | `1` (`SCL`), `uint8`, `0`, values ⊆ `[0..11]` | Exact match (`12/12`) | **PASS** |
| SR `NoData=65535` vs `SCL==0` pair parity | `0` mismatch px | `0` mismatch px (`12/12` dates, `0.0%` NoData) | **PASS** |
| Radiometric scaling (`COPERNICUS/S2_SR_HARMONIZED`) | No `+1000` BOA offset | `B2 < 1000 DN`: **`89.76%–99.98%`** (do **NOT** subtract `1000`!) | **PASS** |
| Actual total disk size | `~492 MB` initial est. | **`891.52 MB`** (`73.1–76.3 MB`/COG SR w/ overviews, `0.07–0.19 MB`/SCL) | **INFO** |

---

## 2. Per-File QA Table (All 24 Exports)

Full machine-readable table with exact 64-character SHA-256 hashes: `s2_post_export_qa_table.csv` & `s2_post_export_qa.json`.

| Season | Date | Stage | Type | Size (MB) | NoData % | Cloud/SCL Bad % | `B2` min/p1/med/p99 (`<1k%`) or SCL Uniq | Status / Note |
|---|---|---|---|---:|---:|---:|---|---|
| `2021` | `2021-01-17` | `early_pre` | SR | `74.413` | `0.0%` | — | `0/0/320/1777` (`89.76%`) | **PASS_WITH_WARNING** (`71,835` `B2==0` px; see §3) |
| `2021` | `2021-01-17` | `early_pre` | SCL | `0.092` | `0.0%` | `0.01%` | `[2,4,5,7,8,10]` | **PASS** |
| `2021` | `2021-02-01` | `pre` | SR | `73.265` | `0.0%` | — | `5/107/214/769` (`99.90%`) | **PASS** |
| `2021` | `2021-02-01` | `pre` | SCL | `0.081` | `0.0%` | `0.02%` | `[2,4,5,7,10]` | **PASS** |
| `2021` | `2021-02-21` | `early_fire` | SR | `73.145` | `0.0%` | — | `76/235/416/893` (`99.47%`) | **PASS** |
| `2021` | `2021-02-21` | `early_fire` | SCL | `0.186` | `0.0%` | `0.25%` | `[2,3,4,5,7,8,9]` | **PASS** |
| `2021` | `2021-03-03` | `peak_fire` | SR | `73.879` | `0.0%` | — | `158/258/386/821` (`99.86%`) | **PASS** |
| `2021` | `2021-03-03` | `peak_fire` | SCL | `0.148` | `0.0%` | `0.00%` | `[2,4,5,7]` | **PASS** |
| `2021` | `2021-04-17` | `mid_post` | SR | `76.270` | `0.0%` | — | `145/234/364/703` (`99.98%`) | **PASS** |
| `2021` | `2021-04-17` | `mid_post` | SCL | `0.149` | `0.0%` | `0.00%` | `[2,4,5,7]` | **PASS** |
| `2021` | `2021-05-12` | `late_post` | SR | `75.162` | `0.0%` | — | `118/300/378/699` (`99.89%`) | **PASS** |
| `2021` | `2021-05-12` | `late_post` | SCL | `0.069` | `0.0%` | `0.16%` | `[2,3,4,5,7,8,9]` | **PASS** |
| `2023` | `2023-01-12` | `early_pre` | SR | `73.356` | `0.0%` | — | `0/87/184/723` (`99.97%`) | **PASS_WITH_WARNING** (`3` `B2==0` px — negligible) |
| `2023` | `2023-01-12` | `early_pre` | SCL | `0.072` | `0.0%` | `0.00%` | `[2,4,5]` | **PASS** |
| `2023` | `2023-02-11` | `late_pre` | SR | `73.184` | `0.0%` | — | `78/182/286/793` (`99.94%`) | **PASS** |
| `2023` | `2023-02-11` | `late_pre` | SCL | `0.096` | `0.0%` | `0.00%` | `[2,4,5,7]` | **PASS** |
| `2023` | `2023-02-21` | `early_fire` | SR | `73.114` | `0.0%` | — | `123/201/314/802` (`99.93%`) | **PASS** |
| `2023` | `2023-02-21` | `early_fire` | SCL | `0.098` | `0.0%` | `0.00%` | `[2,4,5,7]` | **PASS** |
| `2023` | `2023-03-03` | `peak_fire` | SR | `73.779` | `0.0%` | — | `170/249/383/830` (`99.89%`) | **PASS** |
| `2023` | `2023-03-03` | `peak_fire` | SCL | `0.159` | `0.0%` | `0.04%` | `[2,3,4,5,7,8,9,10]` | **PASS** |
| `2023` | `2023-04-12` | `mid_post` | SR | `75.213` | `0.0%` | — | `231/294/406/757` (`99.94%`) | **PASS** |
| `2023` | `2023-04-12` | `mid_post` | SCL | `0.098` | `0.0%` | `0.00%` | `[2,4,5,7]` | **PASS** |
| `2023` | `2023-05-07` | `late_post` | SR | `75.416` | `0.0%` | — | `0/284/399/787` (`99.44%`) | **PASS_WITH_WARNING** (`564` `B2==0` px; `98.4%` are `SCL=3/8`!) |
| `2023` | `2023-05-07` | `late_post` | SCL | `0.075` | `0.0%` | `1.32%` | `[2,3,4,5,7,8,9]` | **PASS** |

---

## 3. Diagnostic Note on Warnings (`B2 == 0` Clamped Pixels — NOT File Corruption)

1. **`2021-01-17` (`early_pre`, `71,835` px = `2.60%` `B2 == 0`):**
   - `ALL_BANDS == 0` count is **`0` px**; **`B5, B6, B7, B8, B8A, B11, B12` have `0` zeros**.
   - `71,813 / 71,835` (`99.97%`) are `SCL = 4` (Vegetation) with `B4_med = 107` (vs `413` outside) and intact `B8_med = 2149` / `B12_med = 538`.
   - **Cause:** Atmospheric over-correction under winter haze/shadow clamping negative `B2` reflectance to `0` in `COPERNICUS/S2_SR_HARMONIZED` (`B2_p99 = 1777` also indicates patchy winter mist/haze).
   - **Guidance:** Safe for **`NDVI`, `NDMI`, `NBR`** (none use `B2`). **Caution** if using `2021-01-17` as a `B02`-dependent ML model input — prefer `2021-02-01` or `2021-02-06` as cleaner pre-fire ML anchors!
2. **`2023-05-07` (`late_post`, `564` px = `0.020%` `B2 == 0`):**
   - `555 / 564` (`98.4%`) are `SCL = 3` (Cloud Shadow) and `9` are `SCL = 8` (Cloud) — **`100%` automatically removed** by standard `SCL` masking `[0,1,3,8,9,10,11]`.
3. **`2023-01-12` (`early_pre`, `3` px = `0.0001%` `B2 == 0`):** Negligible.

---

## 4. Missing / Failed Files Report
- **Missing files:** **None (`0 / 24`)**.
- **Failed files:** **None (`0 / 24`)**.
- **Original data/workflow protection:** `22/22` original Similipal artifact SHA-256 hashes verified unchanged.

---

## 5. Updated Inventory & Output Files
- `s2_post_export_qa_report.md` (this report)
- `s2_post_export_qa_table.csv` (`24` rows with all metrics & SHA-256)
- `s2_post_export_qa.json` (complete structured QA + SR/SCL pair checks)
- `../phase2_prepared_data_inventory.csv` (updated non-destructively with all `24` verified downloads + QA logs)

**Ready for downstream Phase 2/3 scientific analysis:** Complete **`8`-date/season (`2021` & `2023`)** pixel-aligned `20 m` Sentinel-2 L2A time series is now verified locally (`EPSG:32645`, `1660 × 1667`, exact match to `terrain_5band_core_20m.tif` and `watershed_hybas_l12_core_20m.tif`).
