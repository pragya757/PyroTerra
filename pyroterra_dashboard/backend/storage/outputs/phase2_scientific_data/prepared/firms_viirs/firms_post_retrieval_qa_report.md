# Phase 2 — NASA FIRMS VIIRS 375 m SP Post-Retrieval Scientific QA Report

**Date:** 2026-12-29  
**Directory:** `backend/storage/outputs/phase2_scientific_data/prepared/firms_viirs/`  
**Overall QA Status:** **`PASS`** (`96/96` HTTP 200, `96/96` SHA-256 intact, `0` missing fields, `0` bad coords, `0` within-product duplicates, `0` key leaks, `22/22` original Similipal workflow hashes unchanged)

> **Critical Scientific Caveat:** NASA FIRMS VIIRS `375 m` detections are **active-fire thermal-anomaly POINT observations** — **NOT** `20 m` burned-area masks or pixel-level ground truth. Missing detection dates indicate **zero thermal detections returned** (HTTP 200), **NOT** missing satellite coverage or absence of sub-canopy/low-intensity smoldering fire.

---

## 1. API Completeness, Availability & Security Verification

| Check | Expected | Observed | Status |
|---|---|---|---|
| Live archive availability (`raw_data_availability.csv`, SHA verified) | Full `2021` & `2023` coverage | `VIIRS_SNPP_SP`: `2012-01-20..2026-09-30`; `VIIRS_NOAA20_SP`: `2018-04-01..2026-09-30` | **PASS** |
| Area API requests (`2` products × `2` seasons × `24` windows) | `96` | `96/96` returned **`HTTP 200`** (`0` errors, `0` error bodies) | **PASS** |
| Raw chunk preservation (`raw_chunks/`, `1.068 MB`) | `96` files | `96/96` on disk, `0` orphans, `96/96` SHA-256 match manifest | **PASS** |
| API key redaction check | `0` leaks | All logged URLs use `[REDACTED]`; no key stored in any JSON/CSV | **PASS** |
| Date-window & bounding-box boundary check | `0` outside | `0` rows outside requested dates; `0` rows outside `FULL_BBOX` (`85.93244,21.44255,86.76355,22.25887`) | **PASS** |
| Core bbox tagging (`86.19832,21.71883,86.52100,22.02128`) | `0` mismatches | `0` mismatches across all `14,067` total records | **PASS** |
| Raw → merged CSV → GeoJSON → QA summary reconciliation | Exact match | Exact match for both `2021` & `2023` (SHA-256 verified) | **PASS** |
| Existing Similipal workflow artifact hashes | `22/22` unchanged | **`22/22` unchanged** | **PASS** |

---

## 2. Season-by-Season Record Counts & Distributions

| Metric | `similipal_2021` (`2021-01-17..2021-05-12`) | `similipal_2023` (`2023-01-12..2023-05-07`) |
|---|---:|---:|
| Raw sum across `48` chunks | `9,424` | `4,643` |
| Exact accidental duplicates removed | `0` | `0` |
| Merged CSV / GeoJSON records | **`9,424` / `9,424`** | **`4,643` / `4,643`** |
| Inside core bbox (`in_core_bbox=True`) | **`2,417`** (`25.6%`; `n+h=2,139`, `l=278`) | **`707`** (`15.2%`; `n+h=628`, `l=79`) |
| Outside core (remainder of full tile) | `7,007` (`74.4%`) | `3,936` (`84.8%`) |
| By product (`SNPP` / `NOAA-20`) | `4,922` (`N`) / `4,502` (`N20`) | `2,155` (`N`) / `2,488` (`N20`) |
| Processing version / instrument | `version = 2`, `VIIRS` (`100%`) | `version = 2`, `VIIRS` (`100%`) |
| Confidence (`high` / `nominal` / `low`) | `77` / `7,899` / `1,448` | `27` / `4,002` / `614` |
| Day / Night overpass (`D` / `N`) | `4,405` / `5,019` (`53.3%` night!) | `2,234` / `2,409` (`51.9%` night!) |
| Fire `type` (`0`=veg / `3`=other-static) | `9,424` / `0` | `4,641` / **`2`** *(see note §4)* |
| Missing essential fields | **`0`** (`{}`) | **`0`** (`{}`) |
| FRP (MW): min / median / p95 / max | `0.09` / `2.22` / `8.76` / `73.16` | `0.19` / `1.94` / `8.11` / `56.80` |
| Unique active-fire dates (`SNPP` / `NOAA-20` / both) | `88` / `83` / `74` | `75` / `80` / `64` |
| Monthly counts (`Jan / Feb / Mar / Apr / May`) | `47 / 1,018 / 7,938 / 420 / 1` | `64 / 687 / 3,563 / 327 / 2` |
| **Peak 5 active-fire days** | `03-06` (`1,758`), `03-07` (`1,440`), `03-05` (`752`), `03-08` (`713`), `03-09` (`421`) | `03-05` (`673`), `03-04` (`609`), `03-06` (`451`), `03-03` (`318`), `03-08` (`234`) |
| Inside `GlobFire 2021` window (`02-09..03-13`) | `6,929 / 9,424` (`73.5%`) | N/A |

---

## 3. Duplicates vs. Genuine Cross-Satellite Observations

- **Accidental within-product duplicates** `(source_product, acq_date, acq_time, lat, lon)`: **`0`** in `2021`, **`0`** in `2023`.
- **Exact identical cross-satellite coordinates** (same date + day/night): **`0`** in `2021`, **`0`** in `2023`.
- **Genuine cross-satellite co-detections** (different satellite, same UTC date & day/night, `≤ 500 m` apart): **`2,133`** `SNPP` points in `2021` and **`811`** in `2023`.
  - These are **independent dual-satellite confirmations** (Suomi-NPP + NOAA-20 separated by `~50` min overpass offset), **NOT** duplicate bugs. **Do NOT drop them** for temporal timing; **DO NOT double-count** `SNPP + NOAA-20` raw point sums as unique burned area!

---

## 4. Empty Windows & Minor Data-Quality Notes

- **`11` empty windows (`HTTP 200`, `0` detections returned — NOT missing/failed requests!):**
  - `2021`: `SNPP` (`05-02..05-06`, `05-12`), `NOAA-20` (`05-02..05-06`, `05-07..05-11`, `05-12`) — late post-fire tail after seasonal containment.
  - `2023`: `SNPP` (`04-22..04-26`, `04-27..05-01`, `05-07`), `NOAA-20` (`03-18..03-22`, `04-22..04-26`, `05-07`) — post-fire tail + brief mid-March lull (`03-18..03-22`, likely low fire activity or cloud obscuration; do not equate zero detections with unavailable satellite data!).
- **`2` `type = 3` non-vegetation/offshore flags in `2023` (left intact in raw/merged files):**
  - `VIIRS_SNPP_SP` (`2023-03-08 19:39 UTC`, `21.44430°N, 86.59388°E`, `FRP=1.1 MW`, `in_core_bbox=False`)
  - `VIIRS_NOAA20_SP` (`2023-03-08 20:28 UTC`, `21.44465°N, 86.59433°E`, `FRP=0.9 MW`, `in_core_bbox=False`)
  - Both sit on the extreme southern edge of the full tile (`~30 km` south of the Similipal core), co-detected `49` min apart — recommend filtering `type == '0'` (or `in_core_bbox == True`) during downstream forest-fire analysis.
- **Note on `2021` `S2` date alignment:** Our `8`-date S2 series captures `2021-03-03` right at the start of the `Mar 5–8` peak, and `2021-03-28` cleanly after `94%+` of active fire detections finished.

---

## 5. Provenance & Updated Inventory
- **Added `10` FIRMS entries** non-destructively to `../phase2_prepared_data_inventory.csv` (now **`51` total rows**), plus `96` verbatim raw chunk CSVs (`1.068 MB`) verified in `firms_retrieval_manifest.json`.
- **Machine-readable audit JSON:** `firms_post_retrieval_audit.json`.
- **Next step:** These `14,067` active-fire points (`2,417` core in `2021`, `707` core in `2023`) are now ready as **active-fire timing/corroboration context** alongside our `8`-date S2 L2A time series, `terrain_5band_core_20m.tif`, and `watershed_hybas_l12_core_20m.tif` (keeping blinded manual annotation strictly free of model predictions).
