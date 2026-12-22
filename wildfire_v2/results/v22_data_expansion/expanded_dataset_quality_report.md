# V2.2 — Expanded FLOGA Dataset Quality Report (`46` Total Local Events)

**Date:** 2026-12-22  
**Manifest:** [expanded_event_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv)  
**Important:** Existing legacy `norm_stats.json` was **NOT modified**. Recomputing `train_only` normalization statistics for the expanded `34`-event training split must be done cleanly inside V2.4 (stored as a **new V2 norm-stats file**, never overwriting legacy stats!).

---

## 1. Before vs. After Expansion Summary

| Metric | Legacy Local (`Phase 1–6B.4`) | **V2.2 Expanded (`Tier B`)** | Gain |
|---|---:|---:|---:|
| **Total unique `(Year, ID)` events** | `16` | **`46`** | **`2.88×`** |
| **`train` events (`sen2_20` / `sen2_60`)** | `9` (`1` / `8`) | **`34`** (`5` / `29`) | **`3.78×`** (`20m: 5.0×!`) |
| **`val` events (`sen2_20` / `sen2_60`)** | `5` (`1` / `4`) | **`10`** (`1` / `9`) | **`2.00×`** |
| **`test` events *(LOCKED, unchanged)*** | `2` (`1` / `1`) | **`2`** (`1` / `1`) | unchanged |
| **Years covered (`train` / `val`)** | `2017, 2019–2021` (**missing `2018`!**) | **`2017–2021` (all 5!)** | **`+6` `2018` events!** |
| **New `dNBR` Cohen's `d` quality** | `val` had `2` negative-`dNBR` fires | **ALL `30/30` new events have `d ≥ +1.038`!** | huge boost! |

### Year Breakdown Across Splits (`46` Total Events)

| Split | `2017` | `2018` | `2019` | `2020` | `2021` | Total |
|---|---:|---:|---:|---:|---:|---:|
| **`train`** | `6` | **`5`** | `2` | `9` | `12` | **`34`** |
| **`val`** | `3` | **`1`** | `1` | `3` | `2` | **`10`** |
| **`test` *(locked)*** | `0` | `0` | `1` | `0` | `1` | **`2`** |

---

## 2. Quality Highlights of the `30` Newly Downloaded Events

- **Optical burn separability (`dNBR` Cohen's `d`):**
  - Range across all `30` new events: **`+1.0381` to `+4.1692`** (**`30 / 30`** exceed the V2.1 observable threshold of `d ≥ 0.50`!).
  - **`5` new `val` events** (Cyclades + East Aegean) **all** have `dNBR d = +2.2168 to +3.0269` and **`0.00%–13.55%` true in-swath cloud/shadow**, raising **observable `val` events from `2` → `7` (`3.5×`)**!
- **New `sen2_20_mod_500` `train` events (`4` events across 4 years × 4 regions):**
  - `2020/786861_351` (Thrace/Evros): **`7,473`** valid burned px, `d = +3.0132`, `cldA_true = 23.93%`
  - `2017/517631_378` (Ionian Islands): **`2,933`** valid burned px, `d = +3.3473`, `cldA_true = 0.22%`
  - `2021/877515_493` (Rhodes/Dodecanese): **`1,774`** valid burned px, `d = +2.3636`, `cldA_true = 0.28%`
  - `2018/571879_115` (Crete): **`1,489`** valid burned px, `d = +1.0381`, **`cldA_true = 49.33%`** *(borderline high cloud — flagged for transparency; still retains `1,489` valid burned px!)*
- **Total newly added valid burned pixels:**
  - `25` new `train` events add **`20,418`** unique valid burned pixels (`+130%` on top of the legacy `15,713`, reducing `2019/662850_102`'s share from **`83.1%` → `~36.1%`**!).
  - `5` new `val` events add **`1,991`** valid burned pixels (`+81.7%` on top of the legacy `2,436`!).
- **Resolution & normalization hygiene:** `sen2_20` (`B8A` idx `9`, 10 bands) and `sen2_60` (`B8A` idx `10`, 11 bands) remain cleanly tagged in `expanded_event_manifest.csv` and loaded **by header name only**.
