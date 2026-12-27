# PyroTerra V2.8.1 — FLOGA Locked-Test ↔ burn2scar Spatial Leakage Investigation Report

**Audit Date:** 2026-12-23  
**Scope:** Strictly read-only geometric, pixel-level, and temporal investigation of all **10** bounding-box contact pairs between the **2 locked FLOGA test events** (`2019/637342_48`, `2021/887929_754`) and **5 `burn2scar` `train` fires** (`effis_218895`, `effis_221043`, `effis_231926`, `effis_237462`, `effis_54719`).  
**Common Metric CRS:** `EPSG:32635` (UTM Zone 35N, Northern Greece); pixel comparisons performed via nearest-neighbor reprojection onto each `burn2scar` `10 m` tile grid (`256×256`).

## 1. Executive Verdict

**CRITICAL LEAKAGE CONFIRMED ON `1 OF 10` PAIRS (`P10`):**
- **`P10`: `FLOGA 2021/887929_754` (LOCKED TEST) ↔ `burn2scar effis_54719` (`TRAIN`)** is a **CONFIRMED SHARED WILDFIRE EVENT (`Class D`, High confidence)**!
  - Same exact fire season (`2021`), same exact region (`Κεντρική Μακεδονία, EL`, `2021-09-01`, `508 ha`), distance **`0.01 km` (`10 m`)**.
  - **Raw burned-pixel intersection:** **`35,543` `10 m` pixels (`355.43 ha`)** = **`70.50%` of the ENTIRE locked FLOGA test fire's burned area** AND **`97.88%` of `effis_54719`'s burned area (`36,311` px)**.
  - **Valid shared-pixel intersection (`FLOGA label==1` & `b2s fresh_burn==2`, `age=24 d`):** **`17,330` px** (**`IoU = 0.9288`**, **`Dice = 0.9631`**; `0` old-burn, `0` older-burn).
  - Second `burn2scar` pass (`2022-05-25`, `age=265.5 d`) matches the exact same **`35,543` px**!
- **All other `9` pairs (`P01–P09`) are `Class B` (image-footprint overlap, ZERO burned-pixel overlap, High confidence):**
  - **`0`** FLOGA target-burn (`label==1`) pixels, **`0`** FLOGA other-fire (`label==2`) pixels, **`0`** burned-pixel intersection across all 9 pairs.
  - **`P01` & `P06` (`effis_218895`, 2023):** `60,425` px inside the outer rectangular FLOGA raster grid (`5,111` nodata `255`), **`0` px inside FLOGA's observed swath**, `40.81 km` / `57.96 km` from the FLOGA burn scar.
  - **`P02–P05`, `P07–P09`:** `65,532–65,536` `10 m` px inside FLOGA's observed swath, **`29.28 km` to `133.29 km`** from the FLOGA burn scar, and `2–5` fire seasons later (`P05` is `2021`, `62.15 km` from `2019/637342_48`).

## 2. Complete 10-Pair Classification Table

| Pair | FLOGA Test Event | `burn2scar` Fire (Train) | Fire Date (`b2s`) | B2S Area (ha) | Swath Overlap (10 m px) | Dist. to FLOGA Burn (km) | Raw Burn Inter. (px) | Valid Burn Dice | Class | Confidence |
|---:|---|---|---|---:|---:|---:|---:|---:|:---:|:---:|
| `P01` | `2019/637342_48` | `effis_218895` | `2023-08-21` | `1359` | `0` *(fill/nodata)* | `40.81` | `0` | `0.0000` | **`B`** | High |
| `P02` | `2019/637342_48` | `effis_221043` | `2023-09-20` | `15` | `65,532` | `133.29` | `0` | `0.0000` | **`B`** | High |
| `P03` | `2019/637342_48` | `effis_231926` | `2024-06-18` | `43` | `65,536` | `105.75` | `0` | `0.0000` | **`B`** | High |
| `P04` | `2019/637342_48` | `effis_237462` | `2024-08-09` | `1575` | `65,536` | `74.35` | `0` | `0.0000` | **`B`** | High |
| `P05` | `2019/637342_48` | `effis_54719` | `2021-09-01` | `508` | `65,536` | `62.15` | `0` | `0.0000` | **`B`** | High |
| `P06` | `2021/887929_754` | `effis_218895` | `2023-08-21` | `1359` | `0` *(fill/nodata)* | `57.96` | `0` | `0.0000` | **`B`** | High |
| `P07` | `2021/887929_754` | `effis_221043` | `2023-09-20` | `15` | `65,536` | `69.17` | `0` | `0.0000` | **`B`** | High |
| `P08` | `2021/887929_754` | `effis_231926` | `2024-06-18` | `43` | `65,536` | `43.35` | `0` | `0.0000` | **`B`** | High |
| `P09` | `2021/887929_754` | `effis_237462` | `2024-08-09` | `1575` | `65,536` | `29.28` | `0` | `0.0000` | **`B`** | High |
| **`P10`** | **`2021/887929_754`** | **`effis_54719`** | **`2021-09-01`** | **`508`** | **`65,536`** | **`0.01`** | **`35,543`** | **`0.9631`** | **`D`** | **High** |

## 3. Classification Tally (A–F)

- `A` (Bounding-box contact only): **`0`**
- `B` (Image-footprint overlap, no burned-pixel overlap): **`9`** (`P01–P09`)
- `C` (Burned-pixel overlap, unconfirmed shared event): **`0`**
- **`D` (Confirmed shared wildfire event): `1` (`P10: FLOGA 2021/887929_754 ↔ burn2scar effis_54719`)**
- `E` (Nearby independent wildfire events — *separate fires in the same S2 tile fall under `B` because footprints physically overlap*): **`0`**
- `F` (Inconclusive): **`0`**

## 4. Metadata Limitation Note

FLOGA GeoTIFF headers carry no embedded acquisition date tags (`AREA_OR_POINT: Area` only); event year (`2019`, `2021`) comes from the official `event_id`. External incident lookup was unnecessary because `P10` exhibits **`96.3%` pixel Dice** and exact same-year (`2021`) `fresh_burn` alignment.
