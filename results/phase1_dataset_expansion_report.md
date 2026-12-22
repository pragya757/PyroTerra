# Phase 1 Dataset Expansion Report

**Date:** 2026-12-20
**Project Directory:** [wildfire_project/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/)
**Storage Limit:** 20.00 GB maximum additional download (**actual new download: `10.5805 GB` = `52.9%` of limit**, `0` failures)
**Download Manifests:**
- Global Phase 1 manifest (1,917 files): [phase1_download_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase1_download_manifest.csv)
- `burn2scar` manifest (1,752 files): [burn2scar_phase1_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/burn2scar_phase1_manifest.csv)
- `FLOGA` manifest (165 files): [floga_phase1_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/floga_phase1_manifest.csv)
- Quality JSON logs: [burn2scar_phase1_quality.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/burn2scar_phase1_quality.json), [floga_phase1_quality.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/floga_phase1_quality.json)

> [!NOTE]
> All **original starter downloads** (8 `burn2scar` fires + `FLOGA` `sample_2021_881961_635` + `FLOGA-annotations`) were preserved **completely untouched**. No full `.tar` archives were downloaded (HTTP `Range` requests extracted exact byte spans), and no GWIS, GEE, or Bhuvan data were downloaded in this phase. No model training has been started.

---

## 1. Executive Summary (Items 1–6)

| Metric | `burn2scar` (Total Local) | `FLOGA` (Total Local) | Combined Total |
| :--- | ---: | ---: | ---: |
| **1. Distinct wildfire events** | **300** (8 orig + 292 new) | **16** (1 orig + 3×20 m + 12×60 m) | **316** |
| **2. Satellite image tiles/scenes** | **600** (S2 L1C `256×256`) | **64** (32 S2 L2A + 32 MODIS rasters) | **664** |
| *Total GeoTIFF files on disk* | **1,800** (600 img + 600 mask + 600 age) | **176** (16 events × 11 core GeoTIFFs) | **1,976** |
| **3. Valid image–mask pairs** | **597 / 600** *(3 empty tiles flagged)* | **16 / 16 S2** · **14 / 16 MODIS** *(2 height mismatches flagged)* | **597** mono-temp + **30** aligned bitemporal |
| **4. Pre-fire / post-fire pairs** | **0** *(no pre-fire exists; 300 post-fire pairs)* | **32 sensor pairs** (16 S2 + 16 MODIS across 16 events) | **32** (16 events) |
| **5. Countries represented** | **4** (`IT`: 75, `ES`: 75, `FR`: 75, `EL`: 75) | **1** (`Greece`) | **4 unique countries** |
| **5b. Years represented** | **7** (`2020`–`2026`) | **4** (`2017`, `2019`, `2020`, `2021`) | **8 unique years** (`2017`, `2019`–`2026`) |
| **6. Phase 1 new download size** | **0.6610 GB** (1,752 files) | **9.9195 GB** (`6.9959 GB` 20 m + `2.9236 GB` 60 m) | **10.5805 GB** / 20 GB cap |
| *Total folder size on disk (`du -sh`)* | **675 MB** (incl. `index.csv` & orig 8) | **9.7 GiB** (incl. `FLOGA-annotations` & orig 1) | **~10.4 GiB** *(~84.4 GB free)* |
| *Failed downloads* | **0** | **0** | **0** |

---

## 2. `burn2scar` Expansion & Quality Verification

- **Selection criteria (from 13,895 total indexed fires; 9,712 eligible 2-scene confirmed-burn fires):**
  - Stratified across **4 countries** (exact **75 fires each**: `IT`, `ES`, `FR`, `EL`), **all 7 years** (`2020`: 49, `2021`: 45, `2022`: 49, `2023`: 41, `2024`: 41, `2025`: 41, `2026`: 34), and **official spatially separated splits**:
    - **`train`:** **180 fires** (360 tiles)
    - **`val`:** **60 fires** (120 tiles)
    - **`test`:** **60 fires** (120 tiles)
  - Fire area range: **`5.0 ha` – `1,792.0 ha`** (median **`43.0 ha`**).
- **Technical checks (1,800 GeoTIFFs inspected):**
  - Missing files: **`0`** · Corrupted tiles: **`0`** · Shape mismatches: **`0`** · CRS mismatches: **`0`** · NaN/Inf: **`0`**.
  - Shape: **`(13, 256, 256)`**, dtype: **`uint16`**, nodata: **`0.0`**, value range: **`0 – 19,247`**, GSD: **`10.0 m × 10.0 m`**.
  - Exact band order: `['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B10', 'B11', 'B12']`.
  - CRS: Local UTM zones **`EPSG:32628` – `EPSG:32635`**.
  - Masks: `uint8`, nodata **`255.0`** · Age rasters: `uint16`, range **`0 – 2,878` days**.
- **Burned vs. unburned pixel distribution (Item 7 — `burn2scar` label scheme ONLY, `39,321,600` total px):**

| Mask Value | Class Meaning (`burn2scar`) | Pixel Count | Share (%) |
| :---: | :--- | ---: | ---: |
| `0` | `clear` (non-burn/cloud/shadow/water) | 28,796,161 | **73.232%** |
| `2` | `fresh_burn` (0–90 days post-fire) | 3,100,646 | **7.885%** |
| `3` | `old_burn` (>90–365 days post-fire) | 3,265,989 | **8.306%** |
| `7` | `older_burn` (>365 days, from 2018+) | 2,821,231 | **7.175%** |
| `6` | `water` | 719,146 | **1.829%** |
| `4` | `cloud` (OmniCloudMask) | 107,798 | **0.274%** |
| `5` | `cloud_shadow` (OmniCloudMask) | 37,195 | **0.095%** |
| `255` | `no data` | 473,434 | **1.204%** |

*(Value `1` is genuinely unused in `burn2scar`. **312** tiles contain `fresh_burn`, **597** contain any burn [`2/3/7`], and **33** tiles contain cloud/shadow [`4/5`].)*

---

## 3. `FLOGA` Expansion & Quality Verification

- **Archive strategy:** Used HTTP `Range` requests to inspect `label.tiff` **before** downloading full events, selecting **15 NEW distinct fire IDs** (zero duplicate IDs with original `2021/881961_635` or across 20 m / 60 m collections):
  - **`sen2_20_mod_500` (3 events, 33 GeoTIFFs, `6.9959 GB`):** `2019/662850_102` (2.37 GB), `2020/794018_404` (2.25 GB), `2021/887929_754` (2.37 GB) — **all 11 core GeoTIFFs** per event (`MODIS_QC` skipped).
  - **`sen2_60_mod_500` (12 events, 132 GeoTIFFs, `2.9236 GB`):** `2017/519057_417`, `2017/499999_8`, `2017/501230_16`, `2019/637342_48`, `2020/742837_34`, `2020/743489_37`, `2020/744130_40`, `2020/786775_345`, `2020/786481_337`, `2021/869091_219`, `2021/869475_233`, `2021/882005_641`.
  - **Original untouched sample:** `2021/881961_635` (`sen2_60_mod_500`, 11 GeoTIFFs).
- **Years represented:** `2017`: 3, `2019`: 2, `2020`: 6, `2021`: 5 (**Total: 16 distinct events**; `2018` was not present in the first events of the 7 scanned 60 m tars).
- **Technical & Band Specs:**
  - All rasters are **`EPSG:4326`** (WGS 84); **MODIS (`MOD09GA`, 7 bands, `int16`, nodata `-28672.0`)** is **pre-resampled** onto the Sentinel-2 grid (`~0.000204°–0.000209°` in `sen2_20_mod_500`, `~0.000609°–0.000634°` in `sen2_60_mod_500`) even though its native sensor resolution is **500 m**.
  - **Band count/order difference caught:**
    - `sen2_20_mod_500` S2 L2A: **`10` bands** — `['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B11', 'B12', 'B8A']` *(omits `B08`, `B09`, `B10`)*.
    - `sen2_60_mod_500` S2 L2A: **`11` bands** — adds `B09` (`['B01'..'B07', 'B09', 'B11', 'B12', 'B8A']`).
    - `burn2scar` S2 L1C: **`13` bands** — adds `B08`, `B09`, `B10`, with **`B8A` before `B09`**.
    - **Safe cross-collection intersection (select by name!):** **`10` bands** (`B01–B07, B8A, B11, B12`).
- **Burned vs. unburned pixel distribution (Item 7 — `FLOGA` label scheme ONLY, `133,727,508` total S2 px across all 16 events):**

| Label Value | Class Meaning (`FLOGA`) | S2 Pixel Count | Share (%) |
| :---: | :--- | ---: | ---: |
| `0` | Non-burnt (incl. sea/unburned land) | 133,413,411 | **99.765%** |
| `1` | **Target fire burnt pixels** | **31,523** | **0.0236%** |
| `2` | Other fires of same year *(exclude!)* | 282,574 | **0.211%** |

- **Auxiliary / quality pixels (all 16 S2 scenes):**
  - Land pixels (`sea_mask == 0`): **`91,836,036`** (**`68.67%`**).
  - Post-fire SCL cloud/shadow (`codes 3, 8, 9, 10`): **`9,506,986`** (**`7.11%`**).
- **`256×256` non-overlapping (`floor`) patches across all 16 `FLOGA` events:**
  - Total: **`1,933`** · Land-containing (`sea==0`): **`1,605`**
  - Contains target burn (`label == 1`): **`19`** patches!
  - Contains only other-fire (`label == 2`): **`71`** patches *(exclude from train/eval)*
  - Only unburned (`label == 0`): **`1,843`** patches.

### Per-Event `FLOGA` Summary

| Collection | Event ID | Shape (H×W) | S2 Bands | `label==1` (burn) | `label==2` (other) | `floor` Patches (burn / land / total) | Post-fire SCL Cloud/Shadow px | Alignment |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | ---: | :---: |
| `sen2_60` *(orig)* | `2021/881961_635` | 1674×2098 | 11 | 173 | 2,366 | 1 / 30 / 48 | 27,326 | OK |
| `sen2_20` | `2019/662850_102` | 4991×6335 | 10 | **13,053** | 93,300 | 2 / 352 / 456 | 1,652,052 | OK |
| `sen2_20` | `2020/794018_404` | 4831×6214 | 10 | **1,702** | **0** | 1 / 284 / 432 | 80,765 | OK |
| `sen2_20` | `2021/887929_754` | 4894×6462 | 10 | **12,604** | 3,034 | 2 / 439 / 475 | 2,703,980 | OK |
| `sen2_60` | `2017/499999_8` | 544×2065 | 11 | 132 | 1,131 | 1 / 16 / 16 | 2,690 | *MODIS lbl H=1582!* |
| `sen2_60` | `2017/501230_16` | 1033×2065 | 11 | 131 | 1,631 | 1 / 32 / 32 | 21,949 | *MODIS lbl H=1582!* |
| `sen2_60` | `2017/519057_417` | 1569×2076 | 11 | **1,474** | **0** | 1 / 48 / 48 | 732,305 | OK |
| `sen2_60` | `2019/637342_48` | 1631×2154 | 11 | 228 | **0** | 1 / 46 / 48 | 1,005,216 | OK |
| `sen2_60` | `2020/742837_34` | 1626×2040 | 11 | 147 | 2,467 | **0** / 32 / 42 | 92,618 | OK *(border drop!)* |
| `sen2_60` | `2020/743489_37` | 1602×2061 | 11 | 144 | 96 | 1 / 48 / 48 | 766,559 | OK |
| `sen2_60` | `2020/744130_40` | 1577×2083 | 11 | 239 | 334 | 2 / 48 / 48 | 408,988 | OK |
| `sen2_60` | `2020/786481_337` | 1650×2069 | 11 | 179 | 11,208 | 1 / 47 / 48 | 2,631 | OK |
| `sen2_60` | `2020/786775_345` | 1595×2055 | 11 | 464 | 112 | 2 / 47 / 48 | 383,921 | OK |
| `sen2_60` | `2021/869091_219` | 1602×2061 | 11 | 460 | 392 | 1 / 48 / 48 | 309,361 | OK |
| `sen2_60` | `2021/869475_233` | 1664×2112 | 11 | 217 | 83,231 | 1 / 44 / 48 | 891,580 | OK |
| `sen2_60` | `2021/882005_641` | 1664×2112 | 11 | 176 | 83,272 | 1 / 44 / 48 | 425,045 | OK |

---

## 4. Missing, Incomplete, or Flagged Issues (Item 8)

> [!WARNING]
> **Real Upstream Data Issues Caught by Verification (Originals Preserved Untouched):**
> 1. **3 completely empty `burn2scar` tiles** (marked `scene_rule_pass == True` in `index.csv`, yet `img_nz == 0` and all-`255` mask):
>    - `effis_19794/2020-11-21T11-53-40` (`ES`, `train`)
>    - `effis_207480/2023-02-08T10-38-38` (`FR`, `test`)
>    - `effis_289770/2026-07-06T11-09-10` (`FR`, `test`)
>    → Exclude these 3 tiles in the PyTorch DataLoader (`597 / 600` valid pairs remain).
> 2. **2 `FLOGA` 2017 `MODIS_500_label.tiff` height mismatches:**
>    - `2017/499999_8`: `MODIS_500_label` is `1582×2065` vs. `544×2065` for all other 10 rasters.
>    - `2017/501230_16`: `MODIS_500_label` is `1582×2065` vs. `1033×2065` for all other 10 rasters.
>    → S2 pairs and labels are valid; `MODIS_500_label` must be clipped/aligned by geographic bounds before pairing with `MODIS_500_before/after`.
> 3. **Border-crop loss on `FLOGA` `2020/742837_34` (`1626×2040`):** All `147` target burnt pixels sit outside the naive `floor` `256×256` grid (`burn = 0`). Use padded `ceil` tiling or fire-centered crops so positive pixels are never dropped.
> 4. **0 failed downloads** across all 1,917 Phase 1 files.

---

## 5. Dataset Limitations (Item 9)

1. **No Landsat 8/9 imagery** in either dataset (must be sourced separately via GEE / USGS EarthExplorer for the comparative thesis title).
2. **No Indian / Similipal ground truth** — both datasets are European (Mediterranean/Greek biomes) and must **not** be treated as Similipal ground truth.
3. **Atmospheric processing mismatch:** `burn2scar` is **Sentinel-2 L1C (TOA)**, whereas `FLOGA` is **Sentinel-2 L2A (BOA)**. Do not merge raw reflectance values without correction/separate normalization.
4. **No pre-fire imagery in `burn2scar`:** Supports mono-temporal segmentation and scar-age analysis (`fresh`/`old`/`older`), **not** bitemporal Siamese/dNBR change detection.
5. **No purely unburned negative tiles in this `burn2scar` sample:** Every valid tile (`597 / 597`) contains at least some burn pixels (`2`, `3`, or `7`). Add a modest set of background/clear tiles later if false-positive calibration over unburned regions is evaluated on `burn2scar`.
6. **FLOGA MODIS resolution:** Already resampled onto S2's 20 m / 60 m grid — native physical resolution remains **500 m** (`MOD09GA`).
7. **FLOGA extreme class imbalance & small positive patch count:** Only **0.0236%** of all S2 pixels are `label == 1`, yielding **19 positive `256×256` patches** from 16 events (and `2018` is not yet represented).
8. **Label semantics differ:** `burn2scar` `1` is unused (`0/2/3/4/5/6/7/255`), whereas `FLOGA` `1` = target burnt and `2` = ambiguous same-year other fire.

---

## 6. Readiness Recommendation for Initial Model Experiments (Item 10)

- **`burn2scar` (300 fires, 597 valid tiles, 180/60/60 official spatial splits): YES — READY NOW** for **initial mono-temporal Sentinel-2 burn-scar segmentation experiments** (e.g., U-Net / SegFormer / DeepLabV3+ baseline, fresh vs. old vs. older burn analysis, loss/metric debugging, and cross-country sanity checks). *Filter out the 3 empty tiles in your loader.*
- **`FLOGA` (16 events, 32 pre/post sensor pairs, 14 fully shape-aligned): READY for bitemporal pipeline prototyping & multi-sensor S2 vs. MODIS code verification**, **NOT yet large enough for high-confidence bitemporal DL generalization** (only **19 positive `256×256` patches** across 16 events!). Before serious `FLOGA` benchmark training (e.g., Siamese U-Net / BAM-CD / B-Mamba), use **fire-centered patch sampling + 1:1 land-negative sampling** and consider adding **~15–25 more high-burn events** (including `2018`, staying within disk space — ~`84 GB` free!).
- **Similipal / Landsat 8/9 evaluation: NOT READY YET** — requires **Phase 2** to acquire cloud-screened Similipal Sentinel-2 L2A, Landsat 8/9 L2, and MODIS imagery (2021, 2023, 2024) plus GWIS/Bhuvan context.
