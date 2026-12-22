# Dataset Sample Count Report (Currently Downloaded Subsets)

**Date:** 2026-12-20
**Scope:** Strictly the **locally downloaded** files in [wildfire_project/datasets/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/) — **no files were modified or downloaded** to generate this report.

> [!NOTE]
> **Key Terminology Distinction (Why These Numbers Differ):**
> - **GeoTIFF files:** Total `.tif`/`.tiff` files on disk (includes satellite images, masks, age rasters, cloud/SCL masks, sea masks, and land-cover masks).
> - **Satellite image tiles/scenes:** Only the multispectral reflectance rasters (`*_s2.tif`, `*_SEN2_2a_60_*.tiff`, `*_MODIS_500_*.tiff`).
> - **Burned-area masks:** Only the raster segmentation/label files (`*_mask.tif`, `*_label.tiff`). Auxiliary masks (age, cloud/SCL, sea, CLC) are counted separately.
> - **Image–mask pairs:** Valid aligned `(satellite_image, burned_area_mask)` combinations sharing identical shape and CRS with valid non-nodata content.
> - **Pre-fire & post-fire image pairs:** Bitemporal `(pre_fire_image, post_fire_image)` pairs capturing the **same** wildfire event before and after ignition. (Multi-temporal *post-fire* pairs do **not** count as pre/post pairs.)
> - **Distinct wildfire events:** Unique real-world fire IDs (`fire_id` in `burn2scar`; `ID` in `FLOGA`).
> - **Generated `256×256` training patches:** Fixed `256×256` pixel crops usable as model inputs (`burn2scar` tiles are already `256×256`; `FLOGA` rasters are `1674×2098` and must be tiled).
> - **Vector annotation records:** Polygon shapefiles in `FLOGA-annotations/` — **metadata/perimeters only, NOT downloaded satellite imagery.**

---

## 1. Executive Summary Table

| Metric | `burn2scar` (Downloaded Subset) | `FLOGA` (Downloaded Subset: `2021/881961_635`) | Combined Downloaded Total |
| :--- | ---: | ---: | ---: |
| **Total GeoTIFF files on disk** | **48** (`.tif`) | **11** (`.tiff`) | **59** |
| **1. Satellite image tiles/scenes** | **16** (16 × S2 L1C `256×256`) | **4** (2 × S2 L2A + 2 × MODIS `1674×2098`) | **20** |
| **2. Burned-area mask rasters** | **16** (`*_mask.tif`) | **2** (1 × S2 label + 1 × MODIS label) | **18** |
| *Auxiliary rasters (not masks/images)* | *16 (`*_age.tif`)* | *5 (2 cloud/SCL + 2 sea + 1 CLC)* | *21* |
| **3. Valid image–mask pairs** | **16** | **2 bitemporal** (or 2 post-fire-only)* | **18** |
| **4. Pre-fire & post-fire image pairs** | **0** *(no pre-fire exists)* | **2 sensor pairs** (1 S2 + 1 MODIS) | **2** |
| **5. Distinct wildfire events** | **8** (`effis_*` IDs) | **1** (`881961_635`)** | **9** |
| **6. `256×256` patches (non-overlapping `floor`)** | **16** (native `256×256`) | **48** S2 / **48** MODIS (30 land-containing) | **64** (per-sensor S2) / **112** (if counting S2+MODIS separately) |
| **6b. `256×256` patches (padded `ceil`)** | **16** | **63** S2 / **63** MODIS (45 land-containing) | **79** (S2) / **142** (S2+MODIS) |
| **7. Burned vs. unburned (`256×256` `floor`)** | **8** w/ `fresh_burn` (class `2`), **8** w/o `fresh_burn` · **16** w/ any burn (`2/3/7`), **0** purely unburned | **S2:** **1** w/ target burn (`1`), **6** w/ other-fire (`2`) only, **41** only unburned (`0`) · **MODIS:** **1** w/ `1`, **8** w/ `2` only, **39** only `0` | See Section 4 |

*\*In `FLOGA`, each sensor has 1 pre-fire + 1 post-fire raster paired with 1 post-fire burned-area label raster (`before` + `after` → `label`). Counting single post-fire images paired with labels also gives **2** (`S2_after + S2_label`, `MODIS_after + MODIS_label`). Pre-fire images do not carry a burn scar on their own.*
*\*\*Separately, the cloned `FLOGA-annotations/polygons/v2/` vector repository contains **2,347 polygon records** (2017–2021) — these are **vector metadata/perimeters only**, NOT downloaded satellite imagery.*

---

## 2. `burn2scar` Detailed Breakdown

- **Local path:** [datasets/burn2scar/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/burn2scar/)
- **Total `.tif` GeoTIFF files:** **48**
  - Satellite images (`*_s2.tif`): **16** (13 bands, `uint16`, `256×256`, 10 m, Sentinel-2 L1C TOA)
  - Burned-area masks (`*_mask.tif`): **16** (1 band, `uint8`, `256×256`, 10 m)
  - Days-since-fire rasters (`*_age.tif`): **16** (1 band, `uint16`, `256×256`, 10 m) — auxiliary, not images or segmentation masks
- **Valid image–mask pairs:** **16 / 16** (all match `256×256` dimensions, identical CRS, valid non-nodata imagery and masks; 0 missing, 0 corrupted).
- **Pre-fire & post-fire pairs:** **0**. Per the dataset README, `burn2scar` contains **no pre-fire imagery**.
  - Instead, all **8 fires** have **2 post-fire scenes** each (**8 multi-temporal post-fire pairs**): 1 earlier (`fresh_burn`, 9–57 days post-fire) + 1 later (`old_burn`, 155–263 days post-fire).
- **Distinct wildfire events:** **8** (`IT`: 2, `ES`: 2, `FR`: 2, `EL`: 2)
  - Split distribution (from `index.csv`, spatially separated): **`train`: 8 tiles (4 fires)**, **`val`: 4 tiles (2 fires)**, **`test`: 4 tiles (2 fires)**.
- **Generated `256×256` patches:** **16** (native tile size is already `256×256`, so 1 tile = 1 non-overlapping patch; no cropping or padding needed).
- **Burned vs. unburned patch counts (depends on class definition):**
  - **Contains `fresh_burn` (class `2`):** **8** patches (the earlier scene of each fire) vs. **8** without `fresh_burn` (the later scenes, where the fire has aged into `old_burn`, class `3`).
  - **Contains `fresh_burn` OR `old_burn` (class `2` or `3`):** **16** patches vs. **0** without.
  - **Contains ANY burn (`2`, `3`, or `7` `older_burn`):** **16** patches vs. **0** purely unburned/clear/water patches.

### Per-Tile Pixel Counts (`burn2scar`, each tile = 65,536 pixels)

| `fire_id` | Country | Split | Age (d) | Valid Pair? | `0` clear | `2` fresh | `3` old | `7` older | `6` water | `255` nodata |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `effis_179773` | IT | train | 53.4 | Yes | 45,712 | 19,718 | 0 | 0 | 106 | 0 |
| `effis_179773` | IT | train | 263.4 | Yes | 45,818 | 0 | 19,718 | 0 | 0 | 0 |
| `effis_181829` | IT | val | 45.4 | Yes | 54,934 | 7,882 | 1,112 | 1,608 | 0 | 0 |
| `effis_181829` | IT | val | 155.4 | Yes | 54,934 | 0 | 7,882 | 2,720 | 0 | 0 |
| `effis_179509` | ES | train | 9.0 | Yes | 54,685 | 8,330 | 979 | 1,542 | 0 | 0 |
| `effis_179509` | ES | train | 176.0 | Yes | 48,812 | 0 | 14,870 | 1,854 | 0 | 0 |
| `effis_179903` | ES | test | 10.5 | Yes | 35,313 | 6,081 | 0 | 24,142 | 0 | 0 |
| `effis_179903` | ES | test | 175.5 | Yes | 34,794 | 0 | 6,600 | 24,142 | 0 | 0 |
| `effis_179398` | FR | train | 15.0 | Yes | 45,344 | 10,347 | 828 | 9,017 | 0 | 0 |
| `effis_179398` | FR | train | 180.0 | Yes | 45,344 | 0 | 10,347 | 9,845 | 0 | 0 |
| `effis_179592` | FR | val | 57.0 | Yes | 52,249 | 8,281 | 0 | 4,982 | 24 | 0 |
| `effis_179592` | FR | val | 177.0 | Yes | 52,273 | 0 | 8,281 | 4,982 | 0 | 0 |
| `effis_182051` | EL | test | 28.9 | Yes | 30,829 | 5,877 | 0 | 2,450 | 26,380 | 0 |
| `effis_182051` | EL | test | 248.9 | Yes | 30,629 | 0 | 6,314 | 2,450 | 26,143 | 0 |
| `effis_192870` | EL | train | 54.9 | Yes | 57,365 | 7,474 | 0 | 0 | 697 | 0 |
| `effis_192870` | EL | train | 189.9 | Yes | 57,361 | 0 | 7,474 | 0 | 701 | 0 |

*(Note: cloud `4` and cloud shadow `5` are 0 across all 16 tiles in this cloud-free starter subset.)*

---

## 3. `FLOGA` Detailed Breakdown (`sample_2021_881961_635`)

- **Local raster path:** [datasets/floga/sample_2021_881961_635/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/floga/sample_2021_881961_635/)
- **Total `.tiff` GeoTIFF files:** **11** (all `1674×2098` px = `3,512,052` px, `EPSG:4326`, `0.000609°` spacing)
  - **Satellite image rasters:** **4**
    - `881961_635_SEN2_2a_60_before.tiff` (11 bands, `uint16`)
    - `881961_635_SEN2_2a_60_after.tiff` (11 bands, `uint16`)
    - `881961_635_MODIS_500_before.tiff` (7 bands, `int16` — resampled onto S2 grid; native 500 m)
    - `881961_635_MODIS_500_after.tiff` (7 bands, `int16` — resampled onto S2 grid; native 500 m)
  - **Burned-area label masks:** **2**
    - `881961_635_SEN2_2a_60_label.tiff` (`0`: `3,509,513`, **`1`: `173`**, **`2`: `2,366`**)
    - `881961_635_MODIS_500_label.tiff` (`0`: `3,508,391`, **`1`: `322`**, **`2`: `3,339`**)
  - **Auxiliary mask rasters:** **5** (not imagery, not burn masks)
    - `881961_635_SEN2_2a_cloud_mask_60_before.tiff` & `..._after.tiff` (S2 SCL codes `0–11`)
    - `881961_635_SEN2_2a_60_sea_mask_before.tiff` & `..._after.tiff` (`0`=land, `253/255`=sea/water)
    - `881961_635_SEN2_2a_60_clc_mask.tiff` (Corine Land Cover)
- **Valid data quality note:**
  - All 4 image rasters have **`202,083` all-zero pixels** (exact match to `SCL == 0` No Data).
  - `MODIS_500_before.tiff` has **`1,946,742` partial-nodata pixels** (`-28672`) **exclusively in Band 7 (SWIR2)** — only **157** of those are over land (`sea_mask == 0`), and **0** fall on target burn (`1`) or other-fire (`2`) pixels.
- **Valid image–mask pairs:** **2 bitemporal sensor pairs** (`(S2_before, S2_after) ↔ S2_label`, and `(MODIS_before, MODIS_after) ↔ MODIS_label`).
- **Pre-fire & post-fire image pairs:** **2** (1 Sentinel-2 L2A pair + 1 MODIS pair, both for the same wildfire event).
- **Distinct wildfire events:** **1** (`2021/881961_635`).
  - *Note on `FLOGA-annotations/polygons/v2/`:* Contains **2,347 vector polygon records** across Greece (2017: 511, 2018: 169, 2019: 363, 2020: 465, 2021: 839) — metadata only, **not** downloaded GeoTIFF imagery.

### `FLOGA` `256×256` Patch Counts (`1674 × 2098` Grid)

- **Non-overlapping (`floor`):** `⌊1674/256⌋ × ⌊2098/256⌋ = 6 × 8` = **48 patches** per sensor.
  - Drops bottom **138 rows** + right **50 cols** (`366,324 px`, `10.43%` of image).
  - **0% of fire pixels are lost:** S2 keeps `173/173` target burn (`1`) and `2,366/2,366` other-fire (`2`); MODIS keeps `322/322` (`1`) and `3,339/3,339` (`2`).
- **Full-coverage padded (`ceil`):** `⌈1674/256⌉ × ⌈2098/256⌉ = 7 × 9` = **63 patches** per sensor (edge patches require padding).

| Sensor & Tiling Mode | Total Patches | Target Burn (`1`) | Other Fire (`2`) Only* | Unburned (`0`) Only | All-Sea / No Land | Land-Containing (`sea==0`) | >50% Cloud Over Land |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S2 non-overlapping (`floor`)** | **48** | **1** (`(3,1)`: 173 px) | **6** | **41** | 18 | **30** (`1` burn, `6` other-fire, `23` unburned) | 1 |
| **S2 padded (`ceil`)** | **63** | **1** (`(3,1)`: 173 px) | **6** | **56** | 18 | **45** (`1` burn, `6` other-fire, `38` unburned) | 1 |
| **MODIS non-overlapping (`floor`)** | **48** | **1** (`(3,1)`: 322 px) | **8** | **39** | 18 | **30** (`1` burn, `8` other-fire, `21` unburned) | 1 |
| **MODIS padded (`ceil`)** | **63** | **1** (`(3,1)`: 322 px) | **8** | **54** | 18 | **45** (`1` burn, `8` other-fire, `36` unburned) | 1 |

*\*Label `2` = pixels burned in **other** fire events of the same year (FLOGA README recommends **excluding** these from training/evaluation because dates relative to imagery acquisition are ambiguous).*
- **Patch `(3, 1)`** is the **only** patch containing target fire `881961_635` (0 overlap with label `2`; `24,562` land pixels out of `65,536`).
- **Other-fire (`2`) only patch coordinates:**
  - S2: `(1, 4)` (1,429 px), `(1, 5)` (75 px), `(1, 6)` (25 px), `(2, 0)` (25 px), `(2, 1)` (102 px), `(2, 6)` (710 px).
  - MODIS: same 6 plus `(1, 0)` (27 px) and `(1, 1)` (36 px) due to coarser 500 m footprint.

---

## 4. Practical Implications for Model Training

1. **You cannot train a deep-learning model on the current starter subsets alone** — they contain only **9 distinct wildfire events** total (**16** `burn2scar` tiles with **0** purely unburned negative patches, and **1** `FLOGA` event yielding only **1** positive `256×256` patch!).
2. **Do not treat S2 + MODIS from the same `FLOGA` event as independent fires** — they represent the **same** 1 wildfire event (`881961_635`) viewed by two sensors.
3. **Always keep `burn2scar` and `FLOGA` event splits separate** and include negative (`clear`/unburned) tiles when expanding `burn2scar` (or use land-filtered `0`-only patches from `FLOGA`) so models do not over-predict burn.
4. **Filter `FLOGA` sea patches (18/48 = 37.5% here) and mask label `2`**, and remember that **FLOGA MODIS is already resampled to ~60 m** even though its native resolution is 500 m.
