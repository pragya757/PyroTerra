# Phase 5B: Preprocessing & Patch Generation Report

**Date:** 2026-12-21
**Pipeline Script:** [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py)
**Verification Script:** [phase5b_verify_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_verify_patches.py)
**Output Directory:** [datasets/phase5_patches/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/phase5_patches/) *(new directory; Phase 1–4 raw data untouched)*
**Companion Outputs:**
- Patch manifest (`3,302` accepted rows): [phase5b_patch_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_patch_manifest.csv)
- Rejected patches log (`510` rejected rows): [phase5b_rejected_patches.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_rejected_patches.csv)
- Quality verification JSON: [phase5b_quality_report.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_quality_report.json)
- Split & leakage verification: [phase5b_split_verification.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_split_verification.md)
- Train-only normalization stats: [norm_stats.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/phase5_patches/norm_stats.json)

> [!NOTE]
> **Status:** Complete without rerunning or overwriting any Phase 1–4 or Phase 5B patch files. **No model training has been started.**

---

## 1. Exact Verified Patch Counts & Storage (`3,302` Generated, `7.6334 GB`)

| Dataset & Split | Events | Total Patches | Pos Patches | Neg Patches | Patches w/ `valid_px > 0` | `valid_px == 0` *(empty_valid)* | Valid Px | Burned Px *(valid)* | Other-Fire (`2`) Px | Size (MB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`burn2scar` — `train`** (L1C TOA) | 180 | **359** | 359 | 0 | **359** | 0 | 23,265,609 | 6,232,511 | 0 | 567.18 |
| **`burn2scar` — `val`** (L1C TOA) | 60 | **120** | 120 | 0 | **120** | 0 | 7,789,022 | 1,438,504 | 0 | 189.29 |
| **`burn2scar` — `test`** (L1C TOA) | 60 | **118** | 118 | 0 | **118** | 0 | 7,647,112 | 1,516,816 | 0 | 185.81 |
| **`floga_s2` — `train`** (L2A, pos-aware) | 9 | **208** | **52** | **156** | **208** | 0 | 9,326,948 | 77,056* | 89,923 | 598.18 |
| **`floga_s2` — `val`** (L2A, `ceil` det.) | 5 | **542** | **6** | **536** | **197** | **345** | 6,591,115 | 2,436 | 4,262,744 | 497.61 |
| **`floga_s2` — `test`** (L2A, `ceil` det.) | 2 | **545** | **3** | **542** | **426** | **119** | 13,545,471 | 6,450 | 3,072,320 | 1,179.36 |
| **Similipal S2 `20m`** (`inference_only`) | 2 | **1,029** | — | — | **1,029** | 0 | 65,779,691 | *(no GT)* | 0 | 3,437.89 |
| **Similipal Landsat `30m`** (`inference_only`) | 2 | **379** | — | — | **379** | 0 | 23,928,989 | *(no GT)* | 0 | 975.41 |
| **Similipal MODIS `500m`** (`inference_only`) | 2 | **2** | — | — | **2** | 0 | 61,560 | *(no GT)* | 0 | 2.63 |
| **TOTAL (All `.npz` Patches)** | — | **3,302** | — | — | **2,838** | **464** | — | — | — | **7,633.36 MB** (`7.6334 GB`) |

*\*`floga_s2 train` burned pixel count (`77,056`) reflects intentional positive-patch-aware oversampling (`stride=128` + fire-centered crops); raw unique pixels across the 9 train events = `15,789`.*
*\*\*Plus auxiliary terrain array `datasets/phase5_patches/similipal_inference/ancillary/terrain_conditioning_30m.npz` (`183.1 MB`; `elevation`, `slope`, `aspect_sin`, `aspect_cos`, strictly conditioning only).*

---

## 2. Verification Results Across All 3,302 Patches

| Verification Check | Count | Result |
| :--- | ---: | :---: |
| Corrupted / unreadable `.npz` files | **0** | **PASS** |
| Band name / order mismatches (named-band loading!) | **0** | **PASS** |
| Dtype mismatches (`float32` imagery/indices, `uint8` labels, `bool` `valid_mask`) | **0** | **PASS** |
| Shape mismatches | **0** | **PASS** |
| `NaN` / `Inf` inside `valid_mask == True` pixels | **0** | **PASS** |
| `label` or `mask` keys inside any Similipal inference `.npz` | **0** | **PASS** |
| **`valid_mask.sum() == 0` (`empty_valid`) patches** | **464** | **FLAGGED** *(all in `FLOGA val/test` — see Section 4!)* |

### Rejected Patches Logged (`510` Total in `phase5b_rejected_patches.csv`)
- `burn2scar__flagged_empty_all_nodata_tile`: **3** (`effis_19794`, `effis_207480`, `effis_289770`)
- `floga_s2__all_sea_no_land`: **187**
- `floga_s2__gt_50pct_cloud_over_land`: **192** (`train` split filter)
- `similipal_landsat__zero_valid_pixels_or_excluded_east_fringe`: **101** (`L8_2021_PRE` east fill)
- `similipal_s2__zero_valid_pixels`: **27**

---

## 3. Root-Cause Investigation: `FLOGA 2020/743489_37` (`pos_patches = 0`, `valid_burned_px = 0`)

Direct read-only check on the original `FLOGA` rasters confirmed:
- **Genuinely absent burned pixels?** **NO** — `743489_37_SEN2_2a_60_label.tiff` contains **`144` target burnt pixels (`label == 1`)**.
- **Label alignment issue?** **NO** — `sea_mask == 0` (land) for **all `144 / 144` pixels** in both before & after masks.
- **Spatial cropping issue?** **NO** — `val` uses a full `ceil`-padded `256×256` grid (no border pixels dropped).
- **Exact root cause = `100.0%` cloud cover in the post-fire Sentinel-2 scene:**
  - `SCL before` on `label == 1`: `{4 (veg): 78, 5 (bare): 32, 11 (snow/ice/bright): 34}` → **100% clear**.
  - **`SCL after` on `label == 1`:** **`{8 (cloud med prob): 11, 9 (cloud high prob): 132, 10 (thin cirrus): 1}`** → **`144 / 144` (`100.0%`) cloud-obscured!**
- **Action taken (strictly non-destructive):** Event `2020/743489_37` was **NOT removed, relabeled, or replaced**. It remains intact in `val` for false-positive monitoring over its **`2,100,983`** valid unburned pixels, and **must be flagged/excluded from per-event recall/IoU/Dice denominators** (since `valid_burned_px == 0`).

---

## 4. Investigation of `464` `empty_valid` Patches (No Source Files Modified)

All **`464` `empty_valid` patches** occur strictly inside **`FLOGA val` (`345`)** and **`FLOGA test` (`119`)** — **`0`** in `burn2scar`, **`0`** in `FLOGA train`, and **`0`** in `Similipal`:

| Split | Event ID | Empty Patches / Total | Total Nodata Px | Total Cloud/Shadow Px | Total `label==2` Px |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `val` | **`2020/794018_404`** (20 m) | **`312 / 327` (95.4%)** | 18,651,636 | 25,167 | 871,686 |
| `val` | `2020/786775_345` (60 m) | `25 / 62` | 1,513,116 | 3,691 | 201,728 |
| `val` | `2020/743489_37` (60 m) | `4 / 63` | 262,144 | 0 | 251,302 |
| `val` | `2021/869091_219` (60 m) | `4 / 63` | 262,144 | 0 | 251,302 |
| `test` | `2021/887929_754` (20 m) | `107 / 484` | 6,291,428 | 6,246 | 2,354,364 |
| `test` | `2019/637342_48` (60 m) | `12 / 61` | 709,164 | 29,041 | 373,930 |

**Cause:** `FLOGA val/test` filtered out `all_sea_no_land` only; patches with tiny coastal land slivers that were completely covered by `nodata` fill (`65535`/all-zero), `SCL` cloud/shadow, or padded `label==2` passed into disk storage with `valid_mask.sum() == 0`.
**Recommended non-destructive fix (Phase 6 DataLoader):** Filter **`df["valid_px"] > 0`** when loading `phase5b_patch_manifest.csv` into PyTorch — zero patch deletion/modification needed, leaving **`197` valid `val` patches** and **`426` valid `test` patches** (`2,838` total valid-pixel patches) and preventing NaN/div-by-zero losses.

---

## 5. Preprocessing Parameters Recorded
- **Named-band order (canonical 9-band S2 intersection):** `['Blue','Green','Red','RE1','RE2','RE3','NIR_Narrow','SWIR1','SWIR2']` mapped by `src.descriptions.index(name)` (`B02..B07,B8A,B11,B12` on `burn2scar`/`FLOGA`; `B2..B7,B8A,B11,B12` on Similipal).
- **Landsat 8/9 (Similipal):** `['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7']` (6 bands, `30 m`, native).
- **MODIS (Similipal):** `['sur_refl_b03','sur_refl_b04','sur_refl_b01','sur_refl_b02','sur_refl_b06','sur_refl_b07','sur_refl_b05']` (7 bands, `500 m`, native full `180×171` scene).
- **Reflectance scaling:** `float32 = uint16 × 0.0001`.
- **Masking:** `burn2scar`: excl. `img==0`, `mask ∈ {4,5,255}` · `FLOGA`: excl. `65535`/all-zero, `SCL ∈ {0,1,3,8,9,10}`, `sea != 0`, `label == 2` · Similipal S2/L89: excl. `65535`, `SCL ∈ {0,1,3,8,9,10}` or `QA_PIXEL` bits `0–4`.
- **Normalization stats (`norm_stats.json`):** Computed **strictly from `train` split only** (`burn2scar`: `23,265,609` valid px; `FLOGA`: `48,014,134` valid px).
- **Label/feature separation preserved:** Reference masks (`mask`/`label`), spectral indices (`NDVI/NBR/dNBR`), and auxiliary terrain (`terrain_conditioning_30m.npz`) remain clearly separated; **Similipal contains zero labels**.
