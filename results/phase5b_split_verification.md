# Phase 5B: Split Integrity & Zero-Leakage Verification

**Date:** 2026-12-21
**Source Audit:** [phase5b_quality_report.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_quality_report.json)

---

## 1. `burn2scar` Official Split Verification (`597` Valid Tiles, `300` Fires)

| Check | Result | Status |
| :--- | :---: | :---: |
| Official split mismatches (`patch_split != index.csv split`) | **`0`** | **PASS** |
| Overlapping `fire_id` (`train–val` / `train–test` / `val–test`) | **`0` / `0` / `0`** | **PASS** |
| Overlapping `0.5°` spatial `block` (`train–val` / `train–test` / `val–test`) | **`0` / `0` / `0`** | **PASS** |
| Previously flagged 3 empty tiles present (`effis_19794`, `effis_207480`, `effis_289770`) | **`0`** | **PASS** |
| Exact tile counts (`train` / `val` / `test`) | **`359` / `120` / `118`** | **PASS** |
| Fires per split (`train` / `val` / `test`) | **`180` / `60` / `60`** (balanced 4 countries) | **PASS** |

---

## 2. `FLOGA` Footprint-Grouped Split Verification (`16` Events)

| Check | Result | Status |
| :--- | :---: | :---: |
| Exact match to approved Phase 5A event assignments | **`True`** | **PASS** |
| Pairwise bounding-box **`max IoU` (`train` vs `val`)** | **`0.000000`** | **PASS** |
| Pairwise bounding-box **`max IoU` (`train` vs `test`)** | **`0.000000`** | **PASS** |
| Pairwise bounding-box **`max IoU` (`val` vs `test`)** | **`0.000000`** | **PASS** |
| `val` / `test` sampling modes (zero rebalancing verified!) | `['val_det_ceil_grid', 'test_det_ceil_grid']` | **PASS** |
| Positive-patch-aware oversampling applied to `val`/`test`? | **NO (`train` only)** | **PASS** |

### Per-Event `FLOGA` Patch & Pixel Breakdown

| Split | Event ID | Patches (`pos` / `neg`) | Valid Px | Valid Burned Px (`label==1`) | Ignored `label==2` Px | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| `train` | `2017/501230_16` (60 m) | `20` (`5` / `15`) | 892,193 | 655 | 141 | Pos-aware + fire-centered |
| `train` | `2017/519057_417` (60 m) | `16` (`4` / `12`) | 857,618 | 5,884 | 0 | Pos-aware stride-128 |
| `train` | `2019/662850_102` (20 m) | `48` (`12` / `36`) | 2,317,799 | 65,265 | 16,588 | Group A (20 m) |
| `train` | `2020/742837_34` (60 m) | `20` (`5` / `15`) | 1,016,319 | 735 | 2,363 | Border scar rescued! |
| `train` | `2020/744130_40` (60 m) | `36` (`9` / `27`) | 1,912,452 | 1,589 | 0 | Pos-aware + fire-centered |
| `train` | `2020/786481_337` (60 m) | `20` (`5` / `15`) | 921,292 | 895 | 27,925 | Pos-aware + fire-centered |
| `train` | `2021/869475_233` (60 m) | `8` (`2` / `6`) | 185,520 | 288 | 19,968 | Group A |
| `train` | `2021/881961_635` (60 m) | `20` (`5` / `15`) | 359,472 | 865 | 2,493 | Orig starter sample |
| `train` | `2021/882005_641` (60 m) | `20` (`5` / `15`) | 864,283 | 880 | 20,445 | Group A |
| `val` | `2017/499999_8` (60 m) | `27` (`2` / `25`) | 746,448 | 132 | 647,243 | Det. `ceil` grid |
| `val` | **`2020/743489_37` (60 m)** | `63` (**`0`** / `63`) | 2,100,983 | **`0`** | 827,142 | **100% post-fire cloud on `label==1` (kept untouched!)** |
| `val` | `2020/786775_345` (60 m) | `62` (`2` / `60`) | 814,305 | 377 | 851,155 | Det. `ceil` grid (`25` `empty_valid`) |
| `val` | `2020/794018_404` (20 m) | `327` (`1` / `326`) | 256,202 | 1,484 | 1,109,766 | Det. `ceil` grid (`312` `empty_valid`) |
| `val` | `2021/869091_219` (60 m) | `63` (`1` / `62`) | 2,673,177 | 443 | 827,438 | Group C (`4` `empty_valid`) |
| `test` | `2019/637342_48` (60 m) | `61` (`1` / `60`) | 1,505,844 | **139** | 615,594 | Group B (`12` `empty_valid`) |
| `test` | `2021/887929_754` (20 m) | `484` (`2` / `482`) | 12,039,627 | **6,311** | 2,456,726 | Group B (`107` `empty_valid`) |

---

## 3. Similipal Isolation Verification

- **All `1,410` Similipal patches** (`1,029` S2 20 m + `379` Landsat 30 m + `2` MODIS 500 m) carry `split = "inference_only"`.
- **`similipal_has_labels = 0`** — verified programmatically that **zero** Similipal `.npz` files contain `label` or `mask` arrays.
- **`norm_stats.json`** excludes Similipal, `val`, and `test` completely (`computed_from_split = "train_only"`).

---

## 4. Test-Split Representativeness Reminder
The `FLOGA` test split contains **2 events from 1 geographic footprint (Group B)** — required to preserve `max IoU = 0.000000`. Always report **per-event Precision, Recall, IoU, Dice/F1, and PR-AUC** separately for `2021/887929_754` (`6,311` valid burnt px) and `2019/637342_48` (`139` valid burnt px) alongside pooled scores, and flag `2020/743489_37` (`0` valid burnt px) in validation reporting.
