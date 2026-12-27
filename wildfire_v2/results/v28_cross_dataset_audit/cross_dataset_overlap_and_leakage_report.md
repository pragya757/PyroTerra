# Cross-Dataset Overlap & Data Leakage Report (PyroTerra V2.8)

**Artifacts:** `pairwise_overlap_summary.json`, `pairwise_overlap_detail.csv`, `burn2scar_internal_audit.json`  
**Method:** Complete pairwise WGS84 bounding-box intersection (`IoU > 0`) across **all `5` PyroTerra datasets** (`FLOGA`, `CaBuAr`, `Wildfires-CEMS`, `FireSR`, `burn2scar`).

## 1. Complete `5 × 5` Pairwise Geographic Overlap Matrix

| Dataset Pair | Overlapping Pairs (`IoU > 0`) | Max BBox IoU | Touches Any Test Split? | Risk / Action |
|---|---:|---:|---:|---|
| `FLOGA <-> CaBuAr` | `0` | `0.000000` | `0` | **Disjoint** (Greece vs. California) |
| `FLOGA <-> FireSR` | `0` | `0.000000` | `0` | **Disjoint** (Greece vs. Canada) |
| `CaBuAr <-> Wildfires-CEMS` | `0` | `0.000000` | `0` | **Disjoint** (California vs. CEMS) |
| `CaBuAr <-> FireSR` | `0` | `0.000000` | `0` | **Disjoint** (California vs. Canada) |
| `CaBuAr <-> burn2scar` | `0` | `0.000000` | `0` | **Disjoint** (California vs. S. Europe) |
| `Wildfires-CEMS <-> FireSR` | `0` | `0.000000` | `0` | **Disjoint** (CEMS vs. Canada) |
| `FireSR <-> burn2scar` | `0` | `0.000000` | `0` | **Disjoint** (Canada vs. S. Europe) |
| **`FLOGA <-> Wildfires-CEMS`** | **`72`** | `0.049012` | **`1`** | `EMSR217_AOI04` (`test`) vs `FLOGA 2017/519057_417` (`train`); **`0` locked FLOGA test overlaps!** |
| **`FLOGA <-> burn2scar`** | **`117`** | `0.000822` | **`25`** | **`10` pairs touch locked `FLOGA` `test` bboxes** (`15` touch `burn2scar` `test`); exclude/audit before cross-dataset pretraining! |
| **`Wildfires-CEMS <-> burn2scar`** | **`23`** | **`0.162693`** | **`14`** | Mediterranean overlap (`EMSR544_AOI01` val vs `effis_55011` test `IoU=0.0853`, etc.); audit before combining in Track B! |

## 2. Intra-Dataset Leakage & Caveat Summary

| Dataset | Event-ID Overlap Across Splits | Spatial / Repeat-Fire Leakage Finding | Status / Policy |
|---|---:|---|---|
| **FLOGA V2** | `0` | Small outer tile bbox overlaps (`IoU 0.004–0.054`), `0` burned-pixel overlap, `0` val↔test overlap. V2.2 `forbidden_neg_boxes_yx` blocks `1,062,369` negative anchors from overlapping val/test boxes. | **Clean (locked test intact)** |
| **CaBuAr** | `0` | `246 train / 52 val / 20 test` `uuid`-grouped honoring `chabud_test.h5`; **fixed** upstream HDF5 suffix renumbering bug (`594/600` misaligned → `600/602` recovered via GEE `B12`). | **Clean** |
| **Wildfires-CEMS** | `0` | **CRITICAL UPSTREAM BUG:** **`EMSR226_AOI01_01` (`test`) == `EMSR247_AOI01_01` (`train`)** (`IoU = 1.0`, identical timestamp `2017/10/07_08:05:51`, identical burned px `85,491`). Plus `EMSR592_AOI01` (`train`) ↔ `EMSR619_AOI01` (`val`) (`IoU = 0.5377`) and `18` smaller pairs. Official `test` is **83.8% 2017**. | **Official split preserved untouched**; create separate leak-free deduplicated split for internal PyroTerra benchmarking! |
| **FireSR** | `0` *(proposed)* | `338` internal pairs `IoU ≥ 0.10` (`161` cross the `2017–21 / 2022 / 2023` temporal split — real repeat/neighboring boreal fires). | Proposed temporal split; cluster spatially if geographic independence is needed |
| **burn2scar** (Phase 5B) | `0` | **`0` cross-split overlapping pairs** in our `300`-fire subset (`35` within-split pairs, `max IoU = 0.9547`). Upstream full dataset notes `83.1%` tile overlap if split randomly. | **Clean (official event split preserved)** |

## 3. Normalization Statistics Contamination Audit

| Config File | Key | `computed_from_split` | `uses_val_or_test_pixels` | Contamination? |
|---|---|---|---|:---:|
| `datasets/phase5_patches/norm_stats.json` | `burn2scar_s2_l1c_9band` | `train_only` | *(legacy schema; verified Phase 6A.2)* | **NO** |
| `wildfire_v2/configs/floga_v2_train_norm_stats.json` | `floga_v2_s2_l2a_9band` | `train_only` | `False` | **NO** |
| `wildfire_v2/configs/floga_v23_terrain_norm_stats.json` | `floga_v23_terrain_5band_land_only` | `train_only` | `False` | **NO** |
| `wildfire_v2/configs/cabuar_train_norm_stats.json` | `cabuar_s2_l2a_9band` | `train_only` | `False` | **NO** |
| `wildfire_v2/configs/cabuar_terrain_norm_stats.json` | `cabuar_terrain_5band_land_only` | `train_only` | `False` | **NO** |
| `wildfire_v2/configs/wildfires_cems_train_norm_stats.json` | `wildfires_cems_s2_l2a_9band` | `train_only` | `False` | **NO** |
| `wildfire_v2/configs/wildfires_cems_terrain_norm_stats.json` | `wildfires_cems_terrain_5band_land_only` | `train_only` | `False` | **NO** |
| FireSR | *(not generated)* | — | — | **N/A** (deferred until full archive on `≥250 GiB`) |

**Zero validation/test leakage found in ANY normalization config, and `HYBAS_ID` is excluded from ALL terrain normalization configs.**
