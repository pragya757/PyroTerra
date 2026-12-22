# V2.2 Post-Expansion Quality Review — Summary Report

**Status:** `COMPLETE_PASS` (read-only audit + targeted sampler guard + new V2 `train_only` normalization stats)  
**Notebook:** `wildfire_v2/notebooks/09_v22_post_expansion_quality_review.ipynb` (all 11 sections executed end-to-end with real project data)  
**Verification JSON:** `wildfire_v2/results/v22_data_expansion/v22_post_expansion_verification.json`  
**Automated Tests:** `15 / 15 PASS` (`test_v21_pipeline.py` `7/7` + `test_v22_quality_review.py` `8/8`)

> **Scope & Safety Confirmed:** Zero new downloads, zero GEE exports, zero event additions/removals, zero changes to `train`/`val`/`test` assignments, zero access to locked `test` raster pixel values, zero modifications to legacy datasets or legacy `norm_stats.json`, zero model implementation, and zero model training. **Work stopped after Notebook 09 & verification.**

---

## 1. Executive Summary of the Three Resolved Items

| Item | Status | Key Verified Result | Deliverable |
|---|---|---|---|
| **1. Spatial outer-bbox overlap & negative-crop rule** | `RESOLVED_IN_SAMPLER` | `13` minor corner overlaps (`11 train_vs_val`, `2 train_vs_test`, **`0 val_vs_test`, max IoU = `0.000000`**). **`0` burned `train` pixels** inside any `val`/`test` bbox. Sampler guard excluded **`1,062,369`** valid negative anchors across `8` affected `train` events (`6.02%` of their negative pixels) with **`0 / 8,000` encroaching `256×256` crops**. | `spatial_overlap_review.csv`, `spatial_overlap_review.png`, `wildfire_v2/preprocessing/random_crop_sampler.py` |
| **2. High-cloud training event `2018/571879_115`** | `RETAINED_IN_TRAIN` | `49.33%` true post-fire cloud/shadow in swath (highest of `34`), **`0` cloud/shadow px leaked into `valid_mask`**. Retains **`1,489 / 3,167`** coherent valid burned pixels (`5` 8-connected components; largest = `876` px; `~1.05 × 1.81 km`) with `dNBR Cohen's d = +1.0381` full tile (`+1.0340` ROI). Sensitivity norm delta `≤ 0.001769` mean / `0.002035` std. | `high_cloud_event_review.md`, `high_cloud_2018_571879_115_review.png` |
| **3. Expanded V2 `train_only` normalization** | `COMPUTED_AND_VALIDATED` | Exact `float64` chunked stats from **`34` `train` events deduplicated to `31` unique SHA-256 scene pairs** (`60,702,265` unique valid pair px = `121,404,530` pre+post observations). Exact canonical 9-band order (`B02..B07,B8A,B11,B12`), zero `val`/`test` pixels, zero `NaN`/`Inf`, all `std > 0`. Legacy `norm_stats.json` untouched. | `wildfire_v2/configs/floga_v2_train_norm_stats.json`, `v2_normalization_report.md`, `v2_normalization_comparison.png` |

---

## 2. Spatial Overlap Findings & Negative-Crop Exclusion (`Issue 1`)

- Across all `46` expanded FLOGA events (`34 train / 10 val / 2 locked test`):
  - **`val` vs locked `test`:** `0` overlapping pairs (`max IoU = 0.000000`).
  - **`train` vs locked `test`:** `2` corner-overlap pairs (`train 2020/766939_86` vs `test 2019/637342_48`, `IoU = 0.040746`, and vs `test 2021/887929_754`, `IoU = 0.040741`; `135,481` valid unburned train land px inside the edge strip, `0` burned px).
  - **`train` vs `val`:** `11` minor corner-overlap pairs (`IoU = 0.004228–0.053809`; `0` burned px).
  - **Locked `test` pixel isolation:** Only bounding-box metadata from `expanded_event_manifest.csv` was inspected for `test` events; **zero `test` raster pixel values were opened or read**.

### Before vs. After Negative-Anchor Counts (`8` Affected `train` Events)

| `train` Event | Collection | Overlapping `val`/`test` Event(s) | Valid Neg Before | Excluded Anchors | Valid Neg After | `%` Excluded | Pos Px Preserved | `256×256` Crops Tested | Encroaching |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2017/506434_86` | `sen2_60` | `val:2019/678689_249`, `val:2021/871351_293` | 682,911 | 7,012 | 675,899 | 1.027% | 550 | 1,000 | **0** |
| `2017/517631_378` | `sen2_20` | `val:2020/743489_37`, `val:2020/786775_345`, `val:2021/869091_219` | 4,656,952 | 919,876 | 3,737,076 | 19.753% | 2,933 | 1,000 | **0** |
| `2018/567878_88` | `sen2_60` | `val:2017/517401_373` | 301,654 | 0 | 301,654 | 0.000% | 27 | 1,000 | **0** |
| `2018/571879_115` | `sen2_20` | `val:2017/517401_373` | 3,445,029 | 0 | 3,445,029 | 0.000% | 1,489 | 1,000 | **0** |
| `2020/766939_86` | `sen2_60` | `test:2019/637342_48`, `test:2021/887929_754` | 1,827,683 | 135,481 | 1,692,202 | 7.413% | 198 | 1,000 | **0** |
| `2021/868916_210` | `sen2_60` | `val:2017/517401_373` | 284,633 | 0 | 284,633 | 0.000% | 557 | 1,000 | **0** |
| `2021/877515_493` | `sen2_20` | `val:2019/678689_249`, `val:2021/871351_293` | 6,239,494 | 0 | 6,239,494 | 0.000% | 1,774 | 1,000 | **0** |
| `2021/880695_614` | `sen2_60` | `val:2017/517401_373` | 202,391 | 0 | 202,391 | 0.000% | 308 | 1,000 | **0** |
| **Total (`8` events)** | — | — | **17,640,747** | **1,062,369** | **16,578,378** | **6.022%** | **7,836** | **8,000** | **0** |

*Implementation:* `wildfire_v2/preprocessing/random_crop_sampler.py` now enforces:
1. `lonlat_bounds_to_pixel_box(...)` + `_boxes_intersect(...)` (`@` matmul, half-open intervals, zero deprecation warnings).
2. `build_event_mask_index(..., forbidden_neg_boxes_yx=...)` masks out all negative anchors inside `val`/`test` bounding boxes.
3. `RandomizedFireCropSampler._sample_neg_origin()` rejects any `256×256` negative crop **window** intersecting a forbidden box (with a deterministic fallback scan on narrow strips and `RuntimeError` if completely blocked).

*Remaining minor limitation:* Future training scripts must pass each event's `forbidden_neg_boxes_yx` (loaded from `spatial_overlap_review.csv` / manifest metadata) when constructing `EventMaskIndex`. Positive crops remain centered on valid burned pixels (`0` burned pixels overlap any `val`/`test` bbox).

---

## 3. High-Cloud Event & Expanded Normalization

- **`2018/571879_115`:** See detailed analysis in `high_cloud_event_review.md`. **Decision: Retain in official `train` split.**
- **V2 `train_only` Normalization:** See exact per-band tables and deduplication audit in `v2_normalization_report.md`. Saved to `wildfire_v2/configs/floga_v2_train_norm_stats.json`.

---

## 4. Protected Legacy Integrity (SHA-256 Verified Before & After)

| File | SHA-256 | Match |
|---|---|---|
| `datasets/phase5_patches/norm_stats.json` | `94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373` | **EXACT MATCH** |
| `results/phase5b_patch_manifest.csv` | `d0d31541759b6bcdc2245528362cdb29af1c4b38e1a71cb5a0bd988376141875` | **EXACT MATCH** |
| `wildfire_v2/configs/dataset_pointers.json` | `8d825cb32781d96f10cb5cb576189af7dede8ef24499c299dc2acbba3279c397` | **EXACT MATCH** |

- Locked `test` events intact: `['2019/637342_48', '2021/887929_754']`.
- `discover_floga_events(..., split="test", allow_test=False)` raises `PermissionError`.
- Exact split counts preserved: `34 train / 10 val / 2 test` (`46` unique `fire_key`s).
