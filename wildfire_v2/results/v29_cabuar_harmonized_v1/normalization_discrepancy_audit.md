# PyroTerra V2.9 — CaBuAr Normalization Discrepancy Audit (Phase 1)

**Status:** **`PASS — DISCREPANCY 100% RESOLVED (EXACT 0-PIXEL PARITY WITH V2.5A)`**  
**Sample Inclusion Manifest:** `normalization_sample_inclusion.csv` (`602` rows)  
**Finalized Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json`  
**Original V2.5A Stats Modified:** **NO** (`wildfire_v2/configs/cabuar_train_norm_stats.json` untouched)

## 1. Exact Root Cause of the `262,144`-Pixel Discrepancy

| Metric | V2.5A Original (`cabuar`) | Initial `cabuar_harmonized_v1` (post-only dedup) | **Finalized `cabuar_harmonized_v1` (pre+post MD5 dedup)** |
|---|---:|---:|---:|
| `pre_valid_pixels` | `72,427,793` | `72,689,937` (`+262,144`) | **`72,427,793`** (**`Δ = 0`**) |
| `post_valid_pixels` | `114,930,708` | `114,930,708` (`0`) | **`114,930,708`** (**`Δ = 0`**) |
| **Total `valid_pixels`** | **`187,358,501`** | `187,620,645` (`+262,144`) | **`187,358,501`** (**`Δ = 0`**) |

### Exact Duplicate Pair Identified (Train Split)

| `sample_id` | `event_id` | `split` | `pre_timestamp` | `post_timestamp` | `post_b8a_md5` | `valid_px` | `burned_px` | `utm_xmin, utm_ymin` |
|---|---|---|---|---|---|---:|---:|---|
| `964b5e0b-8cc8-4f63-ae51-0e2ae2a94bab_1` | `964b5e0b...` | `train` | `2020-09-30T18:31:09` | `2021-09-30T18:31:51` | `c488066c0e07cd59` | `262,144` | `713` | `451160.0, 3790200.0` |
| **`a253b245-bb18-4657-8797-6809b754bf52_0`** | `a253b245...` | `train` | `2020-09-30T18:31:09` | `2021-09-30T18:31:51` | `c488066c0e07cd59` | `262,144` | `746` | `451160.0, 3790200.0` |

- **`post_fire` image comparison:** **`exact_equal = True`, `max_abs_diff = 0.0`**.
- **`pre_fire` image comparison:** **`exact_equal = True`, `max_abs_diff = 0.0`**.
- **`mask` comparison:** `exact_equal = False` (`713` vs. `746` burned px — two nearby/overlapping fire polygons in the identical Sentinel-2 acquisition).
- **Why the discrepancy happened:**
  - V2.5A (`cabuar_pipeline.py:694`) called `tr_df.drop_duplicates(subset=["post_b8a_md5"], keep="first")` *before* summing both `pre` and `post`, excluding `a253b245-bb18-4657-8797-6809b754bf52_0` from both (`-262,144` pre px, `-262,144` post px).
  - The initial `build_cabuar_harmonized_v1.py` deduplicated `post_fire` by `post_b8a_md5` but did not deduplicate `pre_fire`, double-counting the identical `pre_fire` tile (`+262,144` pre px).
- **Additional transparent note:** `9` `train` `pre_fire` patches have completely empty `valid_mask` (`0` valid pixels: `adc21d31..._{3..10}`, `ee00694d..._0`); they are explicitly recorded and excluded from `pre` moments (`293 - 9 - 1 = 283` unique non-empty `pre` patches).

## 2. Final Deterministic Normalization Policy

1. Restrict strictly to `split == "train"` (`0` validation pixels, `0` test pixels).
2. Sort deterministically by `sample_id`.
3. Independently for `pre_fire` and `post_fire`, compute the full 9-band image MD5 and keep the first occurrence (`keep="first"`), skipping patches with empty `valid_mask`.
4. Result: **`283` unique non-empty `pre` patches (`72,427,793` px)** + **`439` unique non-empty `post` patches (`114,930,708` px)** = **`187,358,501` valid train pixels** (exact `0`-pixel parity with V2.5A!).
5. Effect vs. post-only dedup: `max |Δ mean| = 0.000016`, `max |Δ std| = 0.000054`.

## 3. Loader & Terrain Consistency Verification

- **All three model loader modes verified identical** (`mtu_temporal`, `siamese`, `wst_mtunet`) on `cabuar_harmonized_v1/`:
  - Same `s2_mean`, `s2_std` (`cabuar_harmonized_v1_norm_stats.json`, `reflectance_scale_factor = 1.0`, `uses_val_or_test_pixels = False`).
  - `cabuar_terrain_norm_stats.json` remains unchanged and `train_only` (`uses_val_or_test_pixels = False`); `watershed_ids` remains unnormalized `int64`.
- **No validation or test pixels contribute to spectral or terrain normalization.**
- **Phase 1 PASSED — cleared to proceed to Phase 2 (MTU-Net retraining on `cabuar_harmonized_v1`).**
