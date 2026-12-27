# PyroTerra V2.9 — Stage 4: Vector-Aware D4 Augmentation Report

**Status:** **`COMPLETE_PASS` (`57/57` unit tests passing, `64/64` analytic commutativity checks passing)**  
**Module:** `wildfire_v2/preprocessing/vector_d4_augmentation.py`  
**Tests:** `wildfire_v2/tests/test_v29_stage4_vector_d4.py`  
**Executed Notebook:** `wildfire_v2/notebooks/22_v29_stage4_augmentation_verification.ipynb`

## 1. Finalized Decisions (Written to `frozen_experiment_config.json`)

| Parameter | Frozen Value | Verified? |
|---|---|---:|
| `augmentation` | **`vector_aware_D4`** | **`true`** |
| `augmentation_applies_to` | **`train_only`** (`val`/`test` raise `ValueError`) | **`true`** |
| `resolution` | **`512x512`** (native `20 m` CaBuAr grid) | **`true`** |
| `random_crops` | **`false`** (full patch + watershed context preserved) | **`true`** |

## 2. Critical Bug Caught & Fixed During Verification

Initial test execution caught a **subtle in-place PyTorch view aliasing bug** inside `apply_d4_terrain_tensor`: assigning `out[..., sin_idx, :, :] = s_new` before computing `c_new` overwrote the underlying tensor view referenced on `R90`, `R270`, `FH_R90`, and `FH_R270` (`N R90` `cos` error = `1.0`). Fixed immediately by cloning `s_src` and `c_src` before component assignment, driving **all `64/64` analytic errors below `1e-5`**.

## 3. Additional Data-Quality Observation (Real CaBuAr Aspect Magnitudes)

On real CaBuAr `512×512` terrain (`ds[0]`), original bilinearly resampled `30 m → 20 m` ridge crests exhibit `hypot(aspect_sin, aspect_cos)` ranging from `0.000214` (opposite-slope crest averaging) to `0.999999` (median `0.9797`). Verification confirms our D4 transform is **strictly isometric** (`max|hypot(s', c') - hypot(s, c)| < 1e-6` everywhere on real CaBuAr data, and `max|hypot(s', c') - 1.0| < 1e-5` on all `8` analytic tilted planes).

## 4. Verification Summary

- **`64 / 64` analytic plane tests (`N, NE, E, SE, S, SW, W, NW × 8 D4 ops`):** `Horn(D4(DEM)) == D4_vec(Horn(DEM))` with `max_err < 1e-5` (`d4_transformation_test_results.csv`).
- **Exact group inverse & `4 × R90` identity:** `max_abs_diff == 0.0` (exact bit-for-bit restoration across spectral, mask, terrain, and `watershed_ids` tensors).
- **Categorical `int64` `HYBAS_ID` integrity:** Exact unique value set and pixel counts preserved under every D4 transform (zero interpolation).
- **`val` / `test` refusal guard:** Verified `apply_d4_sample(..., split="val" | "test")` raises `ValueError`.
- **Full suite:** **`57 / 57 PASS` (`4.423 s`)**, **`12 / 12` protected baseline SHA-256 hashes unchanged**.
