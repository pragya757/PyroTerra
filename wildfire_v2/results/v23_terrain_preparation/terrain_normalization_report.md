# V2.3 Train-Only Terrain Normalization Report

**Output Configuration:** `wildfire_v2/configs/floga_v23_terrain_norm_stats.json`  
**Primary Key:** `floga_v23_terrain_5band_land_only`  
**Protected Earlier Norm Files (UNMODIFIED):**
- `wildfire_v2/configs/floga_v2_train_norm_stats.json` (SHA-256 `de85797904ee2b434cd607cb4ac8318577de3e13f03efa47fbec9e5ac5493f03`)
- `datasets/phase5_patches/norm_stats.json` (SHA-256 `94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373`)

---

## 1. Methodology & Leakage Prevention

- **Split used:** `train_only` (`34` `train` events). **`uses_val_or_test_pixels = false`.**
- **Grid deduplication:** Static terrain rasters sharing an identical `(CRS, H, W, transform)` Sentinel-2 grid are byte-identical across repeat-year events. Deduplicating reduced `34` `train` events to **`21` unique `train` grids** so no pixel is double-counted.
- **Land-basin mask (`dem_valid & watershed_valid == 1`):** Excludes `-9999.0` nodata AND open Mediterranean sea pixels (which GLO-30 codes as `~0 m` / `0°` slope inside coastal tiles).
- **Precision:** Exact `float64` chunked sum / sum-of-squares accumulation (`512`-row windows).
- **Total valid land pixels used:** **`91,635,564`** (vs. `199,582,221` including open sea — shown for comparison only!).
- **Categorical exclusion:** **`HYBAS_ID` is strictly excluded from normalization.**

---

## 2. Primary Land-Only Statistics vs. Including-Sea Comparison

| Band | Land Mean (`n = 91.64M`) | Land Std | Land Min | Land Max | Incl. Sea Mean (`comparison_only`) | Incl. Sea Std | Recommended Model Scaling |
|---|---:|---:|---:|---:|---:|---:|---|
| `elevation` (m) | **`341.396804`** | **`377.839279`** | `-10.407763` | `2615.795410` | `156.747995` | `307.393612` | Z-score (`train_only`) |
| `slope` (deg) | **`11.529684`** | **`9.795576`** | `0.000000` | `75.559433` | `5.293982` | `8.778774` | Z-score (`train_only`) |
| `aspect_sin` | **`-0.000149`** | **`0.654421`** | `-1.000000` | `0.999999` | `-0.000081` | `0.443463` | Keep raw `[-1, 1]` (or optional z-score) |
| `aspect_cos` | **`0.012617`** | **`0.673186`** | `-1.000000` | `1.000000` | `0.546567` | `0.670973` | Keep raw `[-1, 1]` (or optional z-score) |
| `relative_elevation` (m) | **`0.598497`** | **`47.379691`** | `-491.392242` | `513.382690` | `-0.003272` | `32.217516` | Z-score (`train_only`) |
| `HYBAS_ID` (`uint32`) | — | — | — | — | — | — | **DO NOT NORMALIZE (categorical ID)** |

---

## 3. Why Land-Only Masking Matters

Including open sea (`0 m`, `0°` slope, flat aspect = `0°` → `cos = +1.0`) severely biases terrain statistics:
- Drops `elevation` mean from **`341.40 m` → `156.75 m`** (`-54%`)
- Drops `slope` mean from **`11.53°` → `5.29°`** (`-54%`)
- Skews `aspect_cos` mean from near-isotropic **`+0.0126` → `+0.5466`** (artificial North bias!)

## 4. Validation Checks

- Zero `NaN` or `Inf` in means, stds, mins, or maxes.
- All `5` standard deviations strictly positive (`[0.654, 377.84]`).
- `aspect_sin` and `aspect_cos` strictly inside `[-1.0, 1.0]` (`aspect_in_unit_range = true`).
- `computed_from_split == "train_only"`, `uses_val_or_test_pixels == false`, `HYBAS_ID` excluded.
