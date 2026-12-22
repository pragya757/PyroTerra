# Expanded FLOGA V2 Train-Only Normalization Report

**Output File:** `wildfire_v2/configs/floga_v2_train_norm_stats.json`  
**Legacy File Preserved:** `datasets/phase5_patches/norm_stats.json` (**UNMODIFIED**, SHA-256 `94a74dba6ff8d58b38810c93dd221022a3aeafa504b29404967f7ad9a7fdb373`)  
**Comparison Plot:** `wildfire_v2/results/v22_data_expansion/v2_normalization_comparison.png`

---

## 1. Methodology & Leakage Prevention

- **Split used:** `train_only` (`34` events from `wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv`). **`uses_val_or_test_pixels = false`.**
- **Canonical 9-band order (loaded strictly BY GeoTIFF header name):**  
  `B02, B03, B04, B05, B06, B07, B8A, B11, B12`  
  *(Confirmed `B8A` at 0-based index `9` in all `sen2_20` files and index `10` in all `sen2_60` files.)*
- **Reflectance scaling:** `raw_uint16 × 0.0001`.
- **Precision:** Exact `float64` chunked sum / sum-of-squares accumulation (`512`-row windows).
- **Exclusion mask:** Raw nodata (`65535` or all-zero across the 9 bands), `SCL ∈ {0, 1, 3, 8, 9, 10}`, `sea != 0`, `label == 2`, and non-finite pixels.
- **Exact SHA-256 Scene Deduplication:** Hashing all `68` `before`/`after` S2 GeoTIFFs across the `34` `train` events identified **`62` unique scene files** and **`31` unique `(before_sha256, after_sha256)` pairs**. Three companion pairs share byte-identical `before` and `after` imagery:
  1. `2018/545865_38` & `2018/545868_43` (`sen2_60`, `635,204` intersected valid pair px)
  2. `2020/782088_247` & `2020/782102_251` (`sen2_60`, `1,365,730` intersected valid pair px)
  3. `2021/893637_821` & `2021/893697_825` (`sen2_60`, `1,586,327` intersected valid pair px)  
  Each unique pair is processed **exactly once**, using the **intersection** of companion valid masks so zero pixels are double-counted and any pixel marked `label == 2` (other fire) in *either* companion event is excluded.
- **Total unique valid observations:** `60,702,265` unique valid pair pixels = **`121,404,530` pre + post observations per band** (`sen2_20`: `5` pairs / `57.2%`; `sen2_60`: `26` pairs / `42.8%`).

---

## 2. Final V2 `train_only` Statistics vs. Legacy & Sub-Cohorts

| Band | V2 Mean | V2 Std | Legacy Mean | Δ (V2 − Legacy) | `sen2_20` Mean | `sen2_60` Mean | w/o `2018/571879_115` | Obs Min | Obs Max | `% > 1.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B02` | `0.166353` | `0.048218` | `0.167035` | `-0.000682` | `0.169481` | `0.162173` | `0.164746` | `0.0001` | `2.3369` | `0.0169%` |
| `B03` | `0.194063` | `0.054404` | `0.197966` | `-0.003903` | `0.197980` | `0.188829` | `0.192627` | `0.0000` | `2.1576` | `0.0161%` |
| `B04` | `0.209007` | `0.073319` | `0.210191` | `-0.001184` | `0.215786` | `0.199947` | `0.207368` | `0.0066` | `2.0091` | `0.0156%` |
| `B05` | `0.253072` | `0.072988` | `0.260209` | `-0.007137` | `0.259989` | `0.243827` | `0.251905` | `0.0001` | `1.9626` | `0.0195%` |
| `B06` | `0.329120` | `0.079177` | `0.350449` | `-0.021329` | `0.331390` | `0.326086` | `0.329178` | `0.0001` | `1.9195` | `0.0146%` |
| `B07` | `0.358960` | `0.089875` | `0.383174` | `-0.024214` | `0.360195` | `0.357310` | `0.359269` | `0.0068` | `1.8990` | `0.0134%` |
| `B8A` | `0.384038` | `0.096167` | `0.407532` | `-0.023494` | `0.386018` | `0.381392` | `0.384535` | `0.0138` | `1.8587` | `0.0126%` |
| `B11` | `0.356114` | `0.105047` | `0.365278` | `-0.009164` | `0.363260` | `0.346563` | `0.354783` | `0.0871` | `1.6837` | `0.0050%` |
| `B12` | `0.274781` | `0.087268` | `0.282643` | `-0.007862` | `0.281693` | `0.265544` | `0.273012` | `0.0760` | `1.6443` | `0.0022%` |

*(All `pct_lt_0_0 == 0.0%` across all 9 bands.)*

---

## 3. Validation Checks & Key Observations

- **Reloaded with `load_train_only_norm_stats(..., key="floga_v2_s2_l2a_9band")`:** `PASS`.
- **Finite & positive std:** All `9` means in `(0.16, 0.39)`, all `9` stds in `(0.048, 0.106)`, zero `NaN`/`Inf`.
- **Shift vs. legacy (`norm_stats.json`, 9 events):** Largest mean shift is `-0.024214` (`B07`) and `-0.023494` (`B8A`), accompanied by broader standard deviations (`B06–B11` std increased by `+0.020` to `+0.024`) reflecting greater geographic and seasonal coverage across `31` unique Aegean/Greek/Mediterranean scene pairs.
- **Cross-resolution consistency:** `sen2_20` vs `sen2_60` max `|Δ mean| = 0.016697` (`B11`), confirming compatible L2A surface-reflectance scaling across both collections. *(Note: `sen2_20` contributes `57.2%` of valid pixel counts from `5` pairs; future model experiments should track both pooled and resolution-stratified metrics.)*
- **High-value tail (`> 1.0`):** Very rare (`0.0022%–0.0195%` of pixels, max `2.3369`), expected for unclipped bright specular/urban/unmasked edge targets in Sentinel-2 L2A reflectance.
- **Sensitivity without `2018/571879_115`:** Max `|Δ mean| = 0.001769`, max `|Δ std| = 0.002035` — negligible.
