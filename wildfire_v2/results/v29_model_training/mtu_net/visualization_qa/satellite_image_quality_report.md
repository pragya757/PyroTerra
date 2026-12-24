# CaBuAr Satellite Image Quality Audit Report (Task 2)

- **Inspected sample:** `039885ad-e4f2-461e-9784-60508d0a7ab5_0` (`train` split, `512 × 512`, `20.0 m`, `EPSG:32610`, `ulx=571660.0, uly=4628360.0`)
- **Pre-fire scene:** `S2A_MSIL2A_20210119T185711_N0214_R113_T10TEM_20210119T212145` (`2021-01-19T18:57:11`, **Processing Baseline `N0214`**)
- **Post-fire scene:** `S2A_MSIL2A_20220127T190641_N0400_R013_T10TEM_20220127T222142` (`2022-01-27T19:06:41`, **Processing Baseline `N0400`**)
- **HDF5 attrs:** `{"comments": [9, 6], "fold": 1}`
- **Valid / Invalid pixels (shared mask):** `100.00%` valid / `0.00%` invalid (`0` NaN, `0` Inf, `0.00%` zero DN)

## 1. Raw HDF5 vs. Processed NPZ Numerical Check

- **Result:** **Bit-for-bit identical** across all 9 canonical bands (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`) for both `pre_fire` and `post_fire` (`max_abs_diff = 0 DN`), and exact match on `mask` (`{0, 1}`).
- Preprocessing (`cabuar_pipeline.py`) introduced **zero** band reordering errors, discontinuities, invalid-value substitutions, or spatial misalignment.
- Full per-band statistics saved in `band_quality_statistics.csv` and visualized in `raw_vs_processed_bands.png`.

## 2. Origin of Rectangular / Block-Like Patterns

- **Conclusion: Real landscape features in the raw Sentinel-2 imagery (NOT preprocessing or tiling artifacts).**
- Edge-periodicity ratios in raw DN arrays: `pre` (`col_even/odd = 0.9999`, `row_even/odd = 1.0018`, mod-16 range `136.4–145.23`); `post` (`col_even/odd = 1.0005`, `row_even/odd = 0.9963`, mod-16 range `190.85–202.03`).
- Visually, the upper-right quadrant contains **rectangular agricultural parcels and center-pivot irrigation circles** in the valley adjacent to the forested ridge where the wildfire scar occurred.

## 3. Upstream Sensor-Baseline Discovery: ESA `N0214` → `N0400` (`+1000 DN` Offset)

- On **2022-01-25**, ESA Sentinel-2 L2A Processing Baseline `04.00` (`N0400`) introduced a **`+1000` DN (`+0.10` reflectance) `BOA_ADD_OFFSET`**.
- CaBuAr stores raw `uint16` DNs **without** subtracting this offset:
  - `pre_fire` (`2021-01-19`, `N0214`): `B02 min=1`, `B11 min=54`, `B12 min=47`.
  - `post_fire` (`2022-01-27`, `N0400`): `B02 min=448`, `B11 min=1044`, `B12 min=1031` (`+984` to `+990 DN` floor shift!).
- **Old independent stretch hid this shift**; the **new common stretch (`common_stretch_composites.png`) exposes it honestly** (`Δ B12 mean ≈ +0.107`).
- **Cohort-wide `N0400` count (`422` common samples):** `train`: `4/293` post-fire `N04`; `val`: `0/63`; `test`: `5/66` post-fire `N04` (`pre_N04 = 0` everywhere).
- *No raw data, normalization stats, or trained models were altered in this QA pass.* Accounting for `N0400` offset harmonization is recommended as a documented limitation / future preprocessing ablation.

## 4. Cloud, Cloud-Shadow, and Snow QA Availability

- **CaBuAr HDF5 contains NO `SCL`, `QA60`, or cloud/cloud-shadow mask** — only `['mask', 'post_fire', 'pre_fire']`.
- `valid_mask` strictly identifies nodata/fill pixels (`all_zero_or_65535_across_9_canonical_bands`); it does **not** guarantee cloud-free or snow-free pixels.
- On this January winter sample (`2021-01-19` & `2022-01-27`), bright visible pixels (`B02–B04` up to `9,755 / 11,508 DN`) appearing bright cyan in SWIR FCC `(B12, B8A, B04)` are spectrally consistent with **snow/ice and/or cloud**, and dark forested slopes include **possible terrain shadow**.
- **Therefore, cloud/cloud-shadow/snow contamination cannot be independently quantified from the available CaBuAr data.** No fabricated `validity_and_cloud_qa.png` was generated.

## 5. Common-Stretch Bounds Used (`common_stretch_composites.png`)

| Composite | Combined 2–98% Reflectance Bounds `(R, G, B)` |
|---|---|
| True Color (B04,B03,B02) | `[(0.0073, 0.3987), (0.0133, 0.4003), (0.0001, 0.4045)]` |
| NIR FCC (B8A,B04,B03) | `[(0.1001, 0.449), (0.0073, 0.3987), (0.0133, 0.4003)]` |
| SWIR FCC (B12,B8A,B04) | `[(0.0211, 0.3045), (0.1001, 0.449), (0.0073, 0.3987)]` |
