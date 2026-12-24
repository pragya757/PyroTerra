# PyroTerra V2.9 — MTU-Net Visualization & Scientific QA Report

**Notebook Updated:** `wildfire_v2/notebooks/23_v29_mtu_net_complete_training.ipynb` (`61` cells, `13` embedded PNGs, `0` error outputs)  
**QA Helper Module:** `wildfire_v2/preprocessing/v29_mtu_net_visualization_qa.py`  
**QA Output Directory:** `wildfire_v2/results/v29_model_training/mtu_net/visualization_qa/`

## 1. Summary of Changes & Exact Cells Modified

Only the targeted cells were modified (all other `54` cells preserved identically; zero retraining, zero weight/split/metric modifications):

| Notebook Cells | Task | Change Made |
|---|---|---|
| **Cells `10–11`** | Task 1 | Replaced independent per-image percentile stretching with reusable paired common-stretch functions (`compute_common_stretch_bounds`, `apply_rgb_stretch`, `stretch_rgb_pair`) computed from combined valid pre+post observations per channel over the shared validity mask. Handles empty masks, `NaN`/`Inf`, and constant bands; renders invalid pixels distinctly (`#475569`). Explicitly documents **visualization only**. Kept single-image `stretch_rgb` compatibility wrapper exclusively for untouched Cell `52`. |
| **Cell `35`** | Task 5 | Added clear execution provenance stating that external runner `v29_mtu_net_runner.py` trained seeds `42`, `123`, and `2024`, saved checkpoints/histories, and that the notebook (`FORCE_RETRAIN = False`) loads those saved artifacts without automatically retraining. |
| **Cells `47–48`** | Task 3 | Replaced ~400-point subsampled PR curve with **exact non-subsampled PR curves** across **all `16,854,150` valid test pixels** (`14,088` / `15,247` / `15,170` distinct `float16` thresholds). Reconciled exact step-wise Average Precision (AP) against saved `float32` JSON AP and trapezoidal PR-AUC. Enhanced confusion matrices with explicit `TN/FP/FN/TP` tags, raw counts, row-normalized %, positive/negative class names, and validation-selected `τ*`. |
| **Cells `49–50`** | Task 4 | Switched pre/post SWIR false-colour composites to `stretch_rgb_pair` (common stretch). Preserved exact 4 performance-spectrum sample selection logic and original validation-selected `τ* = 0.70`. Added required illustrative-sample disclaimer title/caption, full per-sample metadata (ID, pre/post dates, CRS, GT burned px & %, Pred burned %, Dice, `τ*`), and clean vertical title spacing. |

## 2. Task 2 — Raw Imagery & Block-Like Pattern Investigation (`039885ad-e4f2-461e-9784-60508d0a7ab5_0`)

- **Raw HDF5 vs. Processed NPZ:** **Bit-for-bit identical** across all 9 canonical bands (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`) for both `pre_fire` and `post_fire` (`max_abs_diff = 0 DN`), `0` NaN, `0` Inf, `0.00%` zero DN, `100.00%` valid. Exact match on binary `mask` (`{0, 1}`). See `raw_vs_processed_bands.png` and `band_quality_statistics.csv`.
- **Origin of rectangular/block-like patterns:** **Real landscape features** — rectangular agricultural parcels and center-pivot irrigation circles in Northern California adjacent to the burned forested ridge, **not** tiling or preprocessing artifacts. Edge-periodicity ratios in raw DN arrays are unity (`pre`: `col=1.000`, `row=1.002`; `post`: `col=1.001`, `row=0.996`).
- **Critical upstream finding (`N0214` → `N0400` ESA offset):** Pre-fire (`2021-01-19`, `N0214`) has `B12 min = 47 DN`, whereas post-fire (`2022-01-27`, `N0400`) has `B12 min = 1,031 DN` (`+984 DN` floor shift from ESA's `+1000 DN / +0.10` reflectance `BOA_ADD_OFFSET` introduced on 2022-01-25). Across the `422`-sample common cohort: **`train = 4` post-fire `N04`**, **`val = 0`**, **`test = 5` post-fire `N04`** (all 5 test patches belong to one event: `7f958422-4389-4ce4-9228-2a94ec3c35fe`). The old independent stretch hid this shift; the new common stretch (`common_stretch_composites.png`) exposes it clearly. No raw data or trained models were altered.

## 3. Cloud, Cloud-Shadow & Snow QA Availability

- **Unavailable upstream:** CaBuAr HDF5 contains only `['mask', 'post_fire', 'pre_fire']` — **no `SCL`, `QA60`, or cloud/cloud-shadow mask** exists.
- `valid_mask` strictly identifies nodata/fill (`all_zero_or_65535_across_9_canonical_bands`), **not** cloud-free pixels.
- Bright cyan SWIR-FCC patches in the January winter scenes are spectrally consistent with snow/ice and/or cloud, and dark forested slopes may include terrain shadow — **neither can be independently separated or quantified from available CaBuAr data**.
- Accordingly, **no fabricated `validity_and_cloud_qa.png` was generated.**

## 4. Task 3 — PR-AUC / AP Reconciliation (Exact, Zero Subsampling)

> Note: `scikit-learn` is **not installed** in `.venv`; curves and AP are computed via exact pure-NumPy `mergesort` step-wise Average Precision (`validation_reporting.compute_average_precision`), mathematically identical to `sklearn.metrics.average_precision_score`.

| Seed | Valid Pixels | Distinct `float16` Thresholds | Saved JSON AP (`float32`) | Recomputed AP (`float16` Archive) | Δ (`f16 − f32`) | Trapezoidal PR-AUC (`float16`) | Δ (`trap − AP f16`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `16,854,150` | `14,088` | `0.698334` | `0.698441` | `+0.000107` | `0.698327` | `-0.000114` |
| `123` | `16,854,150` | `15,247` | `0.761504` | `0.761600` | `+0.000096` | `0.761502` | `-0.000098` |
| `2024` | `16,854,150` | `15,170` | `0.717695` | `0.717780` | `+0.000085` | `0.717779` | `-0.000001` |

*Test prevalence (no-skill baseline):* **`0.249546`** (`4,205,885 / 16,854,150` valid pixels). Authoritative saved `float32` AP values in `test_metrics_per_seed.json` remain completely unchanged.

## 5. Task 4 — Prediction Visualization Improvements

- Same 4 performance-spectrum test samples preserved (illustrative, non-random): `ee31cbad-6974-4b...` (`Dice=0.985`), `d5229747-f700-40...` (`Dice=0.768`), and two `04800581-b540-4f...` patches (`Dice=0.042`, `Dice=0.000`).
- Pre/post SWIR false-colour panels share identical common stretch bounds per sample.
- Title/caption explicitly declares non-random illustrative selection; each row reports sample ID, pre/post dates, CRS, GT burned px & %, Pred burned %, Dice, and `τ* = 0.70`.

## 6. Verification & Integrity Checks

- **MTU-Net checkpoints, `.npz` predictions, metrics JSON/CSVs, and training histories:** **`23 / 23` SHA-256 hashes UNCHANGED**.
- **Protected V2.1–V2.7 baseline files:** **`12 / 12` SHA-256 hashes UNCHANGED**.
- **Notebook execution:** Completed cleanly (`exit code 0`, `13 s`, `61` cells, `13` embedded PNGs, `0` error outputs).
- **Common-stretch edge-case checks (empty mask, `NaN`, `Inf`, constant bands):** **PASS**.
- **Visual inspection:** Verified `raw_vs_processed_bands.png`, `common_stretch_composites.png`, `mtu_net_input_composites.png`, `mtu_net_confusion_matrices.png`, `mtu_net_pr_curves.png`, and `mtu_net_burned_area_comparisons.png` (fixed minor vertical title spacing on Row 2–4).
- **Regression test (`test_v29_stage4_vector_d4.py`):** **PASS**.

## 7. Unresolved Limitations

- **Missing cloud/shadow/snow QA bands in CaBuAr HDF5** prevent independent atmospheric contamination quantification.
- **Unadjusted ESA `N0400` `+1000 DN` offset** affects `4` train and `5` test post-fire patches (`0` val) in the existing CaBuAr archive; left unmodified here to preserve the completed experiment.
- **`scikit-learn` unavailable in `.venv`**; exact pure-NumPy step-wise AP is used instead.
- All outputs remain strictly on the California CaBuAr benchmark; cross-region transfer is not claimed.
