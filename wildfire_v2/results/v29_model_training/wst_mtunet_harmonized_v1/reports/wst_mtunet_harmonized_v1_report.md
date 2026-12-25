# PyroTerra V2.9 — WST-MTUNet Harmonized v1 Final Report

## 1. Experiment Overview
- **Experiment ID:** `PyroTerra_V29_CaBuAr_Harmonized_V1_WSTMTUNet`
- **Objective:** Third and final primary architecture benchmark evaluating unmodified V2.4 `WSTMTUNet` on `cabuar_harmonized_v1` under the exact frozen V2.9 Stage 3/4 protocol.
- **Device & Runtime:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training time **`409.06 min`**, end-to-end wall time **`411.63 min`**.

## 2. Dataset and Common Cohort
- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform `float32`, ESA `N0400 -1000 DN` corrected on PB `>= 04.00` valid pixels).
- **Spectral Norm:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `187,358,501` valid train pixels, zero val/test leakage).
- **Terrain Norm:** `wildfire_v2/configs/cabuar_terrain_norm_stats.json` (`train_only`, `112,874,385` valid land pixels; `aspect_sin`/`aspect_cos` kept raw in `[-1, 1]`; `HYBAS_ID` never normalized).
- **Cohort:** `293 train (165 events) / 63 val (35 events) / 66 locked test (20 events)` = `422` paired+terrain samples (`2` no-terrain test samples excluded; zero event overlap).

## 3. Architecture Description
- Unmodified V2.4 `WSTMTUNet` (`wildfire_v2/models/wst_mtunet/model.py`):
  - Shared-weight Siamese `UNetEncoder` (9 pre + 9 post channels) → `TemporalFusionBlock(concat_diff)`.
  - Separate 5-channel terrain `UNetEncoder` → identity-initialized `TerrainFiLMBlock` (`gamma=1.0`, `beta=0.0`).
  - `WatershedContextModule`: exact integer gather + masked per-watershed mean pooling & broadcast (`int64` categorical IDs, empty-basin zero fallback).
  - `TriContextFusion` (`[F_temp, F_film, F_ws_ctx]`) → `UNetDecoder` → 1-channel binary burned-area head.
- `base_filters=32`, `norm='group'`, `ReLU`, bilinear upsampling, `Dropout2d(0.2)`. No extra task heads added.

## 4. Temporal, Terrain and Watershed Inputs
- **Temporal (`x_pre`, `x_post`):** 9 canonical Sentinel-2 bands `['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12']` (`512 × 512`, `float32`).
- **Terrain (`x_terrain`):** 5 channels `['elevation', 'slope', 'aspect_sin', 'aspect_cos', 'relative_elevation']` (`512 × 512`, `float32`). Elevation, slope, and relative elevation z-scored train-only; `aspect_sin`/`aspect_cos` kept in native `[-1, 1]`.
- **Watershed (`watershed_ids`, `watershed_valid_mask`):** Categorical `int64` HydroBASINS L12 IDs + `uint8` valid mask (`512 × 512`). Never cast to float, never normalized, never bilinearly interpolated.

## 5. Parameter Count
- **Trainable parameters:** **`15,365,537`** (verified equal to `frozen_experiment_config.json`).

## 6. Loss and Optimization Configuration
- **Loss:** Masked BCE (`pos_weight=1.0`) + Masked Soft Dice (`smooth=1.0`; skipped when batch has 0 valid positives).
- **Optimizer:** `AdamW(lr=1e-4, weight_decay=1e-4)`, batch size `2`, max epochs `50`.
- **Scheduler:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)` on 3-epoch rolling composite validation score.
- **Early stopping:** `patience=15`, `min_delta=1e-4`, `warmup=10` epochs.
- **Augmentation:** Train-only V2.9 Stage 4 vector-aware D4 (`aspect_sin`/`aspect_cos` vector-transformed; `watershed_ids` lossless; val/test refused).

## 7. Three-Seed Training Results

| Seed | Epochs | Best Ep | Best Val `rComp` | Best Pooled Ep / AP | Duration (min) | Peak MPS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| `42` | `35` | `20` | `0.785995` | `19` / `0.833365` | `126.89` | `9541.3` |
| `123` | `45` | `30` | `0.773779` | `9` / `0.825566` | `150.02` | `9527.3` |
| `2024` | `37` | `22` | `0.769971` | `11` / `0.843225` | `132.15` | `9529.3` |

## 8. Validation Checkpoint Selection & 9. Validation Thresholds
- Primary selection metric: 3-epoch rolling mean of `0.5 × pooled_val_PR-AUC + 0.5 × macro_observable_val_PR-AUC`.
- Threshold calibration: Validation split only, grid `[0.10, 0.90]` step `0.05` maximizing pooled valid-pixel Dice/F1.

| Seed | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` |
|---:|---:|---:|---:|---:|---:|---:|
| `42` | `20` | `0.785995` | `0.8102` | `0.7411` | `0.45` | `0.8565` / `0.8430` / `0.8497` / `0.7387` |
| `123` | `30` | `0.773779` | `0.8001` | `0.7603` | `0.40` | `0.8164` / `0.8348` / `0.8255` / `0.7029` |
| `2024` | `22` | `0.769971` | `0.7759` | `0.7269` | `0.80` | `0.7926` / `0.8411` / `0.8161` / `0.6894` |

## 10. Pooled Locked-Test Results & 11. Event-Macro Locked-Test Results
*Locked test cohort: `66` samples / `20` events. Test class prevalence (no-skill PR baseline): **`0.249546`***

| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** |
|---|---:|---:|---:|---:|---:|---:|
| Precision | `0.9604` | `0.9449` | `0.9723` | **`0.9592 ± 0.0137`** | `0.5921 ± 0.0454` | [0.4029, 0.7498] |
| Recall | `0.6016` | `0.3864` | `0.5774` | **`0.5218 ± 0.1179`** | `0.4485 ± 0.0897` | [0.3048, 0.5884] |
| F1 | `0.7398` | `0.5485` | `0.7245` | **`0.6709 ± 0.1063`** | `0.4531 ± 0.0672` | — |
| Dice | `0.7398` | `0.5485` | `0.7245` | **`0.6709 ± 0.1063`** | `0.4531 ± 0.0672` | [0.3071, 0.5952] |
| IoU | `0.5870` | `0.3779` | `0.5680` | **`0.5110 ± 0.1157`** | `0.3663 ± 0.0628` | [0.2267, 0.4945] |
| PR-AUC | `0.8490` | `0.6949` | `0.8701` | **`0.8047 ± 0.0956`** | `0.5531 ± 0.0398` | [0.3930, 0.7096] |
| FP Rate | `0.0083` | `0.0075` | `0.0055` | **`0.0071 ± 0.0014`** | `0.0057 ± 0.0006` | — |

## 12. Per-Event Results (3-Seed Mean, 20 Test Events)

| Event ID | Valid Pos Px | Precision | Recall | Dice | IoU | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `c59ba43e-35ef-4c79-904c-5abaf66a7aec` | `2,996` | `0.9175` | `0.9438` | `0.9304` | `0.8700` | `0.9579` |
| `b2bb8365-9ec0-406c-b94d-93e13053463c` | `5,748` | `0.8785` | `0.8330` | `0.8546` | `0.7463` | `0.8911` |
| `43f2e60a-73b4-4f33-b99e-319d892fcab4` | `1,478` | `0.9322` | `0.7844` | `0.8513` | `0.7417` | `0.9330` |
| `29413474-04b8-4bb1-8b89-fd640023d4a6` | `518` | `0.6995` | `0.9086` | `0.7836` | `0.6529` | `0.9028` |
| `b7e2e73f-fbbd-4a38-8fce-1572a76d8c5e` | `5,192` | `1.0000` | `0.6739` | `0.7815` | `0.6739` | `0.9700` |
| `ee31cbad-6974-4bbc-be80-1fddfe4abdf0` | `2,224,630` | `0.9809` | `0.6493` | `0.7795` | `0.6419` | `0.9298` |
| `d5229747-f700-40f7-ab44-39c602fcfb7d` | `3,145` | `0.7433` | `0.8271` | `0.7704` | `0.6267` | `0.8301` |
| `cbfc4f91-575c-4c17-ae36-f32385a8d1f0` | `904,506` | `0.9756` | `0.4332` | `0.5950` | `0.4289` | `0.8053` |
| `66a920e0-9e54-44bd-a52f-a56059240530` | `675,574` | `0.9878` | `0.4587` | `0.5877` | `0.4550` | `0.8733` |
| `04800581-b540-4f9b-9df8-7ee433e83f46` | `14,371` | `0.9882` | `0.5042` | `0.5856` | `0.4972` | `0.7614` |
| `4a56d03d-01b1-4ffc-abd5-fdee38258da6` | `3,963` | `0.6366` | `0.6035` | `0.5229` | `0.3839` | `0.5004` |
| `adae1db9-3513-4fb5-a2d9-5b6dbc10f5d8` | `4,405` | `0.3854` | `0.5280` | `0.4440` | `0.2854` | `0.2391` |
| `da9f0068-401e-4087-9786-d25918a57b08` | `5,923` | `0.1602` | `0.6008` | `0.2458` | `0.1424` | `0.3053` |
| `9960ce53-9000-4f76-995f-6d72fe6727c6` | `5,582` | `0.1932` | `0.1065` | `0.1364` | `0.0752` | `0.1014` |
| `7f958422-4389-4ce4-9228-2a94ec3c35fe` | `316,757` | `0.9831` | `0.0519` | `0.0970` | `0.0518` | `0.5821` |
| `4be10850-0b79-4aa8-ad9e-29fa5c83e60e` | `145` | `0.3333` | `0.0345` | `0.0625` | `0.0345` | `0.3598` |
| `c35ac14a-6d73-4bdc-b1e8-096659873a82` | `21,665` | `0.0460` | `0.0282` | `0.0345` | `0.0176` | `0.0731` |
| `108ae2a9-d7d6-42f7-b89a-90bb75c23ccb` | `1,559` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0060` |
| `935d4c7e-0f21-4859-9069-5e91c8983bf4` | `7,697` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0391` |
| `3ca85cdd-74fb-4753-b4d7-370d55a5394b` | `31` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0001` |

## 13. Bootstrap Confidence Intervals
- Non-parametric event-level bootstrap (`n_boot=2000`, `seed=2026`) computed across the 20 independent test events (seed-averaged per event).
- See Section 10 table for 95% CIs on precision, recall, Dice, IoU, and PR-AUC.

## 14. Comparison of Training Stability Across Seeds
- Pooled PR-AUC std across seeds: `0.0956` (range `0.6949`–`0.8701`).
- Pooled Dice std across seeds: `0.1063` (range `0.5485`–`0.7398`).
- Macro PR-AUC std across seeds: `0.0398`; Macro Dice std across seeds: `0.0672`.
- Note: FiLM 1×1 projections start at exact zero (identity modulation `γ=1, β=0`), so on step 0 of training only `96/126` parameter tensors receive nonzero gradients; by step 1 all `126/126` parameter tensors (including the terrain encoder) receive finite nonzero gradients.

## 15. Error Analysis
- Strongest event (3-seed mean Dice): `c59ba43e-35ef-4c79-904c-5abaf66a7aec` (`Dice=0.9304`, `PR-AUC=0.9579`).
- Weakest event (3-seed mean Dice): `3ca85cdd-74fb-4753-b4d7-370d55a5394b` (`Dice=0.0000`, `PR-AUC=0.0001`).
- `N0400`-affected test event (`7f958422-4389-4ce4-9228-2a94ec3c35fe`, `5` patches): `Dice=0.0970`, `PR-AUC=0.5821`, `P=0.9831`, `R=0.0519`.
- See `figures/testing/wst_confusion_matrices.png`, `figures/testing/wst_pr_curves.png`, and `figures/satellite_visualizations/wst_burned_area_comparisons.png`.

## 16. Geospatial Prediction Outputs
- `198` georeferenced 4-band UTM GeoTIFFs exported (`66 × 3` seeds) under `predictions/seed_{42,123,2024}/geotiffs/`.
- Preserves original CRS, affine transform, `512 × 512` dimensions, valid masks, and NoData handling.
- Per-seed compressed archives (`*.npz`) store probability maps (`float16`), binary masks (`uint8`), valid masks (`bool`), and locked `τ*`.

## 17. Limitations
- Evaluated exclusively on the California CaBuAr Sentinel-2 benchmark (`20` test events); no global or Indian geographic generalization is claimed.
- Upstream CaBuAr HDF5 files do not provide Sentinel-2 SCL/cloud/shadow masks.
- Apple Silicon MPS exhibits minor floating-point nondeterminism, mitigated via 3-seed aggregation.
- Fixed-grid background tile reuse caveat from V2.9 Stage 1 remains applicable.

## 18. Integrity and Reproducibility Checks
- All 3 full & 3 lightweight inference checkpoints have bit-exact `state_dict` and deterministic CPU forward parity (`max_abs_diff = 0.0`); MPS forward diff is `~1.1e-6–2.3e-6` due to `index_add_` atomic float32 reduction in `WatershedContextModule`.
- Exact train-only normalization provenance verified for both spectral and terrain configs.
- Completed MTU-Net harmonized v1, Siamese U-Net harmonized v1, raw MTU-Net, and protected V2.1–V2.7 artifacts remain unchanged.
- **STOPPED** as requested — awaiting review before any ablation experiments or architecture changes.
