# PyroTerra V2.9 — Siamese U-Net Final Report (`cabuar_harmonized_v1`)

## 1. Dataset, Cohort & Architecture
- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (`float32`, ESA `N0400 -1000 DN` corrected on PB `>= 04.00` valid pixels).
- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `187,358,501` valid train pixels, zero val/test leakage).
- **Cohort:** `293 train (165 ev) / 63 val (35 ev) / 66 locked test (20 ev)` (`2` no-terrain test samples excluded).
- **Architecture:** Unmodified V2.4 `SiameseUNet` (`9+9` ch, strictly shared `UNetEncoder`, `concat_diff` `[F_pre, F_post, F_post - F_pre]`, `base_filters=32`, GroupNorm, ReLU, bilinear upsample, `Dropout2d(0.2)`, **`8,900,865` trainable params**).
- **Device:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training duration **`259.04 min`**.

## 2. Per-Seed Training & Validation-Only Selection

| Seed | Epochs | Best Ep | Best Val `rComp` | Val Pooled PR-AUC | Locked `τ*` | Val Dice / IoU `@τ*` | Duration (min) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `38` | `23` | `0.771643` | `0.7969` | `0.75` | `0.8551` / `0.7469` | `94.69` |
| `123` | `30` | `15` | `0.775584` | `0.8447` | `0.60` | `0.8638` / `0.7602` | `63.08` |
| `2024` | `42` | `27` | `0.773164` | `0.7933` | `0.60` | `0.8476` / `0.7356` | `101.27` |

## 3. Locked-Test Evaluation (`66` Samples / `20` Events, Valid Pixels Only)
*Test class prevalence (no-skill PR baseline):* **`0.249546`**

| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** | *(Ref: MTU-Net Harm v1 Pooled)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Precision | `0.9292` | `0.9404` | `0.9755` | **`0.9484 ± 0.0242`** | `0.5674 ± 0.0455` | [0.3734, 0.7420] | `0.9411 ± 0.0308` |
| Recall | `0.5464` | `0.4850` | `0.3344` | **`0.4553 ± 0.1091`** | `0.4172 ± 0.0884` | [0.2800, 0.5518] | `0.4226 ± 0.0395` |
| F1 | `0.6881` | `0.6400` | `0.4981` | **`0.6087 ± 0.0988`** | `0.4214 ± 0.0205` | — | `0.5826 ± 0.0404` |
| Dice | `0.6881` | `0.6400` | `0.4981` | **`0.6087 ± 0.0988`** | `0.4214 ± 0.0205` | [0.2799, 0.5567] | `0.5826 ± 0.0404` |
| IoU | `0.5245` | `0.4705` | `0.3316` | **`0.4422 ± 0.0995`** | `0.3293 ± 0.0242` | [0.2016, 0.4511] | `0.4118 ± 0.0395` |
| PR-AUC | `0.7963` | `0.7872` | `0.7036` | **`0.7624 ± 0.0511`** | `0.5359 ± 0.0132` | [0.3691, 0.7012] | `0.6734 ± 0.0621` |
| FP Rate | `0.0138` | `0.0102` | `0.0028` | **`0.0090 ± 0.0056`** | `0.0080 ± 0.0053` | — | `0.0088 ± 0.0047` |

## 4. Integrity, Error Analysis & Scientific Interpretation
- All `3` full & `3` inference checkpoints reload identically (`max_abs_diff = 0.0`).
- `198` georeferenced 4-band UTM GeoTIFFs saved (`66 × 3` seeds), preserving original CRS, transform, dimensions, and valid masks.
- Original MTU-Net harmonized v1 artifacts and protected V2.1–V2.7 baselines remain untouched.
- **Limitations:** California CaBuAr benchmark only (no global/Indian transfer claimed); Apple Silicon MPS minor floating-point nondeterminism mitigated via 3-seed aggregation; missing cloud/shadow QA bands in upstream CaBuAr HDF5; fixed-grid background tile reuse caveat from Stage 1.
- **STOPPED** as requested — awaiting approval before starting **WST-MTUNet**.
