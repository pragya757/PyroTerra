# PyroTerra V2.9 — MTU-Net Complete Training & Locked-Test Evaluation Report

- **Experiment:** `PyroTerra_V29_CaBuAr_TrackA2`
- **Architecture:** Unmodified V2.4 `MTUNet` (`18`-ch temporal input, `base_filters=32`, GroupNorm, ReLU, Bilinear upsample, `Dropout2d(0.2)`, **`7,853,921` trainable params**, **`56.93` GMACs**)
- **Cohort:** CaBuAr common terrain-ready (`293 train / 63 val / 66 locked test` across `220` events; `2` terrain-unavailable test samples excluded for 3-model fairness)
- **Augmentation:** Interpolation-free D4 (`train_only`); native `512×512`, `random_crops=false`
- **Device:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`
- **Protected baseline SHA-256 hashes:** **`12 / 12` unchanged**

## 1. Training Runs (Validation-Only Model Selection)

| Seed | Epochs Completed | Best Epoch | Best Val Rolling Composite | Locked `τ*` (Val) | Val Pooled PR-AUC | Duration (min) |
|---:|---:|---:|---:|---:|---:|---:|
| `42` | `32` | `17` | `0.7354` | `0.70` | `0.7628` | `41.63` |
| `123` | `44` | `29` | `0.7509` | `0.50` | `0.8019` | `65.54` |
| `2024` | `46` | `31` | `0.7718` | `0.60` | `0.8239` | `66.97` |

## 2. Locked Test Evaluation (`66` Samples / `20` Events, Valid Pixels Only)

| Metric | Seed 42 | Seed 123 | Seed 2024 | **Pooled Mean ± Std** | **Macro (20 ev) Mean ± Std** | **Event Boot 95% CI** |
|---|---:|---:|---:|---:|---:|---:|
| Precision | `0.9342` | `0.9693` | `0.9771` | **`0.9602 ± 0.0229`** | `0.5633 ± 0.0680` | [0.3771, 0.7337] |
| Recall | `0.5055` | `0.5111` | `0.4892` | **`0.5019 ± 0.0114`** | `0.3925 ± 0.0276` | [0.2366, 0.5469] |
| F1 / Dice | `0.6560` | `0.6693` | `0.6520` | **`0.6591 ± 0.0091`** | `0.3980 ± 0.0317` | [0.2475, 0.5507] |
| IoU | `0.4881` | `0.5030` | `0.4836` | **`0.4916 ± 0.0101`** | `0.3209 ± 0.0272` | [0.1828, 0.4554] |
| PR-AUC | `0.6983` | `0.7615` | `0.7177` | **`0.7258 ± 0.0324`** | `0.4814 ± 0.0211` | [0.3196, 0.6382] |
| FP Rate | `0.0118` | `0.0054` | `0.0038` | **`0.0070 ± 0.0043`** | `0.0063 ± 0.0031` | — |

## 3. Limitations & Scientific Caveats

- **Geographic scope:** CaBuAr is a California Sentinel-2 benchmark. These results do **not** claim generalization to India (Similipal) or Europe (FLOGA); cross-region transfer is evaluated separately.
- **MPS nondeterminism:** Apple Silicon MPS exhibits minor floating-point reduction nondeterminism across runs; mitigated via deterministic seeding and 3-seed mean ± std aggregation.
- **Fixed-grid caveat (from Stage 1 audit):** Although Track A2 has `0` direct `train↔test` burned-pixel leakage, `16/20` test events share static background grid cells with fires from other years; cross-region transfer remains necessary to confirm unseen-terrain generalization.
- **Next step:** Stop here and await explicit approval before starting **Siamese U-Net**.
