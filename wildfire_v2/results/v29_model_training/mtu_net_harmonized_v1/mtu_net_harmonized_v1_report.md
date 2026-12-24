# PyroTerra V2.9 — MTU-Net Final Retraining Report (`cabuar_harmonized_v1`)

- **Dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (uniform `float32`, ESA `N0400 -1000 DN` applied strictly to valid PB `>= 04.00` pixels)
- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, consistent pre+post MD5 dedup: `187,358,501` valid train px)
- **Cohort:** `293 train (165 ev) / 63 val (35 ev) / 66 locked test (20 ev)`
- **Architecture:** Unmodified V2.4 `MTUNet` (`18`-ch, `base_filters=32`, GroupNorm, ReLU, bilinear, `Dropout2d(0.2)`, **`7,853,921` params**)
- **Device:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`

## 1. Three-Seed Training Summary (Validation-Only Model Selection)

| Seed | Epochs Completed | Best Epoch | Best Val Rolling Comp | Val Pooled PR-AUC | Locked `τ*` | Val Dice / IoU `@τ*` | Duration (min) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `34` | `19` | `0.733024` | `0.7837` | `0.45` | `0.8571` / `0.7499` | `47.29` |
| `123` | `40` | `25` | `0.760588` | `0.8126` | `0.50` | `0.8611` / `0.7560` | `63.66` |
| `2024` | `36` | `21` | `0.762281` | `0.8059` | `0.60` | `0.8678` / `0.7664` | `56.41` |

## 2. Original Raw CaBuAr vs. Harmonized v1 — Locked Test (`66` Samples / `20` Events)

| Metric | Orig Pooled (Mean±Std) | **Harm v1 Pooled (Mean±Std)** | Δ Pooled | Orig Macro (20 ev) | **Harm v1 Macro (20 ev)** | Δ Macro | Harm v1 Event Boot 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Precision | `0.9602 ± 0.0229` | **`0.9411 ± 0.0308`** | `-0.0192` | `0.5633 ± 0.0680` | **`0.5351 ± 0.0364`** | `-0.0282` | [0.3469, 0.7099] |
| Recall | `0.5019 ± 0.0114` | **`0.4226 ± 0.0395`** | `-0.0793` | `0.3925 ± 0.0276` | **`0.3544 ± 0.0374`** | `-0.0381` | [0.2014, 0.5138] |
| F1 / Dice | `0.6591 ± 0.0091` | **`0.5826 ± 0.0404`** | `-0.0765` | `0.3980 ± 0.0317` | **`0.3552 ± 0.0334`** | `-0.0428` | [0.2037, 0.5053] |
| IoU | `0.4916 ± 0.0101` | **`0.4118 ± 0.0395`** | `-0.0798` | `0.3209 ± 0.0272` | **`0.2820 ± 0.0315`** | `-0.0389` | [0.1474, 0.4224] |
| PR-AUC | `0.7258 ± 0.0324` | **`0.6734 ± 0.0621`** | `-0.0524` | `0.4814 ± 0.0211` | **`0.4513 ± 0.0070`** | `-0.0301` | [0.2942, 0.6066] |
| FP Rate | `0.0070 ± 0.0043` | **`0.0088 ± 0.0047`** | `+0.0018` | `0.0063 ± 0.0031` | **`0.0080 ± 0.0046`** | `+0.0017` | — |

## 3. Direct Impact on the `N0400`-Affected Test Event (`7f958422-4389-4ce4-9228-2a94ec3c35fe`, `5` Patches)

| Metric | Original Raw (3-Seed Mean ± Std) | **Harmonized v1 (3-Seed Mean ± Std)** | Δ |
|---|---:|---:|---:|
| Precision | `0.9966 ± 0.0059` | **`0.9956 ± 0.0038`** | **`-0.0010`** |
| Recall | `0.0351 ± 0.0273` | **`0.0602 ± 0.0540`** | **`+0.0250`** |
| Dice / F1 | `0.0669 ± 0.0504` | **`0.1102 ± 0.0957`** | **`+0.0432`** |
| IoU | `0.0351 ± 0.0273` | **`0.0601 ± 0.0540`** | **`+0.0250`** |
| PR-AUC | `0.3416 ± 0.0261` | **`0.4225 ± 0.0714`** | **`+0.0809`** |

## 4. Scientific Note & Stop Condition

- Original raw-data MTU-Net artifacts under `wildfire_v2/results/v29_model_training/mtu_net/` were **never modified**.
- All `3` full & `3` lightweight inference checkpoints reload identically (`max_abs_diff = 0.0`).
- Results remain strictly on the California CaBuAr benchmark; cross-region transfer is not claimed.
- **STOPPED** as requested — awaiting approval before starting **Siamese U-Net** or **WST-MTUNet**.
