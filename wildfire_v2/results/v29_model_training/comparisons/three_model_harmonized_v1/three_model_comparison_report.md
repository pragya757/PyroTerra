# PyroTerra V2.9 — Three-Model Comparison (`cabuar_harmonized_v1`)

**Common Locked Test Cohort:** `66` samples / `20` events (California CaBuAr Sentinel-2, `2` no-terrain test samples excluded).  
**Protocol:** Identical train-only normalization, V2.9 Stage 3 optimization (`AdamW 1e-4`, `batch=2`, `max_epochs=50`, `Masked BCE + Soft Dice`, 3-epoch rolling composite selection), Stage 4 vector-aware D4 train-only augmentation, validation-only threshold calibration (`[0.10, 0.90]` step `0.05`), and seeds `42, 123, 2024`.

## 1. Model Complexity, Runtime & Validation Summary

| Model | Trainable Params | Total Train (min) | Val `rComp` Mean ± Std | Val Pooled PR-AUC Mean ± Std | Locked `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---|
| **MTU-Net** | `7,853,921` | `167.36` | `0.7520 ± 0.0164` | `0.8007 ± 0.0151` | `0.45, 0.50, 0.60` |
| **Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.75, 0.60, 0.60` |
| **WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.45, 0.40, 0.80` |

## 2. Pooled (Micro) Locked-Test Metrics (3-Seed Mean ± Std)

| Model | Precision | Recall | Dice / F1 | IoU | PR-AUC | FP Rate |
|---|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | `0.9411 ± 0.0308` | `0.4226 ± 0.0395` | `0.5826 ± 0.0404` | `0.4118 ± 0.0395` | `0.6734 ± 0.0621` | `0.0088 ± 0.0047` |
| **Siamese U-Net** | `0.9484 ± 0.0242` | `0.4553 ± 0.1091` | `0.6087 ± 0.0988` | `0.4422 ± 0.0995` | `0.7624 ± 0.0511` | `0.0090 ± 0.0056` |
| **WST-MTUNet** | `0.9592 ± 0.0137` | `0.5218 ± 0.1179` | `0.6709 ± 0.1063` | `0.5110 ± 0.1157` | `0.8047 ± 0.0956` | `0.0071 ± 0.0014` |

## 3. Event-Macro (20 Events) Locked-Test Metrics (3-Seed Mean ± Std)

| Model | Precision | Recall | Dice / F1 | IoU | PR-AUC | FP Rate |
|---|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | `0.5351 ± 0.0364` | `0.3544 ± 0.0374` | `0.3552 ± 0.0334` | `0.2820 ± 0.0315` | `0.4513 ± 0.0070` | `0.0080 ± 0.0046` |
| **Siamese U-Net** | `0.5674 ± 0.0455` | `0.4172 ± 0.0884` | `0.4214 ± 0.0205` | `0.3293 ± 0.0242` | `0.5359 ± 0.0132` | `0.0080 ± 0.0053` |
| **WST-MTUNet** | `0.5921 ± 0.0454` | `0.4485 ± 0.0897` | `0.4531 ± 0.0672` | `0.3663 ± 0.0628` | `0.5531 ± 0.0398` | `0.0057 ± 0.0006` |

## 4. Objective Summary of Observed Winners (No Unsupported Claims)
- **Highest Pooled PR-AUC:** `WST-MTUNet` (`0.8047 ± 0.0956`).
- **Highest Event-Macro PR-AUC:** `WST-MTUNet` (`0.5531 ± 0.0398`).
- **Highest Pooled Dice/F1:** `WST-MTUNet` (`0.6709 ± 0.1063`).
- **Highest Event-Macro Dice/F1:** `WST-MTUNet` (`0.4531 ± 0.0672`).
- All metrics reflect **California CaBuAr only** and do not establish global or Indian geographic generalization.
- Detailed per-event metrics: `three_model_per_event_comparison.csv`.
- Figures: `three_model_comparison_bars.png`, `three_model_per_event_heatmap.png`, `three_model_pr_curves_overlay.png`.
