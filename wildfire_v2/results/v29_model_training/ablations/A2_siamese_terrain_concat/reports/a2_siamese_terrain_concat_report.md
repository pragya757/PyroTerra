# PyroTerra V2.9 — Ablation A2 Report: Siamese + Direct Multi-Scale Terrain Concatenation

> **Strict Isolation:** Locked test set (`66` samples / `20` events) was **NOT instantiated, read, or evaluated**. Validation metrics only below. A3 and A4 have **NOT** been started.

## 1. Architecture & Protocol
- **Model:** `SiameseTerrainConcatUNet` (`wildfire_v2/models/ablations/siamese_terrain_concat.py`).
- **Trainable parameters:** **`9,256,993`** (vs. A1 `8,900,865`, A5 `15,365,537`).
- **Design:** Shared `9+9` Siamese encoder (`concat_diff`), 5-ch terrain bilinearly resized to all 5 feature scales, direct `[F_temp, terrain_l] → Conv1×1 → GroupNorm → ReLU` projection. **No FiLM, no watershed context, no separate terrain encoder.**
- **Dataset:** `cabuar_harmonized_v1` (`293 train / 63 val`), train-only spectral & terrain normalization (`aspect_sin/cos` raw in `[-1, 1]`), train-only vector-aware D4 augmentation.
- **Device & Runtime:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training **`236.49 min`**, end-to-end wall **`237.51 min`**.

## 2. Per-Seed Training & Validation-Only Selection

| Seed | Epochs | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` | Duration (min) | Peak MPS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `35` | `20` | `0.773602` | `0.8088` | `0.7444` | `0.25` | `0.8314` / `0.8652` / `0.8480` / `0.7361` | `77.72` | `7423.2` |
| `123` | `33` | `18` | `0.763256` | `0.8107` | `0.7199` | `0.80` | `0.8182` / `0.8735` / `0.8449` / `0.7315` | `72.94` | `7431.2` |
| `2024` | `37` | `22` | `0.760865` | `0.7835` | `0.7132` | `0.80` | `0.8254` / `0.8596` / `0.8421` / `0.7273` | `85.83` | `7431.2` |

## 3. Overfitting & Convergence Diagnostics

| Seed | Epochs | Best `rComp` Ep | Peak `pAP` Ep (`pAP`) | Train Loss (`best→last`) | Val Loss (`best→last`) | Gap `val−train` (`best→last`) |
|---:|---:|---:|---|---|---|---|
| `42` | `35` | `20` | `18` (`0.8301`) | `0.3967→0.3027` | `0.4726→0.4877` | `+0.0759→+0.1850` |
| `123` | `33` | `18` | `16` (`0.8362`) | `0.4116→0.2807` | `0.4574→0.4824` | `+0.0458→+0.2017` |
| `2024` | `37` | `22` | `11` (`0.8289`) | `0.3488→0.2734` | `0.4759→0.4842` | `+0.1271→+0.2108` |

## 4. Validation-Only Comparison vs. Immutable References A1 & A5 (NO Test Data)

| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` |
| **A5: Full WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` |

## 5. Reference Integrity & Stop Condition
- `A1_siamese_unet_baseline`: `55/55 files + GeoTIFF Merkle verified unchanged`
- `A5_wst_mtunet_complete`: `57/57 files + GeoTIFF Merkle verified unchanged`
- Locked test set untouched (`test_set_accessed: false`).
- All 3 A2 checkpoints verified bit-exact on CPU reload (`cpu_reload_diff = 0.0`).
- **STOPPED** after A2 — awaiting user review before starting **A3** or **A4**.
