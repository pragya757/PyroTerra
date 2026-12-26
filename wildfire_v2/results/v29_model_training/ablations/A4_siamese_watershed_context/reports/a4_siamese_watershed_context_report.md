# PyroTerra V2.9 — Ablation A4 Report: Siamese + Watershed Context Only (No Terrain)

> **Strict Isolation:** Locked test set (`66` samples / `20` events) was **NOT instantiated, read, or evaluated**. Validation metrics only below.

## 1. Implementation Verification
- **Model:** `SiameseWatershedContextUNet` (`wildfire_v2/models/ablations/siamese_watershed_context.py`).
- **Trainable parameters:** **`9,601,217`** (vs. A1 `8,900,865`, A2 `9,256,993`, A3 `14,316,001`, A5 `15,365,537`).
- **Design:** Shared `9+9` Siamese encoder (`concat_diff`), categorical `int64` HydroBASINS L12 `WatershedContextModule` (reused verbatim from V2.4 WST-MTUNet; float rejected, exact integer gather, masked mean pooling & broadcast, safe empty-basin zero fallback), lightweight 2-branch fusion `[F_temp, F_ws_ctx] → Conv1×1 → GroupNorm → ReLU` at all 5 scales. **NO terrain encoder, NO FiLM, NO terrain concatenation.**
- **Dataset:** `cabuar_harmonized_v1` (`293 train / 63 val`), train-only spectral normalization (`HYBAS_ID` never normalized), train-only vector-aware D4 augmentation.
- **Device & Runtime:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training **`264.28 min`**, end-to-end wall **`265.48 min`**.

## 2. Per-Seed Training & Validation-Only Results

| Seed | Epochs | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` | Duration (min) | Peak MPS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `30` | `15` | `0.740038` | `0.7689` | `0.7024` | `0.80` | `0.8050` / `0.8437` / `0.8239` / `0.7005` | `85.58` | `8487.2` |
| `123` | `29` | `14` | `0.767199` | `0.8435` | `0.7023` | `0.75` | `0.8330` / `0.8454` / `0.8391` / `0.7229` | `93.07` | `8509.2` |
| `2024` | `28` | `13` | `0.766873` | `0.8310` | `0.7002` | `0.70` | `0.8313` / `0.8524` / `0.8417` / `0.7267` | `85.63` | `8517.2` |

## 3. Overfitting, LR Schedule & Threshold Plateau Analysis

| Seed | Epochs | Best `rComp` Ep | Peak `pAP` Ep (`pAP`) | Train Loss (`best→last`) | Val Loss (`best→last`) | Gap `val−train` (`best→last`) |
|---:|---:|---:|---|---|---|---|
| `42` | `30` | `15` | `4` (`0.8088`) | `0.5010→0.3457` | `0.5997→0.5940` | `+0.0987→+0.2484` |
| `123` | `29` | `14` | `5` (`0.8518`) | `0.4843→0.2920` | `0.5450→0.5334` | `+0.0607→+0.2414` |
| `2024` | `28` | `13` | `11` (`0.8415`) | `0.5230→0.3250` | `0.5588→0.5201` | `+0.0358→+0.1951` |

| Seed | LR Drops | Initial LR | Final LR | Max Grad Norm |
|---:|---:|---:|---:|---:|
| `42` | `3` | `1.00e-04` | `1.25e-05` | `97.15` |
| `123` | `2` | `1.00e-04` | `2.50e-05` | `109.00` |
| `2024` | `2` | `1.00e-04` | `2.50e-05` | `65.13` |

| Seed | `τ*` | Val Dice `@τ*` | Val Dice `@0.50` (`Δ`) | Plateau within `0.01` (count) |
|---:|---:|---:|---|---|
| `42` | `0.80` | `0.8239` | `0.8185` (`+0.0054`) | `[0.30..0.85]` (`12`) |
| `123` | `0.75` | `0.8391` | `0.8365` (`+0.0026`) | `[0.20..0.85]` (`14`) |
| `2024` | `0.70` | `0.8417` | `0.8395` (`+0.0022`) | `[0.20..0.85]` (`14`) |

## 4. Complete Validation-Only Ablation Matrix (A1–A5, NO Test Data)

| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` |
| **A3: Siamese + Terrain FiLM** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.10, 0.20, 0.40` |
| **A4: Siamese + Watershed Only** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `0.80, 0.75, 0.70` |
| **A5: Full WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` |

## 5. Reference Integrity & Stop Condition
- `A1_siamese_unet_baseline`: `55/55 files + GeoTIFF Merkle verified unchanged`
- `A5_wst_mtunet_complete`: `57/57 files + GeoTIFF Merkle verified unchanged`
- `A2_siamese_terrain_concat`: `42/42 files verified unchanged`
- `A3_siamese_terrain_film`: `42/42 files verified unchanged`
- `Protected_V21_V27`: `12/12 unchanged`
- Locked test set untouched (`test_set_accessed: false`).
- All 3 A4 checkpoints verified bit-exact on `state_dict` and CPU deterministic forward (`0.0`).
- **STOPPED** after A4 — awaiting user approval before final locked-test evaluation, additional ablations, or GitHub push.
