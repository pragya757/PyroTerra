# PyroTerra V2.9 — Ablation A6 Report: Capacity-Matched Siamese U-Net

> **Strict Isolation:** Locked 66-sample test set (`20` events) was **NOT instantiated, read, or evaluated**. Validation metrics only below.
> **Causal Caution:** Capacity matching alone controls for parameter count, not all inductive-bias or optimization differences; descriptive validation deltas below do **not** prove causal architectural contributions.

## 1. Implementation Verification
- **Model:** `SiameseCapacityMatchedUNet` (`wildfire_v2/models/ablations/siamese_capacity_matched.py`).
- **Stage channels:** `[40, 80, 160, 328, 656]` with exact `GroupNorm(num_groups=8)` at every stage (matching A1's normalization structure).
- **Trainable parameters:** **`14,518,513`** (vs. A1 `8,900,865`, A3 `14,316,001`, A5 `15,365,537`).
- **Design:** Single strictly shared-weight Siamese encoder (`9+9`), `concat_diff` temporal fusion at all 5 scales, bilinear decoder, 1-ch binary burn head. **NO terrain, NO FiLM, NO watershed context, NO extra heads.**
- **Dataset:** `cabuar_harmonized_v1` (`293 train / 63 val`), train-only spectral normalization, train-only D4 augmentation.
- **Device & Runtime:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training **`378.56 min`**, end-to-end wall **`379.67 min`**.

## 2. Per-Seed Training & Validation-Only Results

| Seed | Epochs | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` | Duration (min) | Peak MPS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `34` | `19` | `0.766486` | `0.7950` | `0.7332` | `0.70` | `0.8398` / `0.8607` / `0.8501` / `0.7393` | `126.72` | `8478.9` |
| `123` | `47` | `32` | `0.770596` | `0.8115` | `0.7292` | `0.75` | `0.8484` / `0.8586` / `0.8535` / `0.7444` | `145.93` | `8486.9` |
| `2024` | `35` | `20` | `0.771814` | `0.7952` | `0.7447` | `0.75` | `0.8387` / `0.8688` / `0.8535` / `0.7444` | `105.91` | `8486.9` |

## 3. Overfitting, LR Schedule & Threshold Plateau Analysis

| Seed | Epochs | Best `rComp` Ep | Peak `pAP` Ep (`pAP`) | Train Loss (`best→last`) | Val Loss (`best→last`) | Gap `val−train` (`best→last`) |
|---:|---:|---:|---|---|---|---|
| `42` | `34` | `19` | `8` (`0.8429`) | `0.3719→0.2752` | `0.4545→0.5316` | `+0.0826→+0.2564` |
| `123` | `47` | `32` | `22` (`0.8400`) | `0.3102→0.2268` | `0.4352→0.4764` | `+0.1251→+0.2497` |
| `2024` | `35` | `20` | `18` (`0.8288`) | `0.3608→0.2567` | `0.4662→0.4799` | `+0.1054→+0.2233` |

| Seed | LR Drops | Initial LR | Final LR | Max Grad Norm |
|---:|---:|---:|---:|---:|
| `42` | `3` | `1.00e-04` | `1.25e-05` | `98.26` |
| `123` | `3` | `1.00e-04` | `1.25e-05` | `577.91` |
| `2024` | `3` | `1.00e-04` | `1.25e-05` | `69.16` |

| Seed | `τ*` | Val Dice `@τ*` | Val Dice `@0.50` (`Δ`) | Plateau within `0.01` (count) |
|---:|---:|---:|---|---|
| `42` | `0.70` | `0.8501` | `0.8484` (`+0.0017`) | `[0.15..0.85]` (`15`) |
| `123` | `0.75` | `0.8535` | `0.8499` (`+0.0036`) | `[0.35..0.85]` (`11`) |
| `2024` | `0.75` | `0.8535` | `0.8516` (`+0.0019`) | `[0.25..0.90]` (`14`) |

## 4. Complete Validation-Only Ablation Matrix (A1–A6, NO Test Data)

| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` |
| **A3: Siamese + Terrain FiLM** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.10, 0.20, 0.40` |
| **A4: Siamese + Watershed Only** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `0.80, 0.75, 0.70` |
| **A5: Full WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` |
| **A6: Capacity-Matched Siamese** | `14,518,513` | `378.56` | `0.7696 ± 0.0028` | `0.8006 ± 0.0095` | `0.7357 ± 0.0080` | `0.8524 ± 0.0019` | `0.7427 ± 0.0029` | `0.70, 0.75, 0.75` |

## 5. Planned Capacity-Matched Contrasts (Validation-Only Mean Deltas)

| Contrast | Δ Params | Δ `rComp` | Δ Pooled PR-AUC | Δ Macro Obs PR-AUC | Δ Val Dice `@τ*` | Δ Val IoU `@τ*` |
|---|---:|---:|---:|---:|---:|---:|
| **A6 − A1 (Capacity effect)** | `+5,617,648` | `-0.0038` | `-0.0110` | `+0.0056` | `-0.0032` | `-0.0049` |
| **A3 − A1 (Terrain FiLM + capacity)** | `+5,415,136` | `+0.0050` | `+0.0128` | `+0.0016` | `-0.0077` | `-0.0117` |
| **A3 − A6 (FiLM vs. capacity-matched Siamese)** | `-202,512` | `+0.0089` | `+0.0238` | `-0.0041` | `-0.0045` | `-0.0068` |
| **A5 − A6 (Full WST vs. capacity-matched Siamese)** | `+847,024` | `+0.0069` | `-0.0052` | `+0.0071` | `-0.0219` | `-0.0324` |

## 6. Reference Integrity & Stop Condition
- `A1_siamese_unet_baseline`: `55/55 files + GeoTIFF Merkle verified unchanged`
- `A5_wst_mtunet_complete`: `57/57 files + GeoTIFF Merkle verified unchanged`
- `A2_siamese_terrain_concat`: `42/42 files verified unchanged`
- `A3_siamese_terrain_film`: `42/42 files verified unchanged`
- `Protected_V21_V27`: `12/12 unchanged`
- `A4_siamese_watershed_context`: `41/41 files verified unchanged`
- Locked 66-sample test set untouched (`test_set_accessed: false`).
- All 3 A6 checkpoints verified bit-exact on `state_dict` and CPU deterministic forward (`0.0`).
- **STOPPED** after A6 — awaiting user review before statistical analysis, locked-test evaluation, or GitHub push.
