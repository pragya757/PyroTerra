# PyroTerra V2.9 — Ablation A3 Report: Siamese + Terrain FiLM Only (No Watershed)

> **Strict Isolation:** Locked test set (`66` samples / `20` events) was **NOT instantiated, read, or evaluated**. Validation metrics only below. **A4** has **NOT** been started.

## 1. Architecture & Protocol
- **Model:** `SiameseTerrainFiLMUNet` (`wildfire_v2/models/ablations/siamese_terrain_film.py`).
- **Trainable parameters:** **`14,316,001`** (vs. A1 `8,900,865`, A2 `9,256,993`, A5 `15,365,537`).
- **Design:** Shared `9+9` Siamese encoder (`concat_diff`), separate 5-ch terrain encoder, identity-initialized `TerrainFiLMBlock` (`γ=1, β=0`) at all 5 scales. **NO watershed-context module, NO `tri_fusions`.**
- **Dataset:** `cabuar_harmonized_v1` (`293 train / 63 val`), train-only spectral & terrain normalization (`aspect_sin/cos` raw in `[-1, 1]`), train-only vector-aware D4 augmentation.
- **Device & Runtime:** `mps` (Apple Silicon MPS verified), PyTorch `2.16.0`, total training **`342.56 min`**, end-to-end wall **`343.76 min`**.

## 2. Per-Seed Training & Validation-Only Selection

| Seed | Epochs | Best Ep | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Locked `τ*` | Val P / R / Dice / IoU `@τ*` | Duration (min) | Peak MPS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `35` | `20` | `0.770325` | `0.8223` | `0.7131` | `0.10` | `0.8366` / `0.8395` / `0.8380` / `0.7212` | `98.41` | `8487.3` |
| `123` | `40` | `25` | `0.778720` | `0.8141` | `0.7468` | `0.20` | `0.8316` / `0.8792` / `0.8547` / `0.7463` | `119.60` | `8503.3` |
| `2024` | `46` | `31` | `0.786432` | `0.8369` | `0.7348` | `0.40` | `0.8501` / `0.8513` / `0.8507` / `0.7402` | `124.55` | `8503.3` |

## 3. Overfitting, Convergence & FiLM Modulation Spread (Audit OBS-01)

| Seed | Epochs | Best `rComp` Ep | Peak `pAP` Ep (`pAP`) | Train Loss (`best→last`) | Val Loss (`best→last`) | Gap `val−train` (`best→last`) |
|---:|---:|---:|---|---|---|---|
| `42` | `35` | `20` | `18` (`0.8436`) | `0.4279→0.3162` | `0.5230→0.5415` | `+0.0952→+0.2253` |
| `123` | `40` | `25` | `16` (`0.8314`) | `0.3530→0.2691` | `0.4262→0.5065` | `+0.0733→+0.2374` |
| `2024` | `46` | `31` | `11` (`0.8491`) | `0.3052→0.2310` | `0.4389→0.5008` | `+0.1337→+0.2697` |

| Seed | Best Ep | All-Level `γ` (`mean ± std`) | All-Level `β` (`mean ± std`) | Bottleneck `L4 γ` (`mean ± std`) | Bottleneck `L4 β` (`mean ± std`) |
|---:|---:|---|---|---|---|
| `42` | `20` | `1.0370 ± 0.3004` | `0.0034 ± 0.1759` | `1.2652 ± 0.6037` | `0.1585 ± 0.3515` |
| `123` | `25` | `0.9464 ± 0.4359` | `-0.0007 ± 0.2366` | `1.0735 ± 0.9406` | `0.1082 ± 0.4958` |
| `2024` | `31` | `1.0016 ± 0.5193` | `-0.0125 ± 0.1874` | `1.2349 ± 0.8362` | `0.1288 ± 0.3853` |

## 4. Validation-Only Comparison vs. A1, A2 & A5 (NO Test Data)

| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` |
| **A3: Siamese + Terrain FiLM** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.10, 0.20, 0.40` |
| **A5: Full WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` |

## 5. Reference Integrity & Stop Condition
- `A1_siamese_unet_baseline`: `55/55 files + GeoTIFF Merkle verified unchanged`
- `A5_wst_mtunet_complete`: `57/57 files + GeoTIFF Merkle verified unchanged`
- `A2_siamese_terrain_concat`: `42/42 files verified unchanged`
- Locked test set untouched (`test_set_accessed: false`).
- All 3 A3 checkpoints verified bit-exact on CPU reload (`cpu_reload_diff = 0.0`).
- **STOPPED** after A3 — awaiting user review before starting **A4** or final locked-test evaluation.
