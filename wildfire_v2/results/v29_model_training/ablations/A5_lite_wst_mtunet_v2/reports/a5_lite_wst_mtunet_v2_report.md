# PyroTerra V2.9 — Ablation A5-Lite (A5-v2) Report

> **Strict Isolation:** Locked 66-sample test set (`20` events) was **NOT instantiated, read, or evaluated**.

- **Model:** `WSTMTUNetV2` (`10,783,254` trainable params; `terrain_base_filters=16`, bounded FiLM `alpha=0.5`, watershed pools `f_temp`, residual gate init `sigmoid(-2.2) ≈ 0.0998`).
- **Runtime:** `357.58 min` training / `358.88 min` wall on `mps`.

| Experiment | Params | Train (min) | Val `rComp` | Val Pooled PR-AUC | Val Macro Obs PR-AUC | Val Dice `@τ*` | Val IoU `@τ*` | Val `τ*` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A1: Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` |
| **A3: Siamese + Terrain FiLM** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.10, 0.20, 0.40` |
| **A4: Siamese + Watershed Only** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `0.80, 0.75, 0.70` |
| **A5: Full WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` |
| **A6: Capacity-Matched Siamese** | `14,518,513` | `378.56` | `0.7696 ± 0.0028` | `0.8006 ± 0.0095` | `0.7357 ± 0.0080` | `0.8524 ± 0.0019` | `0.7427 ± 0.0029` | `0.70, 0.75, 0.75` |
| **A5-Lite: Bounded Gated WST-MTUNet v2** | `10,783,254` | `357.58` | `0.7756 ± 0.0051` | `0.8133 ± 0.0138` | `0.7454 ± 0.0184` | `0.8525 ± 0.0037` | `0.7429 ± 0.0057` | `0.30, 0.70, 0.75` |

## Reference Integrity
- `A1_siamese_unet_baseline`: `55/55 files + GeoTIFF Merkle verified unchanged`
- `A5_wst_mtunet_complete`: `57/57 files + GeoTIFF Merkle verified unchanged`
- `A2_siamese_terrain_concat`: `42/42 files verified unchanged`
- `A3_siamese_terrain_film`: `42/42 files verified unchanged`
- `Protected_V21_V27`: `12/12 unchanged`
- `A4_siamese_watershed_context`: `41/41 files verified unchanged`
- `A6_siamese_capacity_matched`: `42/42 files verified unchanged`
