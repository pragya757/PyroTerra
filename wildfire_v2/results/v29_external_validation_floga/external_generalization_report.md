# PyroTerra V2.9 — Independent Geographic Generalization Validation Report

> **Zero-Shot External Test:** Frozen CaBuAr-trained checkpoints (`12` total: `4` models × `3` seeds) evaluated on **geographically independent FLOGA V2 (Greece/Aegean, `0` bbox overlap with CaBuAr)**. **Zero retraining, zero fine-tuning, zero external normalization, zero threshold tuning, zero CaBuAr or FLOGA locked-test access.**

## 1. Compatibility Summary (`dataset_compatibility_matrix.csv`)
- **Category A (directly compatible zero adaptation):** *None* (every external dataset has radiometric, resolution, or mask differences vs. CaBuAr).
- **Category B (compatible after documented frozen-norm & tiling adaptation):** **FLOGA V2 (`44` non-test events: `6 × 20 m` + `38 × 60 m`)** — only dataset with paired pre/post S2 L2A, all `9` canonical bands, binary burn masks, identical `COPERNICUS/DEM/GLO30_2024_1` `5`-ch terrain, and `HydroBASINS L12` integer IDs.
- **Category C (incompatible with temporal V2.9 models):** `Wildfires-CEMS` (post-only, `DEL`/`GRA`), `FireSR` (missing `7/9` bands, unacquired), `burn2scar` (`L1C TOA`, post-only, scar-age, no terrain).

## 2. Zero-Shot FLOGA Event-Macro Results (`Mean ± Std` Across 3 Seeds, `10,000`-Draw Event Boot 95% CI)

### A. Native `20 m` Resolution Matched (`n = 6` events — isolates cross-region + radiometric shift)

| Model | `n` | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---:|---:|---:|---:|---:|
| **MTU-Net** | `6` | `0.3271 ± 0.1181` (`[0.104, 0.601]`) | `0.2900 ± 0.1143` (`[0.077, 0.564]`) | `0.2328 ± 0.0839` | `0.4093` | `0.3925` | `0.2895` |
| **A1: Siamese** | `6` | `0.3242 ± 0.1314` (`[0.097, 0.607]`) | `0.2862 ± 0.1283` (`[0.075, 0.558]`) | `0.2298 ± 0.0937` | `0.3159` | `0.3723` | `0.2891` |
| **A5: WST-MTUNet** | `6` | `0.3618 ± 0.0767` (`[0.131, 0.635]`) | `0.3250 ± 0.0746` (`[0.101, 0.602]`) | `0.2596 ± 0.0646` | `0.3707` | `0.4534` | `0.3261` |
| **A7: A5-Lite** | `6` | `0.3174 ± 0.0990` (`[0.099, 0.600]`) | `0.2798 ± 0.1294` (`[0.078, 0.558]`) | `0.2235 ± 0.1079` | `0.3256` | `0.4041` | `0.2822` |

### B. Cross-Resolution `60 m` (`n = 37/38` non-zero events — adds `3×` spatial coarsening)

| Model | `n` | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---:|---:|---:|---:|---:|
| **MTU-Net** | `37` | `0.2537 ± 0.1821` (`[0.172, 0.340]`) | `0.2155 ± 0.1672` (`[0.142, 0.292]`) | `0.1671 ± 0.1295` | `0.3029` | `0.2066` | `0.2173` |
| **A1: Siamese** | `37` | `0.2981 ± 0.1215` (`[0.211, 0.386]`) | `0.2020 ± 0.1105` (`[0.134, 0.274]`) | `0.1416 ± 0.0823` | `0.4043` | `0.1634` | `0.2117` |
| **A5: WST-MTUNet** | `37` | `0.3898 ± 0.0550` (`[0.287, 0.492]`) | `0.3275 ± 0.0647` (`[0.238, 0.418]`) | `0.2483 ± 0.0588` | `0.4864` | `0.2992` | `0.3304` |
| **A7: A5-Lite** | `37` | `0.3605 ± 0.1223` (`[0.262, 0.459]`) | `0.2813 ± 0.1093` (`[0.193, 0.373]`) | `0.2123 ± 0.0882` | `0.4308` | `0.2560` | `0.2884` |

### C. All Non-Zero Non-Test FLOGA Events Combined

| Model | `n` | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---:|---:|---:|---:|---:|
| **MTU-Net** | `43` | `0.2639 ± 0.1732` (`[0.187, 0.345]`) | `0.2259 ± 0.1596` (`[0.155, 0.300]`) | `0.1763 ± 0.1232` | `0.3177` | `0.2325` | `0.2273` |
| **A1: Siamese** | `43` | `0.3017 ± 0.1222` (`[0.222, 0.385]`) | `0.2137 ± 0.1129` (`[0.147, 0.285]`) | `0.1540 ± 0.0839` | `0.3919` | `0.1926` | `0.2225` |
| **A5: WST-MTUNet** | `43` | `0.3859 ± 0.0545` (`[0.292, 0.480]`) | `0.3272 ± 0.0658` (`[0.244, 0.412]`) | `0.2499 ± 0.0588` | `0.4703` | `0.3207` | `0.3298` |
| **A7: A5-Lite** | `43` | `0.3545 ± 0.1118` (`[0.265, 0.447]`) | `0.2811 ± 0.1052` (`[0.200, 0.365]`) | `0.2139 ± 0.0840` | `0.4161` | `0.2767` | `0.2875` |

## 3. Domain Shift Causes Explaining Cross-Region Gaps
- **Severe radiometric shift (`+1.08σ` to `+1.80σ` brighter in FLOGA):** Because models receive CaBuAr's frozen train-only z-scores, summer Mediterranean dry soils/shrubs enter every band `1.53×–2.57×` brighter than California forest baselines (`B02: 2.57×`, `B06/B07: +1.80σ`).
- **Terrain shift:** FLOGA mean elevation is `341.4 ± 377.8 m` vs. CaBuAr `916.2 ± 728.7 m` (`-0.79σ` lower).
- **Spatial resolution shift (`60 m` vs `20 m`):** `38` of `44` FLOGA events are `3×` coarser (`60 m`), blurring burn perimeters relative to `20 m` CaBuAr training patches.
- **Masking asymmetry:** FLOGA excludes `SCL` clouds/shadows/cirrus and sea pixels + `label==2`; CaBuAr lacks upstream cloud/shadow QA masks.

## 4. Direct Answers to the Six Final Research Questions
1. **Which dataset is genuinely suitable for independent validation?** **FLOGA V2** (Category B) is the **only** currently available dataset compatible with all four temporal CaBuAr-trained models (`MTU-Net`, `A1`, `A5`, `A7`).
2. **Which regions/events are geographically independent?** All `44` non-test Greek/Aegean FLOGA events (`2017–2021`, `0` bbox overlap / `IoU=0.000000` vs. California CaBuAr).
3. **Does A7 generalize beyond CaBuAr?** Read Section 2A–2C quantitatively — compare `A7` directly against `A1`, `A5`, and `MTU-Net` on **both** `20 m` native-res matched (`n=6`) and `60 m` cross-resolution events.
4. **Does terrain-aware conditioning improve external performance?** Compare `A5` & `A7` (terrain+watershed) vs. `A1` & `MTU-Net` (spectral-only) on `20 m` and `60 m` tables above, noting the `-0.79σ` elevation shift between California and Greece.
5. **Does performance degrade across sensors/regions?** Compare Section 2A (`20 m` Greece) vs. Section 2B (`60 m` Greece) vs. CaBuAr in-domain macro PR-AUC (`MTU-Net 0.4513`, `A1 0.5359`, `A5 0.5531`).
6. **Key limitations:** Small `20 m` sample (`n=6` non-test events → wide bootstrap CIs), strong L2A radiometric shift under frozen CaBuAr stats, no `A3`/`A6` evaluated here (only the 4 models requested), and zero validation of burn severity, recovery, or Indian forests (Similipal).
