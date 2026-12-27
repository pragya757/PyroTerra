# PyroTerra

**PyroTerra: A Multi-Temporal, Terrain-Aware Deep Learning Framework for Burned-Area Segmentation and Wildfire Impact Assessment.**

[![Status: V2.9 Complete (NB27–NB30)](https://img.shields.io/badge/Stage-V2.9%20A1%E2%80%93A7%20%2B%20NB27%E2%80%93NB30-blue)](#10-current-results-validation-locked-test-and-external-floga-v2)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)](#6-technology-stack)
[![Unit Tests](https://img.shields.io/badge/Tests-48%2F48%20PASS%20(V2.9%20Suite)-brightgreen)](#9-reproducibility-and-verification)

---

## 1. Research Objective and Scope

PyroTerra is a reproducibility-first deep-learning framework (`wildfire_v2/`) built alongside preserved legacy experiments (Phases 1–6B.4) to study **binary burned-area segmentation** from multi-temporal Sentinel-2 imagery conditioned on metric-projected topography and categorical watershed context.

**Explicit scope boundaries:**
- Current trained models perform **binary burned-area segmentation** only (plus a separate legacy/prepared `burn2scar` scar-age label track, which is *not* burn severity).
- PyroTerra does **not** perform validated burn-severity prediction, post-fire recovery forecasting, ignition prediction, or future wildfire prediction.
- Supervised V2.9 benchmarks use **California CaBuAr Sentinel-2 imagery**; zero-shot external validation (NB29–NB30) tests **Greek/Aegean FLOGA V2 (`2017–2021`)** only and does **not** establish global or Indian (e.g., Similipal) generalization.
- Current evidence does **not** support claiming that watershed context independently improves burned-area generalization.

---

## 2. Project Pipeline Overview

```text
Legacy Phases 1–6B.4 (Preserved Read-Only)
  ├── Curated burn2scar & FLOGA subsets + Similipal GEE exports (S2 / L8-9 / MODIS / DEM / HydroBASINS)
  └── Legacy MultiTaskUNet pilot, threshold calibration, Stage 1–3 ablations & Phase 6B.4 audit

PyroTerra V2 (wildfire_v2/)
  ├── V2.0–V2.1  Workspace scaffold, random-crop sampler, two-tier validation & rolling ckpt selector
  ├── V2.2       Selective Tier B FLOGA expansion (46 events: 34 train / 10 val / 2 locked test) + QC
  ├── V2.3       Copernicus DEM GLO-30 + HydroBASINS L12 alignment for FLOGA (46/46 events)
  ├── V2.4       Independent PyTorch implementations of MTU-Net, Siamese U-Net, and WST-MTUNet
  ├── V2.5A      CaBuAr collection, coordinate recovery, terrain prep & N0400 BOA harmonization (`cabuar_harmonized_v1`)
  ├── V2.6A      Wildfires-CEMS collection, compatibility audit & terrain adapters
  ├── V2.7A      FireSR prefix audit & compatibility assessment
  ├── V2.8–2.8.1 Cross-dataset scientific audit & FLOGA–burn2scar spatial leakage investigation
  └── V2.9       Harmonized CaBuAr training & evaluation (MTU-Net, Siamese, WST-MTUNet),
                 controlled ablations A1–A6, A5 overfitting diagnostic, A7 (`A5-Lite` / `WSTMTUNetV2`),
                 NB27 A1–A7 validation-only statistical comparison, NB28 A7 contribution diagnostic,
                 NB29 external validation (CaBuAr → FLOGA V2: MTU-Net/A1/A5/A7), and
                 NB30 A3/A6 external generalization comparison (6-model controlled OOD study)
```

---

## 3. Dataset Sources and Task Capabilities

Raw satellite rasters, HDF5/GeoTIFF archives, and model checkpoints are **excluded from Git** via `.gitignore`. Lightweight manifests, checksums, normalization configs, and download scripts are versioned.

| Dataset | Source / Sensor | Prepared Status | Task Capability |
|---|---|---|---|
| **CaBuAr (`cabuar_harmonized_v1`)** | Sentinel-2 L2A (`20 m`, `512×512`, ESA PB `N0400 -1000 DN` harmonized `float32`) + Copernicus DEM + HydroBASINS L12 | **Primary V2.9 benchmark** (`293 train / 63 val / 66 locked test`, zero event overlap; `2` no-terrain test patches excluded) | Pre/post paired **binary burned-area segmentation** |
| **FLOGA** | Sentinel-2 L2A (`20 m` & `60 m`, canonical 9 bands) + MODIS `500 m` + V2.3 DEM/HydroBASINS | **Prepared (V2.2–V2.3)** (`46` events: `34 train / 10 val / 2 locked test`) | Multi-temporal **binary burned-area segmentation** |
| **burn2scar** | Sentinel-2 L1C (`10 m`, `256×256`, EFFIS perimeters) | **Prepared subset (Phase 1)** | Single-date burned-area + `4`-class **scar-age** labels (*not* burn severity) |
| **Wildfires-CEMS** | Copernicus EMS wildfire products | **Audited & preprocessed (V2.6A)** | Compatibility adapter / event-perimeter reference |
| **FireSR** | Multi-resolution wildfire SR imagery | **Audited (V2.7A prefix audit only)** | Full archive not downloaded |
| **Similipal, Odisha, India** | Sentinel-2 (`20 m`), Landsat 8/9 (`30 m`), MODIS (`500 m`), DEM, HydroBASINS L12 | **Target-region ancillary exports (Phase 4B)** | Strictly separated from supervised training (future inference only) |

---

## 4. Model Architectures & A1–A7 Ablation Design

All models share the clean-room building blocks in `wildfire_v2/models/common/blocks.py` (`GroupNorm`, `ReLU(inplace=False)`, bilinear upsampling matched to exact skip shapes, `Dropout2d(0.2)` bottleneck) and are implemented independently under `wildfire_v2/models/`.

### Primary Three Architectures (`V2.4`)
- **MTU-Net** (`mtu_net/model.py`, `7,853,921` params in temporal mode): Early concatenation of `9` pre-fire + `9` post-fire Sentinel-2 bands into a shared 4-stage U-Net encoder/decoder.
- **Siamese U-Net** (`siamese_unet/model.py`, `8,900,865` params): Strictly shared-weight encoder called on `x_pre` and `x_post`, fused via `Conv1×1([F_pre, F_post, F_post - F_pre])` (`concat_diff`) at all 5 scales.
- **WST-MTUNet** (`wst_mtunet/model.py`, `15,365,537` params): Shared Siamese encoder + separate 5-channel terrain encoder (`elevation, slope, aspect_sin, aspect_cos, relative_elevation`) + identity-init FiLM + categorical integer `HydroBASINS L12` masked mean pooling (`WatershedContextModule`) + `TriContextFusion`.

### Controlled Ablation Series (`A1–A7`, CaBuAr Track A2)

| ID | Architecture | Research Role | Params | Terrain Input | FiLM | Watershed Context |
|---|---|---|---:|---|---|---|
| **A1** | `SiameseUNet` baseline | Spectral baseline | `8,900,865` | None | None | None |
| **A2** | `SiameseTerrainConcatUNet` | Concat ablation | `9,256,993` | Direct multi-scale concat (5 ch) | None | None |
| **A3** | `SiameseTerrainFiLMUNet` | **Primary research candidate** | `14,316,001` | Separate encoder (`bf=32`) | Unbounded | None |
| **A4** | `SiameseWatershedContextUNet` | Watershed-only ablation | `9,601,217` | None | None | Pools `f_temp` (integer `int64`) |
| **A5** | Original `WSTMTUNet` | **Comparison candidate** | `15,365,537` | Separate encoder (`bf=32`) | Unbounded | Pools `f_film` (integer `int64`) |
| **A6** | `SiameseCapacityMatchedUNet` `(40,80,160,328,656)` | Capacity control | `14,518,513` | None | None | None (`GroupNorm(8)` at all stages) |
| **A7** | **A5-Lite (`WSTMTUNetV2`)** | **Efficient supporting ablation** | `10,783,254` | Compact encoder (`bf=16`) | Bounded `α=0.5` (`γ∈[0.5,1.5]`, `β∈[-0.5,0.5]`) | Pools `f_temp`, residual gate (`σ(-2.2)≈0.10`) |

---

## 5. Frozen Training Methodology & Evaluation Protocol

All V2.9 CaBuAr experiments (`MTU-Net` + `A1–A7`) use the exact same frozen protocol (`wildfire_v2/results/v29_stage3_experiment_design/frozen_experiment_config.json`):
- **Cohort:** `cabuar_harmonized_v1` — `293` train (`165` events) / `63` validation (`35` events, `34` observable) / `66` locked test (`20` events).
- **Normalization:** Train-only spectral (`cabuar_harmonized_v1_norm_stats.json`) and terrain (`cabuar_terrain_norm_stats.json`) z-scores; `aspect_sin`/`aspect_cos` kept raw in `[-1, 1]`; `HYBAS_ID` kept categorical `int64` and never normalized.
- **Augmentation:** Train-only Stage 4 vector-aware D4 (`aspect_sin`/`aspect_cos` mathematically rotated/reflected; `watershed_ids` lossless; `val`/`test` strictly refused).
- **Optimization:** `AdamW(lr=1e-4, weight_decay=1e-4)`, `batch_size=2`, `max_epochs=50`, `Masked BCE (pos_weight=1.0) + Masked Soft Dice (smooth=1.0)`.
- **Scheduling & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)` and early stopping (`patience=15, min_delta=1e-4, warmup=10`) on the `3`-epoch rolling composite validation score (`0.5 × pooled_val_PR-AUC + 0.5 × macro_observable_val_PR-AUC`).
- **Thresholds & Seeds:** Validation-only grid `[0.10, 0.90]` step `0.05` maximizing pooled valid-pixel Dice/F1. Three sequential seeds: `42, 123, 2024` on Apple Silicon MPS.

---

## 6. Technology Stack

- Python `3.14`, PyTorch `2.16` (CPU + Apple Silicon MPS), NumPy, Pandas, Rasterio (`1.5`), `earthengine-api`, Matplotlib, Jupyter / `nbconvert`, `unittest`.

---

## 7. Repository Structure

```text
wildfire_project/
├── README.md
├── .gitignore
├── test_gee.py
├── preprocessing/                       # Legacy Phases 1–5B scripts (preserved)
├── models/                              # Legacy Phase 6A/6B models (preserved)
├── results/                             # Legacy Phase 1–6B.4 reports & metrics
├── datasets/                            # Raw data ignored; lightweight manifests allowlisted
└── wildfire_v2/
    ├── configs/                         # Norm stats & dataset configs (train-only)
    ├── documentation/                   # Protocol & roadmap docs
    ├── references/                      # Citations & licences
    ├── preprocessing/                   # Dataset adapters, D4 aug, build_nb15..build_nb30
    ├── evaluation/                      # Two-tier validation reporting
    ├── models/                          # common, mtu_net, siamese_unet, wst_mtunet, ablations/
    ├── training/                        # Frozen V2.9 runners (MTU-Net, A1–A7)
    ├── notebooks/                       # Executed notebooks 01–30
    ├── results/                         # V2.1–V2.9 reports, CSVs, figures & ref manifests
    └── tests/                           # Unit & regression test suites
```

---

## 8. Installation & Dataset Preparation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy pandas matplotlib rasterio requests \
            earthengine-api nbformat nbconvert ipykernel jupyter
```

Raw satellite datasets, DEMs, and `.pt`/`.pth` checkpoints are excluded from Git. Use the dataset manifests and pipeline scripts under `wildfire_v2/preprocessing/` (FLOGA V2.2–V2.3, CaBuAr V2.5A + harmonization, Wildfires-CEMS V2.6A) to reconstruct local data directories.

---

## 9. Reproducibility and Verification

Run the lightweight V2.9 unit & regression test suite (CPU + MPS where available):

```bash
.venv/bin/python -m unittest \
  wildfire_v2.tests.test_v29_ablation_a5_lite \
  wildfire_v2.tests.test_v29_ablation_a6 \
  wildfire_v2.tests.test_v29_ablation_a2 \
  wildfire_v2.tests.test_v29_ablation_a3 \
  wildfire_v2.tests.test_v29_ablation_a4 \
  wildfire_v2.tests.test_v24_siamese_unet \
  wildfire_v2.tests.test_v29_stage4_vector_d4 -v
```

Run `test_cabuar_harmonized_v1.py` from the parent directory of `wildfire_project/`.
All A1–A7 and V2.1–V2.7 artifacts are anchored by SHA-256 reference manifests under `wildfire_v2/results/v29_model_training/ablations/`.

---

## 10. Current Results: Validation, Locked Test, and External FLOGA V2

### A. Validation-Only A1–A7 Comparison (NB27, `63` samples / `35` events, `3` seeds `42/123/2024`)

*Source:* `wildfire_v2/results/v29_model_training/ablation_comparison_A1_A7/a1_a7_statistical_comparison_report.md`

| ID | Params | Train (min) | Val `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Dice / F1 `@τ*` | IoU `@τ*` | Best Gap | Final Gap | `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A1** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `+0.0709` | `+0.1802` | `0.75, 0.60, 0.60` |
| **A2** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `+0.0829` | `+0.1991` | `0.25, 0.80, 0.80` |
| **A3** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `+0.1007` | `+0.2442` | `0.10, 0.20, 0.40` |
| **A4** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `+0.0650` | `+0.2283` | `0.80, 0.75, 0.70` |
| **A5** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8305 ± 0.0173` | `0.7103 ± 0.0255` | `+0.1631` | `+0.2839` | `0.45, 0.40, 0.80` |
| **A6** | `14,518,513` | `378.56` | `0.7696 ± 0.0028` | `0.8006 ± 0.0095` | `0.7357 ± 0.0080` | `0.8524 ± 0.0019` | `0.7427 ± 0.0029` | `+0.1043` | `+0.2431` | `0.70, 0.75, 0.75` |
| **A7** | `10,783,254` | `357.58` | `0.7756 ± 0.0051` | `0.8133 ± 0.0138` | `0.7454 ± 0.0184` | `0.8525 ± 0.0037` | `0.7429 ± 0.0057` | `+0.0961` | `+0.2121` | `0.30, 0.70, 0.75` |

**Key statistical findings (paired `34` observable validation events, `10,000` bootstrap draws, Wilcoxon + Holm):**
- **None of the five primary paired comparisons (`A7−A5`, `A7−A3`, `A7−A6`, `A7−A1`, `A5−A6`) are statistically significant at `α = 0.05` after Holm correction** (all `p_holm ≥ 0.4233`). **A7 is NOT claimed as a statistically proven winner.**
- Descriptively vs. original A5, A7 reduces parameters by **`-29.8%`**, reduces final overfitting gap by **`-0.0718`**, recovers Recall (`+0.0254`), improves pooled Dice (`+0.0220`), IoU (`+0.0326`), and pooled PR-AUC (`+0.0179`), and achieves lower cross-seed variance; however, learned watershed gates remained near initialization (`~0.10`).
- In the supplementary reference family, standalone watershed (`A4`) is **statistically significantly worse than A1 on event Dice** (`Δ = -0.0360`, `95% CI [-0.0743, -0.0022]`, `p_holm = 0.0088`).

### B. Locked-Test Results (Earlier Initial Three-Model Run Only — `66` samples / `20` events)

*Note: **A2, A3, A4, A6, and A7 have NOT been evaluated on the CaBuAr locked test set.** Only the three initial harmonized V2.9 models below (including the earlier **A5** locked-test evaluation) have locked-test metrics (`three_model_comparison_report.md`):*

| Model | Params | Pooled Dice | Pooled IoU | Pooled PR-AUC | Macro (20 ev) Dice | Macro PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | `7,853,921` | `0.5826 ± 0.0404` | `0.4118 ± 0.0395` | `0.6734 ± 0.0621` | `0.3552 ± 0.0334` | `0.4513 ± 0.0070` |
| **Siamese U-Net (A1)** | `8,900,865` | `0.6087 ± 0.0988` | `0.4422 ± 0.0995` | `0.7624 ± 0.0511` | `0.4214 ± 0.0205` | `0.5359 ± 0.0132` |
| **WST-MTUNet (A5)** | `15,365,537` | `0.6709 ± 0.1063` | `0.5110 ± 0.1157` | `0.8047 ± 0.0956` | `0.4531 ± 0.0672` | `0.5531 ± 0.0398` |

### C. Zero-Shot External Geographic Generalization — CaBuAr → FLOGA V2 (NB29 & NB30)

*Sources:* [`external_generalization_report.md`](wildfire_v2/results/v29_external_validation_floga/external_generalization_report.md) (NB29) and [`a3_a6_external_generalization_report.md`](wildfire_v2/results/v29_external_validation_floga_a3_a6/a3_a6_external_generalization_report.md) (NB30). Frozen CaBuAr checkpoints evaluated zero-shot on **`43` non-zero non-test Greek/Aegean FLOGA V2 events** (`6 × 20 m` native-res matched + `37 × 60 m` cross-resolution; `2020/743489_37` has `0` valid burned px and is excluded from macro averages; **`0` bbox overlap, `IoU = 0.000000`**; FLOGA locked test `2019/637342_48` & `2021/887929_754` untouched).

| Model | Role | Params | `20 m` PR-AUC (`n=6`) | `60 m` PR-AUC (`n=37`) | All `43` PR-AUC | All `43` Dice `@τ*` | All `43` Dice `@0.50` |
|---|---|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | Temporal baseline | `7.85M` | `0.3271 ± 0.1181` | `0.2537 ± 0.1821` | `0.2639 ± 0.1732` | `0.2259 ± 0.1596` | `0.2273` |
| **A1: Siamese** | Spectral baseline | `8.90M` | `0.3242 ± 0.1314` | `0.2981 ± 0.1215` | `0.3017 ± 0.1222` | `0.2137 ± 0.1129` | `0.2225` |
| **A3: Terrain FiLM** | **Primary candidate** | `14.32M` | **`0.4106 ± 0.0116`** | `0.3845 ± 0.0701` | **`0.3881 ± 0.0602`** | **`0.3319 ± 0.0765`** | `0.3252` |
| **A5: WST-MTUNet** | **Comparison candidate** | `15.37M` | `0.3618 ± 0.0767` | **`0.3898 ± 0.0550`** | `0.3859 ± 0.0545` | `0.3272 ± 0.0658` | **`0.3298`** |
| **A6: Cap-Matched** | Capacity control | `14.52M` | `0.3106 ± 0.0623` | `0.2822 ± 0.0787` | `0.2862 ± 0.0709` | `0.2427 ± 0.0702` | `0.2511` |
| **A7: A5-Lite** | Efficient supporting ablation | `10.78M` | `0.3174 ± 0.0990` | `0.3605 ± 0.1223` | `0.3545 ± 0.1118` | `0.2811 ± 0.1052` | `0.2875` |

*Paired event-level tests on `All 43` (two-sided Wilcoxon + `10,000`-draw event bootstrap, Holm-corrected within the 5-contrast primary family):*
- **`A3 − A6` (Terrain FiLM vs. capacity-matched spectral-only):** **SIG\*** on PR-AUC (`Δ = +0.1019`, `95% CI [+0.0480, +0.1648]`, `p_holm = 0.0057`, `W/L/T = 31/12/0`) and Dice `@τ*` (`Δ = +0.0892`, `p_holm = 0.0225`, `22/10/11`); at fixed `τ = 0.50`, `Δ = +0.0741` (`p_raw = 0.0311`, `p_holm = 0.1245`, NS).
- **`A3 − A1`:** **SIG\*** on PR-AUC (`Δ = +0.0864`, `p_holm = 0.0002`), Dice `@τ*` (`Δ = +0.1182`, `p_holm = 0.0001`), and Dice `@0.50` (`Δ = +0.1027`, `p_holm = 0.0002`).
- **`A3 − A5` (direct comparison):** **No statistically significant difference** on PR-AUC (`Δ = +0.0022`, `p_holm = 0.7176`, `16/27/0`), Dice `@τ*` (`Δ = +0.0048`, `p_holm = 0.4780`), or Dice `@0.50` (`Δ = -0.0045`, `p_holm = 0.2416`).
- **`A6 − A1` (pure capacity scaling):** **NS** on PR-AUC (`Δ = -0.0156`, `p_holm = 0.7176`) and Dice `@τ*` (`Δ = +0.0290`, `p_holm = 0.2413`).
- **`A3 − A7`:** PR-AUC **NS** (`Δ = +0.0336`, `p_holm = 0.5891`); Dice `@τ*` **SIG\*** (`Δ = +0.0508`, `p_holm = 0.0218`); Dice `@0.50` **NS** (`Δ = +0.0377`, `p_holm = 0.1245`).
- **A7 Architecture Contribution Diagnostic (NB28, inference-time neutralization on CaBuAr val):** Terrain FiLM showed a modest Dice drop when neutralized (`ΔDice = +0.0303`, `p_holm = 0.0442`, `ΔPR-AUC = +0.0165` NS); watershed neutralization had negligible effect (`ΔPR-AUC = -0.0006`, `ΔDice = +0.0057`, NS; learned gates stayed near `~0.10`).
- **Pooled pixel metrics note:** NB29's `external_per_event_metrics.csv` did not persist raw `tp/fp/tn/fn`, so pooled pixel-level metrics are reported strictly for **A3** and **A6** in [`a3_a6_pooled_pixel_metrics.csv`](wildfire_v2/results/v29_external_validation_floga_a3_a6/a3_a6_pooled_pixel_metrics.csv); cross-model comparisons use event-macro metrics.

---

## 11. Known Limitations and Future Work

- **Research candidate positioning:** **A3 (`SiameseTerrainFiLMUNet`)** is the primary research candidate (strongest mean `20 m` & `All 43` external PR-AUC, lower in-domain overfitting gap `+0.1007` vs. A5's `+0.1631`, no watershed complexity); **A5 (`WST-MTUNet`)** is retained as the comparison candidate; **A7 (`A5-Lite`)** is an efficient supporting ablation (`-29.8%` params vs. A5).
- **No validated watershed, severity, or recovery claim:** Watershed context is **not** proven to independently improve burned-area generalization, and neither burn severity nor post-fire vegetation recovery has been validated.
- **Domain shift & calibration:** FLOGA L2A imagery is `+1.08σ` to `+1.80σ` brighter than CaBuAr under frozen train-only statistics; `A3` exhibits lower/wider locked `τ*` (`0.10, 0.20, 0.40`) than `A6` (`0.70, 0.75, 0.75`). Native `20 m` external validation contains only `6` non-test events.
- **Event concentration:** A single large validation event (`abf18d65`) accounts for `51.5%` of CaBuAr validation burned pixels; `ee31cbad` accounts for `52.9%` of locked-test burned pixels.
- **Sample size & seeds:** `34` observable CaBuAr validation events (`20` locked test events) and `3` seeds limit statistical power.
- **Geographic & sensor scope:** External validation covers one region (Mediterranean Greece/Aegean) and does not validate Indian forests (e.g., Similipal).
- **Compound changes in A7:** A7 bundles four fixes (bounded FiLM, `f_temp` watershed pooling, residual gating, compact terrain encoder), so individual sub-fix effects are not isolated independently.
- **Next pending step:** Explicit approval before any one-time common CaBuAr locked-test evaluation across the candidate panel (**A3, A5, A6, A7** alongside already-evaluated **A1** & **MTU-Net**), and before any Similipal inference.

---

## 12. Citations & Licences

See [`wildfire_v2/references/CITATION.md`](wildfire_v2/references/CITATION.md) for full attribution:
- **CaBuAr:** Arnaudo et al., IEEE Geoscience and Remote Sensing Magazine, 2023, `doi:10.1109/MGRS.2023.3292467`.
- **FLOGA:** Sdraka et al., IEEE JSTARS, 2024, `doi:10.1109/JSTARS.2024.3381737`.
- **burn2scar:** Thind, P. K. (2026), v5.0, `doi:10.5281/zenodo.24397115` (CC BY 4.0).
- **Copernicus DEM GLO-30 (`2024_1`):** © DLR e.V. / Airbus Defence and Space GmbH / ESA Copernicus.
- **HydroSHEDS / HydroBASINS Level 12:** Lehner & Grill (2013), Hydrological Processes 27(15), 2171–2186.
