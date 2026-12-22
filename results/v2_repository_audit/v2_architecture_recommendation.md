# V2 Architecture Recommendations (`MTU-Net`, `Siamese U-Net`, `WST-MTUNet`)

**Date:** 2026-12-22  
**Status:** Design Specification ONLY — **NO model code written, NO training launched.**

> **Scientific fairness principle:** All three V2 architectures must be evaluated on the **exact same locked `FLOGA` benchmark** (same event/footprint-grouped splits, same 9 canonical S2 bands per date, same valid-pixel masks, same evaluation resolution, same on-the-fly training sampling, same stabilised checkpoint-selection rule, and ≥ 3 random seeds). `burn2scar` (`burn + scar_age`, S2 L1C mono-temporal) remains a **separate multi-task track**, and `Similipal` remains strictly **inference + cross-sensor + watershed impact analysis**.

---

## 1. Shared V2 Engineering Foundations (Applied Uniformly to All 3 Models)

Derived directly from our Phase 6B.4 diagnostics and audited repository bugs:

| Component | Recommended V2 Standard | Justification |
|---|---|---|
| **Capacity option** | Configurable `base_filters ∈ {16, 24, 32}` (default `16` or `24` when `train` events < 25; `32` after expansion) | Legacy `32..512` (`7.77M` params) had `~494` params per unique burned `train` pixel and overfit at `Ep 17`. `forest_change_detection` uses `[16..128]` effectively for scarce labels. |
| **Normalization** | Configurable `GroupNorm` (`groups ≤ 8`) vs `BatchNorm2d` (ablate once!) | `BatchNorm` is noisy at `batch_size=4`; `GroupNorm` eliminates batch-size coupling and train/eval stat drift across skewed events. |
| **Regularization** | `Dropout2d(0.1–0.2)` (bottleneck + configurable encoder/decoder stages) + `AdamW(lr=1e-4, weight_decay=1e-3)` | Directly counters memorisation (`Phase 6B.4`). |
| **Decoder attention** | Optional toggle: `SCSE` (spatial + channel squeeze-excitation, inspired by `FLOGA` `BAM_CD`) | Lightweight attention over spectral channels & spatial scar boundaries; **ablate ON/OFF cleanly**. |
| **Upsampling** | Bilinear (`align_corners=False`) + `3×3 Conv` (default) vs `ConvTranspose2d` | Eliminates checkerboard artifacts associated with `ConvTranspose2d` while preserving clean gradient flow. |
| **Loss (binary burn)** | Valid-pixel-masked **BCE (`pos_weight=1.0` default) + Soft Dice (`skip on zero-pos batch`)**; optional **Tversky** ablation | Avoids `maclean` `SoftBCE.mean()` bug, `FLOGA` `ignore_index=2` hardcode, and `forest_change_detection` `Focal`/`Lovasz` bugs. |
| **Sampling (train only)** | **On-the-fly `RandomTiledSampler` / fire-centered jittered crops** reading full GeoTIFFs + `D4` + mild spectral gain jitter (`±0.02–0.05`) | Directly eliminates Phase 6B.4's **`4.90×` static pixel duplication** (`maclean`-inspired!). |
| **Checkpoint selection** | **3-epoch rolling mean** of `0.5 * pooled_PR_AUC + 0.5 * macro_observable_PR_AUC` (warmup ≥ 12 epochs) — *locked identically for all 3 models!* | Eliminates `A3_d4_seed2024`'s noisy `Ep 3` early-stop trap (`Phase 6B.4`). |

---

## 2. Model 1: V2 Multi-Task U-Net (`wildfire_v2/models/mtu_net/`)

- **Role:** Early-fusion baseline on bitemporal `FLOGA` (`[pre, post]` = `18` ch, `burn` head active) **AND** genuine 2-task multi-task model on `burn2scar` (`9` ch post-fire: `burn` + 4-class `scar_age`).
- **Key improvements over legacy Phase 6A.2 `MultiTaskUNet`:**
  1. **Configurable decoder sharing:** compare **dual-decoder** (legacy `burn` + `scar_age` branches) vs. **shared-decoder dual-head** (inspired by `maclean`'s `CustomEncoderDecoder` — cuts parameter count by ~30%!).
  2. **Multi-task loss balancing:** keep static `λ_burn=1.0, λ_age=0.5` as baseline, plus optional **homoscedastic uncertainty weighting** (Kendall et al.) when both heads are active on `burn2scar`.
  3. **Optional future auxiliary head (`land_cover`, `mask_lc=True`):** *only* when an independent pre-fire land-cover raster (`CLC` / `ESA WorldCover`) is verified and aligned for training events (never invent labels!).
  4. **Explicit task-head contract:** zero dummy heads for unsupported tasks (`burn_severity`, `vegetation_impact`, `vegetation_recovery`).

---

## 3. Model 2: V2 Siamese U-Net (`wildfire_v2/models/siamese_unet/`)

- **Role:** Dedicated bitemporal change-detection architecture for pre-fire (`t0`, 9 ch) and post-fire (`t1`, 9 ch) Sentinel-2 pairs.
- **Design:**
  1. **Shared-weight twin encoder** (`siamese=True` default, optional `pseudo_siamese=False` ablation inspired by `FLOGA` `BAM_CD V2`). Shared weights enforce identical spectral feature representation for both dates — **half the encoder parameters** of pseudo-siamese, far better suited to small `N`!
  2. **Multi-scale temporal feature fusion (configurable ablation!):**
     - `diff_signed`: **`f_post - f_pre`** (recommended default — **preserves burn direction** vs. green-up, unlike `forest_change_detection`'s `|x1 - x2|`!).
     - `hybrid_concat_diff`: **`[f_pre, f_post, f_post - f_pre]`** projected via `1×1 Conv` (lets the decoder inspect *both* pre-fire land cover — helpful for `SCL==5` bare soil! — *and* directional change).
     - `conc`: `[f_pre, f_post]` (for direct comparison against `BAM_CD` style).
     - `diff_abs`: `|f_post - f_pre|` (included *solely* as a diagnostic ablation to quantify the polarity-loss penalty).
  3. **Single U-Net decoder** with optional `SCSE` attention and bilinear upsampling → `1×H×W` binary burn logits.
  4. **Why it should improve on early-fusion `MTU-Net`:** Explicit temporal weight sharing provides stronger inductive bias against date-specific radiometric/illumination shifts (like `2020/743489_37`'s bare-soil darkening).

---

## 4. Model 3: V2 WST-MTUNet (`wildfire_v2/models/wst_mtunet/`)

- **Full concept:** **W**atershed- and **S**urface/**T**errain-conditioned **M**ulti-**T**ask **U**-**Net**.
- **CRITICAL data-availability & scientific integrity check:**
  - **DEM (`elevation`, `slope`, `aspect_sin`, `aspect_cos`)** and **HydroBASINS Level 12** currently exist locally **only for `Similipal`** (`datasets/similipal_gee/`), **NOT yet for `FLOGA` or `burn2scar`!**
  - Therefore, **do NOT train `WST-MTUNet` on `FLOGA` with zero/dummy terrain tensors!** First, export/align Copernicus DEM GLO-30 + HydroBASINS L12 strictly for the training/validation/test event footprints (lightweight! — requires user approval for GEE export before implementation).
  - **Watershed boundaries are spatial context, NOT fire boundaries.** DEM features are **conditioning covariates, NOT target labels**.
- **Recommended conditioning & fusion architecture (two clean, ablatable mechanisms):**
  1. **Base temporal backbone:** identical shared-weight Siamese encoder + signed/hybrid fusion as Model 2 (so any gain over `Siamese U-Net` isolates terrain/watershed conditioning cleanly!).
  2. **Lightweight Auxiliary Terrain/Watershed Encoder:** encodes continuous terrain maps (`[elev_norm, slope_sin_or_deg_norm, aspect_sin, aspect_cos]` + optional terrain-derived context: e.g., topographic position index / relative elevation inside watershed, **distance-to-water** or **slope-aspect solar proxy** — *never* leaking fire labels!). Optionally includes a coarse **watershed-pooled context feature** (average/std of terrain & pre-fire reflectance inside each HydroBASINS polygon — computed identically on `train`/`val`/`test`/`Similipal`, zero label leakage!).
  3. **Feature-wise Linear Modulation (`FiLM`) at decoder/bottleneck stages** (`γ(t) ⊙ f + β(t)`, initialized to identity `γ=1, β=0`!) — **preferred over naive channel concatenation** because:
     - Starts strictly identical to unconditioned `Siamese U-Net` (safe optimization, zero initial hurt).
     - Prevents the 4 smooth terrain channels from being washed out or memorized as geographic site IDs (crucial! **z-score or use *relative* elevation `elev - median_elev_in_patch/basin`** so the network cannot memorize absolute Greek mountain altitudes!).
  4. **Multi-task compatibility:** supports `burn` head on `FLOGA` (fair benchmark comparison) and optional `burn + scar_age` heads on `burn2scar` once DEM is attached to `burn2scar` events.
  5. **Mandatory zero-terrain / shuffled-terrain ablation:** prove empirically that real terrain conditioning beats both (a) no-terrain `Siamese U-Net` and (b) spatially shuffled terrain!

---

## 5. What We Will **NOT** Adopt From Audited Repositories

| Rejected Method / Pattern | Origin | Reason |
|---|---|---|
| `torch.abs(x1 - x2)` as default fusion | `forest_change_detection` (`SiamUnet_diff`) | Loses burn vs. green-up polarity. |
| `ResNet-101` trained from scratch | `FLOGA` (`bam_cd.json`) | Severely over-parameterized for small fire-event counts. |
| `SoftBCEWithLogitsLoss.mean()` over ignored pixels | `maclean` (`soft_bce.py`) | Biases gradients downward on cloudy/padded tiles. |
| Batch-scalar `FocalLoss` & sigmoid-before-`lovasz_hinge` | `forest_change_detection` (`losses.py`) | Mathematically buggy implementations. |
| Fixed USGS `dNBR` thresholds claimed as "ground-truth severity" | `witra`, `JanHuizman` | Circular — spectral indicator ≠ independent field CBI. |
| Legacy `QA60`-only cloud masking | `JanHuizman` (`post_fire_succession.py`) | Misses cloud shadows and thin cirrus (`SCL` / OmniCloudMask far superior). |
| `ElasticTransform` / `GridDistortion` by default | `forest_change_detection` | Risks distorting thin fire scars and DEM/watershed geometry. |
| Mixing `onlymasksplit` in train vs full split in eval | `forest_change_detection` README | Asymmetric, invalid evaluation. |
| Copying unlicenced source code | `JanHuizman`, `forest_change_detection` | No licence file = all rights reserved. |

---

## 6. Downstream Non-DL Modules (`impact_assessment/`, `severity_analysis/`, `recovery_analysis/`)

Strictly **decoupled** from supervised segmentation training:
- **`impact_assessment/`:** Polygon-level aggregation of predicted burn masks over `HydroBASINS L12` watersheds (total burned area ha/km², % watershed impacted, cross-sensor `S2 20 m` vs `L8/9 30 m` vs `MODIS 500 m` agreement, `MCD64A1`/`GlobFire` overlap metrics).
- **`severity_analysis/`:** Continuous `dNBR`, `RdNBR`/`RBR` **spectral impact indicators** (explicitly labeled *spectral proxy severity*, **not** field-validated CBI!).
- **`recovery_analysis/`:** Annual-window `rNDVI` (`(NDVI_t - NDVI_post)/(NDVI_pre - NDVI_post)` with **safe zero-denominator mask**, fixing `witra`'s bug!) and **land-cover-matched unburned control buffer** (fixing `JanHuizman`'s mixed-landcover 10 km buffer limitation!), plus restoration priority tiers.
