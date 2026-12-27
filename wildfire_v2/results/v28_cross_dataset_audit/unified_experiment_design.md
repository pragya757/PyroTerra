# Unified Experiment Design (PyroTerra V2.8)

To ensure scientifically fair, apples-to-apples comparisons with **zero** forced band fabrication, **zero** temporal-mode cheating, and **zero** cross-track apples-to-oranges claims, PyroTerra experiments are divided into **four strictly separated tracks**.

## Track A — Paired Bi-Temporal Burned-Area Detection *(Primary Common Benchmark)*

**Eligible architectures (ALL 3 unmodified V2.4 models!):**
1. **`MTUNet`** (`dataset_mode="floga"`, `18`-ch pre+post concatenation, 1-ch burn head)
2. **`SiameseUNet`** (`9+9`-ch strictly shared-weight encoder, `concat_diff` primary + `concat`/`abs_diff` ablations)
3. **`WSTMTUNet`** (`9+9`-ch shared Siamese + `5`-ch terrain encoder + identity-init FiLM + `int64` HydroBASINS L12 regional context pooling)

**Two strictly separated dataset benchmarks:**
- **A1 — FLOGA V2 (Greece/Aegean, `46` events: `34 train / 10 val / 2 locked test`)**
  - Uses V2.1 deduplicated random-crop sampler (`forbidden_neg_boxes_yx`), V2.2 train-only spectral norm (`floga_v2_train_norm_stats.json`), V2.3 DEM+`uint32` HydroBASINS L12 (`floga_v23_terrain_norm_stats.json`).
  - *Mandatory caveat:* Locked test has only `2` events (`2019/637342_48` 60 m, `2021/887929_754` 20 m); emphasize **both** 10-event val diagnostics (All-event vs. Observable tiers) AND per-event test reporting.
- **A2 — CaBuAr (California, **`424` paired pre+post samples / `220` events; `422` w/ terrain for WST**)**
  - **Stronger statistical power!** `293` paired train / `63` paired val / `68` paired test (`20` independent test fires — `10×` more test events than FLOGA!).
  - Uses `cabuar_train_norm_stats.json` + `cabuar_terrain_norm_stats.json` (lossless `int64` `HYBAS_ID`).
  - **Strict fairness rule:** All 3 models evaluated on the **exact same `422` paired+terrain subset** (`68/68` test samples all have terrain!), same random seeds (`42, 123, 2024`), same loss, optimizer, scheduler, and valid-pixel masks!
- **A3 — Cross-Region Zero-Shot Transfer *(High-Novelty Test!)*:**
  - Train on **CaBuAr** → evaluate zero-shot (with dataset-specific vs. target-domain norm ablation) on **FLOGA** (`0` geographic overlap!), AND vice versa!
  - Plus **Similipal, Odisha** qualitative/cross-sensor inference (S2 20 m vs. Landsat 30 m vs. MODIS 250 m vs. MCD64A1/GlobFire — **explicitly NO pixel-level accuracy claims** without Indian field labels!).

## Track B — Post-Fire-Only Burned-Area, Scar-Age & Damage Grading *(Separate Track)*

**Never compared directly against Track A bi-temporal models!**
- **B1 — Wildfires-CEMS (`431` usable `~10 m` L2A scenes, `float32 × 1.0`)**
  - `DEL` binary delineation using `MTUNet(dataset_mode="burn2scar", enable_scar_age=False)` (or future post-fire terrain-conditioned U-Net consuming `post_only_with_terrain`).
  - **Mandatory split control:** Report official split (with `EMSR226`/`EMSR247` duplicate + `2017`-test-skew caveat) **AND** a leak-free deduplicated split!
  - **Future B1-GRA:** Separate 5-class `GRA` (`0–4`) damage-grading head (`312` scenes, `99/99 test`) — requires future architecture extension (do NOT reuse scar-age head!).
- **B2 — burn2scar (`597` `10 m` L1C TOA tiles, `300` fires)**
  - Separate `MTUNet(dataset_mode="burn2scar")` experiment for **burn + 4-class scar-age** (`{0,2,3,7}` → `{0,1,2,3}`).
  - Exclude the `10` Greece tiles overlapping locked FLOGA test bboxes if ever running cross-dataset pretraining with FLOGA!

## Track C — Native 3-Band / Super-Resolution FireSR Track *(Deferred Until `≥250 GiB` Storage)*

- Dedicated **3-band `(B12, B08, B04)` + MODIS `(B7, B2, B1)`** experiment for Canadian boreal wildfires (`1,079` events, `0` overlap with all other 4 datasets).
- Requires separate `3`-ch / `6`-ch architecture + spatial-cluster check (`338` pairs `IoU ≥ 0.1`, `161` cross-split) + handling `536` `MODIS` `NaN` events.

## Track D — Multi-Temporal Post-Fire Vegetation Recovery *(Future Data-Collection Phase)*

- **Current status:** **Insufficient independent reference data.** None of the 5 datasets contain validated recovery ground truth.
- **Proposed future data-collection strategy:**
  1. Select well-dated fires in **Similipal, Odisha** + **CaBuAr** / **Wildfires-CEMS** with confirmed perimeters.
  2. Collect harmonized multi-year **Sentinel-2 + Landsat 8/9** post-fire time series (`t = 0, +3, +6, +12, +24, +36 months`, cloud-masked, seasonally matched to avoid phenology confounding!).
  3. Acquire **independent reference labels** (e.g., GEDI/ICESat-2 canopy height/biomass profiles, FSI forest-cover change assessments, or field regeneration plots) before claiming validated recovery prediction.
