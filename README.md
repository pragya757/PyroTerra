# PyroTerra

**PyroTerra: A Multi-Temporal, Terrain-Aware Deep Learning Framework for Wildfire Damage Assessment and Post-Fire Vegetation Monitoring.**

[![Status: V2.4 Architectures Verified](https://img.shields.io/badge/Stage-V2.4%20Synthetic%20Verification-blue)](#12-current-progress-and-limitations)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)](#7-technology-stack)
[![Unit Tests](https://img.shields.io/badge/V2%20Tests-34%2F34%20PASS%20(CPU%20%2B%20MPS)-brightgreen)](#11-model-execution-and-verification)

---

## 1. Research Motivation and Problem Statement

Wildfire impact assessment from medium-resolution Earth-observation satellites faces four persistent challenges:

1. **Temporal confounding:** Single-date post-fire imagery struggles to separate recent burn scars from dark soils, agricultural harvesting, water, and topographic shadows.
2. **Severe class imbalance & spatial leakage:** Burned pixels occupy a tiny fraction of satellite scenes; static overlapping patch grids duplicate burned pixels across epochs and drive overfitting, while random tile splits leak geographic footprints between train and test.
3. **Topographic and hydrological context:** Wildfire spread, fuel moisture, and post-fire erosion are strongly shaped by elevation, slope, aspect, local topographic position, and watershed structure — information ignored by spectral-only segmentation baselines.
4. **Domain transfer & label honesty:** Global/regional training sets (e.g., European Mediterranean fires) cannot be treated as pixel-level ground truth for Indian forests such as Similipal Biosphere Reserve, Odisha, and hotspot detections (e.g., FSI/MODIS active fires) are not burned-area segmentation masks.

**PyroTerra** is a clean-room, reproducibility-first research framework (`wildfire_v2/`) built alongside preserved legacy experiments (Phases 1–6B.4) to address these challenges systematically.

---

## 2. Project Objectives

- Establish leak-free, event- and footprint-grouped multi-temporal Sentinel-2 datasets with train-only normalization statistics and strict locked test isolation.
- Replace static overlapping patching with deduplicated, on-the-fly, randomized fire-centered sampling and stabilized rolling composite checkpoint selection.
- Pair satellite imagery with metric-projected Copernicus DEM GLO-30 terrain features and categorical HydroBASINS Level 12 watershed context.
- Independently implement and fairly compare three architectures under a shared FLOGA benchmark (with separate `burn2scar` scar-age experiments):
  - **MTU-Net**
  - **Siamese U-Net**
  - **WST-MTUNet**
- Support eventual cross-sensor (Sentinel-2, Landsat 8/9, MODIS) target-region inference and watershed-level impact assessment over Similipal, Odisha, India.

---

## 3. Overall Workflow

```text
Legacy Phases 1–6B.4 (Preserved Read-Only)
  ├── Curated burn2scar & FLOGA samples + Similipal GEE exports (S2 / L8-9 / MODIS / DEM / HydroBASINS)
  └── Baseline MultiTaskUNet pilot, threshold calibration, Stage 1–3 ablations & Phase 6B.4 root-cause audit

PyroTerra V2 (wildfire_v2/)
  ├── V2.0  Workspace scaffold, read-only legacy pointers & scientific protocol
  ├── V2.1  Deduplicated random-crop sampler, two-tier validation reporting, rolling composite ckpt selector
  ├── V2.2  Selective Tier B FLOGA expansion (46 events: 34 train / 10 val / 2 locked test) + post-expansion QC
  ├── V2.3  Copernicus DEM GLO-30 (2024_1) + HydroBASINS L12 alignment for all 46 events + land-only norm stats
  ├── V2.4  Independent implementation & synthetic verification (CPU + MPS) of MTU-Net, Siamese U-Net, WST-MTUNet
  └── V2.5+ [PENDING APPROVAL] Controlled training, ablations, locked test evaluation & Similipal inference
```

---

## 4. Datasets

> **Honesty notice:** Not all five datasets listed below have been collected yet. Only **FLOGA** and **burn2scar** are currently prepared locally; **CaBuAr**, **Wildfires-CEMS**, and **FireSR** are **planned** for future collection and compatibility assessment. Raw satellite rasters and extracted archives are **excluded from this Git repository** via `.gitignore`; lightweight manifests and normalization metadata are versioned.

| Dataset | Sensor / Resolution | Current Status | Intended Role |
|---|---|---|---|
| **FLOGA** (`orion-ai-lab/FLOGA-GeoTIFFs`) | Sentinel-2 L2A (`20 m` & `60 m` canonical 9 bands) + MODIS `500 m` | **Prepared (V2.2)** — `46` unique events (`34 train / 10 val / 2 locked test`; `7×20 m`, `39×60 m`) | Common multi-temporal burned-area benchmark across all 3 models |
| **burn2scar** (`neet1797/burn2scar`, v5.0) | Sentinel-2 L1C (`10 m`, `256×256` tiles, EFFIS perimeters) | **Prepared (Phase 1)** — curated subset (`phase1_selected_tiles.csv`) | Separate single-date burned-area + `4`-class scar-age track (*not* burn severity) |
| **CaBuAr** | Sentinel-2 (California burned areas) | **Planned** (not yet collected) | Compatibility assessment / potential cross-region benchmark |
| **Wildfires-CEMS** | Copernicus EMS wildfire products | **Planned** (not yet collected) | Compatibility assessment / event-perimeter reference |
| **FireSR** | Multi-resolution wildfire super-resolution / SR imagery | **Planned** (not yet collected) | Compatibility assessment / multi-scale study |

**Additional local ancillary/target-region data (excluded from Git):**
- **Similipal Biosphere Reserve, Odisha, India (Phase 4B GEE exports):** Sentinel-2 L2A (`20 m`), Landsat 8/9 (`30 m`), MODIS `MOD09GA`/`MCD64A1` (`500 m`), GlobFire 2021 perimeters, Copernicus DEM GLO-30 (`30 m`), HydroBASINS L12. Kept strictly separate from supervised training for target-region inference and cross-sensor comparison.
- **FLOGA V2.3 Terrain & Watersheds:** Copernicus DEM GLO-30 `2024_1` (`30 m` native) and HydroBASINS Level 12 (`1,842` polygons) aligned to all `46` FLOGA event grids.

---

## 5. Model Architectures (V2.4 — Synthetically Verified Only)

All three architectures are implemented as independent modules under `wildfire_v2/models/` using shared clean-room primitives (`common/blocks.py`: `GroupNorm`, `ReLU(inplace=False)`, bilinear upsampling matched to exact skip sizes for odd-dimension safety, `Dropout2d(0.2)` bottleneck, configurable `base_filters ∈ {16, 24, 32}`).

| Architecture | Module | Inputs | Temporal / Terrain Fusion | Outputs | Params (`bf=16 / 24 / 32`) |
|---|---|---|---|---|---:|
| **MTU-Net** | `wildfire_v2/models/mtu_net/model.py` | FLOGA: `[B, 18, H, W]` (`9` pre + `9` post)<br>burn2scar: `[B, 9, H, W]` (post) | Early concatenation (FLOGA); optional `shared` or `dual` decoder (`burn2scar` only) | FLOGA: `burn` (`1` ch sigmoid)<br>burn2scar: `burn` + `scar_age` (`4` ch softmax) | FLOGA: `1.97M / 4.42M / 7.85M`<br>b2s dual: `2.75M / 6.18M / 10.99M` |
| **Siamese U-Net** | `wildfire_v2/models/siamese_unet/model.py` | `x_pre`, `x_post`: `[B, 9, H, W]` each | **One strictly shared encoder** + per-scale `Conv1×1([F_pre, F_post, F_post - F_pre])` (plus `concat`, `abs_diff`, `concat_abs_diff` ablations) | `burn` (`1` ch sigmoid) | `2.23M / 5.01M / 8.90M` (`concat_diff`) |
| **WST-MTUNet** | `wildfire_v2/models/wst_mtunet/model.py` | `x_pre`, `x_post` (`9` ch), `x_terrain` (`5` ch), `watershed_ids` (integer), `watershed_valid_mask` | Shared Siamese temporal encoder + separate `5`-ch terrain encoder + identity-init FiLM (`γ=1, β=0`) + masked categorical watershed pooling + tri-context `Conv1×1([F_temp, F_film, F_ws])` | `burn` (`1` ch sigmoid) | `3.85M / 8.65M / 15.37M` |

---

## 6. Terrain and Watershed Conditioning (V2.3)

- **DEM source:** `COPERNICUS/DEM/GLO30_2024_1` (`30 m` native, EGM2008). Slope and aspect are computed in **local metric UTM projections** (`EPSG:32634` for `< 24°E`, `EPSG:32635` for `≥ 24°E`) with a `1,200 m` buffer — never in geographic degrees.
- **Continuous terrain stack (`5` bands, `float32`, `nodata=-9999.0`, bilinear aligned):**
  1. `elevation` (m)
  2. `slope` (degrees, Horn 1981 3×3)
  3. `aspect_sin` (`[-1, 1]`, flat → `0.0`)
  4. `aspect_cos` (`[-1, 1]`, flat → `1.0`)
  5. `relative_elevation` (m, `TPI_1km` = `elev_30m - masked 67×67 box mean, radius 990 m`, computed via `float64` summed-area table)
- **Watersheds (separate categorical rasters):** `HydroBASINS Level 12` (`uint32` `HYBAS_ID`, `nodata=0`, **never normalized**) plus binary `watershed_valid_mask` (`uint8`). Used strictly as spatial context — **not** fire boundaries or burned-area labels.
- **Train-only normalization (`wildfire_v2/configs/floga_v23_terrain_norm_stats.json`):** Computed across `21` unique `train` S2 grids (`91,635,564` land-basin pixels, excluding open sea `~0 m` pixels and zero `val`/`test` data).
- **Resolution note:** Bilinear alignment of `30 m` DEM onto `20 m` Sentinel-2 grids does **not** increase native DEM resolution (remains `30 m`).

---

## 7. Technology Stack

- **Language & ML:** Python `3.14` / `3.11+`, PyTorch `2.16` (CPU + Apple Silicon MPS), NumPy, Pandas
- **Geospatial:** Rasterio (`1.5`, GDAL/PROJ), Google Earth Engine Python API (`earthengine-api 1.7.57`)
- **Workflow & Viz:** Jupyter / `nbconvert` / `ipykernel`, Matplotlib, `unittest`

---

## 8. Project Directory Structure

```text
PyroTerra/
├── README.md
├── .gitignore
├── test_gee.py                          # Quick GEE connection test script
├── preprocessing/                       # Legacy Phases 1–5B scripts (preserved read-only)
├── models/                              # Legacy Phase 6A/6B MTU-Net & training scripts
├── results/                             # Legacy Phase 1–6B.4 reports, CSVs, plots & repo audit
│                                        #   (all *.pth checkpoints excluded via .gitignore)
├── datasets/                            # Excluded raw data; tiny metadata manifests allowlisted:
│   ├── burn2scar/{phase1_selected_tiles.csv,subset_manifest.json}
│   ├── floga/FLOGA_github_README.md
│   └── phase5_patches/norm_stats.json
└── wildfire_v2/                         # Clean-room V2 workspace
    ├── configs/                         # Pointers, V2.2 S2 norm stats, V2.3 terrain plan & norm stats
    ├── documentation/                   # Benchmark protocol & V2 roadmap
    ├── references/                      # Citations, licences & clean-room attribution log
    ├── preprocessing/                   # floga_io, random_crop_sampler, V2.2 & V2.3 pipelines
    ├── evaluation/                      # Two-tier validation reporting (All-event + Observable)
    ├── training/                        # 3-epoch rolling composite checkpoint selector
    ├── models/                          # Independent V2.4 architectures (common, mtu_net, siamese_unet, wst_mtunet)
    ├── notebooks/                       # 13 executed notebooks (01–13 covering V2.0–V2.4)
    ├── results/                         # V2.1–V2.4 reports, CSVs, verification JSONs & plots
    └── tests/                           # 34 automated unit tests (V2.1–V2.4)
```

---

## 9. Installation Instructions

```bash
git clone https://github.com/pragya757/PyroTerra.git
cd PyroTerra

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch numpy pandas matplotlib rasterio requests \
            earthengine-api nbformat nbconvert ipykernel jupyter
```

---

## 10. Dataset Preparation Instructions

Raw satellite imagery, DEMs, and checkpoints are **not** stored in Git. To reproduce the local datasets:

1. **FLOGA V2 (46 events):**
   - Inspect `wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv` and `selective_download_plan.md`.
   - Use `wildfire_v2/preprocessing/v22_tar_index_and_gate.py` and `v22_download_and_validate.py` (selective HTTP `206` Range requests from `orion-ai-lab/FLOGA-GeoTIFFs` — avoids downloading the ~1.2 TB full archive).
   - Reproduce post-expansion QC & train-only normalization via `wildfire_v2/notebooks/09_v22_post_expansion_quality_review.ipynb`.
2. **burn2scar (Phase 1 subset):**
   - Follow `datasets/burn2scar/phase1_selected_tiles.csv` and `preprocessing/phase1_download_burn2scar.py` (source: `neet1797/burn2scar`, DOI `10.5281/zenodo.24397115`).
3. **DEM & HydroBASINS (V2.3):**
   - Authenticate Google Earth Engine (`earthengine authenticate`) with a registered Earth Engine Cloud Project.
   - Run notebooks `10_v23_dem_hydrobasins_audit.ipynb` → `11_v23_dem_hydrobasins_preprocessing.ipynb` → `12_v23_terrain_validation.ipynb` sequentially.
4. **Similipal target-region exports (optional, inference only):**
   - Run `preprocessing/phase4b_export_similipal.py` with your GEE project ID.

---

## 11. Model Execution and Verification

| Stage | Status | Command / Notebook |
|---|---|---|
| V2.0–V2.1 workspace, sampler, validation, ckpt selector | **Implemented & verified** | `wildfire_v2/notebooks/01`–`06` |
| V2.2 selective FLOGA expansion & QC | **Implemented & executed** | `wildfire_v2/notebooks/07`–`09` |
| V2.3 DEM & HydroBASINS alignment & norm stats | **Implemented & executed** | `wildfire_v2/notebooks/10`–`12` |
| V2.4 MTU-Net, Siamese U-Net, WST-MTUNet synthetic checks | **Implemented & verified** | `wildfire_v2/notebooks/13_v24_model_architecture_implementation.ipynb` |
| V2.5+ controlled training, ablations & locked test eval | **Pending** (not yet started) | — |
| Similipal inference & post-fire recovery analysis | **Pending** (not yet started) | — |

Run the full V2 automated verification suite (CPU, plus Apple Silicon MPS when available):

```bash
.venv/bin/python -m unittest discover -s wildfire_v2/tests -v
```

Latest verified result: **`34 / 34 PASS`** (`test_v21_pipeline`, `test_v22_quality_review`, `test_v23_terrain`, `test_v24_mtu_net`, `test_v24_siamese_unet`, `test_v24_wst_mtunet`).

---

## 12. Current Progress and Limitations

- **Completed:** V2.0–V2.4 infrastructure, data expansion (`46` FLOGA events), quality review (spatial negative-crop guard, `2018/571879_115` audit, SHA-256 deduplicated `train_only` S2 norm stats), terrain/watershed preparation (`46/46` events, `4.80 GiB` local), and independent PyTorch implementations + synthetic verification (`CPU` & `MPS`) of all three architectures.
- **Not yet established:** **Zero V2 model training, real-data accuracy evaluation, hyperparameter tuning, or comparative superiority claims** have been made. Locked test events (`2019/637342_48`, `2021/887929_754`) remain untouched by training, normalization, and selection.
- **Known limitations:**
  - The locked FLOGA test set contains only `2` events (limited statistical power; per-event metrics must be reported alongside pooled metrics).
  - `30 m` DEM resampled to `20 m` S2 grids does not add true `20 m` terrain detail; `HydroBASINS L12` (~`500 m`) provides coarse basin context only.
  - `CaBuAr`, `Wildfires-CEMS`, and `FireSR` are planned but not yet collected or integrated.
  - Legacy Phase 6B exploratory FLOGA pilot/ablation reports in `results/` reflect the earlier `16`-event dataset and are kept purely for historical transparency.

---

## 13. Dataset and Code Citations / Licences

See [`wildfire_v2/references/CITATION.md`](wildfire_v2/references/CITATION.md) for the full clean-room attribution log.

- **FLOGA:** Sdraka et al., *"FLOGA: A Machine-Learning-Ready Dataset, a Benchmark, and a Novel Deep Learning Model for Burnt Area Mapping With Sentinel-2"*, IEEE JSTARS, 2024, `doi:10.1109/JSTARS.2024.3381737` (Code: MIT; Data: CC BY 4.0).
- **burn2scar:** Thind, P. K. (2026), `burn2scar` v5.0, `doi:10.5281/zenodo.24397115` (CC BY 4.0; contains modified Copernicus Sentinel data 2020–2026 & EFFIS perimeters, © EU).
- **Copernicus DEM GLO-30 (`2024_1`):** © DLR e.V. / Airbus Defence and Space GmbH / ESA Copernicus Programme.
- **HydroSHEDS / HydroBASINS Level 12:** Lehner & Grill (2013), *"Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems"*, Hydrological Processes 27(15), 2171–2186.
- **Google Earth Engine / USGS / NASA:** Sentinel-2 L2A (ESA/Copernicus), Landsat 8/9 C2 L2 (USGS/NASA), MODIS `MOD09GA` & `MCD64A1` (NASA LP DAAC), GlobFire (EU JRC).
- **Conceptual references studied (zero code copied):** `links-ads/maclean-burned-area-segmentation` (MIT), `witra/post-fire-recovery-monitoring` (MIT), `JanHuizman/WildfireRecovery` (no licence), `QuantuMobileSoftware/forest_change_detection` (no licence).
