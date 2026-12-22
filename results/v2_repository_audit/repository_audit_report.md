# Wildfire Project V2 — Master Repository Audit Report

**Date:** 2026-12-22  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Audit Type:** **READ-ONLY** technical, scientific, and licensing audit + V2 redesign plan.  
**Legacy Assets Status:** **100% preserved and unmodified** (zero files overwritten, zero checkpoints altered, zero models trained, zero datasets downloaded, `wildfire_v2/` NOT yet created pending approval).

---

## Companion Deliverables in `results/v2_repository_audit/`

1. [repository_audit_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/repository_audit_report.md) *(this master report)*
2. [repository_comparison.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/repository_comparison.csv)
3. [architecture_comparison.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/architecture_comparison.md)
4. [data_pipeline_comparison.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/data_pipeline_comparison.md)
5. [licence_and_attribution_audit.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/licence_and_attribution_audit.md)
6. [research_gaps_and_opportunities.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/research_gaps_and_opportunities.md)
7. [v2_architecture_recommendation.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/v2_architecture_recommendation.md)
8. [v2_implementation_roadmap.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/v2_implementation_roadmap.md)

---

## 1. Executive Summary of All Five Audited Repositories

All five GitHub repositories returned **HTTP 200** on 2026-12-22; **81 source files, READMEs, configs, and licence files** were inspected directly via the GitHub API / raw endpoints (stored temporarily in scratch, **never** copied into `wildfire_project/`).

1. **`witra/post-fire-recovery-monitoring`** *(MIT licence, `main`)* — **NOT deep learning.** A Sentinel-2 L2A STAC/Zarr spectral-index workflow paired with a **FastMCP + LangGraph + Ollama (`qwen2.5:7b`) AI agent**. Computes `dNBR` severity classes (`0.10/0.27/0.66`), normalized recovery `rNDVI`, and polygon-level restoration priority (`Immediate inspection` / `Monitor` / `No intervention`).
2. **`JanHuizman/WildfireRecovery`** *(NO licence — all rights reserved, `main`)* — **NOT deep learning.** A single Google Earth Engine Python script (`post_fire_succession.py`) deriving fire perimeters from 500 m MODIS `MCD64A1`, building annual Sentinel-2 composites (pre, 1y, 2y, 3y post), computing USGS 6-class `dNBR` and `NDVI_3yr / NDVI_pre` recovery classes, and comparing against a 10 km unburned control buffer.
3. **`Orion-AI-Lab/FLOGA`** *(MIT code, CC BY 4.0 data, `main`)* — **Deep-learning bitemporal wildfire benchmark** (Sdraka et al., IEEE JSTARS 2024). Provides 10 change-detection architectures including **`BAM_CD`** (Siamese/Pseudo-Siamese `ResNet-101` U-Net with `SCSE` decoder attention and `conc` / signed `diff` fusion), event/year splitting, `OverSampler`, and Corine land-cover-stratified metrics.
4. **`QuantuMobileSoftware/forest_change_detection`** *(NO licence — all rights reserved, `master`)* — **Deep-learning forest clear-cutting / deforestation repository** (Isaienkov et al., IEEE JSTARS 2021; **NOT wildfire**). Contains Daudt et al. (2018) `SiamUnet_diff`/`conc`, `UNet-diff`, `UNet-CH`, `UNet3D`, and `UNet-LSTM`, plus legacy PyTorch 1.4/Catalyst 19.05 training scripts.
5. **`links-ads/maclean-burned-area-segmentation`** *(MIT licence, `main`)* — **Deep-learning mono-temporal multi-task burned-area repository** (Arnaudo et al., ECML PKDD MACLEAN 2023). Uses PyTorch Lightning + MMSegmentation 1.x (`SegFormer`, `UPerNet`) with a **shared decoder and dual `1×1` heads** (`DEL` delineation + auxiliary `ESA_LC` land cover with **`mask_lc=True`**) and on-the-fly **`RandomTiledSampler` / `RandomTiledBatchSampler`**.

---

## 2. Private Research Reference Table

| Repository | Relevant Files Inspected | Methodology Studied | Useful Architectural / Pipeline Ideas | Verified Limitations & Bugs | Potential Application in V2 | Licence Info |
|---|---|---|---|---|---|---|
| `witra/post-fire-recovery-monitoring` | `README.md`, `LICENSE`, `geo.py`, `mcp_server.py`, `requirements.txt` | STAC/ODC-STAC `S2 L2A` `SCL` masking, median compositing, `dNBR` + `rNDVI`, polygon prioritization, FastMCP agent | `rNDVI = (NDVI_t - NDVI_post)/(NDVI_pre - NDVI_post)` formulation; polygon-level decision-support tiering | Not DL; mixes 10 m `B08` with 20 m `B12`/`SCL`; `cal_rndvi` returns `1` whenever `denom <= 0`; treats USGS `dNBR` thresholds directly as severity | Conceptual reference for `recovery_analysis/` & `impact_assessment/` (fixing zero-denom bug) | Code: **MIT**; external HF zips: unspecified |
| `JanHuizman/WildfireRecovery` | `README.md`, `post_fire_succession.py` | GEE `MCD64A1` perimeter + multi-year `S2_SR_HARMONIZED` composites + 10 km unburned control buffer | Annual-window composites (reduces seasonality bias); burned-vs-control NDVI trajectory tracking | **No licence**; uses legacy `QA60` (misses shadow/cirrus); `CLOUD_FILTER=85` never applied in `make_composite()`; picks only largest `MCD64A1` polygon; hardcoded Windows path; mixed land-cover control | Conceptual reference for `recovery_analysis/` using **land-cover-matched** control zones | Code: **None (all rights reserved)**; GEE public catalogs |
| `Orion-AI-Lab/FLOGA` | `README.md`, `LICENSE`, `DATA_LICENSE`, `models/bam_cd/{model,decoder,modules}.py`, `losses/bce_and_dice.py`, `configs/{config,method/bam_cd}.json`, `dataset_utils.py`, `create_dataset.py`, `run_experiment.py`, `utils.py` | Bitemporal S2/MODIS burnt area mapping; Siamese & Pseudo-Siamese `BAM_CD`; signed `diff` vs `conc`; event/year splits; `log_landcover_metrics` | **`SCSE` attention**; **signed `x2 - x1` fusion**; Siamese vs pseudo-Siamese toggle; non-overlapping padded patching; land-cover-stratified metrics | Hardcoded band indices (fragile across V1/V2); `[1..1]` placeholder norm stats for `sen2_60`/`mod`; `BCEandDiceLoss` crashes if `weights=None` & hardcodes `ignore_index=2`; `resnet101` too large for small N; no LR sched/WD in `bam_cd.json`; no terrain/watershed | Primary bitemporal benchmark reference; conceptual ideas for `siamese_unet/`, `SCSE`, and `evaluation/` LC stratification | Code: **MIT**; Data: **CC BY 4.0** (cite Sdraka et al. 2024) |
| `QuantuMobileSoftware/forest_change_detection` | `README.md`, `time_dependent/README.md`, `models/{siamese,losses,metrics}.py`, `trainsiam.py`, `dataset.py` | Regular deforestation change detection with `SiamUnet_diff/conc`, `UNet-diff`, `UNet-CH`, `UNet3D`, `UNet-LSTM` | Compact **`[16..128]` + `Dropout2d(0.2)`** capacity; `Tversky` & `SoftBootstrapping` loss ideas; auxiliary image-level presence head (`UNet-CH`) | **No licence**; deforestation ≠ wildfire; `abs(x1-x2)` loses change polarity; `ConvTranspose2d` used for 3×3 convs; **buggy `FocalLoss` (batch mean) & `LovaszHingeLoss` (sigmoid before logits)**; obsolete PT 1.4/Catalyst stack; README mixes `onlymasksplit/valid_df` | Conceptual reference for lightweight encoder capacity & loss-design ablations only (**zero code reuse**) | Code: **None (all rights reserved)**; contains Daudt et al. 2018 code |
| `links-ads/maclean-burned-area-segmentation` | `README.md`, `LICENSE`, `configs/{datasets/ems,multi/pretrained/masked/...}.py`, `src/baseg/{datasets,datamodules,modules/multi,models/encoder_decoder,models/heads/base,losses/dice,losses/soft_bce,samplers/batched}.py` | Mono-temporal post-fire S2 L2A multi-task learning (`DEL` + auxiliary `ESA_LC`), `mask_lc=True`, on-the-fly random tiling | **`RandomTiledSampler` / `RandomTiledBatchSampler`** (fixes static patch duplication!); **shared-decoder dual-head** option; **`mask_lc=True`**; mild brightness/contrast jitter (`±0.02`); sliding-window tiler | Mono-temporal only (no pre-fire/dNBR); **`SoftBCEWithLogitsLoss.mean()` divides by ignored px too!**; heavy `mmcv`/`mmseg` coupling; unused `GRA` severity modality; unreachable duplicate `return` lines in `EMSCropDataset` | Conceptual reference for **on-the-fly random cropper** (solving Phase 6B.4 `4.90×` duplication!), shared-decoder ablation in `mtu_net/`, and optional `mask_lc=True` | Code: **MIT** (note upstream `smp`/`pytorch-toolbelt` MIT & `mmseg` Apache-2.0); verify `wildfires-cems` HF card before any download |

---

## 3. Existing Project Assets Preserved & Audited

All local assets under `wildfire_project/datasets/` were verified against Phase 1 / 4B / 5B / 6A.2 / 6B.4 manifests and `du -sh`:
- **`burn2scar` (`675M`):** `300` fires (`180/60/60`, 4 countries, 2020–2026), `597` valid L1C tiles (`3` empty excluded). *No re-download needed.*
- **`FLOGA` (`9.7G`):** `16` events (`3×20 m`, `13×60 m`, 2017/2019–2021). **Small subset (`9/5/2` events, `test` = 1 footprint) — selective expansion strongly recommended (with approval!) before final 3-model comparison.**
- **`similipal_gee` (`2.1G`):** `49/49 OK` GeoTIFF/GeoJSON (`EPSG:32645`), S2 20 m (`2021/2023`), L8/9 30 m, MODIS 500 m, `DEM GLO-30` (`100%`), `HydroBASINS L12` (`76` polys), `MCD64A1`, `GlobFire 2021`. *Inference & cross-sensor/watershed only; zero pixel-level Indian GT.*
- **`phase5_patches` (`7.3G`):** `3,302` verified `.npz` + `train_only` `norm_stats.json` + `terrain_conditioning_30m.npz`. *Note: `464` `empty_valid` patches in `FLOGA val/test` (filtered by `valid_px > 0`) and `4.90×` static pixel duplication in `FLOGA train` (`15,713` unique vs `77,056` summed px).*
- **Empty placeholder dirs:** `bhuvan/` (`0B`), `firecci/` (`0B`), `gwis/` (`0B`).
- **`results/` (`992M`):** Complete Phase 1–6B.4 reports, checkpoints, and diagnostics preserved untouched.

---

## 4. Summary of Scientific Guardrails Enforced in V2

1. **Burned-area segmentation ≠ future fire prediction.**
2. **Burn severity (CBI) ≠ burned-area detection** (`dNBR` thresholds are spectral proxies, not field GT).
3. **Vegetation recovery (multi-year trajectory) ≠ scar age** (`burn2scar` classes are EFFIS fire-date ages).
4. **DEM = terrain conditioning covariates, NOT burned-area labels.**
5. **HydroBASINS watershed boundaries = spatial context / aggregation units, NOT fire perimeters.**
6. **Resampled MODIS (500 m native) ≠ high-resolution imagery.**
7. **Sentinel-2 ≠ thermal LST.**
8. **FSI/Bhuvan hotspots = point observations, NOT segmentation masks.**
9. **Zero data leakage:** identical footprint-grouped splits, `train_only` normalization, single locked `test` pass across all three architectures.

---

## 5. Summary Recommendation

Proceed **sequentially** according to [v2_implementation_roadmap.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/v2_implementation_roadmap.md):
1. Approve creating the clean `wildfire_v2/` scaffold (referencing existing `datasets/` without duplication).
2. Fix the **Phase 6B.4 bottlenecks first** (`RandomTiledSampler` to kill `4.90×` duplication, rolling/composite checkpoint selection, dual All-event/Observable-tier reporting).
3. **Estimate & approve** selective `FLOGA` event expansion (V2.2) **and** `Copernicus DEM + HydroBASINS` export for `FLOGA` footprints (V2.3 — required before `WST-MTUNet`!).
4. Independently implement and unit-test **`MTU-Net`**, **`Siamese U-Net`**, and **`WST-MTUNet`** under one locked, multi-seed, leak-free benchmark protocol.
5. Keep **`burn2scar` multi-task (`burn + scar_age`)** and **`Similipal` impact/recovery assessment** cleanly decoupled.

*Audit complete. Stopped cleanly awaiting approval — zero training, zero downloads, zero modifications to legacy assets.*
