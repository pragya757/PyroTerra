# V2 Data Pipeline Comparison — Audited Repositories vs. Local Project Assets

**Date:** 2026-12-22  
**Status:** Verified from source code and local Phase 1–6B.4 manifests.

---

## 1. Data Pipeline Comparison Matrix

| Pipeline Stage | `witra/post-fire-recovery-monitoring` | `JanHuizman/WildfireRecovery` | `Orion-AI-Lab/FLOGA` | `QuantuMobileSoftware/forest_change_detection` | `links-ads/maclean-burned-area-segmentation` | **Current Project (`Phase 5B` + `6A.2`)** |
|---|---|---|---|---|---|---|
| **Data source & format** | Planetary Computer STAC (`sentinel-2-l2a`) → Zarr | GEE (`S2_SR_HARMONIZED`, `MCD64A1`) → GeoTIFF | V1 HDF5 (`.h5`, BZip2) / V2 GeoTIFF (HF) → `.npy`/`.pt` pickles | PEPS / SciHub S2 → GeoTIFF/PNG + GeoJSON | CEMS GeoTIFFs (`S2L2A`, `DEL`, `GRA`, `ESA_LC`, `CM`) | Local GeoTIFFs → verified `.npz` patches + CSV manifests (`burn2scar`, `FLOGA`, `Similipal`) |
| **Band selection safety** | Named STAC bands (`B04,B03,B02,B08,B12,SCL`) | Named GEE bands (`B2,B3,B4,B8,B12,QA60`) | **Hardcoded indices** in `config.json` *(fragile across V1/V2!)* | Named channel folders (`rgb, b8, b8a, b11, b12, ndvi, ndmi`) | Reads all `S2L2A` bands (`bands=None`, 12/13 ch configs) | **Named-band loading verified** (`B02..B07,B8A,B11,B12` = 9 ch) |
| **Cloud / shadow masking** | **`SCL ∈ {0,1,3,8,9,10,11}`** (good; excludes snow too) | Legacy **`QA60` bits 10–11** (misses shadows & thin cirrus!) | Separate pre/post `cloud_mask` (`SCL` 0–11) + `sea_mask` | `sentinel-cloud-detector` / archive cloud map | Separate `CM == 1` → masks `DEL` & `ESA_LC` to `255` | `FLOGA`: `SCL ∈ {0,1,3,8,9,10}` + `sea!=0` + `label==2`; `burn2scar`: raw `{4,5,6,255}` |
| **Reflectance scaling / norm** | Median / `10,000` (physical reflectance `[0..1]`) | `/ 10,000` (physical reflectance `[0..1]`) | `clamp_scale_10000` default; **`sen2_60` & `mod` mean/std = `[1..1]` placeholders!** | Reads TIFF + precomputed `ndvi`/`ndmi` | `np.clip(S2L2A, 0, 1)` (no z-scoring in `_preprocess`) | **`float32 = uint16 × 0.0001`** + **strict `train_only` z-score** (`norm_stats.json`), then **zero invalid/padded px** |
| **Patching & sampling** | Full AOI Zarr (`256×256` chunks) | Full MODIS perimeter (`scale=20 m` export) | **Non-overlapping padded** `256×256` patches + `OverSampler(positive_prc)` | Grid split + `BalanceClassSampler` (`mask_pxl > 5`) | **`RandomTiledSampler` / `RandomTiledBatchSampler`** on-the-fly (`512×512`)! | `FLOGA train`: stride-128 + fire-centered (**caused `4.90×` duplication!**); `val`/`test`: det. `ceil` grid (`464` `empty_valid` skipped in loader) |
| **Augmentation** | None | None | **Disabled** in `config.json` (`false`) | Heavy Albumentations: `Rotate90, Flip, RandomSizedCrop, BrightnessContrast, ElasticTransform, GridDistortion, MaskDropout` | `HFlip, VFlip, Rotate90, ShiftScaleRotate(360), RandomBrightnessContrast(0.02)` | Stage 3 added exact **`D4` (flips + 90° rotations)**, `train` only |
| **Loss masking safety** | N/A | N/A | `ignore_index=2` hardcoded in `BCEandDiceLoss` | No explicit nodata/cloud ignore mask in `BCE_Dice_Loss` | **BUG in `SoftBCEWithLogitsLoss`**: `loss.mean()` divides by ignored px too! `DiceLoss` properly zeroes empty classes | **Hardened in Phase 6A.2**: valid-pixel mean, boolean-indexed `scar_age` CE, zero-pos Dice skip, `nan_to_num` fallback |
| **Leakage prevention** | Single fire | 3 separate historical fires | `event` or `year` split mode (good!) | CSV split (README accidentally mixes `onlymasksplit/valid_df` vs `valid_df`) | Folder-level EMS activation splits | **Verified zero overlap:** `burn2scar` official `0.5°` blocks (`0` overlap); `FLOGA` footprint-grouped `max IoU = 0.000000`; `Similipal` zero labels |
| **Resolution honesty** | **Mixes 10 m `B08` with 20 m `B12`/`SCL`** (upsampled to 10 m) | Exports S2 at 20 m; perimeter from 500 m MODIS | V2 keeps 20 m and 60 m separate; **MODIS pre-resampled to S2 grid** | Resamples 20 m bands to 10 m | Resamples S2 bands to 10 m grid | Keeps S2 20 m, L8/9 30 m, MODIS 500 m, DEM 30 m **strictly at native/aligned grids** |

---

## 2. Audit of Existing Local Project Assets (`wildfire_project/datasets/`)

Verified directly against local disk (`du -sh`) and Phase 1 / 4B / 5B / 6A.2 / 6B.4 reports on 2026-12-22:

| Local Asset | Disk Size | Verified Counts & Quality | Key Issues / Caveats to Carry into V2 | Re-download Needed? |
|---|---:|---|---|---|
| **`datasets/burn2scar/`** | `675M` | `300` fires (`180/60/60` official splits, 4 countries, 2020–2026), `600` S2 L1C tiles (`13×256×256`, 10 m), `1,800` GeoTIFFs | **3 empty tiles** (`effis_19794`, `effis_207480`, `effis_289770`); **L1C TOA** (not L2A BOA); **no pre-fire imagery**; **no pure negative tiles**; `scar_age` = EFFIS date class (NOT severity/recovery) | **NO** |
| **`datasets/floga/`** | `9.7G` | `16` events (`3×20 m`, `13×60 m`, 2017/2019–2021), `176` GeoTIFFs + `FLOGA-annotations` v2 shapefiles | **Only 9 `train`, 5 `val`, 2 `test` (1 footprint!)**; `2017` `MODIS_500_label` height mismatch (`1582` vs `544`/`1033`); `2020/743489_37` 100% cloud over `label==1`; **`2017/499999_8` & `2021/869091_219` have negative `dNBR` Cohen's `d` (`-0.35`, `-0.19`)** | **Optional expansion ONLY** (more complete events from HF archive; requires user approval!) |
| **`datasets/similipal_gee/`** | `2.1G` | `49/49 OK` GeoTIFF/GeoJSON (`EPSG:32645`, snapped `85.5×90.0 km`), S2 20 m (`2021/2023`), L8/9 30 m, MODIS 500 m, `DEM GLO-30` (`4×3000×2850`), `HydroBASINS L12` (`76` polys), `MCD64A1`, `GlobFire 2021` (`137` polys) | `L8_2021_PRE` covers `54.8%` (cloudy east fringe excluded); **zero pixel-level Indian ground truth** (`inference_only` + cross-sensor/watershed analysis only) | **NO** |
| **`datasets/phase5_patches/`** | `7.3G` | `3,302` verified `.npz` (`597` `burn2scar`, `1,295` `FLOGA`, `1,410` `Similipal`) + `norm_stats.json` (`train_only`) + `terrain_conditioning_30m.npz` | **`464` `empty_valid` patches** in `FLOGA val/test` (filtered by `valid_px > 0`); **`4.90×` positive-patch spatial duplication** in `FLOGA train` (`15,713` unique vs `77,056` summed burned px; `83.1%` from `2019/662850_102`) | **NO** *(V2 should add an on-the-fly random-crop loader reading existing full `FLOGA` GeoTIFFs to fix duplication!)* |
| `datasets/bhuvan/`, `firecci/`, `gwis/` | `0B` each | Empty placeholder dirs | FSI/Bhuvan hotspots remain point observations (not segmentation masks) | Not required now |
| `results/` | `992M` | Complete Phase 1–6B.4 reports, checkpoints, manifests, diagnostics | Preserve 100% untouched | — |

---

## 3. Specific Pipeline Upgrades Recommended for V2

1. **Replace static stride-128 `FLOGA train` patches with on-the-fly `RandomTiledSampler` / polygon-centered jittered crops** reading existing `datasets/floga/` GeoTIFFs — inspired by `links-ads/maclean`'s `RandomTiledSampler` — eliminating the **`4.90×` spatial pixel duplication** measured in Phase 6B.4 while preserving `val`/`test` deterministic `ceil` grids.
2. **Retain our project's verified strengths** that *beat* all five audited repos:
   - Named-band header lookup (fixes `FLOGA` hardcoded-index fragility).
   - Strict `train_only` z-scoring + zero-fill invalid/padded pixels *after* normalization.
   - Valid-pixel-only loss mean + boolean-indexed multiclass CE + zero-positive Soft Dice skip (avoids `maclean` `SoftBCE.mean()` bug, `FLOGA` `ignore_index=2` crash, and `forest_change_detection` `Focal`/`Lovasz` bugs).
   - Zero-leakage footprint-grouped splits + `Similipal` label isolation.
3. **Never adopt `ElasticTransform` / `GridDistortion` blindly** from `forest_change_detection` for quantitative raster mapping without testing — warping pixel geometry can distort thin linear fire scars and co-registered DEM/watershed alignment. Prefer exact **D4 dihedral transforms** + **mild radiometric/gain jitter (`±0.02–0.05`)** + **random spatial crop jitter**.
4. **Add land-cover-stratified evaluation logging** (inspired by `FLOGA`'s `log_landcover_metrics`) to quantify false-positive enrichment on `SCL==5` bare soil / coastal strips (directly addressing Phase 6B.4 Investigation C!).
