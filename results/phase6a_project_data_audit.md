# Phase 6A — Part 1: Verified Project Data Audit

**Date:** 2026-12-21
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`
**Audit Method:** Direct read-only inspection of actual directory trees, `norm_stats.json`, `phase5b_patch_manifest.csv`, `phase5b_quality_report.json`, `phase5b_split_verification.md`, and live `.npz` samples across every collection. **No files modified; no training started.**

---

## 1. Directory Inventory

```text
wildfire_project/
  datasets/
    burn2scar/            # Phase 1 raw (300 fires / 600 tiles / 1,800 GeoTIFFs, untouched)
    floga/                # Phase 1 raw (16 events / 176 GeoTIFFs + FLOGA-annotations v1/v2, untouched)
    similipal_gee/        # Phase 4B raw (49 verified items, 2.28 GB, EPSG:32645, untouched)
    phase5_patches/       # Phase 5B .npz patches (3,302 accepted, 7.63 GB) + norm_stats.json
    firecci/, gwis/, bhuvan/  # Empty (reserved)
  models/                 # Empty before Phase 6A (new MTU-Net code saved here)
  notebooks/              # Empty
  preprocessing/          # Phases 1–5B scripts (untouched)
  results/                # Phases 1–5B reports, manifests, quality JSONs (untouched)
  test_gee.py
```

---

## 2. Verified `.npz` Tensor Schemas, Bands, Dtypes & Missing Values

| Dataset (`datasets/phase5_patches/...`) | Processing Level | Keys & Exact Shapes / Dtypes | Verified Band Order (`band_names`) | Temporal Type | Missing / Invalid Handling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`burn2scar/{train,val,test}/*.npz`** | S2 **L1C (TOA)**, `10 m` | `image (9,256,256) f32`<br>`indices (2,256,256) f32` (`NDVI,NBR`)<br>`mask (256,256) u8`<br>`age (256,256) u16`<br>`valid_mask (256,256) bool` | `['B02','B03','B04','B05','B06','B07','B8A','B11','B12']` | **Post-fire ONLY** *(no pre-fire image exists!)* | `valid_mask=False` on `raw==0`, cloud (`4`), shadow (`5`), nodata (`255`); `indices` set `NaN` where invalid |
| **`floga_s2/{train,val,test}/*.npz`** | S2 **L2A (BOA)**, `~20 m / 60 m` | `pre (9,256,256) f32`<br>`post (9,256,256) f32`<br>`indices_pre/post (2,256,256) f32`<br>`dnbr (256,256) f32`<br>`label (256,256) u8`<br>`valid_mask (256,256) bool` | `['B02','B03','B04','B05','B06','B07','B8A','B11','B12']` | **Pre-fire + Post-fire pairs** | `valid_mask=False` on `65535`/all-zero, `SCL ∈ {0,1,3,8,9,10}`, `sea!=0`, `label==2`; `indices`/`dnbr` `NaN` where invalid |
| **`similipal_inference/*/s2_20m/*.npz`** | S2 **L2A (BOA)**, `20 m` | `pre/post (9,256,256) f32`<br>`indices_pre/post (2,256,256) f32`<br>`dnbr (256,256) f32`<br>`valid_mask (256,256) bool` | `['B2','B3','B4','B5','B6','B7','B8A','B11','B12']` | **Pre + Post** *(inference only; **NO labels!**)* | `valid_mask=False` on `65535`, `SCL ∈ {0,1,3,8,9,10}` |
| **`similipal_inference/*/l8{,9}_30m/*.npz`** | Landsat **C2 L2**, `30 m` | `pre/post (6,256,256) f32`<br>`indices_pre/post (2,256,256) f32`<br>`dnbr (256,256) f32`, `valid_mask` | `['SR_B2','SR_B3','SR_B4','SR_B5','SR_B6','SR_B7']` | **Pre + Post** *(inference only; **NO labels!**)* | `L8_2021_PRE` east `45.2%` fill excluded (`101` empty patches skipped) |
| **`similipal_inference/*/modis_500m/*.npz`** | MODIS **C6.1**, `500 m` | `pre/post (7,180,171) f32`<br>`indices_pre/post (2,180,171) f32`<br>`dnbr (180,171) f32`, `valid_mask` | `['sur_refl_b03','b04','b01','b02','b06','b07','b05']` | **Pre + Post** *(inference only; **NO labels!**)* | `100%` valid (`61,560` total px across 2021 & 2023) |
| **`similipal_inference/ancillary/terrain_conditioning_30m.npz`** | Copernicus DEM GLO-30 (2024) | `elevation_m, slope_deg, elevation_norm, slope_norm, aspect_sin, aspect_cos (3000,2850) f32` | Named arrays | Static auxiliary (**NOT fire label!**) | `100%` valid (`elev 13.5–1186.3 m`, `slope 0–67.0°`) |

---

## 3. Verified Train-Only Normalisation Statistics (`norm_stats.json`)

| Band (`CANON_S2_9`) | `burn2scar` L1C TOA Mean | `burn2scar` L1C Std | `FLOGA` L2A BOA Mean | `FLOGA` L2A Std |
| :--- | :---: | :---: | :---: | :---: |
| `B02` (Blue) | `0.105321` | `0.045266` | `0.167035` | `0.051284` |
| `B03` (Green) | `0.095935` | `0.047923` | `0.197966` | `0.054463` |
| `B04` (Red) | `0.088039` | `0.061354` | `0.210191` | `0.072308` |
| `B05` (RE1) | `0.117501` | `0.059509` | `0.260209` | `0.066293` |
| `B06` (RE2) | `0.199605` | `0.080389` | `0.350449` | `0.058747` |
| `B07` (RE3) | `0.234397` | `0.095709` | `0.383174` | `0.065771` |
| `B8A` (NIR-n) | `0.263313` | `0.105217` | `0.407532` | `0.066677` |
| `B11` (SWIR1) | `0.197799` | `0.082102` | `0.365278` | `0.081599` |
| `B12` (SWIR2) | `0.117652` | `0.063532` | `0.282643` | `0.078017` |

*(Computed strictly from `train` only: `burn2scar` = `23,265,609` valid px; `FLOGA` = `48,014,134` valid px. **Notice the large L1C vs. L2A mean shift** — confirms they must NOT be silently mixed without per-dataset normalisation!)*

---

## 4. Label Encodings, Splits & Class Imbalance

- **`burn2scar` (`mask` `uint8` + `age` `uint16`):**
  - `0` = clear (`73.23%`), **`1` = UNUSED**, `2` = `fresh_burn` 0–90 d (`7.89%`), `3` = `old_burn` >90–365 d (`8.31%`), `4` = cloud (`0.27%`), `5` = cloud_shadow (`0.10%`), `6` = water (`1.83%`), `7` = `older_burn` >365 d (`7.18%`), `255` = nodata (`1.20%`).
  - `age` (`uint16`): EFFIS days from fire to scene (`0` where non-burn; observed range `0–2,878` d).
  - Splits (0 fire/block overlap; 3 empty tiles removed): **`train`: `359`** (`180` fires) · **`val`: `120`** (`60` fires) · **`test`: `118`** (`60` fires).
- **`FLOGA` (`label` `uint8`):**
  - `0` = non-burnt (`99.765%`), **`1` = target fire burnt (`0.0236%` raw)**, `2` = other fires same year (`0.211%` — **ignore!**).
  - Splits (`max bbox IoU = 0.000000` across ALL 3 pairs): **`train`: `208`** (`9` events; `52` pos / `156` neg) · **`val`: `542`** (`5` events; **`197` with `valid_px>0`**, `345` `empty_valid`; `2020/743489_37` has `0` valid burn px due to `100%` post-fire cloud!) · **`test`: `545`** (`2` events; **`426` with `valid_px>0`**, `119` `empty_valid`; `6,450` valid burnt px).
- **Similipal (`inference_only`):** **Zero pixel-level ground truth** (`1,029` S2 + `379` L8/9 + `2` MODIS patches).
- **Hardware / PyTorch Environment:** Apple Silicon macOS, Python **`3.14.4`**; `torch` was initially missing and is being installed into `.venv` (`torch 2.16.0`) to execute genuine CPU/MPS architecture tests.
