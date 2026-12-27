# PyroTerra V2.8 — Cross-Dataset Scientific Audit Report

**Audit Date:** 2026-12-23  
**Scope:** Complete read-only audit of all **5** PyroTerra wildfire datasets (`FLOGA`, `CaBuAr`, `Wildfires-CEMS`, `FireSR`, `burn2scar`) and all **3** unmodified V2.4 architectures (`MTUNet`, `SiameseUNet`, `WSTMTUNet`).  
**Companion Matrices:** `dataset_capability_matrix.csv`, `model_dataset_compatibility_matrix.csv`.

## 1. Executive Summary

| Dataset | Role in PyroTerra | Events / Samples | S2 Product & Bands | Resolution / CRS | Temporal Pairing | Direct Labels | Terrain & HydroBASINS L12 | Canonical V2.4 Ready? |
|---|---|---|---|---|---|---|---|---|
| **FLOGA V2** | Primary **Track A** benchmark | `46` events (`34/10/2 locked`) | L2A `uint16 × 1e-4`, **9 canonical** | `60 m` (39) / `20 m` (7), UTM `32634/35` | **YES** (pre + post) | Binary `{0,1}` (`2`=ignore) | `46/46` (`uint32`) | **ALL 3 models** |
| **CaBuAr** | Primary **Track A** cross-region benchmark | `318` events (`602` patches; **`424` paired**) | L2A `uint16 × 1e-4`, **9 canonical** (of 12) | `20 m`, UTM `32610/11` | **PARTIAL** (`424` paired, `178` post-only) | Binary `{0,1}` | `600/602` (`int64`) | **ALL 3 models** (`422` for WST) |
| **Wildfires-CEMS** | **Track B** post-fire + damage grading | `171` EMSR (`431` usable / `433` scenes) | L2A `float32 × 1.0`, **9 canonical** (of 12) | `~10 m`, `EPSG:4326` | **NO** (post-only) | **`DEL` `{0,1}` + `GRA` `{0–4}` (`312/433`)** | `431/431` (`int64`) | `MTUNet` 9-ch burn-only ONLY |
| **FireSR** | **Track C** future 3-ch / SR benchmark | `1,079` NBAC (`2` samples locally) | L2A? `float32 × 1.0`, **3 bands `(B12,B08,B04)`** | `20 m` + MODIS `250 m`, UTM `32607–21` | Pre + post *(per README; `S2/pre` unverified)* | Binary NBAC `{0,1}` | `2/2` samples (`int64`) | **NONE** (missing `7/9` bands) |
| **burn2scar** | **Track B** post-fire scar-age | `300` fires (`597` Phase 5B tiles) | L1C TOA `uint16 × 1e-4`, **9 canonical** (of 13) | `10 m` (upsampled 20/60 m), UTM | **NO** (2-pass post-fire: `5–60 d`, `120–300 d`) | Binary + **4-class scar-age** (`{0,2,3,7}`) | **NO** | `MTUNet` 9-ch burn + age ONLY |

## 2. Per-Dataset Source, Licence & Technical Provenance

1. **FLOGA** (`orion-ai-lab/FLOGA-GeoTIFFs`, MIT/CC-BY-4.0; Greece/Aegean `2017–2021`): `46` event tiles, `SCL` cloud/shadow exclusion `(0,1,3,8,9,10)` + sea mask + `label==2` exclusion. Train-only norm stats: `floga_v2_train_norm_stats.json` (`31` unique scene pairs, `60,702,265` px, `uses_val_or_test_pixels=False`), `floga_v23_terrain_norm_stats.json` (`21` unique grids, `91,635,564` land px).
2. **CaBuAr** (`DarthReca/california_burned_areas`, DOI `10.1109/MGRS.2023.3292467`, California): `602` patches / `318` events (`246 train / 52 val / 20 test`). **Upstream HDF5 suffix renumbering bug resolved** via GEE `B12` template matching (`600/602` verified, `median r=0.9974`). Train-only norm stats: `cabuar_train_norm_stats.json` (`187,358,501` px), `cabuar_terrain_norm_stats.json` (`hybas_id_normalized=False`).
3. **Wildfires-CEMS** (`links-ads/wildfires-cems`, `CC-BY-4.0`, Arnaudo et al. ECML PKDD 2023; global CEMS `2017–2023`, `lon [-100.54, 153.47]`, `lat [-51.37, 67.88]`): `433` scenes (`431` usable; `2` excluded for `DEL=255`). CloudSen12 `CM` (`0–3`, default exclude `1,2,3`). Train-only norm stats: `wildfires_cems_train_norm_stats.json` (`470,362,296` px, `reflectance_scale_factor=1.0`), `wildfires_cems_terrain_norm_stats.json` (`464,782,539` land px).
4. **FireSR** (`Zenodo 13384289`, `DOI: 10.5281/zenodo.13384289`, `CC-BY-4.0`, Eric Brune / KTH, `2024-08-28`; Canada `2017–2023`, >2,000 ha NBAC): Full `73.417 GB` (`68.375 GiB`) monolithic `.tar.gz` **intentionally NOT downloaded** (exceeds `100 GiB` free disk). `200 MiB` prefix audit verified all `1,079` `mask/pre` + `mask/post` + `MODIS` (`536` events with `NaN`s!) + `9` `S2/post` samples. **No cloud mask, no official split file, no norm config generated.**
5. **burn2scar** (`neet1797/burn2scar`, v5.0 `doi:10.5281/zenodo.24397115`, `CC-BY-4.0`; IT/ES/FR/EL `2020–2026`): Phase 5B subset holds **`300` fires / `597` tiles** (`180 train / 60 val / 60 test`, `8` UTM zones, `10 m` grid with `20/60 m` bands bicubic-upsampled, `L1C TOA` reflectance — **different radiometric level from L2A BOA!**). Train-only norm stats in `datasets/phase5_patches/norm_stats.json` (`burn2scar_s2_l1c_9band`).

## 3. Key Radiometric & Quality Findings

- **Never mix normalization configs or radiometric levels:**
  - `burn2scar` is **`L1C TOA`** (atmospherically uncorrected).
  - `FLOGA`, `CaBuAr`, `Wildfires-CEMS` are **`L2A BOA`** (note `FLOGA` reflectance means are roughly `2×` brighter in visible bands than `CaBuAr`/`Wildfires-CEMS` due to summer Mediterranean dry surfaces & processing-baseline differences).
  - `Wildfires-CEMS` & `FireSR` store **`float32` unit reflectance (`× 1.0`)**; the other three store **`uint16 × 0.0001`**.
- **Independent severity reference data:** Available **ONLY** as Copernicus EMS Rapid Mapping **`GRA` (`0–4`)** in `Wildfires-CEMS` (`312/433` scenes; **`99/99 test`**) — still rapid satellite-mapped grading, **not** field-measured CBI plots!
- **Independent vegetation recovery reference data:** **NOT AVAILABLE in ANY of the 5 datasets.**
