# Phase 2C — Burn-Severity Reference & Multi-Temporal Vegetation Data Assessment

**Date:** 2026-12-29  
**Study Area:** Similipal Forest, Odisha, India (`2021` & `2023` fire seasons)

---

## Part A — Burn-Severity Reference Data (CBI / GeoCBI)

### 1. Investigation Summary

| Source Type | Availability for Similipal 2021 / 2023 | Scientific Findings |
|---|---|---|
| **Public open-access field CBI / GeoCBI databases** (USGS Burn Severity Portal, Earth Lab) | **UNAVAILABLE** for India/Similipal | Open CBI/GeoCBI archives overwhelmingly cover North America (conifer/chaparral ecosystems), NOT tropical dry deciduous *Shorea robusta* (Sal) forests. |
| **Peer-reviewed Similipal studies** (e.g., Guria et al. 2024 *RSASE*, Guria et al. 2025 *ESPR*) | Papers exist; **open raw CBI plot CSVs NOT published** | Published Similipal studies rely primarily on GEE Sentinel-2 `dNBR`/NBR thresholds, FIRMS/historical fire points, and ML susceptibility zonation — **not** broad open field-CBI matrices. |
| **Indian institutional/agency datasets** (FSI, NRSC, Odisha Forest Dept.) | **No open downloadable CBI plots** | Field damage assessments are generally internal project records, not public raster/CSV benchmarks. |
| **High-resolution commercial post-fire imagery** (PlanetScope `3 m`, Maxar/Airbus) | Requires external/academic license (e.g., Planet Education/Research) | **NICFI PlanetScope** tropical basemaps (`4.77 m` monthly, `2020–2025`, note program changes — verify current access) may provide visual corroboration of canopy scorching, **not** calibrated understory CBI. |
| **Wildfires-CEMS (`DEL`/`GRA`)** *(local for Europe)* | **NOT applicable to Similipal** | `0` Similipal activations; furthermore rapid damage grading (`GRA`) is a visual proxy, not field CBI. |

### 2. Critical Ecological Difference (California vs. Similipal)
- Similipal is dominated by **tropical moist/dry deciduous Sal (*Shorea robusta*)** where fires are predominantly **dry-season surface litter fires** (Feb–Apr), often occurring alongside **natural pre-monsoon leaf senescence/leaf-drop**!
- Consequence: Standard USGS `dNBR` breakpoints (`0.10 / 0.27 / 0.44 / 0.66`, calibrated in Western US forests) can **confuse seasonal leaf-drop with Low severity** (`dNBR +0.10 to +0.27`), and thick fire-resistant Sal bark means high litter `dNBR` does not automatically imply high canopy mortality.

### 3. Honest Alternative Methodology (Since Field CBI Is Unavailable)
1. **Strictly label outputs as** *“Spectral Surface-Change Classes (USGS-style dNBR reference breakpoints — NOT field-validated ecological severity).”*
2. **Phenology-adjusted baseline:** Add **control unburned forest pixels** (matched by forest type/elevation outside `VIIRS`/burned scars) to compute **dNBR offset / relative ΔdNBR** separating dry-season leaf-drop from actual fire change!
3. **Cross-sensor spectral consistency:** Use the verified **`S2` vs `L8/9` (`r = 0.9788` in 2023!)** and `S2` vs `MODIS` `500 m` comparisons to prove radiometric/index robustness (while explicitly stating *inter-sensor agreement ≠ ecological accuracy*).
4. **Future field validation target:** Coordinate `30–60` `30 m` circular modified CBI/GeoCBI plots stratified across `dNBR` bins in a single post-fire window (within `2–6` weeks post-fire) to calibrate local Similipal breakpoints. **Never invent or convert `dNBR` classes into CBI scores.**

---

## Part B — Multi-Temporal Vegetation Monitoring (`4–8+` Dates per Season)

**Current local limitation:** Only **`2` dates** per sensor per fire season (`pre` + `early post`), preventing recovery trajectory analysis, fire-progression tracking, or phenology separation.

### 1. Verified Candidate GEE Scene Availability (`results/phase3_gee_scene_manifest.csv`)

We already cataloged **563 GEE scenes** across 2021/2023/2024:
- **`similipal_2021`:** `43` low-cloud (`≤ 20%`) **Sentinel-2 L2A** dates (`2021-01-02..2021-05-17`) + `15` low-cloud **Landsat 8** dates.
- **`similipal_2023`:** `39` low-cloud (`≤ 20%`) **Sentinel-2 L2A** dates (`2023-01-04..2023-05-09`) + `21` low-cloud **Landsat 8/9** dates.

### 2. Recommended `8`-Date Per-Season Sentinel-2 Time-Series Selection (Zero Extra Search Needed!)

All dates below have **`≤ 3.7%` mean scene cloud cover** and **`4` full tiles** (unless noted), verified directly from `phase3_gee_scene_manifest.csv`:

#### **Similipal 2021 (`8` Recommended S2 L2A Dates)**
| # | Date | Stage | Tiles | Mean Cloud | Status |
|---:|---|---|---:|---:|---|
| 1 | `2021-01-17` | Early Pre-fire (greenness baseline) | 4 | `0.3%` | *To export* |
| 2 | `2021-02-01` | Immediate Pre-fire | 4 | `0.1%` | *To export* |
| 3 | `2021-02-06` | Fire Onset Boundary | 4 | `0.0%` | **LOCAL (`s2_pre_sr_20m.tif`)** |
| 4 | `2021-02-21` | Early Active Fire | 4 | `0.2%` | *To export* |
| 5 | `2021-03-03` | Peak Active Fire | 4 | `0.0%` | *To export* |
| 6 | `2021-03-28` | Early Post-fire (`+15 d` post-GlobFire) | 4 | `0.1%` | **LOCAL (`s2_post_sr_20m.tif`)** |
| 7 | `2021-04-17` | Mid Post-fire (`+35 d`) | 4 | `0.0%` | *To export* |
| 8 | `2021-05-12` | Late Pre-monsoon Post-fire (`+60 d`) | 4 | `0.1%` | *To export* |

*Optional Landsat 8 cross-check dates (`2021`):* `2021-01-17` (`1.5%`), `2021-02-02` (**local, fix `45%` swath gap!**), `2021-03-06` (`0.0%`), `2021-03-22` (**local**), `2021-04-07` (`0.0%`), `2021-05-09` (`9.0%`).

#### **Similipal 2023 (`8` Recommended S2 L2A Dates)**
| # | Date | Stage | Tiles | Mean Cloud | Status |
|---:|---|---|---:|---:|---|
| 1 | `2023-01-12` | Early Pre-fire | 4 | `2.2%` | *To export* |
| 2 | `2023-01-27` | Immediate Pre-fire | 4 | `0.0%` | **LOCAL (`s2_pre_sr_20m.tif`)** |
| 3 | `2023-02-11` | Late Pre-fire (leaf-drop check!) | 4 | `0.0%` | *To export* |
| 4 | `2023-02-21` | Early Active Fire | 4 | `0.0%` | *To export* |
| 5 | `2023-03-03` | Peak Active Fire | 4 | `0.0%` | *To export* |
| 6 | `2023-03-13` | Early Post-fire | 4 | `0.2%` | **LOCAL (`s2_post_sr_20m.tif`)** |
| 7 | `2023-04-12` | Mid Post-fire (`+30 d`) | 4 | `0.0%` | *To export* |
| 8 | `2023-05-07` | Late Pre-monsoon Post-fire (`+55 d`) | 5 | `0.8%` | *To export* |

*Optional Landsat 8/9 cross-check dates (`2023`):* `2023-01-23/24` (**local**), `2023-02-08` (`0.0%`), `2023-02-24` (`0.0%`), `2023-03-12/13` (**local**), `2023-04-13` (`0.0%`), `2023-05-07` (`0.1%`).

### 3. Extended Recovery Monitoring & Storage Estimate (Before Downloading!)
- **Recommended extra post-fire anchor:** `1` post-monsoon (`Nov–Dec`) scene (`2021` & `2023`) + `1` next-year peak-green/dry baseline (keep **strictly separate** by fire season — never merge 2021 & 2023 into one recovery curve!).
- **MODIS `MOD13Q1`/`MYD13Q1` (`250 m`, 16-day NDVI/EVI) or `MOD09A1` (`500 m`, 8-day SR):** Useful continuous phenology background to separate dry-season deciduous senescence from fire dips.
- **Storage estimate (NOT downloaded yet!):** Each full-tile `4275×4500` `10`-band LZW `uint16` S2 GeoTIFF is `~255 MB` (`~1.5 GB` per season for `6` new dates = **`~3.0 GB` total** for both 2021 & 2023 full tiles; or only **`~0.5 GB` total** if clipped to the `1660×1667` Similipal core window!). Always confirm storage before exporting.
- **Ecological caveat:** Post-monsoon `NDVI` rebound reflects **herbaceous/grass/leaf-flush greenness**, **NOT** complete woody canopy or biodiversity recovery.
