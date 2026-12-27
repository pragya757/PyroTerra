# Wildfires-CEMS Compatibility Report (PyroTerra V2.6A)

Cross-dataset technical and scientific comparison across all four PyroTerra datasets (`FLOGA`, `CaBuAr`, `burn2scar`, and `Wildfires-CEMS`).

## 1. Comprehensive Dataset Comparison Matrix

| Dimension | FLOGA V2 (V2.2/V2.3) | CaBuAr (V2.5A) | burn2scar (Phase 5B) | Wildfires-CEMS (V2.6A) |
|---|---|---|---|---|
| **Region** | Greece / Aegean / W. Turkey | California, USA | Multi-region (official split) | Global CEMS (mostly Europe; `lon [-100.5, 153.5]`) |
| **Years** | 2017–2021 | Multi-year (CAL FIRE) | Multi-year | 2017–2023 |
| **Unique events** | `46` (`34 / 10 / 2 locked`) | `318` (`246 / 52 / 20`) | `300` (`180 / 60 / 60`) | `171` EMSR (`129 / 15 / 27`) |
| **Scenes / patches** | `46` full event tiles | `602` (`424` paired, `178` post-only) | `597` patches (`256×256`) | `433` scenes (`431` usable) |
| **Sensor & product** | Sentinel-2 L2A | Sentinel-2 L2A | Sentinel-2 L1C | Sentinel-2 L2A |
| **Native/stored bands** | 9 canonical (10/11 in raw) | 12 bands (`B01..B12` w/ `B8A`) | 9 canonical | 12 bands (`B01..B12` w/ `B8A`) |
| **Pixel dtype & scale** | `uint16 × 0.0001` | `uint16 × 0.0001` | `uint16 × 0.0001` | **`float32` unit reflectance (`× 1.0`)** |
| **Spatial resolution** | `60 m` (39) & `20 m` (7) | `20 m` | `20 m` | **`~10.0 m`** (resampled by SentinelHub) |
| **Stored CRS** | UTM (`EPSG:32634/32635`) | UTM (`EPSG:32610/32611`) | Local UTM | **`EPSG:4326`** (geographic degrees) |
| **Patch / scene shape** | Variable large tiles | Fixed `512×512` | Fixed `256×256` | Variable `H∈[517,2085]`, `W∈[515,2045]` |
| **Temporal pairing** | **YES — Pre + Post** | **PARTIAL — 424 Pre + Post**, 178 Post-only | **Post-fire ONLY** | **Post-fire ONLY (0 pre-fire)** |
| **Binary burned mask** | YES (`{0,1}`, `2`=ignore) | YES (`{0,1}`) | YES (`burn` derived from codes) | YES (`DEL` `{0,1}`, `2` scenes w/ `255`) |
| **Burn severity label** | **NO** | **NO** | **NO** *(scar-age ≠ severity!)* | **YES — `GRA` (`0–4`) on `312/433` scenes!** |
| **Scar-age label** | NO | NO | YES (`{0,2,3,7}` → 4 classes) | NO |
| **Recovery labels** | NO | NO | NO | NO |
| **Cloud / QA mask** | SCL (`0,1,3,8,9,10` excl.) | All-zero / `65535` nodata | Raw cloud/shadow codes | CloudSen12 `CM` (`0..3`; `1,2,3` excl.) |
| **DEM + HydroBASINS L12** | YES (`46/46`, `uint32`) | YES (`600/602`, `int64`) | Not integrated | YES (V2.6A Stage F, `int64`) |

## 2. Spectral Normalization Comparison (Train-Only, Canonical 9 Bands)

| Band | FLOGA V2 (Pre+Post, L2A) | CaBuAr (Pre+Post, L2A) | burn2scar (Post, L1C) | Wildfires-CEMS (Post, L2A) |
|---|---:|---:|---:|---:|
| `B02` | `0.1664 ± 0.0482` | `0.0654 ± 0.0655` | `0.1053 ± 0.0453` | `0.0493 ± 0.0328` |
| `B03` | `0.1941 ± 0.0544` | `0.0885 ± 0.0689` | `0.0959 ± 0.0479` | `0.0716 ± 0.0415` |
| `B04` | `0.2090 ± 0.0733` | `0.1067 ± 0.0805` | `0.0880 ± 0.0614` | `0.0874 ± 0.0620` |
| `B05` | `0.2531 ± 0.0730` | `0.1360 ± 0.0812` | `0.1175 ± 0.0595` | `0.1196 ± 0.0630` |
| `B06` | `0.3291 ± 0.0792` | `0.1848 ± 0.0803` | `0.1996 ± 0.0804` | `0.1807 ± 0.0723` |
| `B07` | `0.3590 ± 0.0899` | `0.2059 ± 0.0853` | `0.2344 ± 0.0957` | `0.2068 ± 0.0835` |
| `B8A` | `0.3840 ± 0.0962` | `0.2259 ± 0.0889` | `0.2633 ± 0.1052` | `0.2308 ± 0.0909` |
| `B11` | `0.3561 ± 0.1050` | `0.2339 ± 0.1108` | `0.1978 ± 0.0821` | `0.2187 ± 0.1002` |
| `B12` | `0.2748 ± 0.0873` | `0.1718 ± 0.0958` | `0.1177 ± 0.0635` | `0.1560 ± 0.0848` |

*Key insight:* Wildfires-CEMS reflectance statistics sit very close to CaBuAr L2A and substantially darker than Mediterranean summer FLOGA V2 (which contains bright dry soil/atmospheric-baseline differences and `60 m` scenes). **Dataset-specific train-only normalization MUST be kept separate** — do not reuse FLOGA or burn2scar normalization statistics for Wildfires-CEMS!

## 3. Critical Scientific Distinctions

1. **`DEL` ≠ burn severity:** `DEL` is binary burned/unburned delineation only, comparable to FLOGA and CaBuAr masks.
2. **`GRA` (`0–4`) IS genuine Copernicus EMS damage grading**, making Wildfires-CEMS the **only** dataset in PyroTerra with direct reference severity grading labels. (Note: `GRA` reflects rapid post-fire visual/spectral mapping, not field-measured CBI plots.)
3. **`burn2scar` scar-age ≠ `GRA` burn severity:** Never merge or equate `burn2scar` classes `{1: fresh, 2: old, 3: older}` with `GRA` `{1..4}` damage levels.
4. **Resolution honesty:** Wildfires-CEMS `S2L2A` is stored at `~10 m` via SentinelHub resampling, whereas native `B05/B06/B07/B8A/B11/B12` remain `20 m` Sentinel-2 bands and `COPERNICUS/DEM/GLO30` remains `30 m` native. Resampling onto `10 m` grids does **not** increase native physical resolution.
