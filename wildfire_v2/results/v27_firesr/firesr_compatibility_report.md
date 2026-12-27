# FireSR Compatibility Report (PyroTerra V2.7A)

Five-way technical comparison across all PyroTerra datasets (`FLOGA`, `CaBuAr`, `burn2scar`, `Wildfires-CEMS`, and `FireSR`).

## 1. Cross-Dataset Matrix

| Dimension | FLOGA V2 | CaBuAr (V2.5A) | burn2scar | Wildfires-CEMS (V2.6A) | FireSR (V2.7A) |
|---|---|---|---|---|---|
| **Region** | Greece / Aegean | California | Multi-region | Global CEMS | **Canada (`18` prov./terr.)** |
| **Events** | `46` | `318` | `300` | `171` EMSR | **`1,079` NBAC (>2,000 ha)** |
| **Years** | 2017–2021 | Multi-year | Multi-year | 2017–2023 | **2017–2023** |
| **S2 bands** | **9 canonical** | **9 canonical** (from 12) | **9 canonical** | **9 canonical** (from 12) | **3 ONLY (`B12, B08, B04`)!** |
| **Missing canonical bands** | None | None | None | None | **`7/9`: `B02,B03,B05,B06,B07,B8A,B11`** |
| **S2 dtype / scale** | `uint16 × 0.0001` | `uint16 × 0.0001` | `uint16 × 0.0001` | `float32 × 1.0` | **`float32 × 1.0`** |
| **S2 resolution** | `60 m` / `20 m` | `20 m` | `20 m` | `~10 m` | **`20 m`** |
| **CRS** | UTM (`32634/35`) | UTM (`32610/11`) | Local UTM | `EPSG:4326` | **Local UTM (`32607–32621`)** |
| **Temporal pairing** | Pre + Post | 424 Pre+Post / 178 Post | Post-only | Post-only | **Pre + Post** *(per README; `S2/pre` unverified due to 73.4 GB gate)* |
| **Burned-area label** | YES (`{0,1}`, `2`=ign.) | YES (`{0,1}`) | YES (scar-age codes) | YES (`DEL` `{0,1}`) | **YES (NBAC `{0,1}`)** |
| **Severity label** | NO | NO | NO *(scar-age≠sev)* | **YES (`GRA` `0–4`, 312 sc.)** | **NO** |
| **Cloud / QA mask** | SCL | Nodata | Raw codes | CloudSen12 (`0–3`) | **NONE** (`MODIS` has `536` NaN events!) |
| **Geographic overlap w/ others** | `72` pairs w/ CEMS (0 test) | `0` | — | `72` pairs w/ FLOGA (0 test) | **`0` with ALL 3 datasets!** |
| **Terrain / HydroBASINS L12** | `46/46` (`uint32`) | `600/602` (`int64`) | Not integrated | `431/431` (`int64`) | **Verified `2/2` samples (`int64`!)** |

## 2. Model Compatibility Classification (Unmodified V2.4 Architectures)

| Model | Classification | Scientific Reason |
|---|---|---|
| **1. MTU-Net (`floga` 18-ch or `burn2scar` 9-ch)** | **Not compatible** | Requires `9` or `18` canonical S2 bands (`B02..B07,B8A,B11,B12`). FireSR provides only `3` bands (`B12, B08, B04`); broad `B08` MUST NOT substitute for narrow `B8A`. Would require a separate 3-ch/6-ch architecture. |
| **2. Siamese U-Net (`9 + 9` ch)** | **Not compatible** | Requires `9` canonical channels per branch. FireSR lacks `7/9` bands, and `S2/pre` was not downloaded past the disk-space gate. |
| **3. WST-MTUNet (`9 + 9 + 5` ch + `HYBAS_ID`)** | **Not compatible** | Requires `9` canonical channels per temporal branch (missing `7/9`). However, Stage F proves **DEM + `int64` HydroBASINS L12 terrain alignment IS fully compatible** for a future 3-band terrain-aware model! |

## 3. Verdict

**Keep FireSR as an audited, documented external benchmark/dataset pointer — do NOT merge it into PyroTerra's canonical 9-band V2.4 training pool** (and do NOT download the full `73.417 GB` archive onto a `100 GiB`-free machine). It is strongest as a future **separate 3-band `(B12, B08, B04)` + MODIS super-resolution / Canadian generalization track** on high-storage infrastructure.
