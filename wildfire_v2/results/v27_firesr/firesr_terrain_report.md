# FireSR Terrain & HydroBASINS L12 Report (PyroTerra V2.7A)

**DEM Source:** `COPERNICUS/DEM/GLO30_2024_1` (`30.0 m` native, EGM2008)  
**Watershed Source:** `WWF/HydroSHEDS/v1/Basins/hybas_12` (HydroBASINS Level 12)  
**Scope:** End-to-end validation on the **`2` verified real sample events** (`CA_2017_AB_204`, `CA_2017_AB_2418`) extracted from the `200 MiB` Zenodo prefix. (Full `1,079`-event terrain generation is deferred until the full `73.417 GB` archive is hosted on sufficient storage.)

## 1. Verified Alignment Results (`2 / 2` Samples, `0` Failures)

| Event ID | Local UTM CRS | Shape (`20 m`) | DEM Valid | Elev Range (m) | Max Slope (°) | Aspect ∈ `[-1, 1]` | WS Valid | Basins | `HYBAS_ID` Range (`int64`) |
|---|---|---|---:|---|---:|:---:|---:|---:|---|
| `CA_2017_AB_204` | `EPSG:32611` | `(905, 1604)` | **`100.0%`** | `[611.60, 733.88]` | `14.04°` | **Yes** | **`100.0%`** | `14` | `8120291340–8120450440` |
| `CA_2017_AB_2418` | `EPSG:32611` | `(1274, 1271)` | **`100.0%`** | `[1271.59, 2924.11]` | `75.21°` | **Yes** | **`100.0%`** | `13` | `7120293290–7120970200` |

## 2. Critical `uint32` Overflow Catch (Already Prevented!)

Canadian `HYBAS_ID`s span **both** North America (`712xxxxxxx`) and Arctic (`812xxxxxxx`) basin prefixes — **both exceed `uint32` max (`4,294,967,295`)!** Storing them losslessly as **native categorical `int64` GeoTIFFs** (never normalized or cast to float) prevents silent ID corruption.

## 3. Resampling & Projection Guarantees

- Horn 1981 `3×3` slope, aspect (`sin`/`cos`), and masked `990 m` TPI computed natively in each sample's local metric UTM CRS (`EPSG:32611`) with a `1,200 m` buffer.
- Continuous 5-band terrain bilinear-resampled to the exact `20.0 m` FireSR grid (physical terrain resolution remains `30 m` native).
- HydroBASINS L12 rasterized losslessly as categorical `int64` (`nodata = 0`) + binary `watershed_valid_mask` (`uint8`).
- Full terrain normalization config is **not** generated from 2 Alberta samples (would not represent all 18 Canadian provinces/territories).
- Disk used: **`46 MB`** processed terrain (`41 MB` raw verified samples).
