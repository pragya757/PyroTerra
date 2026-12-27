# Wildfires-CEMS Dataset Audit Report (PyroTerra V2.6A)

**Dataset:** `links-ads/wildfires-cems` (Copernicus EMS Rapid Mapping Wildfire Dataset, 2017–2023)  
**Audit Date:** 2026-12-23  
**Mode:** Direct file inspection of all `433` extracted scenes (`3,343` GeoTIFFs, `433` JSON sidecars).

## 1. Provenance, Source & Licence

| Field | Verified Value |
|---|---|
| Official Hugging Face repository | https://huggingface.co/datasets/links-ads/wildfires-cems |
| Baseline code repository | https://github.com/links-ads/burned-area-seg (MIT) |
| Dataset creation repository | https://github.com/MatteoM95/CEMS-Wildfire-Dataset |
| Primary paper | Arnaudo, Barco, Merlo & Rossi (2023), *"Robust Burned Area Delineation through Multitask Learning"*, ECML PKDD MACLEAN Workshop 2023 |
| Funding acknowledgement | OVERWATCH project (Horizon Europe G.A. 101082320, EUSPA) |
| Dataset licence | **CC-BY-4.0** (attribution to Copernicus EMS © EU and `links-ads/wildfires-cems`) |
| Satellite source | Sentinel-2 L2A downloaded via SentinelHub Process API (`maxCloudCoverage: 10`, `mosaickingOrder: "leastCC"`) |
| Label source | Rasterized Copernicus EMS Rapid Mapping (`DEL` delineation and `GRA` grading polygons) |

## 2. Verified Dataset Scale & Structure

- **Total scenes:** **`433`** (`431` usable for post-fire-only supervised delineation; `2` excluded for non-binary `DEL` containing value `255`).
- **Distinct wildfire activations (`EMSR_id`):** **`171`** (`129 train`, `15 val`, `27 test`).
- **Distinct Areas of Interest (`AOI_id`):** **`246`** (`176 train`, `22 val`, `48 test`).
- **Acquisition years:** **`2017–2023`** (`2017: 96`, `2018: 24`, `2019: 48`, `2020: 21`, `2021: 98`, `2022: 86`, `2023: 60`).
- **Geographic span:** **`lon ∈ [-100.5435, 153.4716]`**, **`lat ∈ [-51.3698, 67.8810]`**.  
  *Documentation discrepancy caught:* Although the HF README emphasizes "European soil", actual CEMS Rapid Mapping activations include international sites (e.g., North/South America, Oceania, Caucasus).
- **Raster geometry:** Variable scene dimensions — `H ∈ [517, 2085]` (median `1,222`), `W ∈ [515, 2045]` (median `1,329`).
- **CRS & resolution:** `EPSG:4326` on **`433/433`** scenes; median ground sampling distance **`10.000 m × 10.019 m`**.
- **Pre-fire imagery:** **NONE (0/433 scenes).** Post-fire Sentinel-2 L2A imagery only.
- **Post-fire recovery time series / recovery labels:** **NONE (0/433 scenes).**

## 3. Verified Layer Availability & Documentation Discrepancies

| Suffix | Scenes | Dtype / Values | Source Type | Notes / Discrepancies vs. HF README |
|---|---:|---|---|---|
| `S2L2A.tif` | `433 / 433` | `float32`, 12 bands, unit reflectance (`~0.0–1.0+`) | Directly observed | **HF README discrepancy:** states `reflectance/10k`; actual `evalscript` uses `sampleType: "FLOAT32"` unit reflectance (do **NOT** multiply by `0.0001`). |
| `S2L2A.json` | `433 / 433` | JSON sidecar | Metadata | Contains exact SentinelHub evalscript, acquisition date, bbox, `maxCloudCoverage`. |
| `DEL.tif` | `433 / 433` | `uint8`, `{0, 1}` (`2` train scenes also contain `255`) | Direct CEMS label | Binary burned-area delineation (NOT burn severity). `0`: unburned (`619,067,439 px`), `1`: burned (`137,394,394 px`), `255`: invalid (`72,354 px` across 2 scenes). |
| `GRA.tif` | **`312 / 433`** (`72.1%`) | `uint8`, `{0, 1, 2, 3, 4}` | Direct CEMS label | Copernicus EMS damage grading: `0` No visible damage (`381,541,492 px`), `1` Negligible–slight (`3,800,595 px`), `2` Moderate (`24,108,167 px`), `3` High (`48,395,008 px`), `4` Destroyed (`12,742,919 px`). **`0` mismatch pixels vs. `DEL` across all 312 scenes.** |
| `CM.tif` | `433 / 433` | `uint8`, `{0, 1, 2, 3}` | Model-derived (CloudSen12) | **HF README discrepancy:** states `0 or 1`; actual files contain all 4 CloudSen12 classes: `0` Clear (`752,172,532 px`, `99.55%`), `1` Thick cloud (`1,579,394 px`), `2` Light cloud/smoke (`1,825,220 px`), `3` Shadow (`957,041 px`). |
| `ESA_LC.tif` | `433 / 433` | `uint8`, remapped `{0..8, 255}` | Auxiliary land cover (WorldCover 2020) | Uses remapped labels (`0`=Trees, `1`=Shrubland, ..., `7`=Water, `8`=Wetland, `255`=NoData), NOT raw WorldCover codes (`10, 20, ..., 80`). |
| `Annual9_LC.tif` / `Esri10_LC.tif` | `433 / 433` | `uint8` | Auxiliary land cover (ESRI) | Present on disk; not used as supervised wildfire targets. |

## 4. Scientific Label Taxonomy (Strict Separation)

1. **Directly provided reference labels:** `DEL` (binary burned-area delineation, `431` clean scenes) and `GRA` (Copernicus EMS 5-level damage grading, `312` scenes — **`99/99 test`, `35/53 val`, `178/281 train`**).
2. **Calculated indicators from satellite imagery (NOT ground truth):** Post-fire `NBR = (B8A - B12) / (B8A + B12)` and `NDVI = (B08 - B04) / (B08 + B04)`. Monotonic agreement with labels verifies polarity and physical plausibility:
   - `DEL=0`: `NBR = +0.25808`, `NDVI = +0.45632` | `DEL=1`: `NBR = -0.12038`, `NDVI = +0.26079`.
   - `GRA=0`: `NBR = +0.21621` → `GRA=1`: `-0.06064` → `GRA=2`: `-0.09267` → `GRA=3`: `-0.22316` → `GRA=4`: `-0.26153`.
3. **Model-derived / external auxiliary products:** `CM` (CloudSen12), `ESA_LC` / `Annual9_LC` / `Esri10_LC`, and Stage F terrain/watershed layers (Copernicus DEM GLO-30 + HydroBASINS L12).
4. **Unavailable in Wildfires-CEMS:** Pre-fire Sentinel-2 imagery, bi-temporal `dNBR`, post-fire recovery time series, recovery labels, and Indian forest ground truth.
