# FireSR Dataset Audit Report (PyroTerra V2.7A)

**Dataset:** *FireSR: A Dataset for Super-Resolution and Segmentation of Burned Areas*  
**Official Source (Zenodo):** https://zenodo.org/records/13384289 (`DOI: 10.5281/zenodo.13384289`)  
**Creator:** Eric Brune, KTH Royal Institute of Technology (`ORCID: 0009-0008-4049-9439`, `2024-08-28`)  
**Licence:** **CC-BY-4.0**  
**Associated Research:** Brune & Ban (KTH), *FireSR-DDPM* / *"Daily High-Resolution Wildfire Monitoring Using Context-Aware Multi-Task Diffusion Models"* (see DiVA portal / ESA proceedings).

## 1. Archive & Storage Reality

| Field | Verified Value |
|---|---|
| Single monolithic archive | `FireSR.tar.gz` (`Files = 1` on Zenodo) |
| Exact compressed size | **`73,417,288,782 bytes` (`73.417 GB` / `68.375 GiB`)** |
| Official MD5 checksum | `md5:8f03c00e661cbf1d47e0a496fdca2558` |
| HTTP Range support | **YES** (`206 Partial Content` verified, though `.tar.gz` is sequential gzip) |
| Measured Zenodo download speed | ~`1.2 MiB/s` (~`17+ hours` for full archive) |
| Available local disk space | **`100 GiB`** (insufficient for `68.4 GiB` archive + `~85–120+ GiB` extracted) |

*Verification method:* Stream-peeked the first `200 MiB` (`bytes=0-209715199`) of `FireSR.tar.gz`, directly reading `FireSR/README.md`, **all `1,079` `mask/pre`, `1,079` `mask/post`, and `1,079` `MODIS` GeoTIFFs**, plus the first **`9` complete `S2/post` GeoTIFFs** (saving `2` complete inspection tuples, `~38 MB`, under `wildfire_v2/data/raw/firesr/verified_samples/`).

## 2. Verified Event Scale & Multi-Sensor Specs

- **Unique wildfire events:** **`1,079`** Canadian wildfires (`2017–2023`, >2,000 ha, NBAC polygons).
- **Exact 1:1 filename match (`mask/pre == mask/post == MODIS`):** **`1,079 / 1,079` (`100%`)**.
- **Estimated total burned area (`mask/post`):** **`24,061,112.1 ha`** (`20×20 m` = `0.04 ha/px`).
- **Geographic span:** **`lon ∈ [-141.1714, -55.3336]`**, **`lat ∈ [43.5246, 68.6838]`** (`18` province/territory/Parks Canada codes; **`15` UTM zones `EPSG:32607–32621`**).
- **Temporal distribution:** `2017: 164`, `2018: 139`, `2019: 62`, `2020: 8`, `2021: 222`, `2022: 111`, `2023: 373`.
- **Burned fraction (`mask/post`):** mean **`16.90%`**, median **`19.13%`**, range `[2.96%, 46.27%]`.

| Layer | Resolution | Bands / Format | Verified Status |
|---|---|---|---|
| `S2/post` | **`20.0 m`** | **3 bands: `(B12, B8, B4)`**, `float32` unit reflectance (`× 1.0`), `nodata=None` | Directly verified on `9` files (`0` NaN, `0` zero px). |
| `S2/pre` | `20.0 m` | 3 bands: `(B12, B8, B4)` *(per official `README.md`)* | **NOT reached** in `200 MiB` prefix (archive order puts `S2/post` before `S2/pre`); unverified at pixel level because full `73.4 GB` exceeds free disk. |
| `mask/post` | `20.0 m` | 1 ch, `uint8` `{0, 1}`, NBAC burned area | **All `1,079/1,079` verified** (`0` non-binary, `0` shape mismatches). |
| `mask/pre` | `20.0 m` | 1 ch, `uint8` `{0, 1}`, prior-year NBAC | **All `1,079/1,079` verified** (`0` non-binary). |
| `MODIS` | **`250.0 m`** | 3 bands: `(B7, B2, B1)`, `float32` *(B7 native 500 m resampled to 250 m!)* | **All `1,079/1,079` verified**; **`536` events (`49.7%`) contain `NaN`s (`92,383` px total)!** |
| `LULC` | `10 m` | 1 ch, ESRI 9-class (`1,2,4,5,7,8,9,10,11`) *(per `README.md`)* | **NOT reached** in `200 MiB` prefix. |
| `Daymet` | `1,000 m` | 7 ch (`dayl, prcp, srad, swe, tmax, tmin, vp`) *(per `README.md`)* | **NOT reached** in `200 MiB` prefix. |

## 3. Label Taxonomy & Missing Information

1. **Direct reference labels:** Binary NBAC burned-area masks (`mask/post`, prior-year `mask/pre`). **NO burn-severity labels exist.** **NO post-fire vegetation recovery labels exist.**
2. **Calculated indicators (NOT GT):** Only `B12, B08, B04` exist — narrow-NIR `NBR` (`B8A` vs `B12`) cannot be computed (only broad-NIR `B08` `NBR` proxy or `NDVI`).
3. **External context layers:** ESRI 10 m LULC, Daymet V4 1 km weather, plus Copernicus DEM GLO-30 & HydroBASINS L12 (prepared in Stage F for the 2 verified sample events).
4. **Unavailable in Zenodo release:** Official train/val/test split file, per-scene acquisition date sidecars, cloud masks (`SCL`/`CM`), and `7` of `9` canonical Sentinel-2 bands (`B02, B03, B05, B06, B07, B8A, B11`).
