# CaBuAr Preprocessing Report (PyroTerra V2.5A)

**Output Directory:** `wildfire_v2/data/processed/cabuar/` (`pre_fire/`, `post_fire/`, `masks/`, `terrain/`, `metadata/`)  
**Pipeline Scripts:** `wildfire_v2/preprocessing/cabuar_pipeline.py`, `wildfire_v2/preprocessing/cabuar_recover_patch_coords.py`  
**Executed Notebook:** `wildfire_v2/notebooks/14_v25_cabuar_collection_preprocessing.ipynb`

## 1. Extraction & Radiometric Preprocessing

- **Source untouched:** Raw `512x512.hdf5` and `chabud_test.h5` remain unmodified read-only archives.
- **Canonical 9-band extraction:** Extracted `uint16` raw Sentinel-2 L2A reflectance (`×0.0001` physical scaling applied on load inside `cabuar_io.py`, never double-normalized).
- **Shape & alignment verification:** **`424 / 424`** paired samples share exact `(512, 512)` spatial dimensions between `pre_fire` and `post_fire`.
- **NoData & invalid masking:** All-zero rows or `65535` across any of the 9 canonical bands (plus non-finite values if floating-point) are flagged in `valid_mask`. Mean valid fraction across all `602` patches: **`96.11%`**.
- **Exact duplicate check:** `1` exact `post_b8a_md5` match found (deduplicated during train-only normalization).
- **Zero `NaN` / `Inf`:** Confirmed across all extracted tensors and masks.

## 2. Mask Preprocessing & Polarity Verification

- Observed mask values across ALL `602` patches: strictly binary `{0, 1}` (`uint16` in `512x512.hdf5`, `bool` in `chabud_test.h5`) — converted losslessly to `uint8` (`0=unburned`, `1=burned`) alongside `valid_mask`. Zero unexpected/ignore mask codes found.
- **Mean burned % of valid pixels:** **`10.69%`** (reflects upstream burned-only patch filtering).
- **Physical `dNBR` polarity check (`424` paired patches using `B8A` & `B12`):**
  - Inside `mask == 1` (burned): **`+0.3111`**
  - Inside `mask == 0` (unburned): **`+0.0443`**
  - Strongly confirms `1 == burned`, `0 == unburned` (no inversion).

## 3. Storage Breakdown

| Component | Size |
|---|---:|
| Raw (`512x512.hdf5`, `chabud_test.h5`, `metadata.parquet`) | `6.106 GiB` |
| Processed imagery + masks + metadata (incl. terrain) | `7.360 GiB` |
| Terrain & HydroBASINS subset (`600` patches + GeoJSON) | `2.306 GiB` |
| **Grand Total CaBuAr** | **`13.466 GiB`** |

**QA Figures:** `cabuar_optical_qa.png`, `cabuar_terrain_aligned_qa.png`, `cabuar_event_split_map.png`.
