# CaBuAr Dataset Audit Report (Stage 1 — Read-Only)

**Primary Source:** `https://huggingface.co/datasets/DarthReca/california_burned_areas`  
**Mirror Inspected:** `https://huggingface.co/datasets/9334hq/california_burned_areas` (identical 45-file payload, `103.578 GB`)  
**Reference Implementation:** `torchgeo/datasets/cabuar.py` (MIT)  
**Paper:** Rege Cambrin, D., Colomba, L., & Garza, P. (2023), *IEEE GRSM*, `doi:10.1109/MGRS.2023.3292467`

---

## 1. Repository & Variant Inventory (`45` Files, `103.578 GB` Total)

| Variant | Files | Total Size | Notes |
|---|---:|---:|---|
| **`raw/patched/`** | `2` (`512x512.hdf5`, `chabud_test.h5`) | **`6.548 GB` (`6.098 GiB`)** | **SELECTED.** Official HF `load_dataset` & TorchGeo source; `uint16` raw Sentinel-2 L2A, BZip2 compressed (`hdf5plugin` required). |
| `metadata.parquet` | `1` | **`0.008 GB` (`7.74 MiB`)** | **SELECTED.** Exact 1D `x`, `y` UTM coordinates (`dx=+20, dy=-20 m`), EPSG (`32610`/`32611`), ISO timestamps, S2 product names. |
| `raw/complete/` | `10` (`california_0..9.hdf5`) | `32.029 GB` | Skipped (full `5490×5490` scenes; exceeds 30 GB gate). |
| `normalized/complete/` | `28` | `61.401 GB` | Skipped (pre-normalized `0–255`; unsuitable as primary scientific input). |
| `normalized/pacthed/` | `1` | `3.593 GB` | Skipped (pre-normalized `0–255`; note upstream typo `pacthed`). |
| Repo docs/scripts | `3` | `< 0.01 MB` | Read-only inspected (`README.md`, `california_burned_areas.py`, `.gitattributes`). |

Full per-file sizes and LFS SHA-256 digests are recorded in `cabuar_file_inventory.csv`.

---

## 2. Unique Wildfire Event Audit (`metadata.parquet`)

- **Rows:** `65,340` (`0` nulls, `0` duplicate `(uuid, patch, post)` records)
- **Unique wildfire events (`uuid`):** **`318`** *(NOT 424 — 424 refers to patched pre+post pairs in TorchGeo docs; actual HDF5 counts verified in Stage 3!)*
  - Events with both `pre` & `post` in metadata: **`222`**
  - Events with `post`-only in metadata: **`96`**
  - Events with `pre`-only: **`0`**
- **Unique Sentinel-2 L2A product names:** `485` (`2018-12-15T18:37:51` to `2022-01-29T18:56:29`)
- **CRS distribution:** `EPSG:32610` (UTM Zone 10N, `31,702` rows) and `EPSG:32611` (UTM Zone 11N, `33,638` rows)
- **Patch grid:** `patch ∈ [0, 120]` (`121` = `11×11` tiling of `5490×5490`), **exact `512 × 512` coordinate vectors at `dx = +20.0 m`, `dy = -20.0 m`** on every row.

Per-event metadata summary is recorded in `cabuar_event_inventory.csv`.

---

## 3. Spectral Bands & Canonical PyroTerra Mapping

Published order from `torchgeo/datasets/cabuar.py` (`all_bands`):  
`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12` (12 bands, verified in `cabuar_band_metadata.csv`).

- **Keep (exact 9 canonical PyroTerra bands, indices `[1, 2, 3, 4, 5, 6, 8, 10, 11]`):** `B02, B03, B04, B05, B06, B07, B8A, B11, B12`.
- **Drop:** `B01` (idx 0), `B08` (idx 7 — never substituted for `B8A`), `B09` (idx 9).

---

## 4. Upstream HDF5 Compression & Data-Card Caveats

- Compression: **BZip2 via `hdf5plugin`** (installed `h5py 3.16.0`, `hdf5plugin`, `pyarrow 27.0.0`).
- Pre-patched dataset retains only patches with `>= 1` burned pixel (per README).
- Upstream README states mask has `C=0` (typo) while `california_burned_areas.py` specifies `(512, 512, 1)` `uint16` and TorchGeo squeezes axis `-1`. Verified directly in Stage 3.
- Original official splits (`folds 0–4`, `chabud`) are documented as **5 random splits** — Stage 10 therefore audits and enforces **strict event-level (`uuid`) splitting** with overlap checks.
