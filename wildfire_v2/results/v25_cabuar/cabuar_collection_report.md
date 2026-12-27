# CaBuAr Collection Report (PyroTerra V2.5A)

**Source Repository:** `https://huggingface.co/datasets/DarthReca/california_burned_areas`  
**Target Directory:** `wildfire_v2/data/raw/cabuar/` (isolated from `FLOGA` and `burn2scar`)  
**Download Feasibility Decision:** Selected **raw patched scientific variant** (`6.106 GiB`) rather than full `103.578 GB` repository (skipped `32.03 GB` unpatched scenes and `65.0 GB` pre-normalized `0–255` copies).

## Downloaded & Verified Files

| File | Exact Bytes | Size | MD5 Verification | SHA-256 Prefix |
|---|---:|---:|---|---|
| `512x512.hdf5` | `5,880,491,288` | `5.477 GiB` | `15d78fb825f9a81dad600db828d22c08` (**MATCH**) | `7aaf771259e81131...` |
| `chabud_test.h5` | `667,341,172` | `0.622 GiB` | `a70bb7e4a2788657c2354c4c3d9296fe` (**MATCH**) | `70c23c94ec707003...` |
| `metadata.parquet` | `8,113,831` | `0.008 GiB` | Verified LFS SHA-256 | `a737155168bfa420...` |
| **Total Raw** | **`6,555,946,291`** | **`6.106 GiB`** | **All verified** | — |

## HDF5 Content Summary (Inspected Directly via `h5py 3.16.0` + `hdf5plugin`)

- **`512x512.hdf5`:** `534` patches (`folds={'0': 130, '1': 104, '2': 99, '3': 109, '4': 92}`), `pre_fire=356`, `post_fire=534`, `mask=534`, `dtype(img)=uint16`, `dtype(mask)=uint16`, `comp=None`.
- **`chabud_test.h5`:** `68` patches (`folds={'chabud': 68}`), `pre_fire=68`, `post_fire=68`, `mask=68`, `dtype(img)=uint16`, `dtype(mask)=bool`, `comp=gzip`.
- **Combined:** **`602` patches** across **`318` unique wildfire events (`uuid`)** — **`424` paired (`pre+post`, `220` events)** and **`178` post-fire-only (`98` events)**.
- **Disk safety:** `13.466 GiB` total CaBuAr footprint (`6.106 GiB` raw + `7.360 GiB` processed incl. `2.306 GiB` terrain); `~150 GiB` free disk remaining.
- **Note on upstream licence discrepancy:** Primary `DarthReca` README/`cardData` list `cdla-permissive-2.0`; `california_burned_areas.py` lists `OPENRAIL`; mirror `9334hq` lists `cc-by-nc-4.0`. Documented in `audit/cabuar_license_and_citation.md`.
