# CaBuAr Stage 2 Download Plan & Feasibility Gate

## Decision: **`APPROVED_WITHIN_30GB_GATE` (Selective Raw Patched Variant)**

Rather than downloading the full **`103.578 GB` (`96.464 GiB`)** repository (which contains ~65 GB of pre-normalized `0–255` copies and `32.03 GB` of full unpatched `5490×5490` scenes), we select the exact official raw patched scientific representation used by both Hugging Face `load_dataset` and TorchGeo:

| File | Remote Path | Exact Size | Published Checksum |
|---|---|---:|---|
| `512x512.hdf5` | `raw/patched/512x512.hdf5` | `5,880,491,288 B` (`5.477 GiB`) | MD5 `15d78fb825f9a81dad600db828d22c08` + LFS SHA-256 |
| `chabud_test.h5` | `raw/patched/chabud_test.h5` | `667,341,172 B` (`0.622 GiB`) | MD5 `a70bb7e4a2788657c2354c4c3d9296fe` + LFS SHA-256 |
| `metadata.parquet` | `metadata.parquet` | `8,113,831 B` (`0.008 GiB`) | LFS SHA-256 |
| **Total Download** | — | **`6,555,946,291 B` (`6.106 GiB`)** | **Verified on download** |

## Disk-Space Gate

- **Available disk before download:** **`160.16 GiB`**
- **Download requirement:** **`6.106 GiB`** (`20.4%` of the `30 GB` gate threshold!)
- **Estimated processed 9-band + masks + terrain:** **`~4–7 GiB`**
- **Estimated free disk remaining after V2.5A:** **`> 145 GiB`**
- **HTTP Range Support:** Verified (`HTTP 206 Partial Content`, `Content-Range: bytes 0-63/5880491288`, HDF5 magic bytes `\x89HDF\r\n\x1a\n`). Because HDF5 internal BZip2 chunk addressing makes remote random-access slicing unreliable, downloading the two compact `6.10 GiB` raw patched files locally with resumable HTTP Range transfers + full MD5/SHA-256 verification is both faster and strictly safer.
- **Target Directory:** `wildfire_v2/data/raw/cabuar/` (isolated from `FLOGA` and `burn2scar`).
