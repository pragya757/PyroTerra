# Wildfires-CEMS Download & Extraction Report (PyroTerra V2.6A)

**Source:** `https://huggingface.co/datasets/links-ads/wildfires-cems/resolve/main/data/...`  
**Storage Root:** `wildfire_v2/data/raw/wildfires_cems/`  
**Manifest:** `wildfire_v2/results/v26_wildfires_cems/download_manifest.csv`

## 1. Download Verification Summary

- **Archive parts requested & completed:** **`18 / 18`** (`100%` LFS SHA-256 verified, `0` checksum mismatches, `0` missing files).
- **Total compressed transfer:** **`18.356 GB` (`17.095 GiB`)**.
- **Network retries:** `train.tar.0000.gz.part` (`3` read-timeout retries, resumed cleanly) and `train.tar.0004.gz.part` (`1` retry, resumed cleanly); both verified exact byte size and SHA-256 on completion.
- **Disk safety:** Free disk before download `147.88 GiB` → after download + extraction `111.9 GiB` (well above `20.0 GiB` safety floor).

## 2. Archive Parts by Split

| Split | Parts | Compressed Size (Bytes) | Compressed (GiB) | Status |
|---|---:|---:|---:|---|
| `train` | `11` (`0000–0010`) | `11,544,535,734` | `10.752` | `11/11 DOWNLOADED_VERIFIED` |
| `val` | `3` (`00–02`) | `2,548,015,194` | `2.373` | `3/3 DOWNLOADED_VERIFIED` |
| `test` | `4` (`0000–0003`) | `4,263,009,481` | `3.970` | `4/4 DOWNLOADED_VERIFIED` |
| **Total** | **`18`** | **`18,355,560,409`** | **`17.095`** | **`18/18 DOWNLOADED_VERIFIED`** |

*(Exact per-part URLs, sizes, elapsed seconds, and SHA-256 digests are recorded in `download_manifest.csv`.)*

## 3. Selective Extraction Summary

Redundant `.png` quicklook visualizations were skipped during extraction (`--exclude "*.png"`) while preserving **every** GeoTIFF and JSON metadata sidecar inside `wildfire_v2/data/raw/wildfires_cems/extracted/{split}/`. Original compressed archives remain intact under `archives/`.

| Split | Files Extracted | `.tif` Files | `.json` Files | Extracted (GiB) | Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| `val` | `459` | `406` | `53` | `2.824` | `5.74` |
| `test` | `891` | `792` | `99` | `5.472` | `10.83` |
| `train` | `2,426` | `2,145` | `281` | `11.804` | `29.38` |
| **Total** | **`3,776`** | **`3,343`** | **`433`** | **`20.100`** | **`45.95`** |

## 4. Storage Accounting Note

All raw archives and extracted GeoTIFFs sit strictly under `wildfire_v2/data/raw/wildfires_cems/`, which is excluded from Git via `.gitignore` (no large datasets pushed to GitHub).
