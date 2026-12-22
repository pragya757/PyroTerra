# V2.2 — Selective HTTP Range Download Plan (Plan Only — NOT Executed)

**Date:** 2026-12-22  
**Status:** Planning document only — **awaiting explicit user approval before running any download**.  
**Storage Budget Cap (Recommended):** **`20.0 GB`** (current free disk space: **`80 GiB`**; Tier B leaves **`~63 GiB`** free).

---

## 1. Selective Retrieval Method (Verified HTTP `Range`)

Verified live on 2026-12-22: Hugging Face returns `HTTP 206 Partial Content` and `Accept-Ranges: bytes` for both `sen2_20_mod_500/*.tar` and `sen2_60_mod_500/*.tar`, with valid POSIX `ustar\x00` headers.

**Three-stage safe retrieval protocol (zero full tarball downloads!):**
1. **Stage 1 — Tar header walk (network ~`0.5–0.8 GB` total, zero disk retained):**
   - For the 7 `sen2_60_mod_500` shards (`00000–00006.tar`) and the specific `sen2_20_mod_500` shards indexed by year, jump across 512-byte `ustar` headers using `Range: bytes=<offset>-<offset+511>` (skipping file payloads!).
   - Match **exact `(Year, ID)` fire keys** from the approved `34` events (`candidate_event_ranking.csv`), selecting **strictly ONE crop instance per unique `(Year, ID)`** (avoiding duplicate `_suffix` copies!).
2. **Stage 2 — Pre-download `label.tiff` + `cloud_mask_after.tiff` quality gate (few MB per event!):**
   - Fetch only `SEN2_2a_{gsd}_label.tiff` and `SEN2_2a_cloud_mask_{gsd}_after.tiff` bytes using exact `(offset, size)` spans.
   - Verify: `valid_pos_px >= 25` (reject 100% cloud-occluded fire targets *before* pulling the 250 MB / 2.25 GB imagery!) and check `cloud_after_pct` + `MODIS_500_label` shape match.
   - If a candidate fails the pre-gate, automatically log the reason and substitute the next highest-scoring reserve event from the **same region cluster** (preserving `max IoU = 0.000000`).
3. **Stage 3 — Core 11 GeoTIFF extraction (exact byte spans):**
   - Required 11 files per event (`gsd ∈ {20, 60}`):
     - `{fid}_SEN2_2a_{gsd}_before.tiff`
     - `{fid}_SEN2_2a_{gsd}_after.tiff`
     - `{fid}_SEN2_2a_{gsd}_label.tiff`
     - `{fid}_SEN2_2a_cloud_mask_{gsd}_before.tiff`
     - `{fid}_SEN2_2a_cloud_mask_{gsd}_after.tiff`
     - `{fid}_SEN2_2a_{gsd}_sea_mask_before.tiff`
     - `{fid}_SEN2_2a_{gsd}_sea_mask_after.tiff`
     - `{fid}_SEN2_2a_{gsd}_clc_mask.tiff`
     - `{fid}_MODIS_500_before.tiff`
     - `{fid}_MODIS_500_after.tiff`
     - `{fid}_MODIS_500_label.tiff`
   - *(Optional savings: omitting the 3 MODIS files saves ~`4.1 GB` across Tier B — `12.7 GB` instead of `16.8 GB` — if new events are S2-only.)*

---

## 2. Recommended Tier B Storage Breakdown (`34` New Events)

| Subset | Count | Avg Core Size / Event | Estimated Disk Size |
|---|---:|---:|---:|
| `sen2_60_mod_500` (`24 train` + `6 val`) | `30` | `~0.259 GB` *(measured Phase 1 median)* | **`~7.77 GB`** |
| `sen2_20_mod_500` (`4 train`: `2017/517631`, `2018/571879`, `2020/786861`, `2021/877515`) | `4` | `~2.250 GB` *(measured Phase 1 median)* | **`~9.00 GB`** |
| Tar-header scan (`Range` only, not kept on disk) | — | — | `~0.80 GB` *(network only)* |
| **Total Extracted on Disk** | **`34`** | — | **`~16.77 GB`** *(fits `20 GB` cap!)* |

*(See [storage_estimates.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/storage_estimates.csv) for Tier A `8.81 GB`, Tier B `16.77 GB`, Tier B S2-only `12.70 GB`, and Tier C `34.25 GB` comparisons.)*

---

## 3. Retry, Budget-Enforcement & Integrity Verification Strategy

1. **Configurable budget guard:** Track cumulative `bytes_written` inside a persistent download manifest (`v22_download_manifest.csv`); **hard-stop before exceeding `max_budget_gb = 20.0`** and verify `free_disk_gib >= 40.0` before every event.
2. **Idempotent resume & retries:** Download each file to `.part`, retry HTTP `429`/`5xx`/timeouts up to 4 times with exponential backoff (`2s, 4s, 8s, 16s`), verify `len(bytes) == tar_entry_size`, then atomically rename to `.tiff`. Skip already-verified files safely.
3. **Post-download verification per event (before admitting into V2):**
   - `rasterio.open()` succeeds on all 11 GeoTIFFs (zero truncated/corrupt files).
   - Required 9 canonical S2 bands (`B02..B07, B8A, B11, B12`) present **by header name**.
   - Exact spatial shape/CRS/bounds match across S2 before/after/label/cloud/sea (flag any `MODIS_500_label` height mismatch explicitly).
   - Compute `valid_px`, `valid_pos_px`, `label==2`, `cloud_after_pct`, and **raw `dNBR` Cohen's `d`** (for V2.1 observability-tier metadata).
   - Confirm **`max bbox IoU == 0.000000`** against locked `test` and across `train`/`val` using actual downloaded raster bounds (not just polygon bboxes!).
4. **Preserve CC BY 4.0 / MIT attribution** inside `v22_download_manifest.csv` and `wildfire_v2/references/CITATION.md`.
