# FireSR Verification Report (PyroTerra V2.7A)

**Overall Status:** **`AUDIT_AND_GATE_PASS` (Full `73.417 GB` Archive Intentionally Not Downloaded — Disk & Band Gate)**  
**Executed Notebook:** `wildfire_v2/notebooks/16_v27_firesr_collection_preprocessing.ipynb`  
**Verification JSON:** `wildfire_v2/results/v27_firesr/firesr_verification.json`  
**Automated Test Suite:** **`52 / 52 PASS` (`4.428 s`, `CPU` + Apple Silicon `MPS`)**

## 1. Quality Assurance Checklist (`12 / 12 PASS`)

| # | Check | Status | Verified Evidence |
|---:|---|---|---|
| 1 | Official Zenodo record & licence verified | **PASS** | `10.5281/zenodo.13384289`, `CC-BY-4.0`, Eric Brune (KTH), `2024-08-28` |
| 2 | Disk-space & transfer feasibility gate enforced | **PASS** | `73.417 GB` (`68.375 GiB`) monolithic `.tar.gz` > `100 GiB` free disk after extraction; `200 MiB` prefix verified instead |
| 3 | All `1,079` real event masks + MODIS audited | **PASS** | `1,079/1,079` exact `mask/pre == mask/post == MODIS`, `0` non-binary, `0` shape mismatches |
| 4 | `MODIS` `NaN` issue caught | **PASS** | `536/1,079` events (`49.7%`), `92,383` total `NaN` px |
| 5 | Real `S2/post` headers & burn polarity verified | **PASS** | `9` files: `3` ch (`B12, B08, B04`), `float32 × 1.0`, `20.0 m`, local UTM; `B12` rises `+0.0717` inside burn |
| 6 | Band-incompatibility strictly documented | **PASS** | Missing `7/9` canonical bands (`B02,B03,B05,B06,B07,B8A,B11`) |
| 7 | Event split & internal overlaps audited | **PASS** | Proposed `595 / 111 / 373` (`2017–21 / 22 / 23`); `338` pairs `IoU>=0.1` (`161` cross-split) |
| 8 | Cross-dataset disjointness verified | **PASS** | **`0` overlaps** vs. `FLOGA`, `CaBuAr`, and `Wildfires-CEMS` |
| 9 | Sample terrain & `int64` `HYBAS_ID` verified | **PASS** | `2/2` (`100.0%` DEM + WS valid); `812xxxxxxx` & `712xxxxxxx` stored losslessly as `int64` |
| 10 | Canonical V2.4 modes strictly refused | **PASS** | `FireSRDataset` raises `ValueError` for all `9`/`18`-ch canonical modes |
| 11 | Full automated test suite | **PASS** | **`52 / 52 PASS` (`4.428 s`, `CPU` + `MPS`)** |
| 12 | Protected legacy & V2.1–V2.6A baselines | **PASS** | All **`12 / 12`** SHA-256 baseline hashes exact match |

## 2. Deliverables Index (`wildfire_v2/results/v27_firesr/`)

- `firesr_dataset_audit.md`, `firesr_compatibility_report.md`, `firesr_download_report.md`, `firesr_preprocessing_report.md`, `firesr_band_mapping_report.md`, `firesr_event_split_report.md`, `firesr_terrain_report.md`, `firesr_model_compatibility_report.md`, `firesr_verification_report.md`, `firesr_verification.json`
- `download_manifest.csv`, `firesr_event_inventory.csv`, `firesr_event_split_manifest.csv`, `firesr_internal_overlap_pairs.csv`, `firesr_cross_dataset_overlap.csv`, `firesr_prefix_audit_summary.json`, `firesr_sample_terrain_summary.json`
- `figures/`: `qa_firesr_sample_s2_modis_masks.png`, `qa_firesr_sample_terrain_watersheds.png`, `qa_firesr_1079_events_overview.png`
- Code & tests: `firesr_io.py`, `firesr_prefix_audit.py`, `test_v27_firesr.py`, executed `16_v27_firesr_collection_preprocessing.ipynb`.

## 3. Strict Boundary Attestation

Zero model training, zero architecture edits, zero full-archive disk overflow, zero fabricated bands or pre-fire imagery, zero modifications to previous datasets or locked test sets.
