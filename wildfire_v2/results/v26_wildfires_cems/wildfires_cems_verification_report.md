# Wildfires-CEMS Verification Report (PyroTerra V2.6A)

**Overall Status:** **`COMPLETE_PASS`**  
**Executed Notebook:** `wildfire_v2/notebooks/15_v26_wildfires_cems_collection_preprocessing.ipynb`  
**Verification JSON:** `wildfire_v2/results/v26_wildfires_cems/wildfires_cems_verification.json`  
**Automated Test Suite:** **`46 / 46 PASS` (`3.823 s`, `CPU` + Apple Silicon `MPS`)**

## 1. Quality Assurance Checklist (`16 / 16 PASS`)

| # | Check | Status | Verified Evidence |
|---:|---|---|---|
| 1 | Archives downloaded & checksummed | **PASS** | `18/18` LFS SHA-256 verified (`17.095 GiB` compressed) |
| 2 | Extracted rasters complete | **PASS** | `3,776` files (`3,343 .tif`, `433 .json`, `20.100 GiB`) |
| 3 | Band order & scaling verified | **PASS** | `433/433` identical evalscript; `float32` unit reflectance (`× 1.0`) |
| 4 | Canonical 12→9 mapping exact | **PASS** | `(1,2,3,4,5,6,8,10,11)` = `B02..B07,B8A,B11,B12` |
| 5 | `DEL` / `GRA` / `CM` audited | **PASS** | `431` usable (`2` `del_nonbinary` excluded); `312` `GRA` (`0` mismatches); `CM` `0..3` |
| 6 | Zero `NaN` or `Inf` | **PASS** | `0` NaN/Inf across all `433` scenes |
| 7 | Spectral indicators match physics | **PASS** | Post-fire `NBR`: `DEL=0 +0.2581` vs `DEL=1 -0.1204`; monotonic `GRA 0→4` (`+0.2162 → -0.2615`) |
| 8 | Train-only spectral normalization | **PASS** | `279` unique train scenes, `470,362,296` px, `0` val/test px |
| 9 | Official split & leakage audited | **PASS** | `0` `EMSR_id` overlap; caught `EMSR226`/`EMSR247` duplicate (`IoU=1.0`) & `2017` test skew |
| 10 | FLOGA cross-dataset overlap audited | **PASS** | `72` pairs (`max IoU=0.049`); **`0` overlap with 2 locked FLOGA test events** |
| 11 | DEM + HydroBASINS L12 aligned | **PASS** | `244/244` AOIs (`431/431` usable scenes, `0` failures, `100.0%` median valid) |
| 12 | Categorical `HYBAS_ID` lossless | **PASS** | Native `int64` GeoTIFF, never normalized or cast to float |
| 13 | Train-only terrain normalization | **PASS** | `279` train scenes, `464,782,539` land px, `HYBAS_ID` excluded |
| 14 | Temporal modes strictly refused | **PASS** | `mtu_temporal`, `siamese`, `wst_mtunet` raise `ValueError` |
| 15 | Post-only adapter & `MTUNet` forward | **PASS** | Verified on `CPU` + `MPS` (`post_only_del`, `post_only_del_gra`, `post_only_with_terrain`) |
| 16 | Legacy & V2.1–V2.5A untouched | **PASS** | All `9/9` protected baseline SHA-256 hashes exact match |

## 2. Full Automated Test Suite (`46 / 46 PASS`)

- `test_v21_pipeline.py`: `7/7 PASS`
- `test_v22_quality_review.py`: `8/8 PASS`
- `test_v23_terrain.py`: `7/7 PASS`
- `test_v24_mtu_net.py`: `4/4 PASS`
- `test_v24_siamese_unet.py`: `4/4 PASS`
- `test_v24_wst_mtunet.py`: `4/4 PASS`
- `test_v25_cabuar.py`: `6/6 PASS`
- `test_v26_wildfires_cems.py`: `6/6 PASS`

## 3. Deliverables Index (`wildfire_v2/results/v26_wildfires_cems/`)

- `wildfires_cems_dataset_audit.md`
- `wildfires_cems_compatibility_report.md`
- `wildfires_cems_download_report.md`
- `wildfires_cems_preprocessing_report.md`
- `wildfires_cems_band_mapping_report.md`
- `wildfires_cems_geospatial_report.md`
- `wildfires_cems_terrain_report.md`
- `wildfires_cems_event_split_report.md`
- `wildfires_cems_model_compatibility_report.md`
- `wildfires_cems_verification_report.md`
- `download_manifest.csv`, `extraction_summary.json`, `wildfires_cems_scene_manifest.csv`, `wildfires_cems_event_manifest.csv`, `wildfires_cems_split_manifest.csv`, `wildfires_cems_floga_overlap.csv`, `wildfires_cems_audit_summary.json`, `wildfires_cems_terrain_summary.json`, `wildfires_cems_verification.json`
- `figures/`: `qa_sample_rgb_fcc_del_gra_cm_esalc.png`, `qa_sample_terrain_watersheds.png`, `qa_spectral_nbr_by_gra_and_splits.png`, `qa_global_map_and_floga_overlap.png`
- Notebook: `wildfire_v2/notebooks/15_v26_wildfires_cems_collection_preprocessing.ipynb`

## 4. Strict Boundary Attestation

Zero model training, zero hyperparameter tuning, zero modifications to `FLOGA`, `CaBuAr`, `burn2scar`, or V2.4 architectures, zero fabricated pre-fire imagery, and zero large datasets pushed to GitHub.
