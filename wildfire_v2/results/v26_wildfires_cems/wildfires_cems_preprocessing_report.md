# Wildfires-CEMS Preprocessing Report (PyroTerra V2.6A)

**Pipeline Module:** `wildfire_v2/preprocessing/wildfires_cems_pipeline.py`  
**Adapter Module:** `wildfire_v2/preprocessing/wildfires_cems_io.py`  
**Normalization Config:** `wildfire_v2/configs/wildfires_cems_train_norm_stats.json`

## 1. Preprocessing Contract

1. **No reflectance rescaling (`× 1.0`):** `S2L2A.tif` files are verified `float32` unit reflectance (`sampleType: "FLOAT32"`). Multiplying by `0.0001` would be a severe bug and is explicitly avoided.
2. **Canonical 9-band extraction:** Indices `(1, 2, 3, 4, 5, 6, 8, 10, 11)` from the verified 12-band SentinelHub evalscript order → `(B02, B03, B04, B05, B06, B07, B8A, B11, B12)`. Explicitly drops `B01`, `B08`, `B09`.
3. **Valid-pixel masking:** Excludes:
   - Non-finite (`NaN`/`Inf`) values (`0` found across all `433` scenes).
   - All-zero pixels across all 9 canonical bands (`74,090` pixels total).
   - CloudSen12 masked pixels: default `cloud_exclude_values = (1, 2, 3)` (`1`=thick cloud, `2`=light cloud/smoke, `3`=shadow). Comparison stats with `(1,)` only are also recorded under `comparison_only` in `wildfires_cems_train_norm_stats.json`.
   - Non-binary `DEL` pixels (`DEL ∉ {0, 1}`).
4. **Post-normalization zeroing:** After z-scoring with `train_only` statistics, invalid pixels are set to `0.0`.
5. **Preservation of original rasters:** Source extracted GeoTIFFs are read-only; no raw files were overwritten or altered.

## 2. Scene Quality Control Outcomes (`433` Total Scenes)

| QC Flag | Count | Action |
|---|---:|---|
| `OK` | `413` | `usable_for_post_only = True` |
| `OK_NO_BURNED_PX` | `18` | `usable_for_post_only = True` (retained as valid negative scenes; `11 test`, `5 val`, `2 train`) |
| `del_nonbinary` | **`2`** | `usable_for_post_only = False` (`EMSR306_AOI01_01`, `EMSR571_AOI02_01` in `train` — contain `DEL=255`, `72,354` px total; neither has `GRA`) |

- **Class balance across `431` usable scenes:** `DEL==1` burned fraction has **mean `17.81%`**, **median `13.47%`**, IQR `[3.91%, 28.12%]`, max `81.75%`.
- **Cloud/smoke/shadow coverage (`CM != 0`):** **mean `0.693%`**, **median `0.000%`**, P75 `0.058%`, max `24.310%`.
- **`DEL` vs. `GRA` internal consistency:** **`0` mismatch pixels** across all `312` scenes with `GRA` (`> 470M` pixels audited).

## 3. Train-Only 9-Band Spectral Normalization Statistics

Computed in `float64` strictly over **`279` unique usable `train` scenes** (`470,362,296` valid pixels, `0` duplicates skipped, **`0` `val`/`test` pixels**):

| Band | Mean | Std | Observed Min | Observed Max | `% > 1.0` | `% < 0.0` |
|---|---:|---:|---:|---:|---:|---:|
| `B02` | `0.049307` | `0.032788` | `0.0` | `2.2032` | `0.0001%` | `0.0%` |
| `B03` | `0.071590` | `0.041482` | `0.0` | `1.9664` | `0.0001%` | `0.0%` |
| `B04` | `0.087386` | `0.061950` | `0.0` | `1.8048` | `0.0001%` | `0.0%` |
| `B05` | `0.119642` | `0.062978` | `0.0` | `1.6078` | `0.0002%` | `0.0%` |
| `B06` | `0.180701` | `0.072270` | `0.0` | `1.6430` | `0.0003%` | `0.0%` |
| `B07` | `0.206785` | `0.083474` | `0.0` | `1.6543` | `0.0004%` | `0.0%` |
| `B8A` | `0.230776` | `0.090913` | `0.0` | `1.6678` | `0.0006%` | `0.0%` |
| `B11` | `0.218713` | `0.100170` | `0.0` | `1.5491` | `0.0012%` | `0.0%` |
| `B12` | `0.155985` | `0.084793` | `0.0` | `1.5590` | `0.0028%` | `0.0%` |
