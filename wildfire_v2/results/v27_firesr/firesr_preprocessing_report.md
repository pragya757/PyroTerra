# FireSR Preprocessing Report (PyroTerra V2.7A)

**Module:** `wildfire_v2/preprocessing/firesr_prefix_audit.py`  
**Adapter:** `wildfire_v2/preprocessing/firesr_io.py`

## 1. Verified Data Integrity (All `1,079` Mask + MODIS Rasters + `9` `S2/post` Samples)

| Check | Result |
|---|---|
| `mask/pre` GeoTIFFs inspected | **`1,079 / 1,079`** (`uint8`, `20.0 m`, `0` non-binary px) |
| `mask/post` GeoTIFFs inspected | **`1,079 / 1,079`** (`uint8`, `20.0 m`, **`0` non-binary px**, **`0` shape mismatches** vs. `mask/pre`) |
| `MODIS` GeoTIFFs inspected | **`1,079 / 1,079`** (`float32`, `3` bands, `250.0 m`) |
| **`MODIS` `NaN` finding** | **`536 / 1,079` events (`49.7%`) contain `NaN`s — `92,383` total `NaN` pixels!** |
| `S2/post` samples inspected | **`9` files** (`float32` unit reflectance `× 1.0`, `3` bands, `20.0 m`, **`0` `NaN`**, **`0` all-zero px**) |
| Burned-area mask polarity (`mask=1` burned) | Verified on `CA_2017_AB_204`: `B12` rises from `0.1164` (`mask=0`) to **`0.1881`** (`mask=1`, **`+0.0717`**) |
| Original files preserved? | **YES** — `2` raw verified tuples retained untouched under `wildfire_v2/data/raw/firesr/verified_samples/` |

## 2. Incomplete / Unavailable Components (Documented Honestly)

- **`S2/pre`:** Not reached within the `200 MiB` stream prefix (`S2/post` appears earlier in archive tar order). **Do NOT fabricate or treat `S2/post` as paired pre/post data.**
- **`LULC` & `Daymet`:** Not reached within the `200 MiB` stream prefix.
- **Train-only spectral normalization JSON:** **Not computed** because `S2/post` (`9` Alberta/BC 2017 samples only) does not represent the `595`-event training split (`2017–2021`), and computing dataset-level statistics from `9` samples would mislead future modeling. `FireSRDataset` supports loading a verified `firesr_train_norm_stats.json` (`reflectance_scale_factor = 1.0`, `bands = ('B12', 'B08', 'B04')`) once the full archive is processed on sufficient storage.

## 3. Resolution Honesty Note

FireSR `MODIS` stores `(B7, B2, B1)` at `250 m`, even though MODIS `B7` (`2105–2155 nm`) has native **`500 m`** resolution (upsampled to `250 m` by the upstream dataset creator). Upsampling `B7` to `250 m` does **not** increase its native physical resolution.
