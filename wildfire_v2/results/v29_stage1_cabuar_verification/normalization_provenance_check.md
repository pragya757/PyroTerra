# CaBuAr Normalization Provenance Check (PyroTerra V2.9 Stage 1)

## 1. Spectral Normalization (`wildfire_v2/configs/cabuar_train_norm_stats.json`)

- **Key:** `cabuar_s2_l2a_9band`
- **`computed_from_split`:** **`train_only`** (`PASS`)
- **`uses_val_or_test_pixels`:** **`False`** (`PASS`)
- **Bands (`9`):** `('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')` (`indices (1,2,3,4,5,6,8,10,11)` from 12-band source — `B01`, `B08`, `B09` excluded)
- **Reflectance scale factor:** `0.0001` (`uint16 → float32` unit reflectance before z-scoring)
- **Valid training pixels:** `187,358,501` (`72,427,793` pre + `114,930,708` post across `439` deduplicated of `440` `train` patches)
- **Invalid/nodata post-norm fill:** `0.0` (applied **after** z-scoring in `cabuar_io.py`)
- **Mean / Std check:** All `9` means and stds finite, all `std > 0`.

## 2. Terrain Normalization (`wildfire_v2/configs/cabuar_terrain_norm_stats.json`)

- **Key:** `cabuar_terrain_5band_land_only`
- **`computed_from_split`:** **`train_only`** (`PASS`)
- **`uses_val_or_test_pixels`:** **`False`** (`PASS`)
- **`hybas_id_normalized`:** **`False`** (`PASS` — categorical `int64` `HYBAS_ID` strictly excluded!)
- **Bands (`5`):** `('elevation', 'slope', 'aspect_sin', 'aspect_cos', 'relative_elevation')`
- **`aspect_in_unit_range`:** **`True`** (`aspect_sin` and `aspect_cos` kept unscaled in `[-1, 1]` via `scale_aspect_trig=False` default in `CaBuArDataset`)
- **Mean / Std check:** All `5` means and stds finite, all `std > 0`.

## 3. Verdict

**Both normalization configurations are clean, leak-free, train-only, and match `CaBuArDataset` + V2.4 model input contracts exactly.** No recalculation required.
