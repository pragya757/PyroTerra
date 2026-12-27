# CaBuAr Train-Only Normalization Report (V2.5A)

**Separate CaBuAr Configs Created (FLOGA & burn2scar configs untouched):**
- Spectral 9-band: `wildfire_v2/configs/cabuar_train_norm_stats.json` (key: `cabuar_s2_l2a_9band`)
- Terrain 5-band: `wildfire_v2/configs/cabuar_terrain_norm_stats.json` (key: `cabuar_terrain_5band_land_only`)

## 1. Spectral 9-Band Normalization (`train_only`, `float64` Accumulators)

- **Events / patches used:** `246` `train` events (`440` patches; `1` duplicate `post_b8a_md5` excluded → `439` deduplicated).
- **Valid observations:** `pre = 72,427,793` | `post = 114,930,708` | **total = `187,358,501`** per band (`uses_val_or_test_pixels = False`).
- **Scaling:** `raw_uint16 × 0.0001` → z-score → invalid pixels set to `0.0` AFTER z-scoring.

| Band | Source 12-Band Idx | Mean | Std | Observed Min | Observed Max |
|---|---:|---:|---:|---:|---:|
| `B02` | `1` | `0.065375` | `0.065462` | `0.0000` | `2.1147` |
| `B03` | `2` | `0.088451` | `0.068934` | `0.0000` | `1.9499` |
| `B04` | `3` | `0.106667` | `0.080540` | `0.0000` | `1.8197` |
| `B05` | `4` | `0.136005` | `0.081165` | `0.0000` | `1.7722` |
| `B06` | `5` | `0.184843` | `0.080291` | `0.0000` | `1.7358` |
| `B07` | `6` | `0.205895` | `0.085296` | `0.0000` | `1.7222` |
| `B8A` | `8` | `0.225903` | `0.088915` | `0.0000` | `1.6744` |
| `B11` | `10` | `0.233903` | `0.110817` | `0.0000` | `1.5586` |
| `B12` | `11` | `0.171771` | `0.095750` | `0.0000` | `1.5574` |

*(Distinctly darker vegetation reflectance than Mediterranean FLOGA — confirms why separate dataset-specific normalization is mandatory!)*

## 2. Terrain 5-Band Land-Only Normalization (`train_only`, `float64`)

- **Valid land pixels (`dem_valid & watershed_valid == 1`):** **`112,874,385`** (`uses_val_or_test_pixels = False`, **`HYBAS_ID` strictly excluded**).

| Band | Mean | Std | Observed Min | Observed Max | Recommended Scaling |
|---|---:|---:|---:|---:|---|
| `elevation` (m) | `916.177886` | `728.693202` | `-19.169722` | `4408.599609` | Z-score (`train_only`) |
| `slope` (deg) | `13.711142` | `10.755957` | `0.000000` | `77.525291` | Z-score (`train_only`) |
| `aspect_sin` | `-0.031016` | `0.666007` | `-1.000000` | `1.000000` | Keep raw `[-1, 1]` |
| `aspect_cos` | `-0.019516` | `0.673675` | `-1.000000` | `1.000000` | Keep raw `[-1, 1]` |
| `relative_elevation` (m) | `0.007023` | `54.605420` | `-351.343964` | `499.113525` | Z-score (`train_only`) |
| `HYBAS_ID` (`int64`) | — | — | — | — | **NEVER normalize** |
