# PyroTerra V2.9 — `cabuar_harmonized_v1` Dataset Validation Report

- **Dataset Path:** `wildfire_v2/data/processed/cabuar_harmonized_v1/`
- **Norm Config:** `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` (`train_only`, `uses_val_or_test_pixels=false`)
- **Stored Dtype:** Uniform **`float32`** signed unit reflectance (`reflectance_scale_factor = 1.0`, never `uint16`)
- **Original Files Modified:** **NONE** (`masks/` and `terrain/` symlinked read-only to `../cabuar/`)
- **Build Duration:** `218.7 s`

## 1. Exact Sample & File Counts

- **Corrected samples (`N0400`, `-1000 DN` on valid pixels):** **`9`** (`4` train + `0` val + `5` test, all `post_fire`)
- **Unchanged-baseline samples (`< N0400`, scaled `DN / 10000`):** **`593`** (`593 / 602`)
- **NPZ files written:** **`1026`** (`424` pre-fire + `602` post-fire; `9` offset-corrected, `1017` zero-offset)

| Split | Total Samples | Paired Samples | **Common 422 Cohort** | Unique Events (422) | `N0400` Corrected (`post`) |
|---|---:|---:|---:|---:|---:|
| `train` | `440` | `293` | **`293`** | `165` | **`4`** |
| `val` | `94` | `63` | **`63`** | `35` | **`0`** |
| `test` *(locked)* | `68` | `68` | **`66`** | `20` | **`5`** |

*Excluded terrain-unavailable test samples:* `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1`, `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13`.

## 2. Train-Only Normalization Statistics (`cabuar_harmonized_v1_norm_stats.json`)

- `valid_pixels` = **`187,620,645`** (`pre=72,689,937`, `post=114,930,708`, `dedup=439/440`)

| Band | Orig Mean | **Harm v1 Mean** | Δ Mean | Orig Std | **Harm v1 Std** | Harm Min `ρ` | Harm Max `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B02` | `0.065375` | **`0.064812`** | `-0.000563` | `0.065462` | **`0.065153`** | `-0.0552` | `2.1147` |
| `B03` | `0.088451` | **`0.087891`** | `-0.000560` | `0.068934` | **`0.068704`** | `-0.0402` | `1.9499` |
| `B04` | `0.106667` | **`0.106123`** | `-0.000544` | `0.080540` | **`0.080381`** | `-0.0334` | `1.8197` |
| `B05` | `0.136005` | **`0.135461`** | `-0.000544` | `0.081165` | **`0.081051`** | `-0.0211` | `1.7722` |
| `B06` | `0.184843` | **`0.184289`** | `-0.000554` | `0.080291` | **`0.080239`** | `-0.0147` | `1.7358` |
| `B07` | `0.205895` | **`0.205340`** | `-0.000555` | `0.085296` | **`0.085315`** | `-0.0135` | `1.7222` |
| `B8A` | `0.225903` | **`0.225351`** | `-0.000552` | `0.088915` | **`0.088993`** | `-0.0115` | `1.6744` |
| `B11` | `0.233903` | **`0.233353`** | `-0.000550` | `0.110817` | **`0.111090`** | `-0.0017` | `1.5586` |
| `B12` | `0.171771` | **`0.171218`** | `-0.000553` | `0.095750` | **`0.095903`** | `-0.0006` | `1.5574` |

## 3. Known Caveats & Next Step

- **Negative BOA reflectances preserved** (`observed_min` reaches `-0.0999` on valid ultra-dark `N0400` pixels). Any downstream spectral index (NDVI, NBR, dNBR) MUST clamp negative bands to `>= 0` (or guard `denom > 1e-6`) to prevent zero-crossing division spikes.
- **Cloud/shadow QA remains unavailable** upstream in CaBuAr HDF5.
- **No models retrained.** Original MTU-Net checkpoints, predictions, and metrics remain completely untouched. Awaiting approval before retraining MTU-Net, Siamese U-Net, or WST-MTUNet.
