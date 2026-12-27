# Wildfires-CEMS Model Compatibility Report (PyroTerra V2.6A)

Direct compatibility audit of `Wildfires-CEMS` against the **unmodified** V2.4 architectures (`MTUNet`, `SiameseUNet`, `WSTMTUNet`).

## 1. Compatibility Matrix

| Architecture / Mode | Input Requirement | Wildfires-CEMS Compatible? | Loader Mode (`wildfires_cems_io.py`) | Verdict & Scientific Justification |
|---|---|:---:|---|---|
| **`MTUNet` (`dataset_mode="floga"`)** | `18` ch (`9` pre + `9` post) | **NO** | *Refused (`ValueError`)* | Wildfires-CEMS has **NO pre-fire imagery** (`0/433` scenes). Never duplicate or fabricate pre-fire imagery! |
| **`MTUNet` (`dataset_mode="burn2scar", enable_scar_age=False`)** | `9` ch (post-fire only), 1-ch binary burn head | **YES** | `post_only_del` | Matches exact 9-ch canonical order (`B02..B07,B8A,B11,B12`) and `DEL` `{0,1}` binary mask. Smoke-tested on `CPU` + `MPS`. |
| **`MTUNet` (post-fire + `GRA` severity)** | `9` ch + `DEL` + 5-class `GRA` head | **Future extension only** | `post_only_del_gra` | Loader already serves `gra` (`int64`, `0..4`, `255` ignore) for **`312/433` scenes** (`99/99 test`). Requires a new 5-class severity head in a future phase — **do NOT repurpose `burn2scar`'s 4-class scar-age head as severity**, and **do NOT modify V2.4 `MTUNet` in V2.6A**. |
| **`SiameseUNet`** | `x_pre [9]` + `x_post [9]` | **NO** | *Refused (`ValueError`)* | Strictly requires bi-temporal pre-fire + post-fire pairs. Feeding duplicated post-fire images collapses difference features `F_post - F_pre = 0`. |
| **`WSTMTUNet`** | `x_pre [9]` + `x_post [9]` + `x_terrain [5]` + `HYBAS_ID` | **NO** | *Refused (`ValueError`)* | Strictly requires bi-temporal pre-fire + post-fire pairs. Stage F terrain + HydroBASINS L12 rasters **are** prepared so a future **post-fire terrain-conditioned U-Net** can consume them via `post_only_with_terrain`. |

## 2. Safeguards Enforced in `WildfiresCEMSDataset`

1. Calling `WildfiresCEMSDataset(..., mode="mtu_temporal" | "siamese" | "wst_mtunet")` immediately raises a descriptive `ValueError`.
2. `reflectance_scale_factor = 1.0` is validated from `wildfires_cems_train_norm_stats.json` (prevents accidental `× 0.0001` rescaling).
3. `watershed_ids` are returned strictly as categorical `torch.int64` (never normalized or cast to float).
4. `DEL` binary targets (`{0, 1}`) and `GRA` damage-grading targets (`{0, 1, 2, 3, 4}`, `255` ignore) remain strictly separated.

## 3. Recommended Role of Wildfires-CEMS in PyroTerra

- **Post-fire burned-area pretraining / benchmarking (`post_only_del`):** Strong, clean `~10 m` complement to `burn2scar` (`431` usable variable-size scenes, `171` activations, median `13.47%` burned pixels).
- **Only PyroTerra dataset with direct damage-grading (`GRA`) labels (`post_only_del_gra`):** Ideal for a future dedicated post-fire **burn-severity grading** branch (kept strictly separate from `DEL` binary delineation and `burn2scar` scar-age!).
- **Not eligible for the common bi-temporal FLOGA/CaBuAr benchmark** comparing `MTUNet (18-ch)` vs. `SiameseUNet` vs. `WSTMTUNet`.
