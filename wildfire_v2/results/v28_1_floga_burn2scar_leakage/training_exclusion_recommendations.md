# Training Exclusion & Grouping Recommendations (PyroTerra V2.8.1)

## 1. Bottom-Line Answer

**Can `burn2scar` be used for training while evaluating on the locked `FLOGA` test set?**
- **As-is (unfiltered): NO.** `effis_54719` (`burn2scar` `train` split, **both passes**: `2021-09-25` and `2022-05-25`) directly duplicates **`70.50%` of the burned area** of locked `FLOGA` test event `2021/887929_754` (`Dice = 0.9631`, `IoU = 0.9288`).
- **With `effis_54719` excluded: YES (for strict event-independent evaluation)** — the other `4` overlapping Greece tiles (`effis_218895`, `effis_221043`, `effis_231926`, `effis_237462`) are separate `2023–2024` fires `29–133 km` away with `0` burned-pixel overlap.

## 2. Policy Recommendations by Evaluation Rigor Tier

| Evaluation Tier | Rule for `burn2scar` (`train` split) | Impact on Locked FLOGA Test |
|---|---|---|
| **1. Strict event-independent evaluation** *(minimum mandatory rule!)* | **EXCLUDE `effis_54719` (both passes: `2021-09-25T09-29-06` and `2022-05-25T09-19-07`)** from `burn2scar` training/pretraining whenever evaluating on locked `FLOGA` test. | Eliminates `100%` of confirmed direct same-fire leakage (`35,543` shared `10 m` burned px). Retains `299/300` `burn2scar` fires (`595/597` tiles). |
| **2. Strict geographic independence** *(conservative regional holdout)* | **EXCLUDE ALL `5` fires** (`effis_54719`, `effis_218895`, `effis_221043`, `effis_231926`, `effis_237462`) that fall inside the `13,769 km²` Northern Greece locked FLOGA test bounding boxes (or hold out all `EL` Greece tiles in `burn2scar`). | Eliminates both direct fire leakage AND potential background/biome spatial autocorrelation inside the same `110×110 km` Sentinel-2 tile (`MGRS T34TGL/T35TKF`). |
| **3. Ordinary single-dataset development** (`burn2scar`-only Track B2) | Keep official `burn2scar` split untouched (no cross-dataset evaluation against FLOGA). | Not applicable (`FLOGA` test is never used). |

## 3. Additional Safeguards

- **Do NOT modify original `burn2scar` or `FLOGA` files or official split manifests.** Implement `effis_54719` exclusion as an explicit runtime/experiment config filter (logged in every cross-dataset run manifest).
- **Important note on `CaBuAr`:** `CaBuAr` has **`0`** geographic overlap with both `FLOGA` and `burn2scar` — Track A2 (`CaBuAr`) ↔ Track A1 (`FLOGA`) zero-shot transfer remains **100% uncontaminated**.
