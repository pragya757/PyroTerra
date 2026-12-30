# Phase 2 — Blinded, Stratified Manual Burned-Area Reference Annotation Protocol

**Version:** `v1.0`  
**Study Area:** Similipal Forest Core (`EPSG:32645`, `1660 × 1667` px @ `20 m`, `[86.20, 21.72, 86.52, 22.02]`)  
**Seasons:** `similipal_2021` (`2021-02-06 → 2021-03-28`) and `similipal_2023` (`2023-01-27 → 2023-03-13`) — strictly separated  
**Template Files (UNLABELED — ZERO synthetic labels, ZERO model predictions used):**  
- `reference_annotation/blinded_sample_frame_2021_UNLABELED.csv` & `.geojson` (`450` points)  
- `reference_annotation/blinded_sample_frame_2023_UNLABELED.csv` & `.geojson` (`450` points)

---

## 1. Blinding & Independence Rules (Strict)

1. **NO model predictions visible during annotation:** Interpreters MUST NOT view `pred_mask_masked.tif`, `refined_mask.tif`, `probability_map.tif`, or any PyroTerra model output (`MTU-Net`, `A1–A7`) while assigning labels.
2. **Strata derived strictly from input spectral change:** The sampling frame was stratified using Sentinel-2 `dNBR` bins + `SCL` clear-sky masks only (`unburned < 0.10`: `150`, `low 0.10–0.27`: `100`, `mod-low 0.27–0.44`: `80`, `mod-high 0.44–0.66`: `70`, `high >= 0.66`: `50`; total = `450` pts/season).
3. **Shuffled presentation order:** Rows are deterministically shuffled so interpreters cannot infer stratum order. **Hide `stratum_blind_dnbr_bin` column during labeling!**
4. **Spatial separation (no spatial leakage):** The `1660 × 1667` core window is partitioned into a `4 × 4` checkerboard (`spatial_block_id 0..15`):
   - **Even `(r + c)` blocks → `spatial_cal` (`225` pts/season):** Reserved for threshold calibration / error analysis / optional future adaptation.
   - **Odd `(r + c)` blocks → `spatial_eval_holdout` (`225` pts/season):** Strictly held out for independent evaluation — never used for tuning!

---

## 2. Contextual Layers Allowed During Interpretation

| Layer | Role During Labeling | Restriction |
|---|---|---|
| Sentinel-2 Pre & Post RGB (`B4/B3/B2`) | Visual land cover, smoke, shadow, soil, water | Must inspect BOTH pre and post |
| Sentinel-2 Pre & Post SWIR/NIR False-Color (`B12/B8A/B4`) | Primary burn-scar vs bare-soil / leaf-drop separation | Compare against pre-fire baseline |
| Landsat 8/9 Pre & Post (`30 m`) | Independent cross-sensor check | Note `2021` L8 pre `45%` swath gap |
| `dNBR`, `dNDVI`, `dNDMI` values | Supporting spectral evidence | Do NOT label purely from a fixed `dNBR` cutoff! |
| `GlobFire 2021` (`500 m` vector) / `MCD64A1` (`500 m`) | Coarse regional timing context ONLY | Do NOT snap labels to `500 m` boundaries |
| **NASA FIRMS `VIIRS 375 m`** *(when acquired)* | Confirm active fire occurred within `[pre_date, post_date]` | Point absence does NOT prove unburned! |
| High-res imagery (e.g., Google Earth / PlanetScope if licensed) | Optional visual canopy check | Record exact imagery date if used |

---

## 3. Label Definitions & Interpretation Criteria

| Code | Label | Required Criteria |
|---:|---|---|
| **`1`** | **Burned** | Clear pre→post transition showing dark/charred/ash surface in RGB and distinct reddish-brown/magenta SWIR2 (`B12`) increase + NIR (`B8A`) drop (`SWIR/NIR` false-color), spatially coherent with a fire scar pattern (and ideally corroborated by `VIIRS` active fire / adjacent scar morphology). Distinct from permanent dark shadows, water, bare rock, or roads. |
| **`0`** | **Unburned** | No evidence of combustion/charring between pre and post dates. Includes stable green forest, water bodies, roads, agricultural plots without burn scars, AND uniform **dry-season deciduous leaf-drop** (shows gradual brown/senescent shift across broad topography without char/blackening or sharp fire-front edges). |
| **`255`** | **Ambiguous / Exclude** | Mixed pixel at scar boundary where dominance is uncertain, thin haze/smoke/cloud shadow undetected by `SCL`, missing post-fire data, or severe uncertainty between dry-season senescence and low-intensity surface burn. **Must NOT be forced into `0` or `1`!** Report % ambiguous transparently. |

---

## 4. Required Metadata & Confidence Schema

Every annotated row must populate:
- `human_label_0_1_255`: `0`, `1`, or `255`.
- `confidence_low_med_high`: `low` / `med` / `high` (note: report metrics both *all non-ambiguous* and *high-confidence only*!).
- `evidence_used`: semicolon-separated codes (e.g., `S2_RGB;S2_SWIR;L89;VIIRS`).
- `interpreter_id`: anonymized reviewer code (e.g., `R1`, `R2`).
- `notes`: free text for edge cases (phenology, shadow, sub-canopy suspicion, agriculture).

---

## 5. Independent Dual Review & Area-Adjusted Estimation

- **20% dual-review QA subset (`90` pts/season, flagged `dual_review_subset = True`):** Independently labeled by a second reviewer (`reviewer2_label`) blind to Reviewer 1's label.
- **Agreement target:** Report **raw % agreement** and **inter-annotator Cohen's κ** (target `κ >= 0.80`; resolve disagreements by joint review and log adjudication separately).
- **Stratified area-adjusted metrics (Olofsson et al. 2014):** Because high-`dNBR` strata are oversampled relative to their true pixel fraction (`high >= 0.66` is `< 0.1%` of the tile!), **never compute naive unweighted accuracy/F1 across the 450 points**. Weight every confusion-matrix cell by its true stratum area fraction `W_h = N_h / N_total`!
- **Known limitation (disclose in every report):** Optical interpretation still has **sub-canopy omission bias** for low-intensity litter fires burning beneath closed evergreen/Sal canopy.
