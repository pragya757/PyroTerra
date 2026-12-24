# PyroTerra V2.9 — CaBuAr Sentinel-2 BOA Reflectance Harmonization Audit

**Status:** **`OFFSET_CONFIRMED_READ_ONLY_AUDIT_COMPLETE` (Awaiting Approval Before Creating Harmonized Dataset)**  
**Data Modified:** **NONE** (original HDF5, processed NPZ, norm configs, splits, checkpoints, and locked test labels untouched)

## 1. Executive Verdict

**Confirmed.** CaBuAr stores raw **offset-encoded `uint16` Digital Numbers** without applying ESA Sentinel-2 Processing Baseline `04.00` (`N0400`, deployed **2022-01-25**) `BOA_ADD_OFFSET = -1000 DN` harmonization.

- **Total affected samples (out of `602` total / `422` common Track A2 cohort):** **`9` samples (`2` wildfire events)** — all in **`post_fire`**, **`0` in `pre_fire`**.
- **Unlabeled offset check across all `593` pre-`N0400` samples:** Heuristic threshold (`B12 min >= 950 & B02 min >= 400`) flagged **`2`** candidates (`6ec23152-b3f2-4f1a-97b8-9cc6edc32d45_0, b7e2e73f-fbbd-4a38-8fce-1572a76d8c5e_0`). **Direct inspection confirmed BOTH are genuine pre-`N0400` Southern California arid/desert scenes (`N0300` `2021-06-02` `T11SMU`, `N0301` `2021-09-22` `T11SPV`; `B11/B12` means `3,000–3,600 DN`, `B01 min 492–520 DN`) acquired 4–7 months before the `2022-01-25` cutoff — zero unlabeled `N0400` shifts exist.**

| Split | Total Samples | Common 422 Cohort | Pre-fire `N0400` | **Post-fire `N0400`** | Affected Event UUID |
|---|---:|---:|---:|---:|---|
| `train` | `440` | `293` | `0` | **`4`** (`1.37%` of paired) | `039885ad-e4f2-461e-9784-60508d0a7ab5` (`_0.._3`, `2022-01-27`) |
| `val` | `94` | `63` | `0` | **`0`** (`0.00%`) | — |
| `test` *(locked)* | `68` | `66` | `0` | **`5`** (`7.58%` of 66; `1/20` ev) | `7f958422-4389-4ce4-9228-2a94ec3c35fe` (`_0.._4`, `2022-01-29`) |
| **TOTAL** | **`602`** | **`422`** | **`0`** | **`9`** (`2.13%` of 422) | **`2` events** |

## 2. Official ESA Processing Baseline `04.00` Rules

For Sentinel-2 L2A acquisitions with baseline `>= 04.00` (from **2022-01-25**):

$$\rho_i = \frac{\text{DN}_i + \text{BOA\_ADD\_OFFSET}_i}{\text{QUANTIFICATION\_VALUE}_i}$$

- Standard PB `04.00` values: `BOA_ADD_OFFSET_i = -1000` DN, `QUANTIFICATION_VALUE_i = 10000`.
- **`DN == 0` is strictly `NO_DATA`:** Never subtract `1000` from `0` (or `65535`).
- **Valid negative BOA reflectances:** Valid `DN ∈ [1, 999]` maps to `ρ ∈ [-0.0999, -0.0001]`. **Do NOT store harmonized outputs in `uint16`** (clipping to `0` destroys shadow/dark-surface signals and collides with `NO_DATA`). Use **`float32` + explicit `valid_mask`**.
- **Metadata caveat:** CaBuAr HDF5 archives omit Sentinel-2 product XML (`MTD_MSIL2A.xml`), `SCL`, and `MSK_QUALITY`. Offset `-1000 DN` is confirmed from the official ESA rule and empirically verified across **all 12 raw bands** (including removed `B01`, `B08`, `B09`).

## 3. Empirical Per-Band Verification (All 9 Canonical Bands)

Mean minimum valid post-fire DN across `N0400` samples vs. median minimum across `593` pre-`N0400` controls (full table in `per_band_offset_analysis.csv`):

| Band | Pre-`N0400` Control Median Min DN | Train `N0400` Mean Min DN | Test `N0400` Mean Min DN | Post Harm Min `ρ` (Range) | Train Raw → Harm `Δ(Post−Pre)` | Test Raw → Harm `Δ(Post−Pre)` |
|---|---:|---:|---:|---|---:|---:|
| `B02` | `1` | `654` | `624` | `[-0.0552, -0.0237]` | `+0.1189` → `+0.0189` | `+0.0705` → `-0.0295` |
| `B03` | `40` | `794` | `763` | `[-0.0402, -0.0121]` | `+0.1154` → `+0.0154` | `+0.0665` → `-0.0335` |
| `B04` | `18` | `848` | `774` | `[-0.0334, -0.0079]` | `+0.1152` → `+0.0152` | `+0.0662` → `-0.0338` |
| `B05` | `1` | `890` | `677` | `[-0.0399, -0.0027]` | `+0.1095` → `+0.0095` | `+0.0636` → `-0.0364` |
| `B06` | `1` | `898` | `1055` | `[-0.0147, +0.0126]` | `+0.0974` → `-0.0025` | `+0.0439` → `-0.0561` |
| `B07` | `1` | `904` | `1167` | `[-0.0135, +0.0341]` | `+0.0942` → `-0.0059` | `+0.0346` → `-0.0654` |
| `B8A` | `1` | `940` | `1148` | `[-0.0115, +0.0285]` | `+0.0900` → `-0.0100` | `+0.0312` → `-0.0688` |
| `B11` | `123` | `1028` | `926` | `[-0.0109, +0.0051]` | `+0.0883` → `-0.0117` | `+0.1012` → `+0.0012` |
| `B12` | `86` | `1026` | `959` | `[-0.0053, +0.0055]` | `+0.0958` → `-0.0042` | `+0.1026` → `+0.0026` |

## 4. Impact Assessment

- **Training normalization stats (`cabuar_train_norm_stats.json`):** Only `1,048,576 / 187,358,501` valid train pixels (`0.560%`) are `N0400`. Exact global mean shift if harmonized is **`-0.000560`** reflectance units (tiny — `< 0.0006`!).
- **Individual `N0400` MTU-Net inputs:** **Materially affected!** Each `N0400` post-fire patch is shifted by **`+0.10` reflectance = `~+0.9 to +1.5` z-score standard deviations** across all 9 bands (e.g., `B02 std=0.065 → +1.53σ`, `B12 std=0.096 → +1.04σ`!).
- **All-pixel dNBR impact (label-free, `affected_samples.csv`):** Computed safely with `max(B8A, 0)`, `max(B12, 0)` and zero-denominator guard (`denom > 1e-6`). Removing `+1000 DN` dramatically alters NBR values and shifts all-pixel mean dNBR across all `9` affected patches (visualized in `n0400_pre_post_dnbr_impact.png` and `n0400_before_after_common_stretch.png`).
- **CRITICAL numerical hazard discovered during audit:** Without clamping negative harmonized reflectances to `>= 0` before computing normalized ratios `(B8A − B12) / (B8A + B12)`, ultra-dark shadow pixels in `039885ad-e4f2-461e-9784-60508d0a7ab5_3` crossed `B8A + B12 ≈ 0`, producing unphysical dNBR spikes up to `±20,400`! Any downstream index calculation on harmonized `float32` Sentinel-2 data MUST clamp/mask non-positive band sums.
- **MTU-Net locked test note (descriptive observation only, NOT used for tuning):** All `5` `N0400` test patches belong to event `7f958422-4389-4ce4-9228-2a94ec3c35fe`, which was one of the hardest events in our completed MTU-Net evaluation (`Dice ≈ 0.08`, out of `20` test events). **Impact on the remaining `19/20` (`61/66`) test events is zero** (only tiny indirect train-stat shift `< 0.0006`).
- **Negative reflectances after `-1000 DN`:** Counted per patch in `affected_samples.csv` (`post_neg_px_after_offset_any_band`). Exact `0` NaN/Inf introduced.

## 5. Recommended Harmonization Procedure (Awaiting Approval)

1. **Keep all original files intact** (`wildfire_v2/data/raw/cabuar/`, `wildfire_v2/data/processed/cabuar/`, `cabuar_train_norm_stats.json`, and existing V2.9 MTU-Net results/checkpoints).
2. **Create a separate versioned dataset:** `wildfire_v2/data/processed/cabuar_harmonized_v1/` (see `proposed_harmonization_spec.json`).
   - For `baseline >= N0400` (`9` post-fire patches): apply `rho = (DN - 1000) / 10000.0` strictly on valid pixels `(DN > 0) & (DN < 65535)`, storing **`float32`** with exact `valid_mask` preserved (allowing valid negative BOA reflectances).
   - For `baseline < N0400` (`593` post-fire + `424` pre-fire patches): apply `rho = DN / 10000.0` with no offset subtraction.
   - Preserve exact spatial alignment, CRS, affine transforms, resolution, timestamps, masks, and event-level splits.
3. **Recompute train-only normalization stats** (`wildfire_v2/configs/cabuar_harmonized_v1_train_norm_stats.json`, zero val/test pixels).
4. **Controlled comparison recommendation:** For **Siamese U-Net** and **WST-MTUNet** (and fair 3-model Track A2 benchmarking), decide whether to:
   - **Option A (Recommended for strict consistency with completed MTU-Net):** Run Siamese U-Net and WST-MTUNet on the **same frozen `cabuar` cohort** first for a clean apples-to-apples architecture comparison, AND add a lightweight **harmonized-input sensitivity test** (evaluating existing MTU-Net checkpoints on harmonized `7f958422` vs. raw, plus/or training a harmonized track `cabuar_harmonized_v1`).
   - **Option B (Cleanest physics, higher compute):** Build `cabuar_harmonized_v1` and retrain all 3 models (including MTU-Net, `~3 hr`) on harmonized `float32` reflectances.

## 6. Deliverables Generated (Read-Only Audit)

- `reflectance_harmonization_audit.md` (this report)
- `affected_samples.csv` (all `9` affected patches with exact metadata, neg-px counts, and dNBR shifts)
- `per_band_offset_analysis.csv` (`81` rows: `9` patches × `9` canonical bands)
- `proposed_harmonization_spec.json`
- `figures/n0400_all_band_min_and_mean_shift.png`
- `figures/n0400_before_after_common_stretch.png`
- `figures/n0400_pre_post_dnbr_impact.png`

**STOPPING HERE as requested.** No data modified, no models retrained, Siamese U-Net not started.
