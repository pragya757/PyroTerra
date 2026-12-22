# High-Cloud Training Event Review — `2018/571879_115`

**Official Decision:** **`RETAIN_IN_TRAIN`** (no silent deletion; strictly non-training review)  
**Source Verification:** `wildfire_v2/notebooks/09_v22_post_expansion_quality_review.ipynb` (Sections 6–7)  
**Diagnostic Plot:** `wildfire_v2/results/v22_data_expansion/high_cloud_2018_571879_115_review.png`

---

## 1. Event Metadata & Pixel Accounting

- **Collection / Resolution:** `sen2_20_mod_500` (`5016 × 6144 = 30,818,304 px`, ~`18.3 × 22.4 m/px` at Crete, ~`35.6°N`)
- **Total sea pixels (`sea != 0`):** `21,023,923` (`68.22%` of full tile)
- **Land pixels:** `9,794,381` (`31.78%` of full tile)
- **Swath nodata on land (`SCL == 0`):** `1,608,715` (`16.42%` of land) — *orbit-edge nodata, NOT cloud*
- **True cloud/shadow POST-fire (`SCL ∈ {3, 8, 9, 10}` in swath):** `4,037,651` (`49.33%` of post in-swath land)
- **True cloud/shadow PRE-fire (`SCL ∈ {3, 8, 9, 10}` in swath):** `1,212,244` (`14.81%` of pre in-swath land)
- **`label == 2` (other fires excluded):** `4,153 px`
- **Final valid land pixels (post all masks):** `3,446,518` (`11.18%` of full tile)

### Mask Exclusion Verification

- Cloud/shadow (`SCL ∈ {3, 8, 9, 10}`) pixels surviving in `valid_mask`: **`0`**
- Swath nodata (`SCL == 0`), sea (`sea != 0`), `label == 2`, or raw reflectance nodata surviving in `valid_mask`: **`0`**
- Raw burned pixels (`label == 1`): `3,167`
  - Excluded by cloud/shadow: `1,678` (pre=`247`, post=`1,477`, overlapping on `46` px)
  - Excluded by swath/raw nodata: `0` / `0`
  - **Retained valid burned pixels:** **`1,489`** (`47.0%` of raw burn)

---

## 2. Spatial Coherence & Optical Separability

- **8-connected components of valid burned pixels:** **`5`** components
- **Component pixel sizes (descending):** `[876, 496, 109, 7, 1]` (`99.5%` of retained burn area sits inside the top 3 coherent patches!)
- **Valid burn bounding box:** `y=[3636, 3682]` (`47 px ≈ 1.05 km`), `x=[2540, 2638]` (`99 px ≈ 1.81 km`)
- **Zoomed ROI `dNBR`:**
  - Valid burned: `mean = +0.0909`, `median = +0.0733`, `std = 0.1127`
  - Valid unburned: `mean = -0.0032`, `median = -0.0105`, `std = 0.0621`
  - **Zoomed ROI `dNBR Cohen's d`:** **`+1.0340`** (full-tile manifest value: **`+1.0381`**, large positive optical separation)

---

## 3. Comparison vs. Other 33 Training Events

| Metric | `2018/571879_115` | Rank Among `34` `train` Events | Next Extreme / Cohort Median |
|---|---:|---|---|
| `cldA_true_pct` | **`49.33%`** | **Highest** (`1 / 34`) | Next highest = `46.52%`; median = `1.12%` |
| `dnbr_cohen_d` | **`+1.0381`** | **Lowest** (`34 / 34`) | Next lowest = `+1.3430`; median = `+2.4897` |
| `mask_valid_pos_px` | **`1,489`** | Above median | Median across `34` = `260 px` |
| `mask_valid_px` | **`3,446,518`** | Below `sen2_20` median | `sen2_20` median = `6,241,268 px` |

---

## 4. Non-Training Dataset Sensitivity Analysis

> **Note:** Strictly dataset-composition statistics. **No model training or evaluation was performed.**

| Metric | WITH `2018/571879_115` (Official `train`) | WITHOUT `2018/571879_115` (Sensitivity Only) | Delta |
|---|---:|---:|---:|
| `train` events | **34** | 33 | `-1` |
| `sen2_20` `train` events | **5** | 4 | `-1` (`-20%` of `20 m` events) |
| `sen2_60` `train` events | **29** | 29 | `0` |
| `2018` `train` events | **5** | 4 | `-1` (`-20%` of `2018` events) |
| Total mask-valid land px | **64,292,502** | 60,845,984 | `-3,446,518` (`-5.36%`) |
| Total mask-valid burned px | **36,050** | 34,561 | `-1,489` (`-4.13%`) |
| Mean / Median `cldA_true_pct` | **8.25% / 1.12%** | 7.01% / 0.74% | `-1.24 / -0.38 pp` |
| Mean / Median `dNBR Cohen's d` | **2.5649 / 2.4897** | 2.6111 / 2.5045 | `+0.0462 / +0.0148` |
| Max `\|Δ mean\|` across 9 S2 bands | — | — | **`0.001769`** |
| Max `\|Δ std\|` across 9 S2 bands | — | — | **`0.002035`** |

---

## 5. Scientific Rationale for Retention

1. **Zero cloud contamination in training pixels:** Every cloud, shadow, cirrus, swath-nodata, sea, and `label == 2` pixel is excluded strictly before loss/normalization computation.
2. **Real, spatially coherent burned signal:** `1,489` valid burned pixels (`5.7×` the training median of `260 px`) concentrated in 3 primary coherent patches with `dNBR Cohen's d > +1.0`.
3. **High diversity value:** Represents `20%` of all `sen2_20` training events (`1/5`) and `20%` of all `2018` training events (`1/5`), plus exposure to challenging partial-cloud Crete scenes without sacrificing masking rigor.
4. **Minimal effect on normalization:** Excluding it alters per-band means by at most `0.001769` and standard deviations by at most `0.002035`.

**Remaining caveat:** Because `1,477` of `3,167` raw burned pixels lie under post-fire cloud/shadow and `dNBR Cohen's d` is the lowest in `train` (`+1.0381`), future V2 ablation experiments may optionally test training *with vs. without* this event once approved — without silently altering the official `train` manifest.
