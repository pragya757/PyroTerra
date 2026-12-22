# Phase 6B.4 — Root-Cause Diagnostic Audit of Multi-Task U-Net (`floga_1task_burn`)

**Status:** Complete (Read-Only Diagnostic Audit — no training, no data/checkpoint modifications, `test` split untouched)  
**Scope:** FLOGA Sentinel-2 `train` (9 events) and `val` (5 events) splits only; runs `S1_strat_pos1`, `A1_d4_seed42`, `A2_d4_seed123`, `A3_d4_seed2024`.  
**Machine-readable artifacts:**
- Metrics JSON: [diagnostic_metrics.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/diagnostic_metrics.json)
- Event-level CSV table: [val_event_diagnostic_table.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/val_event_diagnostic_table.csv)
- Diagnostic script: [audit_phase6b4_diagnostics.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/audit_phase6b4_diagnostics.py)
- Plots: [inv_a_dnbr_separability.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_a_dnbr_separability.png), [inv_b_overfitting_gaps.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_b_overfitting_gaps.png), [inv_c_cloud_fp_map.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_c_cloud_fp_map.png)

> **Scope note:** All Phase 6B.1–6B.4 experiments evaluate the single-task binary burn-segmentation configuration (`floga_1task_burn`, `7,767,361` params) of `MultiTaskUNet`. The two-task `burn2scar_2task` configuration remains separate and untrained. No `test` split files, labels, or metrics were loaded or accessed.

---

## Executive Summary

| Phase 6B.4 Question | Primary Evidence-Supported Root Cause | Category |
|---|---|---|
| **1. Zero TP on two 60 m val events (`2017/499999_8`, `2021/869091_219`)** | **Absent/negative optical burn separability** in S2 L2A (`Cohen's d(dNBR) = -0.349` and `-0.191`; raw single-feature `dNBR PR-AUC = 0.000112` and `0.000105`, **0.63–0.64× random**). Pre-fire pixels inside `label==1` were already 69–89% `SCL==5` (non-vegetated/bare soil). **Not** caused by acquisition timing (post-fire was 1–2 days after fire end) and **not** primarily by 60 m resolution (60 m event `2020/786775_345` has `d = +1.953`, model `PR-AUC = 0.419–0.497`). | **Data / label / observability** |
| **2. Large train–val generalisation gap (`train PR-AUC ≈ 0.92–0.97` vs. `val ≈ 0.08`)** | **Severe spatial pixel duplication (`4.90×`) across only 9 train events**, dominated by a single 20 m event (`2019/662850_102` = **83.1%** of all unique burned train pixels). `77,056` summed burned patch pixels represent only **`15,713` unique burned pixels**. Over 42 epochs of `S1`, each unique burned pixel is seen ~206× on average (up to 279× for `2020/744130_40`), driving Soft Dice loss gap onset at **Epoch 17** for `S1`, `A1`, and `A2`. | **Data volume + patch sampling** |
| **3. High macro 4-event PR-AUC variability across seeds (`0.0812 ± 0.0471`)** | **Checkpoint selection on noisy pooled val PR-AUC dominated by the single 20 m event (`2020/794018_404`, 60.8% of valid burn pixels)** coupled with early stopping. `A3_d4_seed2024` locked its `best_pr_auc.pth` on an **Epoch 3** 20 m spike (`20m PR-AUC = 0.1693`, `786775_345 = 0.0032`) and stopped at Epoch 18 while `macro4` was still rising (`0.0432 → 0.0919`). | **Evaluation / model selection** |
| **4. False positives on `2020/743489_37`** | **Zero mask leakage** (0 cloud/shadow, sea, nodata, or `label==2` pixels leaked into valid masks). Event is **not** globally cloud-only (`2,100,983` clear-land pixels, `63.63%`); only the `144` `label==1` pixels are 100% cloud-occluded post-fire. FPs (`411` for `S1`, `97` for `A1`) are **90.0–97.9% `SCL==5` bare soil** with **strong burn-like spectral darkening (`dNBR = +0.373` to `+0.401` vs. TN `-0.031`)**, located `> 20 px` from `label==1`, with **0.00–0.49% within 3 px of cloud/shadow** and **0.00% within 3 px of `label==2`**, but **enriched near coastal/sea edges (`37.1–45.7%` within 3 px of sea vs. `12.6–13.2%` for TN)**. | **Background spectral confusion / possible unlabelled changes + coastal edge** |

---

## Investigation A — Difficult 60 m Validation Events

### A.1 Full Validation Event Comparison (with Exact Acquisition Dates from `FLOGA-annotations/polygons/v2/*.shp`)

| Event ID | Collection (approx. res) | S2 Tile(s) | Fire Dates (Start..End) | S2 Pre / Post (offsets; total gap) | Raster `H×W` | Patches (valid / pos) | Valid px (%) | Raw / Valid `label==1` | `label==2` px | Cloud / Shadow after (%) | Nodata / Sea (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2017/499999_8` | `sen2_60` (`70.0 m`) | `T34SDJ, T34TDK` | `2017-08-24..2017-08-24` | `2017-08-20` (4d bef) / `2017-08-25` (1d aft); `5d` | `544×2065` | `27 / 2` | `746,448` (`66.45%`) | `132 / 132` (`100.0%`) | `1,131` | `0.24% / 0.00%` | `2.31% / 12.69%` |
| `2021/869091_219` | `sen2_60` (`69.2 m`) | `T34SEJ, T34SFJ` | `2021-07-08..2021-07-15` | `2021-06-27` (11d bef) / `2021-07-17` (2d aft); `20d` | `1602×2061` | `59 / 1` | `2,673,177` (`80.96%`) | `460 / 443` (`96.3%`) | `392` | `7.62% / 1.75%` | `1.36% / 8.20%` |
| `2020/786775_345` | `sen2_60` (`69.4 m`) | `T34SDJ` | `2020-09-15..2020-09-22` | `2020-09-13` (2d bef) / `2020-09-25` (3d aft); `12d` | `1595×2055` | `37 / 2` | `814,305` (`24.84%`) | `464 / 377` (`81.25%`) | `112` | `11.11% / 0.61%` | `44.46% / 19.61%` |
| `2020/794018_404` | `sen2_20` (`23.2 m`) | `T35SLD, T35SMD` | `2020-10-06..2020-10-13` | `2020-10-04` (2d bef) / `2020-10-14` (1d aft); `10d` | `4831×6214` | `15 / 1` | `256,202` (`0.85%`) | `1,702 / 1,484` (`87.19%`) | `0` | `0.15% / 0.12%` | `59.36% / 39.59%` |
| `2020/743489_37` | `sen2_60` (`69.2 m`) | `T34SEJ` | `2020-04-14..2020-04-21` | `2020-04-08` (6d bef) / `2020-04-28` (7d aft); `20d` | `1602×2061` | `59 / 0` | `2,100,983` (`63.63%`) | `144 / 0` (`0.0%`) | `96` | `18.72% / 4.50%` | `1.36% / 8.20%` |

*(Pre-fire cloud/shadow percentages: `2017/499999_8` = `16.38% / 2.12%`, `2021/869091_219` = `0.12% / 0.03%`, `2020/786775_345` = `0.60% / 0.00%`, `2020/794018_404` = `0.16% / 0.00%`, `2020/743489_37` = `5.94% / 0.61%`. Approximate metric resolution reflects the `EPSG:4326` degree-grid resampling reported in GeoTIFF metadata.)*

### A.2 Spectral Separability, SCL Composition & Spatial Geometry of `label==1`

| Event ID | `SCL` before on `label==1` | `SCL` after on `label==1` | Spatial `label==1` bbox (`span H×W`; valid comps) | Dist. to cloud/shadow (med) | `dNBR` pos (mean ± std) | `dNBR` neg (mean ± std) | `NBR` pre → post (pos) | Cohen's `d` (`dNBR` / `dNDVI` / `ΔSWIR2`) | Raw `dNBR` PR-AUC (lift vs. random) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `2017/499999_8` | `{4: 41, 5: 91}` (`68.9%` `SCL=5`) | `{4: 42, 5: 90}` | `y[506:521], x[659:672]` (`16×14`; `1` comp: `[132]`) | `> 20 px` (`26.25` px*) | `+0.0070 ± 0.0087` | `+0.0137 ± 0.0258` | `0.054 → 0.047` | **`-0.349`** / `+0.307` / `+0.139` | **`0.000112`** (`0.63×` vs. `0.000177`) |
| `2021/869091_219` | `{4: 52, 5: 408}` (`88.7%` `SCL=5`) | `{4: 26, 5: 434}` | `y[676:695], x[1844:1881]` (`20×38`; `3` comps: `[433, 9, 1]`) | `31.0 px`* | `-0.0112 ± 0.0314` | `-0.0028 ± 0.0537` | `-0.004 → +0.007` | **`-0.191`** / `+0.243` / `+0.608` | **`0.000105`** (`0.64×` vs. `0.000166`) |
| `2020/786775_345` | `{2: 1, 4: 285, 5: 178}` (`61.4%` `SCL=4`) | `{2:15, 3:27, 4:61, 5:296, 7:5, 8:34, 9:26}` | `y[782:829], x[1266:1293]` (`48×28`; `3` comps: `[228, 148, 1]`) | `5.83 px` | **`+0.2144 ± 0.1583`** | `-0.0092 ± 0.0341` | `0.190 → -0.025` | **`+1.953`** / `+1.547` / `+1.962` | **`0.333004`** (`719.28×` vs. `0.000463`) |
| `2020/794018_404` | `{4: 2, 5: 1700}` (`99.9%` `SCL=5`) | `{3:144, 5:1484, 8:74}` | `y[2631:2692], x[6086:6144]` (`62×59`; `1` comp: `[1484]`) | `9.85 px` | **`+0.1729 ± 0.0800`** | `-0.0025 ± 0.0454` | `0.058 → -0.115` | **`+2.696`** / `+1.849` / `+2.333` | **`0.135979`** (`23.48×` vs. `0.005792`) |
| `2020/743489_37` | `{4: 78, 5: 32, 11: 34}` | `{8: 11, 9: 132, 10: 1}` (`100%` cloud!) | `y[856:867], x[940:967]` (`12×28`; `0` valid) | `0 px` (covered) | `N/A` | `-0.0311 ± 0.1395` | `N/A` | `N/A` | `N/A` |

*Note: For Investigation A, `valid_dist_to_cloud_shadow_median_px` was computed with full distance transform in the event raster (not capped at 20 px), showing both zero-TP events are > 26 px from any cloud or shadow pixel. Neither touches image edges.*

![Optical dNBR Separability on FLOGA Validation Events](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_a_dnbr_separability.png)

### A.3 Comparison Against All 9 Training Events (Why the Model Never Learns Zero-`dNBR` Fires)

| Train Event ID | Sensor | S2 Tile(s) | Fire Dates | S2 Pre / Post (offsets; gap) | Pos Patches / Summed px | `dNBR` pos / neg mean | Cohen's `d` (`dNBR`) |
|---|---|---|---:|---:|---:|---:|---:|
| `2017/501230_16` | `S2_60m` | `T34TDK, T34TEK` | `2017-06-29..07-11` | `06-26` (3d) / `07-13` (2d); `17d` | `5 / 655` | `+0.1450 / +0.0279` | **`+1.966`** |
| `2017/519057_417` | `S2_60m` | `T34TDK, TDL, TEK, TEL` | `2017-09-18..09-20` | `09-14` (4d) / `10-04` (14d); `20d` | `4 / 5,884` | `+0.1643 / -0.0007` | **`+2.761`** |
| `2019/662850_102` | `S2_20m` | `T34SGH, T35SKC` | `2019-07-04..07-10` | `06-30` (4d) / `07-20` (10d); `20d` | `12 / 65,265` | `+0.4857 / +0.0186` | **`+3.851`** |
| `2020/742837_34` | `S2_60m` | `T34SEG` | `2020-04-12..04-19` | `03-24` (19d) / `04-28` (9d); `35d` | `5 / 735` | `+0.2471 / -0.0283` | **`+1.740`** |
| `2020/744130_40` | `S2_60m` | `T34TEL` | `2020-04-16..04-23` | `04-13` (3d) / `04-26` (3d); `13d` | `9 / 1,589` | `+0.0547 / -0.0520` | **`+1.343`** |
| `2020/786481_337` | `S2_60m` | `T34SFG` | `2020-09-14..09-21` | `09-12` (2d) / `09-22` (1d); `10d` | `5 / 895` | `+0.1976 / -0.0036` | **`+1.695`** |
| `2021/869475_233` | `S2_60m` | `T34SGH, T35SKC` | `2021-07-09..07-16` | `07-04` (5d) / `07-19` (3d); `15d` | `2 / 288` | `+0.1421 / +0.0032` | **`+3.155`** |
| `2021/881961_635` | `S2_60m` | `T34SGG` | `2021-08-11..08-18` | `08-08` (3d) / `08-23` (5d); `15d` | `5 / 865` | `+0.0978 / -0.0175` | **`+2.720`** |
| `2021/882005_641` | `S2_60m` | `T34SGH, T35SKC` | `2021-08-11..08-18` | `08-08` (3d) / `08-23` (5d); `15d` | `5 / 880` | `+0.0970 / -0.0186` | **`+2.437`** |

### A.4 Evidence-Based Verdict on Zero-TP 60 m Events

1. **Ruled out — Acquisition timing:** Both `2017/499999_8` (pre 4d before, post 1d after, total gap 5d) and `2021/869091_219` (pre 11d before, post 2d after, total gap 20d) are imaged tightly around the recorded fire window — tighter than or equal to train events (`10–35d` gaps).
2. **Ruled out — Cloud/shadow occlusion or spatial cropping:** `2017/499999_8` has `132/132` (`100%`) valid `label==1` pixels (`> 26 px` from clouds); `2021/869091_219` has `443/460` (`96.3%`) valid (`31 px` from clouds). Neither touches image borders.
3. **Ruled out — 60 m resolution as the sole cause:** `2020/786775_345` is in the same `sen2_60_mod_500` collection (`~69.4 m`) and `T34SDJ` tile as `2017/499999_8`, yet yields **`d = +1.953`**, raw `dNBR PR-AUC = 0.3330`, and model `PR-AUC = 0.4193` (`S1`) / `0.4973` (`A1` macro ckpt) — **beating the raw `dNBR` baseline**. All 8 `60 m` training events also exhibit `d = +1.343 to +3.155`.
4. **Confirmed cause — Absent/negative optical burn separability in S2 L2A:** Across every single training event (`9/9`), `dNBR` Cohen's `d ≥ +1.343`. On `2017/499999_8` (`d = -0.349`, `dNBR` 90th percentile `+0.0184` vs. unburned mean `+0.0137`) and `2021/869091_219` (`d = -0.191`, `dNBR` mean `-0.0112`), the burned labels are **indistinguishable from — or slightly lower in `dNBR` than — unburned background** (`raw dNBR PR-AUC < random`). Note `2021/869091_219` shows a modest positive `ΔSWIR2` shift (`d = +0.608`), far smaller than `2020/786775_345` (`+1.962`) or `2020/794018_404` (`+2.333`).
5. **Plausible physical/label explanations (NOT asserted without external imagery/field inspection):** Low-severity surface/understory burning under intact canopy or sparse dry grass (already 69–89% `SCL==5` before fire), vector polygon date/location error in the Hellenic Fire Service record, or sub-70 m mixed-pixel dilution. Because external higher-resolution confirmation (e.g., 10/20 m S2 or SAR) has not been inspected for those two events, **neither event should be silently removed from validation**; instead, they should be **reported both unfiltered and stratified by optical-observability tier**.

---

## Investigation B — Overfitting, Spatial Duplication & Seed Variability

### B.1 Exact Positive-Patch Spatial Pixel Duplication Inside `train`

Stride-128 / fire-centered patching generated `52` positive patches across the 9 training events, causing severe spatial duplication of the exact same geographic pixels:

| Train Event ID | Sensor | Positive Patches | Summed Burned px in Patches | **Unique Burned px** | Duplication Factor | Share of All Unique Burned Train px |
|---|---|---:|---:|---:|---:|---:|
| `2019/662850_102` | `S2_20m` | `12` | `65,265` | **`13,053`** | **`5.00×`** | **`83.1%`** |
| `2017/519057_417` | `S2_60m` | `4` | `5,884` | `1,471` | `4.00×` | `9.4%` |
| `2020/744130_40` | `S2_60m` | `9` | `1,589` | `239` | **`6.65×`** | `1.5%` |
| `2020/786481_337` | `S2_60m` | `5` | `895` | `179` | `5.00×` | `1.1%` |
| `2021/882005_641` | `S2_60m` | `5` | `880` | `176` | `5.00×` | `1.1%` |
| `2021/881961_635` | `S2_60m` | `5` | `865` | `173` | `5.00×` | `1.1%` |
| `2020/742837_34` | `S2_60m` | `5` | `735` | `147` | `5.00×` | `0.9%` |
| `2021/869475_233` | `S2_60m` | `2` | `288` | `144` | `2.00×` | `0.9%` |
| `2017/501230_16` | `S2_60m` | `5` | `655` | `131` | `5.00×` | `0.8%` |
| **TOTAL (`9` events)** | — | **`52`** | **`77,056`** | **`15,713`** | **`4.90×`** | **`100.0%`** |

With a `7.77M`-parameter U-Net (`~494` trainable parameters per **unique** burned training pixel), `S1` exposed each unique positive patch `42×` → **`~206` effective views per unique burned pixel** (and `279×` for `2020/744130_40`, `210×` for `2019/662850_102`).

### B.2 Run-by-Run Generalisation Gap & Checkpoint-Selection Audit (`S1`, `A1`, `A2`, `A3`)

| Metric | `S1_strat_pos1` (no aug, s42) | `A1_d4_seed42` (D4, s42) | `A2_d4_seed123` (D4, s123) | `A3_d4_seed2024` (D4, s2024) |
|---|---:|---:|---:|---:|
| Epochs / Stop reason | `42` (`early_stop`) | `33` (`early_stop`) | `50` (`max_epochs`) | `18` (`early_stop`) |
| Total pos-patch exposures (`ep × 52`) | `2,184` | `1,716` | `2,600` | `936` |
| `best_pr_auc` epoch / `best_macro` epoch | `27 / 27` | `18 / 32` | `38 / 49` | **`3 / 18`** |
| Train PR-AUC @ best / final | `0.9487 / 0.9674` | `0.8142 / 0.9236` | `0.9358 / 0.9296` | `0.7694 / 0.9319` |
| Val pooled PR-AUC @ best | `0.0785` | `0.0823` | `0.0754` | **`0.0914`** |
| **PR-AUC gap (Train − Val) @ best** | **`+0.8703`** | `+0.7319` | `+0.8604` | `+0.6780` |
| Val `20 m` PR-AUC @ best | `0.1152` | `0.1199` | `0.1233` | **`0.1693`** |
| Val `macro4` PR-AUC (`best_pr` / `best_macro` ckpt) | `0.1337 / 0.1337` | `0.1339 / 0.1531` | `0.0666 / 0.1225` | **`0.0432 / 0.0919`** |
| `2020/786775_345` PR-AUC (`best_pr` / `best_macro`) | `0.4193 / 0.4193` | `0.4153 / 0.4973` | `0.1427 / 0.3837` | **`0.0032 / 0.2342`** |
| Dice loss gap @ best / max / final | `0.0680 / 0.1488 / 0.1471` | `0.0568 / 0.1159 / 0.1106` | `0.0740 / 0.1375 / 0.1228` | `0.0198 / 0.0474 / 0.0366` |
| **Dice gap onset (`>0.05` × 2 consec. ep)** | **`Ep 17`** | **`Ep 17`** | **`Ep 17`** | `None` (stopped `Ep 18`) |
| Weighted BCE gap (final) | `+0.0078` | `+0.0084` | `+0.0007` | `+0.0056` |
| Val pooled / `macro4` PR-AUC std (ep 5+) | `0.0064 / 0.0270` | `0.0132 / 0.0437` | `0.0167 / 0.0334` | `0.0039 / 0.0193` |

![Overfitting Gaps S1 vs D4 Seeds](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_b_overfitting_gaps.png)

### B.3 Strongest Evidence-Supported Causes of Overfitting & Seed Variance

1. **Pixel memorisation from `4.90×` duplication + 9-event bottleneck:** D4 geometric augmentation genuinely lowered the final Soft Dice loss gap (`0.1471 → 0.1106–0.1228`) and reduced final `train PR-AUC` (`0.9674 → 0.9236–0.9319`), but **could not delay overfitting onset** (`Ep 17` across all three runs reaching ≥ 33 epochs) because D4 creates rotated/flipped copies of the exact same `15,713` pixels and `2019/662850_102` spectral signature (`83.1%` of unique burned pixels).
2. **Pooled `PR-AUC` checkpointing amplifies `macro4` seed variance:** In validation, `2020/794018_404` (`20 m`) holds `1,484 / 2,436` (**60.9%**) of all valid burned pixels. Consequently, pooled `val PR-AUC` heavily tracks `2020/794018_404` and **ignores multi-event stability**.
   - `A3_d4_seed2024` hit an early noisy `20 m` spike at **Epoch 3** (`20m = 0.1693`, `786775_345 = 0.0032`, `macro4 = 0.0432`), never beat that pooled score before early stopping at `Ep 18`, yet its `macro4` was still climbing (`0.0919` at `Ep 18`).
   - Across `A1/A2/A3`, `best_macro` ckpts are dramatically more consistent (`0.1531`, `0.1225`, `0.0919`; `786775_345`: `0.4973`, `0.3837`, `0.2342`) than `best_pr_auc` ckpts (`0.1339`, `0.0666`, `0.0432`).

---

## Investigation C — Cloud-Occluded Event `2020/743489_37` False Positives

### C.1 Usability & Mask Integrity

- **Is `2020/743489_37` "cloud-only"?** **No.** It contains **`2,100,983` usable clear-land pixels (`63.63%` of the `1602×2061` raster, `59` valid patches)**. Only the **`144` raw `label==1` pixels** (`y[856:867], x[940:967]`) are 100% occluded by post-fire cloud/cirrus (`SCL_after = {8: 11, 9: 132, 10: 1}`).
- **Mask leakage check (all 59 valid patches):** **`{cloud_shadow: 0, sea: 0, nodata: 0, label2: 0}`** — zero mask leakage into `valid_mask`.

### C.2 False-Positive Spectral & Spatial Forensics

| Forensic Metric | `S1_strat_pos1` (`@ thr=0.75`) | `A1_d4_seed42` (`@ thr=0.94`) | Background `TN` (`2.10M` px) |
|---|---:|---:|---:|
| False positive pixels (`FP rate`) | `411` (`0.000196`) | `97` (`0.000046`) | — |
| Connected FP components (`top 5` sizes) | `26` (`[105, 39, 39, 35, 32]`) | `6` (`[52, 25, 8, 6, 5]`) | — |
| **`SCL_after` on FP** | `{4: 39, 5: 370, 7: 2}` (**`90.0%` `SCL=5`**) | `{4: 2, 5: 95}` (**`97.9%` `SCL=5`**) | `SCL=4: 84.36%`, **`SCL=5: 14.71%`**, others `< 0.4%` |
| **`dNBR` mean** | **`+0.3725`** | **`+0.4007`** | **`-0.0311`** (`p99 = +0.5603`) |
| **`dNDVI` mean** | **`+0.2849`** | **`+0.3139`** | **`-0.0471`** |
| `NIR` post / `SWIR2` post / `B02` post mean | `0.309 / 0.331 / 0.170` | `0.273 / 0.323 / 0.166` | `0.423 / 0.241 / 0.158` |
| Within `3 px` of cloud/shadow | **`0.49%`** | **`0.00%`** | `12.80–12.85%` |
| Within `3 px` of `label==2` (other fire) | **`0.00%`** | **`0.00%`** | `0.05%` |
| **Within `3 px` of sea (`SCL==6` / sea mask)** | **`45.74%`** | **`37.11%`** | **`12.60–13.20%`** |
| Within `10 px` / min dist. to raw `label==1` | `0.00%` / **`> 20 px`** | `0.00%` / **`> 20 px`** | — |

*(Note: Distance checks in Investigation C used `max_r=20`, so `21.0` in `diagnostic_metrics.json` indicates `> 20 px`.)*

![False Positive Map on 2020/743489_37](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b4_diagnostic_audit/inv_c_cloud_fp_map.png)

### C.3 Interpretation

1. **Ruled out:** Cloud-edge artifacts (`0.00–0.49%` vs. `12.8%` TN baseline), shadow leakage (`0` px), and `label==2` other-fire border leakage (`0.00%`). All FP clusters lie `> 20 px` away from the cloud-covered `label==1` target fire.
2. **Confirmed spectral driver:** The model is responding strongly to **coherent eastern patches of `SCL==5` (bare soil / non-vegetated) exhibiting strong burn-like spectral darkening**: `dNBR = +0.373–0.401` (higher than **8 of 9** training fires!), `dNDVI = +0.285–0.314`, sharply lowered `NIR` (`0.423 → 0.273–0.309`), and elevated `SWIR2` (`0.241 → 0.323–0.331`). **Any optical model using `dNBR`-like cues would assign high scores to these pixels.**
3. **Additional spatial finding — coastal/sea-edge enrichment:** `37.1–45.7%` of FP pixels fall within `3 px` of the sea mask (**2.8–3.6×** the TN rate of `12.6–13.2%`). Visually in `inv_c_cloud_fp_map.png`, the largest FP clusters sit on high-`dNBR` eastern coastal/peninsular strips.
4. **Honest qualification:** Without external ground-truth verification, we cannot distinguish whether these eastern coastal high-`dNBR` clusters are (a) **unlabelled burn scars / agricultural burning** absent from the Hellenic Fire Service polygon catalogue, (b) **extreme soil/tidal moisture or bare-soil darkening** along coastlines, or (c) a combination. Notice that D4 augmentation (`A1`) already cut FPs by **76.4%** (`411 → 97` at each model's optimal threshold), though largely reflecting its higher calibration threshold (`0.94` vs. `0.75`).

---

## Investigation D — Ranked Recommendations (Controlled Experiments)

### D.1 Data & Label Improvements (Address the Root Bottlenecks)

| Rank | Proposed Action | Problem Addressed | Scientific Validity | Expected Impact | Bias Risk | Compute Cost |
|---:|---|---|---|---|---|---|
| **D1** | **Expand `FLOGA` training set** (selectively extract more complete 20 m + 60 m events from the HF archive — e.g., target 40–100+ diverse events instead of 9, respecting storage limits and zero geographic overlap with locked `val`/`test`). | Only 9 train fires; `2019/662850_102` holds `83.1%` of unique burned px; poor diversity of burn severities & backgrounds (incl. coastal bare soil). | **Very High** | **Very High** | **Low** (keep locked `val`/`test` footprints disjoint) | Medium (download + preprocess; **requires user approval**) |
| **D2** | **Eliminate `4.90×` positive-patch duplication in `train`** — either generate non-overlapping stride-256 patches **or** sample random `256×256` crops around unique burned polygons at epoch time (and cap per-event pixel dominance so `2019/662850_102` is balanced against 60 m fires). | Overfitting onset at `Ep 17`; `206–279×` memorisation of unique burned pixels. | **Very High** | **High** | **Low** (`train` only; zero change to `val`/`test`) | Very Low |
| **D3** | **Stratified diagnostic reporting of `val` events by optical observability tier** (do **NOT** delete `2017/499999_8`, `2021/869091_219`, or `2020/743489_37`; report both **All-event** metrics and **Spectrally observable** metrics: `2020/786775_345` + `2020/794018_404`, plus separate `2020/743489_37` FP rate). | Prevents misinterpreting physically unobservable / cloud-covered fires as model failures while preserving full transparency. | **Very High** | **High** (for valid model comparison) | **Low** (strictly additive reporting, never silent filtering) | Negligible |
| **D4** | **Optional read-only external check on `2017/499999_8`, `2021/869091_219`, and `2020/743489_37` FPs** (inspect S2 10/20 m imagery or SAR/EFFIS records to confirm whether `743489_37` eastern coastal clusters are unlabelled burns/tidal soil and whether the two 60 m fires were low-severity understory burns). | Resolves the remaining physical attribution ambiguity without modifying benchmark labels. | **High** | Medium (clarifies error ceiling) | **None** (read-only verification) | Low |
| **D5** | **Cross-sensor / domain-shift consideration for `burn2scar` pretraining** (keep `burn2scar` benchmark separate; if testing pretraining later, explicitly handle **L1C vs. L2A** radiometric shift and 1-date vs. 2-date encoder input mismatch). | Limited `FLOGA` burn examples. | Medium | Medium | Medium (L1C→L2A & single-date→bi-temporal shift) | Medium |

### D.2 Model, Selection & Training Improvements (No Architecture Change Yet vs. Next Phases)

| Rank | Proposed Action | Problem Addressed | Scientific Validity | Expected Impact | Bias Risk | Compute Cost |
|---:|---|---|---|---|---|---|
| **M1** | **Stabilise checkpoint selection & early stopping:** replace single-epoch pooled `PR-AUC` with **3-epoch rolling mean** or **composite `(pooled + macro4)` PR-AUC**, and raise early-stopping warmup from `10` to `15` epochs (or disallow selecting epochs `< 8` on noisy spikes). | `A3_d4_seed2024` stopping at `Ep 18` on an `Ep 3` 20 m spike; high `macro4` variance (`±0.0471`). | **Very High** | **High** (stability & fair model comparison) | **Low** (must lock rule identically before comparing MTU-Net / Siamese / WST-MTUNet) | Negligible |
| **M2** | **Stronger regularisation for small-N training:** test (one variable at a time) smaller model capacity (`base_filters=16`, ~4× fewer params), `weight_decay` (`1e-3`), `Dropout2D` in encoder/decoder, or `GroupNorm` vs. `BatchNorm` (especially important with `batch_size=4`). | `~494` params per unique burned train pixel; `BN` noise at `B=4`. | **High** | Medium–High | **Low** | Low (~10–15 min/run on MPS) |
| **M3** | **Domain-appropriate spectral/temporal augmentation** (mild per-scene brightness/gain jitter, slight band noise, and small pre/post radiometric shift jitter — **preserving** spectral ratios) and **explicit negative mining of coastal/bare-soil `SCL==5` hard negatives** in `train` only. | Reduces `SCL==5` coastal/bare-soil false positives (`dNBR` darkening confusers) and improves cross-event contrast invariance. | **High** | Medium | Low–Medium (must avoid destroying burn spectral physics) | Low |
| **M4** | **Controlled architecture comparison (`Siamese U-Net` & `WST-MTUNet`)** *only after* locking the common `FLOGA` benchmark improvements (D1/D2/D3/M1) so architectural gains are not drowned out by 9-event duplication and `Ep 3` checkpoint noise. | Core thesis goal: fair comparative deep learning across architectures. | **Very High** | High (once data/eval protocol is clean) | **Low** (strictly identical splits, sampling, loss, selection rule) | Medium |

### D.3 Recommended Execution Order (Do Not Implement Until Approved)

1. **Immediate low-cost protocol cleanup (no new downloads):** D2 (deduplicated/random-crop `train` sampling) + D3 (dual All-event / Observable-tier reporting) + M1 (stabilised checkpoint selection rule).
2. **Highest-leverage scientific upgrade (requires approval & storage estimate):** D1 (expand `FLOGA` training events with disjoint footprints).
3. **Controlled regularisation / augmentation check (one variable at a time):** M2 + M3 on the locked protocol with 3 seeds.
4. **Fair comparative benchmark:** Evaluate `Multi-Task U-Net` (`floga_1task_burn`), `Siamese U-Net`, and `WST-MTUNet` on the identical locked `FLOGA` split/protocol — keeping `burn2scar` scar-age and `Similipal` inference completely separate.

---

## Audit Verification Checklist

- [x] Read-only investigation: no training launched, no checkpoints/datasets/configs modified.
- [x] `test` split untouched and never loaded.
- [x] Exact shapefile acquisition dates verified from `FLOGA-annotations/polygons/v2/*.shp` for all 9 `train` and 5 `val` events.
- [x] All figures and CSV/JSON tables saved under `results/phase6b4_diagnostic_audit/`.
- [x] Physical explanations separated cleanly from verified statistics; zero unverified causal claims.
- [x] Stopped after producing this report — awaiting approval before implementing any fixes.
