# PyroTerra — A5 (Full WST-MTUNet) Overfitting & Model-Quality Diagnostic Audit

> **Audit Scope:** Strictly **READ-ONLY**, **validation-only** investigation (`63` paired+terrain-ready validation samples / `35` events; `34` observable).
> **Strict Isolation:** The locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, inspected, or evaluated (`test_set_accessed: false`). Existing A1–A6 code, checkpoints, histories, configs, reports, and manifests were **NOT** modified.
> **Note on Unavailable Artifacts:** Per-epoch intermediate activation norms/histograms, per-layer gradient norms, per-epoch FiLM `γ/β` standard deviations (A5 history CSVs logged means only), and saved per-event validation `.npz` files do not exist on disk. All internal FiLM, feature-norm, weight-share, calibration, and perturbation measurements below were extracted **read-only** from the saved `best` and `last` checkpoints on `split='val'` via [run_a5_diagnostic.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_overfitting_diagnostic/run_a5_diagnostic.py).

---

## Executive Summary of Root Causes

A5 (`WSTMTUNet`, `15,365,537` params) exhibits the largest validation–training loss gap among A1–A6 (`best_gap = +0.1631 ± 0.0452`, `final_gap = +0.2839 ± 0.0162`) due to **two distinct, measurable mechanisms**:

1. **Model capacity (+0.063 of the +0.104 excess final gap vs. A1):** Scaling pure Siamese width from `8.90M` (A1) to `14.52M` (A6) raises final gap from **`+0.1802 → +0.2431`** (`+0.0629`). A3 (`14.32M`) lands virtually identically at **`+0.2442`**.
2. **Architectural amplification (+0.040 residual excess final gap and +0.060 excess gap *at the best checkpoint*):** In [model.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/models/wst_mtunet/model.py#L235-L238), `WatershedContextModule` pools **terrain-modulated `f_film` (not spectral `f_temp`)** and passes `[f_temp, f_film, f_ws]` into `TriContextFusion`. Unbounded linear FiLM gains explode at `L3–L4` (up to `γ ∈ [-25.64, +44.77]` at best, `[-30.02, +52.91]` at last on S123), pushing `||f_film||` and `||f_ws||` to **`1.5×–2.2×`** the norm of `||f_temp||`, while static-polygon pooling acts as an event/location memorizer (consistent with A4's disproportionate `+0.2283` gap at only `9.60M` params).

---

## 1. Training & Validation Curve Analysis (A5 vs. A1, A3, A6)

Data source: [a5_seed_comparison.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_overfitting_diagnostic/a5_seed_comparison.csv) and `figures/01_a5_vs_a1_a3_a6_learning_curves.png`, `figures/02_a5_per_seed_bce_dice_decomposition.png`.

| Model | Seed | Epochs | Best Ep (`rComp`) | Min `val_loss` Ep | Peak `pAP` Ep | Onset Ep (`gap>0.05`, 3 ep) | `gap_at_best` | `gap_final` | `val_loss` Rebound | `rComp` Drop | `τ*` | Val Dice `@τ*` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** | `42` | `38` | `23` | `21` | `16` | `14` | `+0.0812` | `+0.1570` | `+0.0118` | `0.0150` | `0.75` | `0.8551` |
| **A1** | `123` | `30` | `15` | `29` | `15` | `18` | `+0.0042` | `+0.1721` | `-0.0125` | `0.0350` | `0.60` | `0.8638` |
| **A1** | `2024` | `42` | `27` | `30` | `11` | `14` | `+0.1273` | `+0.2115` | `-0.0051` | `0.0162` | `0.60` | `0.8476` |
| **A3** | `42` | `35` | `20` | `28` | `18` | `10` | `+0.0952` | `+0.2253` | `+0.0185` | `0.0576` | `0.10` | `0.8380` |
| **A3** | `123` | `40` | `25` | `25` | `16` | `18` | `+0.0733` | `+0.2374` | `+0.0803` | `0.0447` | `0.20` | `0.8547` |
| **A3** | `2024` | `46` | `31` | `30` | `11` | `16` | `+0.1337` | `+0.2697` | `+0.0619` | `0.0527` | `0.40` | `0.8507` |
| **A5** | `42` | `35` | `20` | `19` | `19` | `10` | **`+0.1111`** | **`+0.2807`** | `+0.0829` | `0.0541` | `0.45` | `0.8497` |
| **A5** | `123` | `45` | `30` | `35` | `9` | `16` | **`+0.1931`** | **`+0.2696`** | `+0.0032` | `0.0141` | `0.40` | `0.8255` |
| **A5** | `2024` | `37` | `22` | `36` | `11` | `14` | **`+0.1850`** | **`+0.3014`** | `+0.0175` | `0.0178` | **`0.80`** | `0.8161` |
| **A6** | `42` | `34` | `19` | `19` | `8` | `14` | `+0.0826` | `+0.2564` | `+0.0771` | `0.0536` | `0.70` | `0.8501` |
| **A6** | `123` | `47` | `32` | `31` | `22` | `6` | `+0.1251` | `+0.2497` | `+0.0412` | `0.0322` | `0.75` | `0.8535` |
| **A6** | `2024` | `35` | `20` | `32` | `18` | `12` | `+0.1054` | `+0.2233` | `+0.0137` | `0.0219` | `0.75` | `0.8535` |

**Key curve findings:**
- **Earlier/steeper gap formation at the selected checkpoint:** Mean `gap_at_best` is **`+0.1631`** for A5 vs. **`+0.0709`** (A1), **`+0.1007`** (A3), and **`+0.1043`** (A6). On S123 and S2024, A5 already carries a `+0.185–+0.193` generalization gap *at the saved best checkpoint*!
- **Checkpoint lag after peak pooled PR-AUC:** On A5 S123 (`best_ep=30` vs. `peak_pAP_ep=9`, lag `21` ep) and S2024 (`best_ep=22` vs. `peak_pAP_ep=11`, lag `11` ep), optimizing `rComp` (50% macro-observable PR-AUC) pushes selection deep into the overfitting regime where pooled PR-AUC has already eroded while training loss keeps dropping.
- **Post-best deterioration:** On A5 S42, `val_loss` rebounds sharply (`+0.0829`) and `rComp` drops `0.0541` after epoch 20. On S123 and S2024, `val_loss` stays relatively flat after `best_epoch` (`+0.0032`, `+0.0175`), meaning the widening final gap (`+0.270`, `+0.301`) is driven primarily by continued memorization of training loss downward.

---

## 2. Architecture-Level Diagnostic

### 2.1 Parameter Distribution Across Submodules

| Model | Shared/Temp Encoder | Terrain Encoder | Temp Fusions | FiLM Blocks | Watershed / Tri Fusions | Decoder | Head | Total | Non-Spectral Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** | `4,715,936` | `0` | `1,049,536` | `0` | `0` | `3,135,360` | `33` | `8,900,865` | `0.0%` |
| **A3** | `4,715,936` | `4,714,784` | `1,049,536` | `700,352` | `0` | `3,135,360` | `33` | `14,316,001` | `37.8%` |
| **A4** | `4,715,936` | `0` | `1,049,536` | `0` | `700,352` | `3,135,360` | `33` | `9,601,217` | `7.3%` |
| **A5** | `4,715,936` | `4,714,784` | `1,049,536` | `700,352` | `1,049,536` | `3,135,360` | `33` | **`15,365,537`** | **`42.1%`** |
| **A6** | `7,704,808` | `0` | `1,717,088` | `0` | `0` | `5,096,576` | `41` | `14,518,513` | `0.0%` |

- **Critical structural imbalance:** In A5, the **terrain encoder (`4.71M`) is equal in size to the entire Siamese spectral encoder (`4.72M`)**, even though it only encodes 5 smooth static topographic channels (`elev, slope, sin/cos aspect, rel_elev`)! Together with `film_blocks` (`0.70M`) and `tri_fusions` (`1.05M`), **`42.1%`** (`6.46M`) of A5's parameters sit in the conditioning stack, with `Dropout2d(0.2)` placed *only* at the end of the two encoders (zero dropout in stages `L0–L3`, FiLM, `tri_fusions`, or decoder) and weak global `weight_decay=1e-4`.
- **GroupNorm:** All stages use `GroupNorm(8)` (identical across A1, A3, A4, A5, A6); GroupNorm itself is **not** causing A5's excess gap.

### 2.2 FiLM `γ / β` Distributions & Feature Magnitudes (Validation, Saved Checkpoints)

Full per-layer tables are in [a5_architecture_diagnostic.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_overfitting_diagnostic/a5_architecture_diagnostic.json) and `figures/04_a5_architecture_film_watershed_diagnostics.png`.

| Seed / Stage | `L0` `γ` (min..max) | `L3` `γ` (min..max) | `L4` `γ` mean ± std (min..max) | `L4` `β` mean ± std | `L4` Norms `||t|| / ||f|| / ||w||` | `L4` `w/t` |
|---|---|---|---|---|---|---:|
| **S42 `best`** | `1.007 ± 0.114` (`-0.15..+2.57`) | `0.916 ± 0.704` (`-17.35..+14.54`) | `1.040 ± 0.959` (`-18.47..+21.80`) | `+0.110 ± 1.107` | `17.20 / 38.09 / 35.66` | **`2.07×`** |
| **S42 `last`** | `1.007 ± 0.119` (`-0.43..+2.39`) | `0.894 ± 0.804` (`-23.85..+28.17`) | `1.016 ± 0.884` (`-15.69..+17.36`) | `+0.111 ± 1.083` | `16.73 / 36.56 / 33.80` | **`2.02×`** |
| **S123 `best`** | `1.007 ± 0.152` (`-0.16..+1.99`) | `1.125 ± 0.826` (`-16.21..+23.43`) | `1.066 ± 1.454` (`-25.64..+44.77`) | `-0.184 ± 0.707` | `13.24 / 21.56 / 14.96` | `1.13×` |
| **S123 `last`** | `1.002 ± 0.157` (`-0.29..+2.15`) | `1.101 ± 0.803` (`-15.83..+23.33`) | `1.056 ± 1.737` (**`-30.02..+52.91`**) | `-0.264 ± 0.895` | `13.27 / 24.63 / 16.97` | `1.27×` |
| **S2024 `best`** | `1.002 ± 0.114` (`-1.17..+3.27`) | `1.039 ± 0.325` (`-3.71..+8.55`) | `0.995 ± 0.345` (`-5.55..+7.49`) | `-0.094 ± 0.159` | `16.40 / 20.29 / 18.49` | `1.13×` |
| **S2024 `last`** | `1.006 ± 0.115` (`-1.15..+3.58`) | `1.082 ± 0.445` (`-4.26..+13.17`) | `1.038 ± 0.476` (`-9.26..+11.72`) | `-0.108 ± 0.229` | `16.85 / 20.85 / 19.45` | `1.15×` |

**Two striking mechanistic findings:**
- **Unbounded FiLM severely skews representation scale across seeds:** On S42 and S123, unconstrained `γ = 1 + gamma_raw` swings wildly negative and positive (e.g., `-25.6` to `+44.8` on S123 `best`), inflating `||f_film||` and `||f_ws||` to **`1.5×–2.2×`** the norm of `||f_temp||`. On S2024, `γ` stays ~`3–4×` tighter (`std=0.345` vs `0.959/1.454`).
- **Equal `TriContextFusion` weight norms amplify the magnitude imbalance:** Across all 5 levels and all 3 seeds, `TriContextFusion` 1×1 conv weight-norm shares remain nearly uniform (`f_temp`: `0.327–0.335`, `f_film`: `0.331–0.338`, `f_ws`: `0.332–0.337`). Consequently, **at `L3–L4` on S42 (`||f_temp||=17.2`, `||f_film||=38.1`, `||f_ws||=35.7`), the terrain-modulated and watershed-pooled branches carry ~`81%` of the pre-norm input magnitude entering `TriContextFusion`'s `GroupNorm`, drowning out pure `f_temp` (`~19%`)!**

### 2.3 Inference-Time Component Sensitivity Probes (Read-Only, Validation Only)

*(Caution: zeroing/neutralizing branches at inference time tests learned reliance/sensitivity, NOT retrained ablation performance.)*

| Perturbation | S42 `Δ pAP` / `Δ mObs` | S123 `Δ pAP` / `Δ mObs` | S2024 `Δ pAP` / `Δ mObs` | Interpretation |
|---|---:|---:|---:|---|
| **`zero_ws` (`f_ws = 0`)** | `-0.0093` / `+0.0012` | **`+0.0124`** / **`-0.0216`** | **`+0.0132`** / **`-0.0447`** | Watershed context **hurts pooled PR-AUC on 2/3 seeds** while **helping macro-observable PR-AUC** (small fires) on 2/3 seeds. |
| **`neutral_film` (`γ=1, β=0`)** | **`-0.0398`** / **`-0.0459`** | `-0.0000` / `-0.0120` | `+0.0063` / `-0.0085` | Heavy seed divergence: S42 relies strongly on FiLM; S123 & S2024 barely lose (or gain) pooled PR-AUC without it. |
| **`neutral_both` (temporal only)** | `-0.0340` / `-0.0318` | `+0.0013` / `-0.0317` | `+0.0136` / `-0.0363` | Consistent pattern: conditioning stack **consistently helps `mObs` (`-0.032` to `-0.036` when removed)**, while **mixed/harmful on pooled PR-AUC** for S123/S2024. |

---

## 3. Seed-Level Instability & Calibration (`τ* = 0.45, 0.40, 0.80`)

See `figures/03_a5_threshold_pr_calibration.png`.

| Seed | `τ*` | Val Dice `@τ*` | Val Dice `@0.50` (`Δ`) | Plateau `≤0.01` (`count`) | `ECE (10-bin)` | `Brier` | Mean Prob − Prevalence (`bias`) |
|---:|---:|---:|---:|---|---:|---:|---:|
| **`42`** | `0.45` | `0.8497` | `0.8496` (`+0.0001`) | `[0.10..0.80]` (`15`) | **`0.0120`** | **`0.0195`** | `-0.0039` (slightly under-confident) |
| **`123`** | `0.40` | `0.8255` | `0.8255` (`+0.0000`) | `[0.10..0.85]` (`16`) | `0.0181` | `0.0231` | `-0.0012` (well centered) |
| **`2024`** | **`0.80`** | `0.8161` | `0.8014` (`+0.0147`) | **`[0.60..0.85]` (`6`)** | **`0.0227`** | **`0.0270`** | **`+0.0099` (over-confident)** |

- **Why S2024 jumped to `τ*=0.80`:** S42 and S123 have wide flat plateaus spanning `0.10–0.85` where `τ*` and `τ=0.50` differ by `≤ 0.0001`. **S2024 is distinctly over-confident** (nearly double S42's ECE, positive probability bias `+0.0099` on an imbalanced dataset), collapsing its flat plateau to `[0.60..0.85]` and pushing optimal Dice threshold up to `0.80`.
- **High-variance validation events (`a5_dice_range` across the 3 seeds):**
  1. `95bf19a0` (`820` px, small, `3` basins): `0.8975 / 0.3826 / 0.8946` (range **`0.5148`**)
  2. `6487f121` (`8,628` px, medium, `5` basins, flat slope `z=-1.06`): `0.7012 / 0.8424 / 0.4690` (range **`0.3735`**)
  3. `3cad4ddc` (`185` px, small, `4` basins): `0.8953 / 0.8202 / 0.6697` (range **`0.2256`**)
  4. `0a137d2b` (`106` px, small, `6` basins): `0.3692 / 0.4082 / 0.5575` (range **`0.1883`**)
  5. `c90b185b` (`88,588` px, large, `10` basins, **extreme high elevation `z=+2.74`**): `0.2985 / 0.1905 / 0.1229` (range **`0.1757`**)

---

## 4. Dataset & Generalization Analysis (Validation Split Only)

Data source: [a5_event_level_validation_analysis.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_overfitting_diagnostic/a5_event_level_validation_analysis.csv) and `figures/05_a5_event_size_and_variance_val.png`.

- **Severe burned-pixel concentration:** Total validation burned pixels = **`1,115,002`** across `35` events (`34` observable). The **top 1 event (`abf18d65`) = `51.49%`**, **top 3 = `73.66%`**, **top 5 = `86.95%`**. Any change in pooled PR-AUC or Dice is dominated by just 3–5 fires!
- **Watershed coverage & N0400:** Validation watershed valid fraction is very high (`[0.9459, 1.0000]`, mean `0.9985`), with `3–13` unique HydroBASINS L12 polygons per event (median `5.0`). **Missing watershed values are NOT the cause of A5's instability.** Zero (`0`) `N0400`-baseline patches exist in the validation split.
- **Performance by fire size (`34` observable validation events, mean PR-AUC):**

| Fire Size Bin | `n` | A1 | A3 | **A5** | A6 | A5 Seed Std | Observation |
|---|---:|---:|---:|---:|---:|---:|---|
| **Small (`<1k` px)** | `14` | `0.5269` | `0.5458` | **`0.5743`** | `0.5528` | `0.0517` | **A5 leads** (`+0.0474` vs A1, `+0.0285` vs A3, `+0.0215` vs A6) |
| **Medium (`1k–50k` px)** | `14` | **`0.8841`** | `0.8700` | `0.8646` | `0.8777` | `0.0492` | A5 trails A1, A6, and A3 |
| **Large (`≥50k` px)** | `6` | `0.8445` | `0.8423` | **`0.8515`** | `0.8310` | `0.0259` | **A5 leads** on hard multi-basin fires (`b2dc67c1`: `0.7449` vs A3 `0.6221`, A6 `0.6705`; `c90b185b`: `0.4914` vs A6 `0.3674`), while trailing on clean giant fires (`abf18d65`: `0.9700` vs A3 `0.9879`, A6 `0.9874`) |

---

## 5. Comparison of A5 vs. A3 and A6 (Paired 34-Event Tests, Validation Only)

Pure-NumPy paired event-level bootstrap (`10,000` draws) + Wilcoxon signed-rank + Holm correction across the `34` observable validation events (extending NB26 to include **A6**):

| Contrast | Metric | Mean `Δ` | 95% Event Boot CI | `p_raw` | `p_holm` | `r_rb` | W / L / T |
|---|---|---:|---|---:|---:|---:|---|
| **A6 − A1** (Capacity) | PR-AUC | `+0.0056` | `[-0.0215, +0.0298]` | `0.3427` | `1.0000` | `+0.187` | `18 / 16 / 0` |
| **A3 − A6** (FiLM vs cap-matched) | PR-AUC | `-0.0041` | `[-0.0239, +0.0147]` | `0.7910` | `1.0000` | `-0.052` | `18 / 16 / 0` |
| **A5 − A6** (Full WST vs cap-matched) | PR-AUC | `+0.0071` | `[-0.0242, +0.0393]` | `0.6382` | `1.0000` | `+0.092` | `16 / 18 / 0` |
| **A5 − A3** (Adding watershed to FiLM) | PR-AUC | `+0.0112` | `[-0.0089, +0.0334]` | `0.7518` | `1.0000` | `+0.062` | `18 / 16 / 0` |
| **A5 − A1** (Full WST vs baseline) | PR-AUC | `+0.0127` | `[-0.0182, +0.0461]` | `0.6140` | `1.0000` | `+0.099` | `18 / 16 / 0` |
| **A6 − A1** (Capacity) | Dice `@τ*` | `+0.0178` | `[-0.0012, +0.0406]` | `0.1773` | `0.7190` | `+0.269` | `20 / 13 / 1` |
| **A3 − A6** (FiLM vs cap-matched) | Dice `@τ*` | `+0.0032` | `[-0.0181, +0.0241]` | `0.7132` | `1.0000` | `+0.072` | `17 / 17 / 0` |
| **A5 − A6** (Full WST vs cap-matched) | Dice `@τ*` | `+0.0040` | `[-0.0274, +0.0372]` | `0.5439` | `1.0000` | `+0.119` | `18 / 16 / 0` |
| **A5 − A3** (Adding watershed to FiLM) | Dice `@τ*` | `+0.0008` | `[-0.0272, +0.0284]` | `0.8175` | `1.0000` | `+0.045` | `20 / 14 / 0` |
| **A5 − A1** (Full WST vs baseline) | Dice `@τ*` | `+0.0218` | `[-0.0145, +0.0594]` | `0.1438` | `0.7190` | `+0.287` | `21 / 13 / 0` |

**Direct answers (distinguishing descriptive observations from statistical evidence):**
1. **Does A5's watershed module add measurable benefit over A3?** Descriptively **yes on macro-observable PR-AUC (`+0.0112`, driven by small fires and `b2dc67c1`)**, **no on pooled PR-AUC (`-0.0290`) or Val Dice (`-0.0174`)**, and **NO statistically significant difference** (`p_holm = 1.0000` on both metrics).
2. **Does A5's larger parameter count contribute to overfitting?** **Yes (strongly supported by A1→A6→A3→A5):** ~`60%` of A5's excess final gap over A1 (`+0.0629` of `+0.1037`) is reproduced by pure parameter scaling in A6 (`+0.2431` vs A1 `+0.1802`). The remaining ~`+0.040` stems from A5's unbounded-FiLM + watershed-pooling pathway.
3. **Does A6 explain A5's performance?** Partially: A6 matches A5 closely on `rComp` (`0.7696` vs `0.7766`), pooled PR-AUC (`0.8006` vs `0.7954`), and event-level Dice (`Δ=+0.0040, p_holm=1.0000`), while **dramatically beating A5 on seed stability** (`Dice std: ±0.0019 vs ±0.0173`, `τ*: 0.70–0.75 vs 0.40–0.80`). It does **not** fully replicate A5's descriptive advantage on small fires (`0.5528` vs `0.5743`) or the hard mountainous fire `b2dc67c1` (`0.6705` vs `0.7449`).
4. **Which architecture is most stable across seeds?** **A6** (lowest std on pooled PR-AUC `±0.0095`, Val Dice `±0.0019`, Val IoU `±0.0029`) and **A1** (lowest std on `rComp` `±0.0020`). **A5 is the least stable** on threshold calibration (`0.40–0.80`), Val Dice (`±0.0173`), and Val IoU (`±0.0255`).
5. **Event-category specialization:** Descriptively, A5 performs best on **small fires (`<1k` px)** and **complex multi-basin large fires (`b2dc67c1`, `c90b185b`)** — though validation sample counts (`n=14` small, `n=6` large) are underpowered for formal subgroup significance claims.

---

## 6. Reference Integrity Confirmation

Verified read-only after all diagnostic scripts completed:
- `A1_siamese_unet_baseline`: **`55/55` files + GeoTIFF Merkle unchanged**
- `A2_siamese_terrain_concat`: **`42/42` files unchanged**
- `A3_siamese_terrain_film`: **`42/42` files unchanged**
- `A4_siamese_watershed_context`: **`41/41` files unchanged**
- `A5_wst_mtunet_complete`: **`57/57` files + GeoTIFF Merkle unchanged**
- `A6_siamese_capacity_matched`: **`42/42` files unchanged**
- `Protected_V21_V27`: **`12/12` unchanged**
- Locked `66`-sample test set: **NOT accessed (`test_set_accessed: false`)**.
- GitHub push: **NOT performed**.

---

## 7. Final Evidence-Based Recommendation

**Selected Decision: `C` — Simplify the A5 architecture and conduct a separate experiment** (keeping original A5 strictly frozen and untouched as a comparison baseline).

**Why `C` over `A`, `B`, and `D`:**
- **Not `A` (keep unchanged):** Original A5 exhibits three confirmed structural pathologies — unbounded `γ ∈ [-25.6, +44.8]` (up to `+52.9` at `last`), `watershed_pool` consuming distorted `f_film` instead of `f_temp`, and `42.1%` non-spectral parameter share with zero conditioning dropout — causing `+0.2839` final gap and `τ*` swinging `0.40–0.80`.
- **Not `B` (regularization alone on unchanged A5):** Tuning `weight_decay`/dropout alone cannot fix the **structural feedback loop** where unbounded FiLM distorts feature scales `1.5×–2.2×` before pooling into `f_ws` and flooding `TriContextFusion`.
- **Not `D` (retire A5 prematurely):** A5 still achieves the **highest validation macro-observable PR-AUC (`0.7428`)**, strongest **small-fire PR-AUC (`0.5743`)**, and notable gains on **hard mountainous multi-basin fires (`b2dc67c1`: `+0.1227` vs A3)**. A simpler, bounded successor (`WST-MTUNet-v2`) deserves a clean validation-only test before discarding the terrain-watershed hypothesis.
- See [a5_regularization_recommendations.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_overfitting_diagnostic/a5_regularization_recommendations.md) for the exact ranked, single-variable controlled proposals.

**STOPPED as requested.** No code changes, retraining, or locked-test evaluations have been performed.
