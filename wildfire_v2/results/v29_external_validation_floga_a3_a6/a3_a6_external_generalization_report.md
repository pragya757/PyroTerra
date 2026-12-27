# PyroTerra V2.9 — A3 & A6 Zero-Shot External Geographic Generalization Report (Notebook 30)

> **Study Scope:** Extends Notebook 29 (`CaBuAr California → FLOGA V2 Greece/Aegean`, `0` bbox overlap, `IoU = 0.000000`) by evaluating frozen checkpoints for **A3 (`SiameseTerrainFiLMUNet`, `14.32M`)** and **A6 (`SiameseCapacityMatchedUNet`, `14.52M`)** under the **exact same protocol**. Zero retraining, zero fine-tuning, zero external normalization, zero threshold tuning, zero CaBuAr or FLOGA locked-test access.

## 1. Provenance & Protocol Parity
- **Evaluated events:** `44` non-test FLOGA V2 events (`43` non-zero burned: **`6 × 20 m`** native-resolution matched + **`37 × 60 m`** cross-resolution). Zero-burned event excluded from macro averages: `['2020/743489_37']`.
- **Locked-test protection:** FLOGA test events (`2019/637342_48`, `2021/887929_754`) and CaBuAr `66`-sample test set were **never accessed**.
- **Checkpoint SHA-256 verification:** All `6` A3/A6 checkpoints verified bit-identical against `reference_manifest_A3.json` and `reference_manifest_A6.json` (`checkpoint_hash_manifest.json`).
- **Locked CaBuAr thresholds `τ*` (42 / 123 / 2024):** `MTU-Net (0.45, 0.50, 0.60)`, `A1 (0.75, 0.60, 0.60)`, `A3 (0.10, 0.20, 0.40)`, `A5 (0.45, 0.40, 0.80)`, `A6 (0.70, 0.75, 0.75)`, `A7 (0.30, 0.70, 0.75)`.
- **Normalization:** Frozen CaBuAr train-only spectral & terrain stats verbatim (zero FLOGA stats computed). Bands loaded strictly by header name (`CANONICAL_S2_9`).

## 2. Consolidated Six-Model Zero-Shot External Results

### A. Native `20 m` Resolution Matched (`n = 6` events — isolates cross-region + radiometric shift)

| Model | Params | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---|---:|---:|---:|---:|
| **MTU-Net** | `7,853,921` | `0.3271 ± 0.1181` (`[0.104, 0.601]`) | `0.2900 ± 0.1143` (`[0.077, 0.564]`) | `0.2328` | `0.4093` | `0.3925` | `0.2895` |
| **A1: Siamese** | `8,900,865` | `0.3242 ± 0.1314` (`[0.097, 0.607]`) | `0.2862 ± 0.1283` (`[0.075, 0.558]`) | `0.2298` | `0.3159` | `0.3723` | `0.2891` |
| **A3: Terrain FiLM** | `14,316,001` | `0.4106 ± 0.0116` (`[0.136, 0.706]`) | `0.3591 ± 0.0269` (`[0.101, 0.639]`) | `0.2791` | `0.3835` | `0.5225` | `0.3506` |
| **A5: WST-MTUNet** | `15,365,537` | `0.3618 ± 0.0767` (`[0.131, 0.635]`) | `0.3250 ± 0.0746` (`[0.101, 0.602]`) | `0.2596` | `0.3707` | `0.4534` | `0.3261` |
| **A6: Cap-Matched** | `14,518,513` | `0.3106 ± 0.0623` (`[0.076, 0.603]`) | `0.2774 ± 0.0739` (`[0.075, 0.559]`) | `0.2167` | `0.3543` | `0.3545` | `0.2862` |
| **A7: A5-Lite** | `10,783,254` | `0.3174 ± 0.0990` (`[0.099, 0.600]`) | `0.2798 ± 0.1294` (`[0.078, 0.558]`) | `0.2235` | `0.3256` | `0.4041` | `0.2822` |

### B. Cross-Resolution `60 m` (`n = 37` non-zero events — adds `3×` spatial coarsening)

| Model | Params | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---|---:|---:|---:|---:|
| **MTU-Net** | `7,853,921` | `0.2537 ± 0.1821` (`[0.172, 0.340]`) | `0.2155 ± 0.1672` (`[0.142, 0.292]`) | `0.1671` | `0.3029` | `0.2066` | `0.2173` |
| **A1: Siamese** | `8,900,865` | `0.2981 ± 0.1215` (`[0.211, 0.386]`) | `0.2020 ± 0.1105` (`[0.134, 0.274]`) | `0.1416` | `0.4043` | `0.1634` | `0.2117` |
| **A3: Terrain FiLM** | `14,316,001` | `0.3845 ± 0.0701` (`[0.273, 0.494]`) | `0.3275 ± 0.0868` (`[0.231, 0.425]`) | `0.2539` | `0.4156` | `0.3468` | `0.3211` |
| **A5: WST-MTUNet** | `15,365,537` | `0.3898 ± 0.0550` (`[0.287, 0.492]`) | `0.3275 ± 0.0647` (`[0.238, 0.418]`) | `0.2483` | `0.4864` | `0.2992` | `0.3304` |
| **A6: Cap-Matched** | `14,518,513` | `0.2822 ± 0.0787` (`[0.188, 0.382]`) | `0.2371 ± 0.0756` (`[0.151, 0.330]`) | `0.1774` | `0.3470` | `0.2212` | `0.2454` |
| **A7: A5-Lite** | `10,783,254` | `0.3605 ± 0.1223` (`[0.262, 0.459]`) | `0.2813 ± 0.1093` (`[0.193, 0.373]`) | `0.2123` | `0.4308` | `0.2560` | `0.2884` |

### C. All Non-Zero Non-Test FLOGA Events Combined (`n = 43`)

| Model | Params | Macro PR-AUC (`95% CI`) | Macro Dice `@τ*` (`95% CI`) | Macro IoU `@τ*` | Macro Prec `@τ*` | Macro Rec `@τ*` | Macro Dice `@0.50` |
|---|---:|---|---|---:|---:|---:|---:|
| **MTU-Net** | `7,853,921` | `0.2639 ± 0.1732` (`[0.187, 0.345]`) | `0.2259 ± 0.1596` (`[0.155, 0.300]`) | `0.1763` | `0.3177` | `0.2325` | `0.2273` |
| **A1: Siamese** | `8,900,865` | `0.3017 ± 0.1222` (`[0.222, 0.385]`) | `0.2137 ± 0.1129` (`[0.147, 0.285]`) | `0.1540` | `0.3919` | `0.1926` | `0.2225` |
| **A3: Terrain FiLM** | `14,316,001` | `0.3881 ± 0.0602` (`[0.288, 0.493]`) | `0.3319 ± 0.0765` (`[0.241, 0.426]`) | `0.2574` | `0.4111` | `0.3713` | `0.3252` |
| **A5: WST-MTUNet** | `15,365,537` | `0.3859 ± 0.0545` (`[0.292, 0.480]`) | `0.3272 ± 0.0658` (`[0.244, 0.412]`) | `0.2499` | `0.4703` | `0.3207` | `0.3298` |
| **A6: Cap-Matched** | `14,518,513` | `0.2862 ± 0.0709` (`[0.199, 0.379]`) | `0.2427 ± 0.0702` (`[0.162, 0.329]`) | `0.1829` | `0.3480` | `0.2398` | `0.2511` |
| **A7: A5-Lite** | `10,783,254` | `0.3545 ± 0.1118` (`[0.265, 0.447]`) | `0.2811 ± 0.1052` (`[0.200, 0.365]`) | `0.2139` | `0.4161` | `0.2767` | `0.2875` |

### D. Pooled Pixel-Level Metrics — A3 & A6 Only (Exact Saved `TP/FP/TN/FN`)
> Note: Notebook 29's `external_per_event_metrics.csv` did not persist raw `tp/fp/tn/fn`, so pooled pixel metrics are reported strictly for **A3** and **A6** here. Cross-model comparisons use event-macro metrics (Sections 2A–2C).

| Cohort | Model | Pooled Dice `@τ*` | Pooled IoU `@τ*` | Pooled Prec `@τ*` | Pooled Rec `@τ*` | Pooled FP Rate `@τ*` | Pooled Dice `@0.50` |
|---|---|---:|---:|---:|---:|---:|---:|
| `20m_native_matched` | **A3: Terrain FiLM** | `0.1826 ± 0.0183` | `0.1005 ± 0.0111` | `0.1085` | `0.5849` | `0.00387` | `0.1909` |
| `20m_native_matched` | **A6: Cap-Matched** | `0.1430 ± 0.1500` | `0.0819 ± 0.0913` | `0.0986` | `0.3199` | `0.00458` | `0.1391` |
| `60m_cross_resolution` | **A3: Terrain FiLM** | `0.4773 ± 0.0287` | `0.3138 ± 0.0246` | `0.5034` | `0.4992` | `0.00021` | `0.4997` |
| `60m_cross_resolution` | **A6: Cap-Matched** | `0.3971 ± 0.0815` | `0.2499 ± 0.0632` | `0.5546` | `0.3127` | `0.00009` | `0.3934` |
| `ALL_43_nonzero` | **A3: Terrain FiLM** | `0.2190 ± 0.0192` | `0.1231 ± 0.0122` | `0.1370` | `0.5589` | `0.00204` | `0.2303` |
| `ALL_43_nonzero` | **A6: Cap-Matched** | `0.1660 ± 0.1465` | `0.0953 ± 0.0908` | `0.1214` | `0.3177` | `0.00233` | `0.1603` |

## 3. Prioritized Paired Event-Level Statistical Comparisons (`ALL_43_nonzero`, Holm Within 5-Contrast Primary Family)

### Primary 5-Contrast Family
1. `A3 - A6` (pr_auc): `Δ=+0.1019` (`95% CI [+0.0480, +0.1648]`), `p_raw=0.0014`, `p_holm=0.0057` (**SIG***), `r_rb=+0.558`, `W/L/T=31/12/0` | `A3 - A6` (dice_star): `Δ=+0.0892` (`95% CI [+0.0347, +0.1506]`), `p_raw=0.0075`, `p_holm=0.0225` (**SIG***), `r_rb=+0.542`, `W/L/T=22/10/11`
2. `A3 - A1` (pr_auc): `Δ=+0.0864` (`95% CI [+0.0451, +0.1317]`), `p_raw=0.0000`, `p_holm=0.0002` (**SIG***), `r_rb=+0.721`, `W/L/T=34/9/0` | `A3 - A1` (dice_star): `Δ=+0.1182` (`95% CI [+0.0742, +0.1662]`), `p_raw=0.0000`, `p_holm=0.0001` (**SIG***), `r_rb=+0.879`, `W/L/T=29/4/10`
3. `A3 - A5` (pr_auc): `Δ=+0.0022` (`95% CI [-0.0365, +0.0437]`), `p_raw=0.3588`, `p_holm=0.7176` (NS), `r_rb=-0.161`, `W/L/T=16/27/0` | `A3 - A5` (dice_star): `Δ=+0.0048` (`95% CI [-0.0306, +0.0454]`), `p_raw=0.4780`, `p_holm=0.4780` (NS), `r_rb=-0.139`, `W/L/T=14/20/9`
4. `A6 - A1` (pr_auc): `Δ=-0.0156` (`95% CI [-0.0511, +0.0164]`), `p_raw=0.6726`, `p_holm=0.7176` (NS), `r_rb=-0.074`, `W/L/T=19/24/0` | `A6 - A1` (dice_star): `Δ=+0.0290` (`95% CI [-0.0042, +0.0631]`), `p_raw=0.1207`, `p_holm=0.2413` (NS), `r_rb=+0.314`, `W/L/T=20/12/11`
5. `A3 - A7` (pr_auc): `Δ=+0.0336` (`95% CI [-0.0004, +0.0718]`), `p_raw=0.1964`, `p_holm=0.5891` (NS), `r_rb=+0.226`, `W/L/T=24/19/0` | `A3 - A7` (dice_star): `Δ=+0.0508` (`95% CI [+0.0152, +0.0916]`), `p_raw=0.0055`, `p_holm=0.0218` (**SIG***), `r_rb=+0.554`, `W/L/T=25/8/10`

### Supplementary Contrasts (Separately Holm-Adjusted Within 8 Contrasts)
- `A5 - A6` (pr_auc): `Δ=+0.0997` (`95% CI [+0.0585, +0.1429]`), `p_raw=0.0000`, `p_holm=0.0001` (**SIG***), `r_rb=+0.772`, `W/L/T=34/9/0` | `A5 - A6` (dice_star): `Δ=+0.0844` (`95% CI [+0.0481, +0.1233]`), `p_raw=0.0000`, `p_holm=0.0002` (**SIG***), `r_rb=+0.812`, `W/L/T=30/4/9`
- `A5 - A1` (pr_auc): `Δ=+0.0842` (`95% CI [+0.0504, +0.1198]`), `p_raw=0.0000`, `p_holm=0.0001` (**SIG***), `r_rb=+0.765`, `W/L/T=35/8/0` | `A5 - A1` (dice_star): `Δ=+0.1134` (`95% CI [+0.0769, +0.1516]`), `p_raw=0.0000`, `p_holm=0.0000` (**SIG***), `r_rb=+0.973`, `W/L/T=31/3/9`
- `A5 - A7` (pr_auc): `Δ=+0.0314` (`95% CI [+0.0059, +0.0567]`), `p_raw=0.0152`, `p_holm=0.0304` (**SIG***), `r_rb=+0.425`, `W/L/T=29/14/0` | `A5 - A7` (dice_star): `Δ=+0.0460` (`95% CI [+0.0193, +0.0724]`), `p_raw=0.0014`, `p_holm=0.0043` (**SIG***), `r_rb=+0.627`, `W/L/T=27/7/9`
- `A7 - A6` (pr_auc): `Δ=+0.0683` (`95% CI [+0.0280, +0.1121]`), `p_raw=0.0036`, `p_holm=0.0145` (**SIG***), `r_rb=+0.510`, `W/L/T=30/13/0` | `A7 - A6` (dice_star): `Δ=+0.0384` (`95% CI [+0.0043, +0.0765]`), `p_raw=0.0589`, `p_holm=0.0589` (NS), `r_rb=+0.383`, `W/L/T=21/11/11`

*(Full cohort-by-metric tables for `ALL_43_nonzero`, `60m_cross_resolution`, and `20m_native_matched` saved in `paired_statistical_comparison.csv`.)*

## 4. Direct Answers to the Six Scientific Questions
1. **Does terrain FiLM beat capacity-matched spectral-only (`A3 vs A6`)?** On `All 43`, PR-AUC `Δ = +0.1019` (`p_holm = 0.0057`, `W/L/T = 31/12/0`), Dice `@τ*` `Δ = +0.0892` (`p_holm = 0.0225`). Compare `@0.50` in `six_model_per_seed_event_macro.csv` because `A3`'s locked `τ*` (`0.10–0.40`) is far below `A6`'s (`0.70–0.75`).
2. **Is capacity (`8.9M → 14.5M`) responsible for OOD gains (`A6 vs A1`)?** On `All 43`, `A6 - A1` PR-AUC `Δ = -0.0156` (`p_holm = 0.7176`), Dice `@τ*` `Δ = +0.0290` (`p_holm = 0.2413`).
3. **Does watershed + full conditioning add beyond FiLM alone (`A5 vs A3`)?** On `All 43`, `A3 - A5` PR-AUC `Δ = +0.0022` (`p_holm = 0.7176`), Dice `@τ*` `Δ = +0.0048` (`p_holm = 0.4780`).
4. **How does unbounded FiLM-only (`A3`) compare to bounded/compact `A5-Lite` (`A7`)?** On `All 43`, `A3 - A7` PR-AUC `Δ = +0.0336` (`p_holm = 0.5891`), Dice `@τ*` `Δ = +0.0508` (`p_holm = 0.0218`).
5. **Highest descriptive external ranker:** On `All 43`, **A3: Terrain FiLM** (`PR-AUC = 0.3881 ± 0.0602`, `Dice @τ* = 0.3319`) ahead of **A5: WST-MTUNet** (`0.3859 ± 0.0545`). On native `20 m (n=6)`, **A3: Terrain FiLM** leads descriptively (`PR-AUC = 0.4106`).
6. **Key Limitations:** (a) Small native `20 m` sample (`n = 6` → wide CIs, low statistical power); (b) severe radiometric shift (`FLOGA` `+1.08σ..+1.80σ` brighter under frozen CaBuAr stats); (c) `A3` exhibits much wider/lower locked `τ*` (`0.10, 0.20, 0.40`) than `A6` (`0.70, 0.75, 0.75`), making `@0.50` comparisons essential alongside `@τ*` and threshold-free `PR-AUC`; (d) NB29 did not persist raw `tp/fp/tn/fn`, so pooled pixel-level metrics are restricted to `A3` & `A6`; (e) single external region (Mediterranean Greece); zero validation of severity, recovery, or Indian forests (Similipal); (f) `A4` (watershed-only) and `A2` (terrain concat) were not included in this external sweep.

## 5. Evidence-Based Recommendation
- **Primary descriptive ranking (`All 43`):** `A3: Terrain FiLM` (`PR-AUC = 0.3881`), `A5: WST-MTUNet` (`0.3859`).
- Interpret **paired Holm-corrected significance** together with **threshold stability (`@τ*` vs `@0.50`)** and **in-domain overfitting gaps** (`A5`: best gap `+0.1631`, γ explosion vs `A7`: best gap `+0.0961`, `10.8M` params vs `A3`: best gap `+0.1007`, `14.3M` params, `τ*=0.10–0.40`).
- **Before making any final architectural lock for the manuscript:** inspect Section 3's `p_holm` outcomes carefully — **do not** claim superiority from descriptive gaps alone if Holm-corrected tests remain non-significant; evaluate `A4` (watershed-only) externally only if `A5 vs A3` shows a watershed-driven gain that cannot be explained by capacity or FiLM alone.
