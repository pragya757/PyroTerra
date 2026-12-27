# PyroTerra V2.9 — Complete A1–A7 Statistical Comparison Report (Validation Only)

> **Strict Safeguards:** Notebook 26 (`A1–A5`) preserved unchanged. Locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, or evaluated (`test_set_accessed: false`). Zero training or checkpoint modifications occurred.
> **Bootstrap Protocol:** Paired event-level non-parametric bootstrap (`n_boot = 10,000`, `seed = 2026`) and two-sided Wilcoxon signed-rank test (normal approx with tie correction) with Holm multiple-comparison correction across the **`34` observable validation events** (never treating individual pixels as independent statistical observations).

## 1. Consolidated Validation Performance (`Mean ± Std`, 3 Seeds: `42, 123, 2024`)

| ID | Params | Train (min) | Val `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Precision | Recall | Dice / F1 `@τ*` | IoU `@τ*` | FPR | Best Gap | Final Gap | `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A1** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8456 ± 0.0139` | `0.8661 ± 0.0228` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.0126` | `+0.0709` | `+0.1802` | `0.75, 0.60, 0.60` |
| **A2** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8250 ± 0.0066` | `0.8661 ± 0.0070` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.0147` | `+0.0829` | `+0.1991` | `0.25, 0.80, 0.80` |
| **A3** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8394 ± 0.0096` | `0.8567 ± 0.0204` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.0131` | `+0.1007` | `+0.2442` | `0.10, 0.20, 0.40` |
| **A4** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8231 ± 0.0157` | `0.8471 ± 0.0046` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `0.0145` | `+0.0650` | `+0.2283` | `0.80, 0.75, 0.70` |
| **A5** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8218 ± 0.0323` | `0.8396 ± 0.0043` | `0.8305 ± 0.0173` | `0.7103 ± 0.0255` | `0.0146` | `+0.1631` | `+0.2839` | `0.45, 0.40, 0.80` |
| **A6** | `14,518,513` | `378.56` | `0.7696 ± 0.0028` | `0.8006 ± 0.0095` | `0.7357 ± 0.0080` | `0.8423 ± 0.0053` | `0.8627 ± 0.0054` | `0.8524 ± 0.0019` | `0.7427 ± 0.0029` | `0.0129` | `+0.1043` | `+0.2431` | `0.70, 0.75, 0.75` |
| **A7** | `10,783,254` | `357.58` | `0.7756 ± 0.0051` | `0.8133 ± 0.0138` | `0.7454 ± 0.0184` | `0.8406 ± 0.0080` | `0.8650 ± 0.0162` | `0.8525 ± 0.0037` | `0.7429 ± 0.0057` | `0.0131` | `+0.0961` | `+0.2121` | `0.30, 0.70, 0.75` |

## 2. Paired Event-Level Statistical Comparisons (`34` Observable Validation Events)

### Primary Family (5 Contrasts, Holm-adjusted within family)

| Contrast | Question | Event PR-AUC (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) | Event Dice (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) |
|---|---|---|---|
| **A7 - A5** | A5-Lite vs. original A5 | `+0.0027` (`[-0.0163, +0.0195]`, `p_raw=0.6021`, `p_holm=1.0000`, `r=+0.103`, `W/L/T=17/17/0`, NS) | `+0.0020` (`[-0.0224, +0.0267]`, `p_raw=0.6140`, `p_holm=1.0000`, `r=+0.099`, `W/L/T=19/15/0`, NS) |
| **A7 - A3** | A5-Lite vs. terrain FiLM alone | `+0.0139` (`[-0.0031, +0.0335]`, `p_raw=0.8042`, `p_holm=1.0000`, `r=-0.049`, `W/L/T=15/19/0`, NS) | `+0.0028` (`[-0.0128, +0.0174]`, `p_raw=0.5104`, `p_holm=1.0000`, `r=+0.129`, `W/L/T=19/15/0`, NS) |
| **A7 - A6** | A5-Lite vs. capacity-matched Siamese | `+0.0098` (`[-0.0118, +0.0326]`, `p_raw=0.7260`, `p_holm=1.0000`, `r=+0.069`, `W/L/T=16/18/0`, NS) | `+0.0060` (`[-0.0172, +0.0300]`, `p_raw=0.9501`, `p_holm=1.0000`, `r=+0.012`, `W/L/T=16/17/1`, NS) |
| **A7 - A1** | A5-Lite vs. Siamese baseline | `+0.0154` (`[-0.0065, +0.0405]`, `p_raw=0.6753`, `p_holm=1.0000`, `r=+0.082`, `W/L/T=17/17/0`, NS) | `+0.0238` (`[-0.0021, +0.0496]`, `p_raw=0.0847`, `p_holm=0.4233`, `r=+0.344`, `W/L/T=17/16/1`, NS) |
| **A5 - A6** | Original A5 vs. capacity-matched Siamese | `+0.0071` (`[-0.0242, +0.0393]`, `p_raw=0.6382`, `p_holm=1.0000`, `r=+0.092`, `W/L/T=16/18/0`, NS) | `+0.0040` (`[-0.0274, +0.0372]`, `p_raw=0.5439`, `p_holm=1.0000`, `r=+0.119`, `W/L/T=18/16/0`, NS) |

### Supplementary Reference Family (7 Contrasts, Holm-adjusted within supplementary family)

| Contrast | Context | Event PR-AUC | Event Dice |
|---|---|---|---|
| **A6 - A1** | Capacity scaling effect | `+0.0056` (`[-0.0215, +0.0298]`, `p_raw=0.3427`, `p_holm=1.0000`, `r=+0.187`, `W/L/T=18/16/0`, NS) | `+0.0178` (`[-0.0012, +0.0406]`, `p_raw=0.1773`, `p_holm=0.7190`, `r=+0.269`, `W/L/T=20/13/1`, NS) |
| **A3 - A6** | FiLM vs. capacity-matched Siamese | `-0.0041` (`[-0.0239, +0.0147]`, `p_raw=0.7910`, `p_holm=1.0000`, `r=-0.052`, `W/L/T=18/16/0`, NS) | `+0.0032` (`[-0.0181, +0.0241]`, `p_raw=0.7132`, `p_holm=1.0000`, `r=+0.072`, `W/L/T=17/17/0`, NS) |
| **A3 - A1** | Terrain FiLM + capacity vs. A1 | `+0.0016` (`[-0.0285, +0.0317]`, `p_raw=0.5553`, `p_holm=1.0000`, `r=+0.116`, `W/L/T=19/15/0`, NS) | `+0.0210` (`[-0.0043, +0.0493]`, `p_raw=0.0661`, `p_holm=0.3965`, `r=+0.361`, `W/L/T=22/12/0`, NS) |
| **A4 - A1** | Watershed-only vs. A1 | `-0.0284` (`[-0.0642, +0.0010]`, `p_raw=0.1099`, `p_holm=0.7695`, `r=-0.314`, `W/L/T=13/21/0`, NS) | `-0.0360` (`[-0.0743, -0.0022]`, `p_raw=0.0013`, `p_holm=0.0088`, `r=-0.643`, `W/L/T=7/26/1`, SIG*) |
| **A2 - A1** | Direct terrain concat vs. A1 | `-0.0042` (`[-0.0343, +0.0227]`, `p_raw=0.3786`, `p_holm=1.0000`, `r=+0.173`, `W/L/T=21/13/0`, NS) | `+0.0027` (`[-0.0235, +0.0252]`, `p_raw=0.3960`, `p_holm=1.0000`, `r=+0.169`, `W/L/T=20/13/1`, NS) |
| **A5 - A3** | Original watershed + FiLM vs. FiLM | `+0.0112` (`[-0.0089, +0.0334]`, `p_raw=0.7518`, `p_holm=1.0000`, `r=+0.062`, `W/L/T=18/16/0`, NS) | `+0.0008` (`[-0.0272, +0.0284]`, `p_raw=0.8175`, `p_holm=1.0000`, `r=+0.045`, `W/L/T=20/14/0`, NS) |
| **A5 - A1** | Original A5 vs. A1 | `+0.0127` (`[-0.0182, +0.0461]`, `p_raw=0.6140`, `p_holm=1.0000`, `r=+0.099`, `W/L/T=18/16/0`, NS) | `+0.0218` (`[-0.0145, +0.0594]`, `p_raw=0.1438`, `p_holm=0.7190`, `r=+0.287`, `W/L/T=21/13/0`, NS) |

## 3. Architecture Efficiency Summary

| ID | Params (M) | Total Train (min) | Min/Epoch | Dice / 10M Params | Macro PR / 10M Params | Best Gap | Final Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A1** | `8.901` | `259.04` | `2.355` | `0.9612` | `0.8202` | `+0.0709` | `+0.1802` |
| **A2** | `9.257` | `236.49` | `2.252` | `0.9128` | `0.7841` | `+0.0829` | `+0.1991` |
| **A3** | `14.316` | `342.56` | `2.831` | `0.5922` | `0.5110` | `+0.1007` | `+0.2442` |
| **A4** | `9.601` | `264.28` | `3.038` | `0.8696` | `0.7308` | `+0.0650` | `+0.2283` |
| **A5** | `15.366` | `409.06` | `3.496` | `0.5405` | `0.4834` | `+0.1631` | `+0.2839` |
| **A6** | `14.519` | `378.56` | `3.263` | `0.5871` | `0.5067` | `+0.1043` | `+0.2431` |
| **A7** | `10.783` | `357.58` | `3.109` | `0.7906` | `0.6913` | `+0.0961` | `+0.2121` |

## 4. Answers to the Nine Scientific Questions (Validation Evidence Only)

1. **Strongest validation performance?** Mixed by metric: **A3** leads `rComp` (`0.7785`), **A3** leads pooled PR-AUC (`0.8244`), **A7** leads macro observable-event PR-AUC (`0.7454`), and **A1** leads pooled Val Dice `@τ*` (`0.8555`).
2. **Most stable across seeds?** **A1** has the lowest `rComp` std (`±0.0020`), and **A6** has the lowest Val Dice std (`±0.0019`), followed closely by **A7** (`Dice ±0.0037`, `rComp ±0.0051`).
3. **Does A7 significantly outperform original A5?** Descriptively **yes** on pooled metrics (`Dice +0.0221`, `IoU +0.0326`, `Pooled PR-AUC +0.0179`, `Recall +0.0254`, `final_gap -0.0718`, **`-29.8%` params**), **but on paired 34-event Wilcoxon/Holm tests it is NOT statistically significant** — PR-AUC: `+0.0027` (`[-0.0163, +0.0195]`, `p_raw=0.6021`, `p_holm=1.0000`, `r=+0.103`, `W/L/T=17/17/0`, NS); Dice: `+0.0020` (`[-0.0224, +0.0267]`, `p_raw=0.6140`, `p_holm=1.0000`, `r=+0.099`, `W/L/T=19/15/0`, NS).
4. **Does A7 outperform A6 (capacity-matched Siamese)?** Descriptively **yes** on `rComp` (`+0.0060`), pooled PR-AUC (`+0.0127`), macro observable PR-AUC (`+0.0097`), and overfitting gap (`-0.0310` final gap) with **`-3.74M` (`-25.7%`) fewer parameters**, while tying on pooled Dice (`0.8525` vs `0.8524`). Paired 34-event tests are **not statistically significant** — PR-AUC: `+0.0098` (`[-0.0118, +0.0326]`, `p_raw=0.7260`, `p_holm=1.0000`, `r=+0.069`, `W/L/T=16/18/0`, NS); Dice: `+0.0060` (`[-0.0172, +0.0300]`, `p_raw=0.9501`, `p_holm=1.0000`, `r=+0.012`, `W/L/T=16/17/1`, NS).
5. **Does terrain FiLM provide measurable improvement?** Descriptively positive in pooled PR-AUC (`A3 0.8244` vs `A1 0.8116`, `A6 0.8006`), **but NOT statistically significant on paired 34-event tests** (`A3 - A6` PR-AUC: `-0.0041` (`[-0.0239, +0.0147]`, `p_raw=0.7910`, `p_holm=1.0000`, `r=-0.052`, `W/L/T=18/16/0`, NS); `A3 - A1` PR-AUC: `+0.0016` (`[-0.0285, +0.0317]`, `p_raw=0.5553`, `p_holm=1.0000`, `r=+0.116`, `W/L/T=19/15/0`, NS)).
6. **Does watershed conditioning provide measurable improvement?** Standalone watershed (`A4`) is **statistically significantly worse on event Dice vs. A1** (`-0.0360` (`[-0.0743, -0.0022]`, `p_raw=0.0013`, `p_holm=0.0088`, `r=-0.643`, `W/L/T=7/26/1`, SIG*)) and descriptively worse on `rComp` and `mObs`. Inside **A7**, learned residual watershed gates remained anchored near their initial value (`~0.10`), suggesting limited optimization demand for stronger basin pooling on validation.
7. **Is A7's improvement statistically significant?** **No** at `α = 0.05` after Holm correction on paired 34-event validation tests (all primary contrasts cross zero or have `p_holm > 0.05`). A7's strongest verified advantage is **descriptive generalization, recall recovery, variance reduction, and parameter efficiency** over original A5.
8. **Which architecture should be selected for final evaluation?** Do **not** pick a single winner from validation alone before the frozen one-time locked-test evaluation. The cleanest scientific candidate panel for one-time locked-test evaluation is **A1** (lean temporal baseline, `8.90M`), **A3** (terrain FiLM, `14.32M`), **A5** (original WST-MTUNet, `15.37M`), **A6** (capacity-matched Siamese, `14.52M`), and **A7** (compact/bounded/gated A5-Lite, `10.78M`) — optionally alongside A2 and A4 for complete ablation transparency — reporting **both** `τ*` and fixed `τ = 0.50` side-by-side.
9. **Remaining limitations before publication:** (a) Validation-only sample (`34` observable events, top 1 event `abf18d65` = `51.5%` of val burned px); (b) `3` seeds only (`n=3` underpowers seed-level tests); (c) California CaBuAr Sentinel-2 only, no cloud/shadow QA masks; (d) A7 bundled four architectural fixes simultaneously, so individual sub-fix causality cannot be isolated from A7 alone; (e) `A7` vs `A6` differs in capacity (`10.78M` vs `14.52M`).

## 5. Generated Deliverables
- `a1_a7_statistical_comparison_report.md`
- `consolidated_validation_comparison.csv`, `consolidated_validation_per_seed.csv`
- `val_per_event_metrics.csv` (`735` rows = `7 × 3 × 35`)
- `statistical_comparison.csv` (`36` rows = `12` contrasts × `3` metrics)
- `architecture_efficiency_comparison.csv`
- `figures/01_val_pooled_pr_auc.png` … `figures/08_paired_statistical_comparison.png`
