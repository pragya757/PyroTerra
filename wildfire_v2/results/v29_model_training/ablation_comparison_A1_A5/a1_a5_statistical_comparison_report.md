# PyroTerra V2.9 — Complete A1–A5 Ablation Statistical Comparison (Validation Only)

> **Strict Safeguards:** Locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, or evaluated. Zero checkpoints, reports, configs, or reference manifests were modified.
> **Transparency:** No saved per-event validation `.npz` files existed on disk; per-event validation metrics were obtained via read-only inference on `split='val'` (`63` samples / `35` events; `34` observable) with max parity diff verified `< 1e-4` against every saved `validation_metrics.json`.

## 1. Consolidated Validation Performance (`Mean ± Std`, 3 Seeds)

| ID | Params | Train (min) | Val `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Precision | Recall | Dice `@τ*` | IoU `@τ*` | `τ*` (42/123/2024) | Mean Final Gap (`va−tr`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **A1** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8456 ± 0.0139` | `0.8661 ± 0.0228` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `0.75, 0.60, 0.60` | `+0.1802 ± 0.0281` |
| **A2** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8250 ± 0.0066` | `0.8661 ± 0.0070` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `0.25, 0.80, 0.80` | `+0.1991 ± 0.0131` |
| **A3** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8394 ± 0.0096` | `0.8567 ± 0.0204` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `0.10, 0.20, 0.40` | `+0.2442 ± 0.0230` |
| **A4** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8231 ± 0.0157` | `0.8471 ± 0.0046` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `0.80, 0.75, 0.70` | `+0.2283 ± 0.0289` |
| **A5** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8218 ± 0.0323` | `0.8396 ± 0.0043` | `0.8305 ± 0.0173` | `0.7103 ± 0.0255` | `0.45, 0.40, 0.80` | `+0.2839 ± 0.0162` |

## 2. Paired Component Contrasts (`34` Observable Validation Events, `10,000` Bootstrap Draws)

| Contrast | PR-AUC (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) | Dice (`Δ`, 95% CI, Wilcoxon, Holm, `r`, W/L/T) |
|---|---|---|
| **A2 - A1** | `Δ=-0.0042` (`95% CI [-0.0343, +0.0227]`, `p_raw=0.3871`, `p_holm=1.0000`, `r=+0.173`, `W/L/T=21/13/0`) | `Δ=+0.0027` (`95% CI [-0.0235, +0.0252]`, `p_raw=0.4056`, `p_holm=0.8112`, `r=+0.169`, `W/L/T=20/13/1`) |
| **A3 - A1** | `Δ=+0.0016` (`95% CI [-0.0285, +0.0317]`, `p_raw=0.5633`, `p_holm=1.0000`, `r=+0.116`, `W/L/T=19/15/0`) | `Δ=+0.0210` (`95% CI [-0.0043, +0.0493]`, `p_raw=0.0665`, `p_holm=0.2662`, `r=+0.361`, `W/L/T=22/12/0`) |
| **A4 - A1** | `Δ=-0.0284` (`95% CI [-0.0642, +0.0010]`, `p_raw=0.1120`, `p_holm=0.5598`, `r=-0.314`, `W/L/T=13/21/0`) | `Δ=-0.0360` (`95% CI [-0.0743, -0.0022]`, `p_raw=0.0008`, `p_holm=0.0042`, `r=-0.643`, `W/L/T=7/26/1`) |
| **A5 - A1** | `Δ=+0.0127` (`95% CI [-0.0182, +0.0461]`, `p_raw=0.6223`, `p_holm=1.0000`, `r=+0.099`, `W/L/T=18/16/0`) | `Δ=+0.0218` (`95% CI [-0.0145, +0.0594]`, `p_raw=0.1470`, `p_holm=0.4411`, `r=+0.287`, `W/L/T=21/13/0`) |
| **A5 - A3** | `Δ=+0.0112` (`95% CI [-0.0089, +0.0334]`, `p_raw=0.7619`, `p_holm=1.0000`, `r=+0.062`, `W/L/T=18/16/0`) | `Δ=+0.0008` (`95% CI [-0.0272, +0.0284]`, `p_raw=0.8254`, `p_holm=0.8254`, `r=+0.045`, `W/L/T=20/14/0`) |

*(Note: Paired seed-level tests on `n=3` seeds are saved in `statistical_comparison.csv`; minimum exact two-sided p-value for `n=3` is `0.2500`, so seed-level tests cannot establish statistical significance.)*

## 3. Answers to the Nine Scientific Questions (Validation Evidence Only)
1. **Best model on validation?** Mixed by metric: **A3** leads `rComp` (`0.7785`), **A3** leads pooled PR-AUC (`0.8244`), **A5** leads macro observable PR-AUC (`0.7428`), and **A1** leads val Dice `@τ*` (`0.8555`).
2. **Most consistent across seeds?** **A1** has the lowest `rComp` std (`±0.0020`).
3. **Strongest overfitting warning?** **A5** (`mean final val−train gap = +0.2839`), followed by **A3** and **A4** (disproportionate given only `9.60M` params).
4. **Does direct terrain concatenation (A2) improve over A1?** **No on validation.** `Δ=-0.0042` (`95% CI [-0.0343, +0.0227]`, `p_raw=0.3871`, `p_holm=1.0000`, `r=+0.173`, `W/L/T=21/13/0`).
5. **Does terrain FiLM (A3) improve over A1?** Modest/positive point estimates on `rComp` (`0.7785` vs `0.7735`) and pooled PR-AUC (`0.8244` vs `0.8116`), **but check paired 34-event CI**: `Δ=+0.0016` (`95% CI [-0.0285, +0.0317]`, `p_raw=0.5633`, `p_holm=1.0000`, `r=+0.116`, `W/L/T=19/15/0`).
6. **Does watershed context alone (A4) improve over A1?** **No on validation** — lowers `rComp` (`0.7580`) and `mObs` (`0.7016`), accelerates overfitting (`28–30` ep, gap `+0.2283`). `Δ=-0.0284` (`95% CI [-0.0642, +0.0010]`, `p_raw=0.1120`, `p_holm=0.5598`, `r=-0.314`, `W/L/T=13/21/0`).
7. **Does combining terrain FiLM + watershed (A5) beat A3?** **Mixed / synergistic only on macro observable PR-AUC** (`0.7428` vs `0.7316`), lower on pooled PR-AUC (`0.7954` vs `0.8244`) and val Dice (`0.8304` vs `0.8478`). `Δ=+0.0112` (`95% CI [-0.0089, +0.0334]`, `p_raw=0.7619`, `p_holm=1.0000`, `r=+0.062`, `W/L/T=18/16/0`).
8. **Is A5's improvement sufficient to justify `+6.46M` extra parameters vs. A1 (`+1.05M` vs. A3)?** **Not on validation alone.** Capacity-matched Siamese (~15M) has **not** yet been run, so parameter count remains confounded with FiLM/terrain encoding.
9. **Limitations preventing definitive architecture selection:** (a) Validation only (`35` events, `34` observable) — **cannot predict locked-test ranking**; (b) only `3` seeds; (c) capacity imbalance (`8.90M–9.60M` vs `14.32M–15.37M`); (d) boundary threshold `τ*=0.10` on `A3 S42` and `τ*=0.80` on `A2 S123/S2024`, `A4 S42`, `A5 S2024`; (e) California CaBuAr only, no cloud/shadow QA masks.

## 4. Recommended Next Research Step
1. **Run a capacity-matched Siamese U-Net control (`~14–15M` params, no terrain/watershed)** on validation to separate capacity from FiLM terrain conditioning (audit **MAJ-01**).
2. **Freeze calibration policy** (e.g., evaluate fixed `τ=0.50` vs. val-calibrated `τ*` side-by-side) before the **one-time common locked-test evaluation across A1–A5**.
3. **STOP** here — awaiting explicit user approval before any new training or locked-test evaluation.

## 5. Generated Deliverables
- `consolidated_validation_comparison.csv`, `consolidated_validation_per_seed.csv`, `val_per_event_metrics.csv`, `statistical_comparison.csv`
- `figures/01_*.png` through `figures/08_*.png`
- `a1_a5_statistical_comparison_report.md`
- **Locked 66-sample test set touched:** `False`.
