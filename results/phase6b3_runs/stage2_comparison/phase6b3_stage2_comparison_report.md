# Phase 6B.3 Stage 2 — Controlled Sampling Ablation Report (`S1` & `S2` vs. `E1_pw1.0`)

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Scope:** **Stage 2 ONLY** (`S1_strat_pos1` → `S2_event_bal_pos1`), **`pos_weight = 1.0` locked** from `E1_pw1.0`.  
**Strict Boundaries Preserved:** **Test split untouched** (`test_split_evaluated: false`) · **`E1`–`E4` untouched** · **Stage 3 NOT started** · **`burn2scar` NOT started**.  
**Script:** [train_floga_stage2.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/train_floga_stage2.py) · **Device:** Apple Silicon `mps` (`torch 2.16.0`) · **Seed:** `42` *(with documented `index_put_with_accumulate_mps` nondeterminism warning)*.  
**Total Wall Runtime:** **`28.70 minutes`** (`1,722.21 s`: `S1 = 991.96 s`, `S2 = 730.25 s`; `0` NaN/Inf/errors).

---

## 1. Saved Deliverables
- Aggregate comparison folder: `results/phase6b3_runs/stage2_comparison/`
  - [stage2_comparison_summary.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/stage2_comparison/stage2_comparison_summary.csv)
  - [stage2_results.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/stage2_comparison/stage2_results.json)
  - [stage2_vs_e1_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/stage2_comparison/stage2_vs_e1_comparison.png)
- Per-run outputs: `results/phase6b3_runs/S1_strat_pos1/` and `results/phase6b3_runs/S2_event_bal_pos1/` (`best_pr_auc.pth`, `best_macro_pr_auc.pth`, `last_model.pth`, `training_config.json`, `training_history.csv`, `validation_metrics.json`, `threshold_calibration.csv`, `threshold_calibration_macro_ckpt.csv`, `loss_curves.png`).

---

## 2. Head-to-Head Comparison (`pos_weight = 1.0`; Single Changed Variable = Sampler)

| Metric (`best_pr_auc.pth`) | `E1_pw1.0` *(Control: uniform)* | **`S1_strat_pos1` *(1 pos + 3 neg)*** ★ | `S2_event_bal_pos1` *(event-bal 1 pos + 3 neg)* |
| :--- | :---: | :---: | :---: |
| **Dice-skipped batches / ep** | `13–21 / 52` | **`0 / 52`** | **`0 / 52`** |
| **Mean `20 m` share of train burn px** | `0.8470` | `0.8470` *(all 52 pos seen 1×)* | `0.6577` *(5–6 pos/event)* |
| **Epochs *(stop)* / Runtime** | `46` (ES) / `970.5 s` | `42` (ES) / `992.0 s` | `28` (ES) / `730.3 s` |
| **Best Ep (`pooled` / `macro`)** | `31` / `26` | **`27` / `27`** *(aligned!)* | `13` / `13` *(aligned!)* |
| **Train `PR-AUC` *(online, best ep → end)*** | *N/A (not logged)* | `0.9487 → 0.9674` | `0.9082 → 0.9510` |
| **Pooled Val `PR-AUC` ★** | `0.073617` | **`0.078455`** *(**+6.6% vs E1** — new best!)* | `0.074143` |
| **Macro 4-Event Val `PR-AUC`** | `0.063417` | **`0.133680`** *(**2.11× vs E1**!)* | `0.104884` *(1.65× vs E1)* |
| **`20 m` Val `PR-AUC` (`794018_404`)** | **`0.118628`** | `0.115211` | `0.118189` |
| **`60 m` Burn-Present Val `PR-AUC`** | `0.005652` | **`0.044439`** *(**7.86× vs E1**!)* | `0.010471` |
| **`60 m` ALL Val `PR-AUC`** | `0.004296` | **`0.029107`** *(**6.78× vs E1**!)* | `0.005184` |
| **Best `thr*`** | `0.96` | **`0.75`** *(far better calibrated!)* | `0.98` *(upper edge!)* |
| **Pooled `Dice @ thr*`** | **`0.207079`** | `0.203593` | `0.197802` |
| **Pooled `IoU @ thr*`** | **`0.115498`** | `0.113333` | `0.109756` |
| **Pooled `P / R @ thr*`** | `0.1394 / 0.4023` | `0.1260 / `**`0.5304`** | `0.1332 / 0.3842` |
| **Pooled `Dice @ 0.50`** | `0.117537` | **`0.188719`** *(**+60.6% vs E1**!)* | `0.085411` |
| **Cloud-only `743489_37` FP (`FPR`)** | **`27` (`1.29e-5`)** | `411` (`1.96e-4`) | `150` (`7.14e-5`) |

> *In both `S1` and `S2`, **`best_pr_auc.pth` and `best_macro_pr_auc.pth` landed on the EXACT same epoch** (`Ep 27` for `S1`, `Ep 13` for `S2`) — eliminating the pooled-vs-macro tension seen in Stage 1!*

---

## 3. Per-Event Validation Breakdown at `thr*` (`best_pr_auc.pth`)

| Validation Event (`Res`, `GT Pos`, `dNBR Cohen's d`) | `E1_pw1.0` (`thr*=0.96`) | **`S1_strat_pos1` (`thr*=0.75`)** ★ | `S2_event_bal_pos1` (`thr*=0.98`) |
| :--- | :---: | :---: | :---: |
| **`2020/794018_404`** (`20 m`, `1,484` px, `d=+2.70`) | `TP=973, FP=5,887, Dice=0.2332, PR=0.1186` | `TP=1,162, FP=7,959, Dice=0.2191, PR=0.1152` | `TP=916, FP=5,679, Dice=0.2268, PR=0.1182` |
| **`2020/786775_345`** (`60 m`, `377` px, `d=+1.95`) | `TP=7, FP=0, Dice=0.0365, PR=0.1347` | **`TP=130, FP=47, Dice=0.4693, IoU=0.3066, P=0.7345, R=0.3448, PR=0.4193`!!** | `TP=20, FP=2, Dice=0.1003, PR=0.3011` |
| `2017/499999_8` (`60 m`, `132` px, `d=−0.35`) | `TP=0, FP=135, PR=0.000225` | `TP=0, FP=546, PR=0.000120` | `TP=0, FP=247, PR=0.000207` |
| `2021/869091_219` (`60 m`, `443` px, `d=−0.19`) | `TP=0, FP=0, PR=0.000106` | `TP=0, FP=1, PR=0.000090` | `TP=0, FP=14, PR=0.000089` |
| `2020/743489_37` *(cloud, `0` px)* | `FP=27 (1.29e-5)` | `FP=411 (1.96e-4)` | `FP=150 (7.14e-5)` |

> [!TIP]
> **Headline Breakthrough on `2020/786775_345` (`60 m`):** Eliminating zero-positive batches with `S1_strat_pos1` drove **`2020/786775_345` `PR-AUC` from `0.1347 → 0.4193` (`3.11×`!) and `Dice` from `0.0365 → 0.4693` (`12.9×`!, `Precision = 73.4%`, `TP = 130/377`, `FP = 47/813,928`)**! Meanwhile, the two near-zero `dNBR` events (`2017/499999_8` and `2021/869091_219`) stayed at `TP = 0` under *all* samplers — consistent with absent optical burn contrast rather than sampling imbalance.

---

## 4. Overfitting Monitor (`train_pr_auc` vs. `val_pr_auc` & `Soft Dice` Gap)

*(See [S1_strat_pos1/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/S1_strat_pos1/loss_curves.png), [S2_event_bal_pos1/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/S2_event_bal_pos1/loss_curves.png), and [stage2_vs_e1_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/stage2_comparison/stage2_vs_e1_comparison.png).)*

- **Exact online `train_pr_auc` confirms strong positive-patch overfitting (new Stage 2 finding!):**
  - **`S1_strat_pos1`:** `train_pr_auc` jumped `0.0484` (Ep 1) → `0.7625` (Ep 3) → **`0.9487`** (best Ep 27) → **`0.9674`** (Ep 42), vs. `val_pooled_pr_auc = 0.0785` (**gap = `0.870`** at best ep!).
  - **`S2_event_bal_pos1`:** `train_pr_auc` reached **`0.9082`** (best Ep 13) → **`0.9510`** (Ep 28), vs. `val_pooled_pr_auc = 0.0741` (**gap = `0.834`**).
  - *Caveat:* Part of this absolute gap reflects the **`22.3×` prevalence shift** (`0.826%` pos in sampled `train` patches vs. `0.037%` in `val`), **but** reaching `PR-AUC ≈ 0.95–0.97` on only `52` unique positive patches alongside a widening **`Soft Dice` loss gap (`+0.00 → +0.147` in `S1`, `+0.00 → +0.132` peak in `S2`)** confirms genuine **memorization of the `52` training positive patches**.
- **Why `S2_event_bal_pos1` underperformed `S1_strat_pos1`:**
  - Repeatedly sampling tiny `60 m` events (`2–4` pos patches cycled `5–6×` per epoch) while dropping half of `2019/662850_102`'s diverse patches produced severe instability (Ep 27 crashed to `vaPR ≈ 0.0004`!), early stopping at Ep 28, and extreme probability overconfidence (`thr* = 0.98`, `Dice @ 0.50 = 0.0854`).

---

## 5. Conclusions & Recommended Next Step (Stage 3 — Approval-Gated)

- **Clear Stage 2 winner:** **`S1_strat_pos1` (`pos_weight = 1.0`, `1 pos + 3 neg` stratified batching, NO event oversampling)** — wins pooled `PR-AUC` (`0.0785`), macro 4-event `PR-AUC` (**`0.1337`, `2.11×` vs `E1`**), `60 m` pooled `PR-AUC` (**`0.0291`, `6.78×` vs `E1`**), `2020/786775_345` **`Dice = 0.4693`**, **`Dice @ 0.50 = 0.1887`**, and best probability calibration (`thr* = 0.75`).
- **Highest-leverage next experiment (Stage 3, awaiting your approval):**
  - Now that `train_pr_auc = 0.95–0.97` proves positive-patch memorization on `52` patches, **`A1_d4_aug`** (random `D4` dihedral flips/90° rotations on locked `S1_strat_pos1 + pw=1.0`, `seed=42`) directly attacks overfitting!
  - Followed by **3-seed confirmation (`seeds 123, 2024`)** of the best single config before any test-split evaluation or cross-model comparison against Siamese U-Net / WST-MTUNet.

*Paused cleanly after Stage 2. Zero Stage 3, `burn2scar`, or `test`-split actions executed.*
