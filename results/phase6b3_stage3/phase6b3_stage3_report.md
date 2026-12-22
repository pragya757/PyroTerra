# Phase 6B.3 Stage 3 — D4 Augmentation & 3-Seed Confirmation Report

**Date:** 2026-12-22  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Scope:** **Stage 3 ONLY** (`A1_d4_seed42`, `A2_d4_seed123`, `A3_d4_seed2024`) vs. **`S1_strat_pos1` baseline** (`no aug, pw=1.0, seed=42`).  
**Strict Boundaries Preserved:** **Test split untouched** (`test_split_evaluated: false`) · **`E1`–`E4`, `S1`, `S2` checkpoints untouched** · **`burn2scar` NOT started** · **NO subsequent experiments started**.  
**Script:** [train_floga_stage3.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/train_floga_stage3.py) · **Device:** Apple Silicon `mps` (`torch 2.16.0`) · **D4 Self-Test:** `PASS` (8 distinct dihedral symmetries, exact mask alignment, zeroed invalid/padded pixels preserved; **validation data NEVER augmented**).  
**Total Wall Runtime:** **`43.50 minutes`** (`2,609.79 s`: `A1 = 760.8 s`, `A2 = 1,375.2 s`, `A3 = 473.8 s`; `0` NaN/Inf/errors).

---

## 1. Saved Deliverables (`results/phase6b3_stage3/`)
- Summary CSV & JSON: [stage3_comparison_summary.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_stage3/stage3_comparison_summary.csv) · [stage3_results.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_stage3/stage3_results.json)
- Comparison plot (`D4` 3 seeds vs `S1`): [stage3_vs_s1_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_stage3/stage3_vs_s1_comparison.png)
- Per-run folders (`A1_d4_seed42/`, `A2_d4_seed123/`, `A3_d4_seed2024/`): `best_pr_auc.pth`, `best_macro_pr_auc.pth`, `last_model.pth`, `training_config.json`, `training_history.csv`, `per_epoch_events.json` (all 5 events at every epoch!), `validation_metrics.json`, `threshold_calibration.csv`, `threshold_calibration_macro_ckpt.csv`, `loss_curves.png`.

---

## 2. Primary Checkpoints (`best_pr_auc.pth`) vs. `S1_strat_pos1` Baseline

| Metric | `S1_strat_pos1` *(no aug, seed `42`)* | **`A1_d4_seed42`** *(D4, seed `42`)* | `A2_d4_seed123` *(D4, seed `123`)* | `A3_d4_seed2024` *(D4, seed `2024`)* | **3-Seed `D4` Mean ± Std** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Epochs *(stop)* / Runtime** | `42` (ES) / `992.0 s` | `33` (ES) / `760.8 s` | `50` (max) / `1,375.2 s` | `18` (ES) / `473.8 s` | `33.7 ± 16.0` |
| **Best Ep (`pooled` / `macro`)** | `27` / `27` | `18` / `32` | `38` / `49` | `3` / `18` | — |
| **Online `train_pr_auc` (best → end)** | `0.9487 → 0.9674` | `0.8142 → 0.9236` | `0.9358 → 0.9296` | `0.7694 → 0.9319` | **`0.8398 ± 0.0861`** *(end `~0.928`)* |
| **Pooled Val `PR-AUC` ★** | `0.078455` | **`0.082284`** | `0.075369` | **`0.091418`** | **`0.083024 ± 0.008050`** *(**+5.8%**)* |
| **Macro 4-Event Val `PR-AUC`** | **`0.133680`** | **`0.133888`** | `0.066618` | `0.043209` | `0.081238 ± 0.047074` |
| **`20 m` `PR-AUC` (`794018_404`)** | `0.115211` | `0.119927` | `0.123324` | **`0.169316`** | **`0.137522 ± 0.027586`** *(**3/3 > S1!**)* |
| **`60 m` Burn `PR-AUC`** | **`0.044439`** | `0.024259` | `0.002464` | `0.000541` | `0.009088 ± 0.013174` |
| **`60 m` ALL `PR-AUC`** | **`0.029107`** | `0.017229` | `0.001860` | `0.000333` | `0.006474 ± 0.009345` |
| **Best `thr*`** | **`0.75`** | `0.94` | `0.95` | `0.94` | `0.943 ± 0.006` |
| **Pooled `Dice @ thr*`** | `0.203593` | **`0.204063`** | `0.200458` | `0.197665` | **`0.200729 ± 0.003208`** *(very tight!)* |
| **Pooled `IoU @ thr*`** | `0.113333` | **`0.113625`** | `0.111394` | `0.109672` | **`0.111564 ± 0.001982`** |
| **Pooled `P / R @ thr*`** | `0.1260 / 0.5304` | `0.1303 / 0.4700` | `0.1290 / 0.4495` | `0.1592 / 0.2607` | `0.1395 ± 0.0171` / `0.3934 ± 0.1154` |
| **Pooled `Dice @ 0.50`** | **`0.188719`** | `0.147845` | `0.154552` | `0.027619` | `0.110005 ± 0.071427` |
| **Cloud `743489_37` FP (`thr*`)** | `411` | `97` | `63` | **`57`** | **`72.3 ± 21.6`** *(**5.7× lower!**)* |
| **`DiceL` Gap (best → end)** | `~+0.07 → +0.147` | **`+0.0568 → +0.1106`** | `+0.0740 → +0.1228` | `+0.0198 → +0.0366` | `0.0502 ± 0.0277 → 0.0900 ± 0.0466` |

### Diagnostic Checkpoints (`best_macro_pr_auc.pth` — Balanced Across 4 Burn-Present Events)

| Run ID | Macro Best Ep | Pooled `PR-AUC` | **Macro 4-ev `PR-AUC`** | **`60 m` ALL `PR-AUC`** | **`2020/786775_345` (`60 m`) `TP / FP / Dice / PR-AUC`** | **`2020/794018_404` (`20 m`) `PR-AUC`** |
| :--- | :-: | ---: | ---: | ---: | :---: | ---: |
| `S1_strat_pos1` *(no aug)* | `27` | `0.078455` | `0.133680` | **`0.029107`** | `130 / 47 / 0.4693 / 0.4193` | `0.115211` |
| **`A1_d4_seed42`** | `32` | `0.079210` | **`0.153130`** | `0.019045` | **`59 / 0 / 0.2706 / 0.4973` (P=`1.000`!)** | `0.114984` |
| **`A2_d4_seed123`** | `49` | `0.069580` | `0.122452` | `0.012885` | **`52 / 3 / 0.2407 / 0.3837` (P=`0.945`!)** | `0.105553` |
| **`A3_d4_seed2024`** | `18` | **`0.083961`** | `0.091920` | `0.006396` | `10 / 3 / 0.0513 / 0.2342` (P=`0.769`) | **`0.133250`** |

---

## 3. Per-Event Validation Breakdown at `thr*` (`best_pr_auc.pth`)

| Event (`Res`, `GT Pos`, `dNBR d`) | `S1_strat_pos1` (`0.75`) | `A1_d4_seed42` (`0.94`) | `A2_d4_seed123` (`0.95`) | `A3_d4_seed2024` (`0.94`) |
| :--- | :---: | :---: | :---: | :---: |
| **`2020/794018_404`** (`20 m`, `1,484`, `+2.70`) | `TP=1,162, D=0.2191, PR=0.1152` | `TP=1,102, D=0.2240, PR=0.1199` | `TP=1,087, D=0.2330, PR=0.1233` | **`TP=635, D=0.2411, PR=0.1693`** |
| **`2020/786775_345`** (`60 m`, `377`, `+1.95`) | **`TP=130, FP=47, D=0.4693, PR=0.4193`** | `TP=43, FP=0, D=0.2048, PR=0.4153` | `TP=8, FP=0, D=0.0416, PR=0.1427` | `TP=0, FP=14, PR=0.0032` *(ep 3!)* |
| `2017/499999_8` (`60 m`, `132`, `−0.35`) | `TP=0, FP=546, PR=0.000120` | `TP=0, FP=292, PR=0.000156` | `TP=0, FP=571, PR=0.000359` | `TP=0, FP=14, PR=0.000185` |
| `2021/869091_219` (`60 m`, `443`, `−0.19`) | `TP=0, FP=1, PR=0.000090` | `TP=0, FP=0, PR=0.000146` | `TP=0, FP=0, PR=0.000118` | `TP=0, FP=120, PR=0.000124` |
| `2020/743489_37` *(cloud, `0` px)* | `FP=411 (1.96e-4)` | `FP=97 (4.62e-5)` | `FP=63 (3.00e-5)` | **`FP=57 (2.71e-5)`** |

---

## 4. Generalisation Gap, Overfitting & Seed Variability Analysis

1. **Does `D4` reduce overfitting vs. `S1`? YES — modestly, NOT completely.**
   - Same-seed `A1_d4_seed42` lowered final `train_pr_auc` from **`0.9674 → 0.9236`**, lowered peak `Soft Dice` loss gap from **`+0.147 → +0.111`**, cut cloud-only FPs **`4.2×` (`411 → 97`)**, and improved pooled `PR-AUC` (`0.0785 → 0.0823`) and `20 m PR-AUC` (`0.1152 → 0.1199`).
   - Across all 3 seeds, `D4` still hits **`train_pr_auc ≈ 0.92–0.94`** vs. `val ≈ 0.08` (gap `~0.84`) with widening `Soft Dice` gap starting around **Ep 10–15** (`A1`, `A2`). Because `D4` cannot add *new fire landscapes* beyond the `9` train events (`52` positive patches), memorization is slowed rather than eliminated.
2. **Seed variability is REAL and exposes a checkpoint-selection pitfall!**
   - **Pooled `Dice @ thr*` is rock-solid** (`0.2007 ± 0.0032` across `3` seeds!).
   - **`20 m` `PR-AUC` beat `S1` on `3/3` seeds** (`0.1375 ± 0.0276` vs. `0.1152`).
   - **Macro 4-event `PR-AUC` varied massively** (`0.1339, 0.0666, 0.0432`; std **`0.0471`**) — specifically because **pooled `val PR-AUC` early-stopped `A3_d4_seed2024` on an Ep 3 `20 m` spike (`0.1693`) before `60 m` (`2020/786775_345`) had learned** (`Ep 3` = `0.0032`, whereas `Ep 18` had already climbed to **`0.2342`!**).
   - Compare with **`best_macro_pr_auc.pth`:** all 3 seeds learned **both** `2020/794018_404` (`20 m`) **and** `2020/786775_345` (`60 m`, `PR-AUC = 0.234–0.497`, `Precision = 76.9%–100.0%`, `FP = 0–3`!).
3. **Final universal pattern across ALL 9 Phase 6B.3 runs (`E1–E4`, `S1–S2`, `A1–A3`):**
   - The **two optically separable fires** (`2020/794018_404` [`20 m`, `d=+2.70`] and `2020/786775_345` [`60 m`, `d=+1.95`]) are reliably detected across seeds.
   - The **two near-zero `dNBR` events** (`2017/499999_8` [`d=−0.35`] and `2021/869091_219` [`d=−0.19`]) remained `TP = 0` in every single run and seed.

---

## 5. Summary & Recommended Next Step (Paused — Awaiting Approval)

- **Best overall single run (balanced `20 m` + `60 m`):** **`A1_d4_seed42`** (`best_pr_auc.pth`: `PR-AUC = 0.0823, macro4 = 0.1339, Dice = 0.2041`; diagnostic `best_macro_pr_auc.pth`: **`macro4 = 0.1531, 786775_345 PR = 0.4973, P = 1.000`**).
- **Phase 6B.3 `FLOGA` MTU-Net (`floga_1task_burn`) configuration is now fully characterized across 3 independent seeds (`PR-AUC = 0.0830 ± 0.0081`, `Dice = 0.2007 ± 0.0032`, `IoU = 0.1116 ± 0.0020`).**
- **Recommended next decisions (wait for your approval!):**
  1. Freeze **`D4 + S1 (1 pos + 3 neg) + pw = 1.0`** as the **locked common benchmark recipe** (and report **both** `best_pr_auc.pth` AND `best_macro_pr_auc.pth` across `≥3` seeds when comparing against **Siamese U-Net** and **WST-MTUNet**!).
  2. Decide whether to now run **final locked `FLOGA` test-set evaluation** on the 3-seed Stage 3 checkpoints (remembering `test` has only `2` events in `1` footprint — report per-event metrics separately!), **OR** keep `test` locked until **Siamese U-Net / WST-MTUNet** are also trained under the exact same protocol so all 3 models touch `test` exactly once!
  3. Separate milestone: **`burn2scar` 2-task `MTU-Net` training** (`burn` + `scar_age`).

*Paused cleanly after Stage 3. Zero `test`-split evaluation, zero `burn2scar` training, and zero further experiments started.*
