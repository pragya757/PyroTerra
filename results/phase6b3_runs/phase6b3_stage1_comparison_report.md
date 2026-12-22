# Phase 6B.3 Stage 1 — Controlled `pos_weight` Ablation Report

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Scope:** **Stage 1 ONLY** (`E1_pw1.0`, `E2_pw3.0`, `E3_pw5.0`, `E4_pw10.956`).  
**Strict Boundaries Preserved:** **Test split untouched** (`test_split_evaluated: false`) · **Stage 2/3 NOT started** · **`burn2scar` NOT started** · **Phase 1–6B.2 artifacts untouched**.  
**Script:** [train_floga_stage1.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/train_floga_stage1.py) · **Device:** Apple Silicon `mps` (`torch 2.16.0`) · **Seed:** `42` *(with documented `index_put_with_accumulate_mps` nondeterminism warning)*.  
**Total Wall Runtime:** **`43.82 minutes`** (`2,628.96 s` across 4 sequential runs, `121` total epochs; `0` NaN/Inf/errors).

---

## 1. Aggregate Stage 1 Deliverables (`results/phase6b3_runs/`)
- [comparison_summary.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/comparison_summary.csv)
- [stage1_results.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/stage1_results.json)
- [pr_auc_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/pr_auc_comparison.png)
- Per-run folders (`E1_pw1.0/`, `E2_pw3.0/`, `E3_pw5.0/`, `E4_pw10.956/`), each containing: `training_config.json`, `training_history.csv`, `validation_metrics.json`, `threshold_calibration.csv`, `threshold_calibration_macro_ckpt.csv`, `loss_curves.png`, `best_pr_auc.pth` (`31.14 MB`), `best_macro_pr_auc.pth` (`31.14 MB`), and `last_model.pth`.

---

## 2. Head-to-Head Comparison — Primary Checkpoints (`best_pr_auc.pth`)

| Run ID | `pos_weight` | Epochs *(stop)* | Runtime | Best Ep | **Pooled `PR-AUC`** ★ | Macro 4-ev `PR-AUC` | **`20 m` `PR-AUC`** | **`60 m` Burn `PR-AUC`** | `60 m` All `PR-AUC` | `thr*` | **Dice @ `thr*`** | **IoU @ `thr*`** | Prec @ `thr*` | Rec @ `thr*` | Dice @ `0.50` | Cloud FP (`743489_37`) |
| :--- | :---: | :---: | :---: | :-: | ---: | ---: | ---: | ---: | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`E1_pw1.0`** | `1.0` | `46` *(ES)* | `970.5 s` | `31` | `0.073617` | `0.063417` | **`0.118628`** | `0.005652` | **`0.004296`** | `0.96` | **`0.207079`** | **`0.115498`** | **`0.139422`** | `0.402299` | **`0.117537`** | `27` (`1.29e-5`) |
| `E2_pw3.0` | `3.0` | `20` *(ES)* | `401.3 s` | `5` | `0.064087` | `0.029988` | `0.106433` | `0.001097` | `0.000774` | `0.92` | `0.183953` | `0.101293` | `0.116024` | `0.443760` | `0.043107` | `40` (`1.90e-5`) |
| `E3_pw5.0` | `5.0` | `32` *(ES)* | `696.6 s` | `17` | `0.067237` | **`0.066474`** | `0.110839` | **`0.006209`** | `0.004294` | `0.90` | `0.181923` | `0.100063` | `0.118708` | `0.389163` | `0.094974` | `81` (`3.86e-5`) |
| **`E4_pw10.956`** ★ | `10.95633` | `23` *(ES)* | `560.5 s` | `8` | **`0.075731`** | `0.060812` | `0.117704` | `0.005682` | `0.004183` | `0.94` | `0.196913` | `0.109209` | `0.125014` | **`0.463465`** | `0.055790` | **`19` (`9.04e-6`)** |

> *★ Primary selection winner (`best_pr_auc.pth` pooled `val` continuous `PR-AUC`): **`E4_pw10.956` (`0.075731`)**, only **`+0.002114`** ahead of **`E1_pw1.0` (`0.073617`)**. Note `E1_pw1.0` achieved the **highest Dice (`0.2071`), IoU (`0.1155`), Precision (`0.1394`), `20 m PR-AUC` (`0.1186`), and `Dice @ 0.50` (`0.1175`)**, and trained far more smoothly!*

### Diagnostic Checkpoints (`best_macro_pr_auc.pth` — Equal Weight to 4 Burn-Present Events)

| Run ID | Macro Best Ep | Pooled `PR-AUC` | **Macro 4-ev `PR-AUC`** | **`20 m` `PR-AUC`** | **`60 m` All `PR-AUC`** | `thr*` | Dice @ `thr*` | `2020/786775_345` (`60 m`) `TP / FP / PR-AUC` |
| :--- | :-: | ---: | ---: | ---: | ---: | :-: | ---: | :---: |
| `E1_pw1.0` | `26` | `0.058671` | `0.079817` | `0.095618` | `0.009814` | `0.80` | `0.186891` | **`46 / 8 / 0.223354`** (`Dice=0.2135`) |
| `E2_pw3.0` | `18` | `0.056386` | `0.049736` | `0.098267` | `0.002935` | `0.70` | `0.191210` | `24 / 11 / 0.100337` (`Dice=0.1165`) |
| **`E3_pw5.0`** | `26` | **`0.065663`** | **`0.084379`** | `0.103196` | **`0.010902`** | `0.95` | `0.190707` | **`16 / 0 / 0.233807`** (`Dice=0.0814`) |
| `E4_pw10.956` | `21` | `0.065117` | `0.071818` | **`0.104847`** | `0.007585` | `0.85` | `0.187123` | `35 / 10 / 0.181812` (`Dice=0.1659`) |

---

## 3. Per-Event Validation Metrics at `thr*` (`best_pr_auc.pth`)

| Event (`Res`, `GT Pos`) | Metric | `E1_pw1.0` (`thr*=0.96`) | `E2_pw3.0` (`thr*=0.92`) | `E3_pw5.0` (`thr*=0.90`) | `E4_pw10.956` (`thr*=0.94`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`2020/794018_404`** (`20 m`, `1,484` px) | `TP / FP / Dice / PR-AUC` | **`973 / 5,887 / 0.2332 / 0.1186`** | `1,081 / 8,044 / 0.2038 / 0.1064` | `941 / 6,653 / 0.2073 / 0.1108` | `1,123 / 7,656 / 0.2188 / 0.1177` |
| **`2020/786775_345`** (`60 m`, `377` px) | `TP / FP / Dice / PR-AUC` | **`7 / 0 / 0.0365 / 0.1347`** | `0 / 4 / 0.0000 / 0.0131` | **`7 / 1 / 0.0364 / 0.1546`** | **`6 / 0 / 0.0313 / 0.1250`** |
| `2017/499999_8` (`60 m`, `132` px) | `TP / FP / PR-AUC` | `0 / 135 / 0.000225` | `0 / 104 / 0.000302` | `0 / 302 / 0.000345` | `0 / 227 / 0.000371` |
| `2021/869091_219` (`60 m`, `443` px) | `TP / FP / PR-AUC` | `0 / 0 / 0.000106` | `0 / 44 / 0.000107` | `0 / 1 / 0.000104` | `0 / 0 / 0.000138` |
| `2020/743489_37` *(cloud, `0` px)* | `FP / FP Rate` | `27 / 1.29e-5` | `40 / 1.90e-5` | `81 / 3.86e-5` | **`19 / 9.04e-6`** |

---

## 4. Key Scientific Insights & Training Curve Analysis

*(Per-run curves saved in [E1_pw1.0/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/E1_pw1.0/loss_curves.png), [E2_pw3.0/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/E2_pw3.0/loss_curves.png), [E3_pw5.0/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/E3_pw5.0/loss_curves.png), and [E4_pw10.956/loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_runs/E4_pw10.956/loss_curves.png).)*

1. **Reproducibility verified:** Epochs `1–5` of `E4_pw10.956` reproduced Phase 6B.1 (`loss: 0.6904, 0.5803, 0.5205, 0.4769, 0.5098`; `PR-AUC: 0.0018, 0.0396, 0.0611, 0.0577, 0.0725`) to **4 full decimal places** despite the MPS warning!
2. **`pos_weight` is NOT the primary bottleneck:** Across a **`10.96×` range** (`1.0 → 10.956`), pooled `PR-AUC` varied by only **`0.0116`** (`0.0641–0.0757`), and `E4` beat `E1` by only **`+0.0021`** while `E1` had **better Dice (`0.2071` vs `0.1969`), IoU (`0.1155` vs `0.1092`), Precision (`0.1394` vs `0.1250`), and far smoother loss/PR-AUC curves**.
3. **Why `thr*` stayed `0.90–0.96` even at `pos_weight = 1.0`:** `E1_pw1.0` still produced `gt_pos median = 0.8204` (`p75 = 0.9954`) and `thr* = 0.96`! That proves probability inflation comes mainly from **`Soft Dice` + the `22.3×` sampling prior shift** (`0.826%` pos in sampled `train` patches vs. `0.037%` in `val`), **not** just `pos_weight`.
4. **Major hidden `60 m` improvement (`2020/786775_345`):** Extended training lifted **`2020/786775_345` (`60 m`)** from `PR-AUC 0.019–0.030` (pilot) to **`0.125–0.155`** (`best_pr_auc.pth`, `FP = 0–1`!) and **`0.182–0.234`** (`best_macro_pr_auc.pth`, up to **`TP = 46 / FP = 8`, `Dice = 0.2135`!**). However, **`2017/499999_8`** (`132` px) and **`2021/869091_219`** (`443` px) remained at `TP = 0` (`PR-AUC < 0.0005`) across all four runs — pulling `60 m` *pooled* `PR-AUC` down to `~0.004`.
5. **High validation volatility on `E4_pw10.956`:** `E4` swung wildly (`0.0757 → 0.0319 → 0.0650 → 0.0112` between Ep 8–11), triggering early stopping at Ep 23, whereas **`E1_pw1.0` converged steadily** (`val_loss 0.47 → 0.09`, `PR-AUC 0.05–0.074`). *All 4 runs still show decreasing `val_bce_weighted` after `best_ep`, indicating calibration drift/overconfidence rather than simple divergence.*

---

## 5. Checkpoint Details & Verification
- Every run saved `best_pr_auc.pth` (`31.14 MB`, state dict only), `best_macro_pr_auc.pth` (`31.14 MB`), and `last_model.pth`.
- Best primary checkpoint: `results/phase6b3_runs/E4_pw10.956/best_pr_auc.pth` (Epoch 8, `PR-AUC = 0.075731`).
- Best Dice/IoU & stability alternative: `results/phase6b3_runs/E1_pw1.0/best_pr_auc.pth` (Epoch 31, `PR-AUC = 0.073617`, `Dice = 0.2071`, `IoU = 0.1155`).
- Best `macro` / `60 m` checkpoint: `results/phase6b3_runs/E3_pw5.0/best_macro_pr_auc.pth` (Epoch 26, `macro4 = 0.0844`, `60m_all = 0.0109`).

---

## 6. Recommendation Before Launching Stage 2

- **Primary rule says:** advance **`pw* = 10.956330` (`E4`)** to Stage 2 (`S1_strat_pos1`, `S2_event_bal_pos1`).
- **Scientific judgment option:** because `E4` only beat `E1` by `+0.0021` `PR-AUC` (likely inside single-seed variance) while **`E1_pw1.0`** achieved **higher `Dice`/`IoU`/`Precision`, higher `macro4`, higher `20 m` & `60 m` `PR-AUC`, and much lower training volatility**, consider **either**:
  - **Option A:** Advance `E1_pw1.0` (`pw=1.0`) to Stage 2 for cleaner optimization stability & better probability balance, **or**
  - **Option B:** Strictly follow the pre-registered primary rule and advance `E4_pw10.956` (`pw=10.956330`).
- **Stage 2 priority:** Both `S1_strat_pos1` (zero Dice-skipped batches) and `S2_event_bal_pos1` (event-balanced `1/9` positive draw) directly address the remaining instability and the `2` undetected `60 m` fires (`2017/499999_8`, `2021/869091_219`).

*Paused cleanly after Stage 1. Waiting for your choice of `pw*` and approval before starting Stage 2.*
