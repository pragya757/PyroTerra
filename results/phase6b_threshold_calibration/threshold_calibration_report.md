# Phase 6B.2 — FLOGA Validation Threshold Calibration Report

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Evaluation Scope:** **Validation split ONLY** (`197` valid-pixel patches, `5` events, `6,591,115` valid px, `2,436` GT burned px; `345` empty-valid patches dropped).  
**Train / Test Splits Touched?** **NO** (`train_split_used: false`, `test_split_used: false`).  
**Model Weights Modified?** **NO** (`model_weights_modified: false`; Phase 1–6B.1 artifacts preserved untouched).  
**Script:** [calibrate_floga_threshold.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/calibrate_floga_threshold.py) · **Device:** Apple Silicon `mps` (`torch 2.16.0`).

---

## 1. Saved Deliverables (`results/phase6b_threshold_calibration/`)
- [threshold_metrics.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_threshold_calibration/threshold_metrics.csv) — Full `17`-threshold sweep (`0.10`–`0.90`, step `0.05`), pooled + all `5` events × both checkpoints.
- [threshold_metrics.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_threshold_calibration/threshold_metrics.json) — Machine-readable sweep, continuous PR-AUC, probability distributions, and preferred checkpoint/threshold.
- [threshold_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_threshold_calibration/threshold_curves.png) — Side-by-side threshold curves for `best_model` vs. `last_model`.

---

## 2. Head-to-Head Checkpoint Comparison (Pooled Valid Pixels)

| Metric | `best_model.pth` (Epoch 4) @ `thr=0.50` | `best_model.pth` (Epoch 4) @ **Best `thr=0.80`** | `last_model.pth` (Epoch 5) @ `thr=0.50` | **`last_model.pth` (Epoch 5) @ Best `thr=0.90`** ★ |
| :--- | ---: | ---: | ---: | ---: |
| **PR-AUC *(continuous, NOT thresholded)*** | `0.057663` | `0.057663` | **`0.072524`** | **`0.072524`** |
| **Dice** *(== F1, max diff `0.0`)* | `0.076957` | `0.167026` | `0.073754` | **`0.201486`** |
| **IoU (Jaccard)** | `0.040018` | `0.091123` | `0.038289` | **`0.112029`** |
| **Precision** | `0.041403` | `0.111385` | `0.039279` | **`0.127599`** |
| **Recall** | `0.544745` | `0.333744` | **`0.603038`** | `0.478654` |
| **TP / FP / FN** | `1,327 / 30,724 / 1,109` | `813 / 6,486 / 1,623` | `1,469 / 35,930 / 967` | **`1,166 / 7,972 / 1,270`** |
| **TN** | `6,557,955` | **`6,582,193`** | `6,552,749` | `6,580,707` |
| **FP Rate** | `0.00466315` | **`0.00098442`** | `0.00545329` | `0.00120995` |

> *Binary **F1** (computed separately as `2·P·R / (P+R)`) produced the **exact same best threshold** and `0.00000000` max difference against **Dice** across all 17 thresholds for both checkpoints.*

### Selected Key Thresholds (`0.50`–`0.90`)

| Thr | `best_model` (Ep 4) Dice | `best_model` IoU | `best_model` P / R | `best_model` FP | `last_model` (Ep 5) Dice | `last_model` IoU | `last_model` P / R | `last_model` FP |
| :-: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `0.50` | `0.076957` | `0.040018` | `0.0414 / 0.5447` | `30,724` | `0.073754` | `0.038289` | `0.0393 / 0.6030` | `35,930` |
| `0.70` | `0.161619` | `0.087914` | `0.1007 / 0.4097` | `8,916` | `0.166235` | `0.090653` | `0.0978 / 0.5538` | `12,445` |
| `0.75` | `0.165415` | `0.090165` | `0.1065 / 0.3707` | `7,579` | `0.179180` | `0.098406` | `0.1074 / 0.5398` | `10,927` |
| **`0.80`** | **`0.167026`** | **`0.091123`** | `0.1114 / 0.3337` | `6,486` | `0.189765` | `0.104829` | `0.1157 / 0.5267` | `9,803` |
| `0.85` | `0.161644` | `0.087929` | `0.1130 / 0.2841` | `5,434` | `0.197167` | `0.109365` | `0.1223 / 0.5086` | `8,893` |
| **`0.90`** | `0.151587` | `0.082009` | `0.1150 / 0.2225` | `4,173` | **`0.201486`** | **`0.112029`** | **`0.1276 / 0.4787`** | **`7,972`** |

### Why Threshold `0.90` Outperformed `0.50` (Continuous Probability Diagnostic)
- `best_model` (Ep 4): `gt_pos` median = `0.5779` (`p75 = 0.8768`) vs. `gt_neg` `p99 = 0.4429`, `p99.9 = 0.7943`.
- **`last_model` (Ep 5):** `gt_pos` median = **`0.8673`** (`p75 = 0.9911`, `max = 0.9997`) vs. `gt_neg` `p99 = 0.4309`, `p99.9 = 0.9550`.
- High `pos_weight = 10.956330` pushes predicted burn probabilities close to `1.0`. Selecting checkpoints by **threshold-free `PR-AUC`** (instead of default `thr=0.50` Dice) correctly identifies Epoch 5 as superior!

---

## 3. Per-Event Validation Breakdown at Each Checkpoint's Best Threshold

### A. `best_model.pth` (Epoch 4) at **`thr = 0.80`**
| Event | Res. | Valid Px | GT Pos | TP | FP | FN | Precision | Recall | Dice / F1 | IoU | FP Rate | PR-AUC *(cont.)* |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2017/499999_8` | `60 m` | `746,448` | `132` | `0` | `156` | `132` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000209` | `0.000387` |
| `2020/743489_37` *(cloud)* | `60 m` | `2,100,983` | `0` | `0` | `71` | `0` | *null* | *null* | *null* | *null* | `0.000034` | *null* |
| `2020/786775_345` | `60 m` | `814,305` | `377` | `0` | `2` | `377` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000002` | `0.019111` |
| `2020/794018_404` | `20 m` | `256,202` | `1,484` | `813` | `6,219` | `671` | `0.1156` | `0.5478` | `0.1909` | `0.1055` | `0.024415` | `0.100703` |
| `2021/869091_219` | `60 m` | `2,673,177` | `443` | `0` | `38` | `443` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000014` | `0.000128` |

### B. **`last_model.pth` (Epoch 5) at `thr = 0.90` ★**
| Event | Res. | Valid Px | GT Pos | TP | FP | FN | Precision | Recall | Dice / F1 | IoU | FP Rate | PR-AUC *(cont.)* |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2017/499999_8` | `60 m` | `746,448` | `132` | `0` | `117` | `132` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000157` | `0.000309` |
| `2020/743489_37` *(cloud)* | `60 m` | `2,100,983` | `0` | `0` | **`11`** | `0` | *null* | *null* | *null* | *null* | **`0.000005`** | *null* |
| `2020/786775_345` | `60 m` | `814,305` | `377` | `0` | `2` | `377` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000002` | **`0.029832`** |
| **`2020/794018_404`** | **`20 m`** | `256,202` | `1,484` | **`1,166`** | `7,839` | `318` | **`0.1295`** | **`0.7857`** | **`0.2223`** | **`0.1251`** | `0.030775` | **`0.115445`** |
| `2021/869091_219` | `60 m` | `2,673,177` | `443` | `0` | `3` | `443` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.000001` | `0.000098` |

> [!WARNING]
> **Critical Scientific Caveat:** At high thresholds (`0.80` / `0.90`), **100% of pooled `TP` comes from the single `20 m` validation fire (`2020/794018_404`)**, while all three `60 m` validation fires have `TP = 0` (even though `2020/786775_345` continuous `PR-AUC` rose from `0.0191 → 0.0298`). Do **not** treat this validation threshold score as test performance or multi-resolution generalization!

---

## 4. Final Conclusions (Required Summary)

- **Best validation threshold (within `0.10–0.90`):** **`0.90`** (on `last_model.pth`, Epoch 5). *(Note: `0.90` sits at the upper boundary of the sweep — Dice was still climbing monotonically from `0.50 → 0.90`!)*
- **Metrics at `thr = 0.90` (`last_model.pth`, pooled valid px):** **`Dice = F1 = 0.201486`**, **`IoU = 0.112029`**, **`Precision = 0.127599`**, **`Recall = 0.478654`**, continuous **`PR-AUC = 0.072524`** (`TP = 1,166`, `FP = 7,972`, `TN = 6,580,707`, `FN = 1,270`).
- **Best checkpoint vs. last checkpoint?** **`last_model.pth` (Epoch 5) is clearly preferable** — higher continuous `PR-AUC` (`0.0725` vs `0.0577`, **`+25.8%`**), higher calibrated `Dice` (`0.2015` vs `0.1670`, **`+20.6%`**), higher `Recall` (`0.4787` vs `0.3337`), and drastically fewer FPs on `2020/743489_37` (`11` vs `71` px).
- **Does this justify proceeding to extended training?** **YES — strongly.** The pilot was only 5 epochs and had not converged (`PR-AUC`, calibrated `Dice`, and `val_loss` were all still improving at Epoch 5). For the extended run, we recommend:
  1. Selecting the best checkpoint by **threshold-free validation `PR-AUC`** (not fixed `thr=0.50` Dice!).
  2. Extending threshold calibration up to **`0.98`** (or **reducing `pos_weight`**, e.g. ablating `1.0 / 3.0 / 5.0 / 10.96`).
  3. Addressing `60 m` under-detection via **event-balanced / stratified positive sampling** (so `2019/662850_102` [`20 m`] doesn't supply `84.7%` of all burned training pixels!).
  4. Training `40–60` epochs with LR scheduling and `D4` geometric augmentation — keeping the `test` split strictly locked until final model selection is complete.

*Validation calibration complete. Stopped before any test evaluation or extended training.*
