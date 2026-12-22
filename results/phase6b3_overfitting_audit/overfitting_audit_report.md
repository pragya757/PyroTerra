# Phase 6B.3 Stage 1 — Read-Only Overfitting, Convergence & Generalisation Audit

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Audit Mode:** **STRICTLY READ-ONLY.** Zero training/fine-tuning, zero checkpoint edits, zero test-split access (`test_split_accessed: false`), zero Stage 2/3 or `burn2scar` execution.  
**Deliverables:**
- Machine-readable metrics: [overfitting_metrics.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_overfitting_audit/overfitting_metrics.json)
- 4-panel diagnostic figure: [overfitting_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_overfitting_audit/overfitting_comparison.png)

> [!NOTE]
> **Explicit Unavailable-Metric Disclosure:** **`train_pr_auc` was NOT recorded** in Stage 1 (`training_history.csv` contains only `train_loss_total`, `train_bce_weighted`, `train_dice_loss_pos_batches`, `train_batches_dice_skipped`, `train_mean_grad_norm`, and `train_pred_pos_px`). We **do NOT fabricate or reconstruct `train_pr_auc`**. Overfitting is assessed honestly from **BCE gap**, **positive-batch Soft Dice loss gap**, **validation PR-AUC trajectories/oscillation**, and **LR/early-stopping behavior**.

---

## 1. Overfitting Analysis

| Run ID | `BCE_w` Train (`ep1 → end`) | `BCE_w` Val (`ep1 → min → end`) | `BCE_w` Gap (`ep1 → best → end`) | **DiceL(pos) Train (`ep1 → min → end`)** | **DiceL(pos) Val (`ep1 → min → end`)** | **DiceL Gap (`ep1 → end`)** | PR-AUC Drop (`peak → end`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1_pw1.0`** | `0.5058 → 0.0472` | `0.4471 → 0.0460@45 → 0.0524` | `−0.0587 → +0.0071 → +0.0052` | `0.9774 → 0.7480 → 0.8045` | `0.9895 → 0.9273@38 → 0.9323` | **`+0.0120 → +0.1278`** *(pk `~0.18` @ ep40–44)* | `0.0736 → 0.0584` (`−0.0152`) |
| **`E2_pw3.0`** | `0.5201 → 0.1172` | `0.4519 → 0.1128@20 → 0.1128` | `−0.0682 → +0.0001 → −0.0044` | `0.9751 → 0.8717 → 0.8717` | `0.9888 → 0.9585@19 → 0.9592` | **`+0.0137 → +0.0875`** | `0.0641 → 0.0532` (`−0.0109`) |
| **`E3_pw5.0`** | `0.5328 → 0.0837` | `0.4595 → 0.0912@27 → 0.1084` | `−0.0732 → +0.0162 → +0.0247` | `0.9737 → 0.8311 → 0.8479` | `0.9884 → 0.9485@26 → 0.9580` | **`+0.0147 → +0.1101`** | `0.0672 → 0.0544` (`−0.0128`) |
| **`E4_pw10.956`** | `0.5643 → 0.0942` | `0.4694 → 0.0906@20 → 0.0991` | `−0.0949 → +0.0250 → +0.0048` | `0.9711 → 0.8537 → 0.8755` | `0.9871 → 0.9514@23 → 0.9514` | **`+0.0159 → +0.0759`** *(pk `~0.11` @ ep22)* | `0.0757 → 0.0647` (`−0.0110`) |

### Key Evidence
1. **Why `BCE_w` gap looks deceptively small (`−0.004` to `+0.025`):** `99.963%` of validation pixels are unburned (`6,588,679 / 6,591,115`). So `val_bce_weighted` keeps falling alongside `train_bce_weighted` simply as background calibration sharpens — **BCE alone cannot rule out positive-patch overfitting.**
2. **The *real* overfitting signal is in the top-right panel of [overfitting_comparison.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_overfitting_audit/overfitting_comparison.png) (`Soft Dice Loss Gap`):** On positive batches, **all 4 runs trace the exact same steadily widening gap** from `+0.012–0.016` (Ep 1) → `~+0.05` (Ep 5) → `~+0.08–0.09` (Ep 15–20) → `~+0.11` (Ep 30) → **`+0.128` to `~0.18` (Ep 40–46 in `E1`)**! Training positive-patch overlap keeps improving dramatically while validation positive-patch overlap **barely moves past `0.93–0.96`** (`val_diceL` stalls).
   - **Estimated onset:** **Around Epochs `10–15`** in all 4 runs, where the `DiceL` gap passes `+0.06–0.09` and `val_diceL` flattens while `train_diceL` keeps dropping (most clearly visible past **Ep `31` in `E1`** and **Ep `26` in `E3`**).
3. **Note on `train_loss_total`:** Not used as the primary gap metric because `train_batches_dice_skipped` varies epoch-to-epoch (`13–21/52`), whereas `BCE_w` and `DiceL(pos batches)` are unconfounded.

---

## 2. Underfitting, Convergence & Scheduler / Early-Stopping Behavior

| Run ID | Completed / Max | Stop Reason | LR Drops (`ep: old→new`) | Train `BCE_w` Slope (`last 10 / last 5`) | Val `BCE_w` Slope (`last 10`) | `PR-AUC` Last 10 Eps (`mean ± std`) | `PR-AUC` Stability `ep5+` (`std / mean|Δ| / max drop`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`E1_pw1.0`** | `46 / 50` | Early stop *(best ep 31)* | `ep13: 1e-4→5e-5`<br>`ep39: 5e-5→2.5e-5`<br>`ep46: 2.5e-5→1.25e-5` | `−0.00123 / −0.00067` *(nearly flat!)* | `−0.00084` | **`0.0598 ± 0.0042`** | **`0.0087 / 0.0071 / −0.0214`** *(most stable!)* |
| **`E2_pw3.0`** | `20 / 50` | Early stop *(best ep 5)* | `ep13: 1e-4→5e-5`<br>`ep20: 5e-5→2.5e-5` | `−0.00554 / −0.00279` *(still falling)* | `−0.00393` | `0.0486 ± 0.0106` | `0.0105 / 0.0122 / −0.0297` |
| **`E3_pw5.0`** | `32 / 50` | Early stop *(best ep 17)* | `ep14: 1e-4→5e-5`<br>`ep25: 5e-5→2.5e-5`<br>`ep32: 2.5e-5→1.25e-5` | `−0.00157 / −0.00073` *(nearly flat)* | `−0.00016` | **`0.0611 ± 0.0050`** | `0.0104 / 0.0094 / −0.0307` |
| **`E4_pw10.956`** | `23 / 50` | Early stop *(best ep 8)* | `ep16: 1e-4→5e-5`<br>`ep23: 5e-5→2.5e-5` | `−0.00394 / −0.00458` *(still falling)* | `−0.00507` | `0.0513 ± 0.0107` | **`0.0163 / 0.0196 / −0.0537`** *(noisiest!)* |

- **Was 50 epochs sufficient?** **YES — more than sufficient.** Every single run triggered early stopping *before* Epoch `50` (`20, 23, 32, 46` epochs). Extending beyond `50` epochs without regularization/augmentation or better sampling would only widen the `Soft Dice` gap.
- **Early-stopping nuance (`E2` and `E4`):** Because `E2` peaked early on a transient spike (`ep 5`) and `E4` peaked on an oscillating spike (`ep 8`), early stopping terminated them at `ep 20` / `ep 23` **while both `train_bce` and `val_bce` were still declining** (`slope ≈ −0.004` to `−0.005 / ep`)! Notice in **`E1` and `E3`**, the LR dropped to `2.5e-5` and `train_bce` slopes flattened (`−0.0007 / ep`) — genuine convergence plateau, *not* premature truncation!
- **All 4 runs still show mild `PR-AUC` oscillation** because `val` pooled `PR-AUC` rests on only **`6` positive patches (`2,436` px)**!

---

## 3. Checkpoint Integrity & Selection Audit

**Programmatic verification against `training_history.csv` (read-only `torch.load`):** **`ALL PASS` (`True` across all 4 runs!)**

| Run ID | `best_pr_auc.pth` Epoch & Value | `best_macro_pr_auc.pth` Epoch & Value | `last_model.pth` Epoch & Value | Exact CSV Match? |
| :--- | :---: | :---: | :---: | :-: |
| `E1_pw1.0` | Ep `31` (`PR=0.073617`, `mac=0.063417`) | Ep `26` (`PR=0.058671`, **`mac=0.079817`**) | Ep `46` (`PR=0.058376`, `mac=0.071894`) | **PASS** |
| `E2_pw3.0` | Ep `5` (`PR=0.064087`, `mac=0.029988`) | Ep `18` (`PR=0.056386`, `mac=0.049736`) | Ep `20` (`PR=0.053159`, `mac=0.026576`) | **PASS** |
| `E3_pw5.0` | Ep `17` (`PR=0.067237`, `mac=0.066474`) | Ep `26` (`PR=0.065663`, **`mac=0.084379`**) | Ep `32` (`PR=0.054364`, `mac=0.045071`) | **PASS** |
| `E4_pw10.956` | Ep `8` (`PR=0.075731`, `mac=0.060812`) | Ep `21` (`PR=0.065117`, `mac=0.071818`) | Ep `23` (`PR=0.064702`, `mac=0.067862`) | **PASS** |

- **Does `best_pr_auc.pth` hide weak event-level performance? YES — in two ways:**
  1. It **favors `2020/794018_404` (`20 m`, `60.9%` of val burned px)**: on `E1` and `E3`, `best_macro_pr_auc.pth` scored **much higher on `2020/786775_345` (`60 m`)** (`E1`: `PR-AUC 0.135 → 0.223`, `TP 7 → 46`, `Dice 0.036 → 0.214`!; `E3`: `PR-AUC 0.155 → 0.234`, `TP 7 → 16`, `FP = 0`!) and **2× higher on `60 m` pooled `PR-AUC`** (`0.0043 → 0.0098–0.0109`).
  2. In `E2` and `E4`, pooled `best_pr_auc.pth` picked **early noisy epochs (`ep 5` and `ep 8`)** before the model stabilized on `60 m` (`E2` ep 5 had `macro=0.030`, `2020/786775_345` `PR-AUC=0.013`!).

---

## 4. Generalisation Analysis — **Key Evidence-Based Discovery!**

To avoid guessing causes without evidence, we ran a **read-only spectral separability check** (`dNBR = NBR_pre − NBR_post` and `dNDVI`) across all 5 `FLOGA` **validation** events (**NO `test` data accessed**):

| Validation Event | Res. | Valid GT Pos | Valid Neg | `dNBR` (`label==1`) | `dNBR` (`label==0`) | **Cohen's $d$ (`dNBR`)** | Cohen's $d$ (`dNDVI`) | Stage 1 Result (`best_pr_auc`) |
| :--- | :-: | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| **`2020/794018_404`** | `20 m` | `1,484` | `254,718` | **`+0.173 ± 0.080`** | `−0.002 ± 0.045` | **`+2.70`** | **`+1.85`** | **Detected** (`PR-AUC 0.106–0.119`, `Dice 0.204–0.233`) |
| **`2020/786775_345`** | **`60 m`** | `377` | `813,928` | **`+0.214 ± 0.158`** | `−0.009 ± 0.034` | **`+1.95`** | **`+1.55`** | **Detected** (`PR-AUC 0.125–0.155`, diag. **`0.234`**!) |
| **`2017/499999_8`** | `60 m` | `132` | `746,316` | **`+0.007 ± 0.009`** | `+0.014 ± 0.026` | **`−0.35`** | `+0.31` | **`TP = 0`** (`PR-AUC 0.0002–0.0004`) |
| **`2021/869091_219`** | `60 m` | `443` | `2,672,734` | **`−0.011 ± 0.031`** | `−0.003 ± 0.054` | **`−0.19`** | `+0.24` | **`TP = 0`** (`PR-AUC 0.00010–0.00014`) |
| `2020/743489_37` | `60 m` | `0` | `2,100,983` | *— (100% cloud)* | `−0.031 ± 0.140` | *N/A* | *N/A* | Low FP (`19–81` px / `2.1M`, `FPR ≤ 3.9e-5`) |

> [!IMPORTANT]
> **Evidence-Backed Interpretation (Do NOT Overclaim!):**
> - **Resolution shift alone is NOT why `2017/499999_8` and `2021/869091_219` failed!** `2020/786775_345` is **also `60 m`**, yet has strong optical separability (`dNBR +0.214`, `Cohen's d = +1.95`) — **and the model detected it clearly (`PR-AUC` up to `0.2338`, `FP = 0–10`)!**
> - In contrast, **`2017/499999_8` (`dNBR = +0.007`, `d = −0.35`)** and **`2021/869091_219` (`dNBR = −0.011`, `d = −0.19`)** exhibit **virtually zero burn-vs-background optical `dNBR` contrast** in the paired `pre`/`post` Sentinel-2 imagery!
> - **What the evidence *does* support:** Low/absent optical signal (possible causes to verify later with raw dates/metadata: rapid vegetation regrowth before post-fire scene, low-severity understory burn, or polygon/acquisition timing mismatch — *do not assert one specific cause without checking event dates!*), **combined with** small sample size (`6` positive validation patches total) and `Soft Dice` gap growth (`+0.08–0.13`, consistent with mild memorization of the `52` training positive patches).

---

## 5. Deep Comparison: `E1_pw1.0` vs. `E4_pw10.956`

| Criterion | `E1_pw1.0` | `E4_pw10.956` | Better? |
| :--- | :---: | :---: | :---: |
| Raw peak pooled `PR-AUC` (`best_pr_auc.pth`) | `0.073617` (Ep 31) | **`0.075731`** (Ep 8) | `E4` (`+0.002114`) |
| **3-epoch rolling mean peak `PR-AUC`** | `0.0658` (Ep 31) | **`0.0685`** (Ep 8) | `E4` (`+0.0027`, brief early spike) |
| **Post-Ep-5 mean `PR-AUC`** | **`0.0556`** | `0.0519` | **`E1`** (`+0.0037`) |
| **Last-10-epoch `PR-AUC` (`mean ± std`)** | **`0.0598 ± 0.0042`** | `0.0513 ± 0.0107` | **`E1`** (`+0.0085`, `2.5×` tighter!) |
| **Epoch-to-epoch oscillation (`mean|Δ|` / `max drop`)** | **`0.0071 / −0.0214`** | `0.0196 / −0.0537` | **`E1`** (**`2.76×` smoother!**) |
| **Pooled Dice / IoU / Precision (@ `thr*`)** | **`0.2071 / 0.1155 / 0.1394`** | `0.1969 / 0.1092 / 0.1250` | **`E1`** |
| **Default-threshold Dice (@ `0.50`)** | **`0.1175`** | `0.0558` | **`E1`** (**`2.11×` better!**) |
| **`20 m` `PR-AUC` & `60 m` `PR-AUC` (`best_pr_auc`)** | **`0.1186 / 0.0043`** | `0.1177 / 0.0042` | **`E1`** (slightly higher on both!) |
| **Macro 4-event `PR-AUC` (`best_pr` / `best_macro`)** | **`0.0634 / 0.0798`** | `0.0608 / 0.0718` | **`E1`** |
| Cloud-only `2020/743489_37` FP (@ `thr*`) | `27` (`1.29e-5`) | **`19`** (`9.04e-6`) | `E4` (both negligible!) |
| Convergence state at early stop | **Converged** (`s5 = −0.0007`) | Still declining (`s5 = −0.0046`) | **`E1`** |

- **Is `E4`'s `+0.002114` pooled `PR-AUC` advantage practically meaningful?** **NO.** It is a **single-epoch spike** (`Ep 8`) surrounded by huge drops (`0.0757 → 0.0319`, `0.0650 → 0.0112`, max drop **`−0.0537`** — **`25×` larger** than the `0.0021` difference!). Once averaged over epochs (post-Ep-5 mean or last-10 mean) or evaluated by **Dice, IoU, Precision, `20 m`, `60 m`, or macro 4-event `PR-AUC`**, **`E1_pw1.0` matches or beats `E4_pw10.956` across the board** with **`2.76×` lower epoch-to-epoch volatility**.

---

## 6. Final Classifications per Experiment

| Run ID | Overfitting Classification | Underfitting Classification | Generalisation Concerns |
| :--- | :--- | :--- | :--- |
| **`E1_pw1.0`** | **Possible overfitting** *(widening `DiceL` gap `+0.012 → +0.128`, mild PR-AUC pullback `0.0736 → 0.0584`; `BCE_w` gap flat)* | **Low / Converged** (`lr=2.5e-5`, `s5=−0.00067`) | **Moderate–High** (`2` low-dNBR `60 m` val events undetected; `6` pos val patches) |
| **`E2_pw3.0`** | **Possible overfitting** *(early `DiceL` gap `+0.014 → +0.088`, noisy PR-AUC below `E1`/`E3`)* | **Moderate** *(early-stopped at Ep 20 while `BCE_w` still falling at `−0.0039 / ep`)* | **High** (weakest `60 m` & macro `PR-AUC`: `0.0008` / `0.0300`) |
| **`E3_pw5.0`** | **Possible overfitting** *(widening `DiceL` gap `+0.015 → +0.110`, PR-AUC pullback `0.0672 → 0.0544`)* | **Low / Near-converged** (`lr=2.5e-5`, `s5=−0.00073`) | **Moderate** (**best macro/60 m diagnostic ckpt**: `0.0844` / `0.0109`; `2` low-dNBR `60 m` events still `TP=0`) |
| **`E4_pw10.956`** | **Possible overfitting** *(early `DiceL` gap `+0.016 → +0.076` + **highest val PR-AUC instability**: `std=0.0163`, `max drop=−0.0537`)* | **Moderate** *(early-stopped at Ep 23 while `BCE_w` still falling at `−0.0051 / ep`)* | **High volatility** (single-epoch spike @ Ep 8; poor `Dice @ 0.50 = 0.0558`; `2` low-dNBR `60 m` events `TP=0`) |

*(None of the four runs showed catastrophic "strong evidence of overfitting" where `val_bce` diverges sharply upward — instead, all four exhibit **possible positive-class overfitting** on `Soft Dice`, masked by `99.963%` easy background pixels in `BCE`.)*

---

## 7. Scientific Recommendation for Stage 2 `pos_weight`

**Recommend locking `burn_pos_weight = 1.0` (`E1_pw1.0`) for Stage 2 (`S1_strat_pos1`, `S2_event_bal_pos1`)!**

**Justification (strictly evidence-based):**
1. **`E4`'s `+0.0021` raw peak lead is not practically significant** (`25×` smaller than `E4`'s own single-epoch drop of `−0.0537`!).
2. **`E1_pw1.0` dominates on stability and calibration:** `2.76×` smaller epoch-to-epoch `PR-AUC` jumps, `2.11×` higher default-threshold Dice (`0.1175` vs `0.0558`), higher calibrated Dice (`0.2071`), IoU (`0.1155`), Precision (`0.1394`), post-Ep-5 mean `PR-AUC` (`0.0556` vs `0.0519`), and higher `20 m`, `60 m`, and macro 4-event `PR-AUC` at `best_pr_auc.pth`.
3. **Cleanest interaction with Stage 2 sampling:** Because `S1_strat_pos1` and `S2_event_bal_pos1` **already increase positive-batch frequency to `100%`** (`0` Dice-skipped batches!), adding aggressive `pos_weight = 10.956` on top would compound gradient volatility and overconfidence! Starting Stage 2 from `pw = 1.0` cleanly isolates the sampling effect.
4. **Bonus suggestion for Stage 2 logging (non-breaking):** Also record **`train_pr_auc`** (or `train_dice` on pos batches) and use a **3-epoch rolling mean** diagnostic alongside raw `val PR-AUC` so checkpoint selection is less vulnerable to single-epoch spikes!

*Read-only audit complete. Zero files modified, zero training launched, test split untouched.*
