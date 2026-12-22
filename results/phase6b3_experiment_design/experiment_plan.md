# Phase 6B.3 — Extended FLOGA Training Experiment Design (Approval Proposal)

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Status:** **DESIGN ONLY — AWAITING APPROVAL.** *(No training started, no test split accessed, no existing checkpoints or Phase 1–6B.2 files modified, no `burn2scar` training started.)*  
**Companion Config:** [experiment_configs.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b3_experiment_design/experiment_configs.json)

---

## 1. Current Baseline Audit (Phase 6A.2 – 6B.2 Findings)

Inspected directly from [train_floga_pilot.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/train_floga_pilot.py), [wildfire_datasets.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py), [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py), [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json), [pilot_training_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/pilot_training_report.md), and [threshold_calibration_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_threshold_calibration/threshold_calibration_report.md):

| Component | Current State | Phase 6B.3 Takeaway |
| :--- | :--- | :--- |
| **Model** | `MultiTaskUNet` (`floga_1task_burn`, `18` ch, `7,767,361` params) | **Freeze architecture** across all Phase 6B.3 runs (single-task baseline; honest naming). |
| **Input & norm** | `pre[0..8] + post[9..17]`, `B02..B12`, `floga_s2_l2a_9band` (`train_only`), invalid/padded zeroed after z-score | **Freeze unchanged** (`17/17` verified in Phase 6A.2). |
| **Loss** | `0.5 × WeightedBCE + 0.5 × (1 − SoftDice)` (skip Dice on zero-pos batches) | High `pos_weight=10.956` pushed `gt_pos` median prob to `0.867` (Ep 5); **best `thr=0.90` hit upper sweep edge** → ablate lower `pos_weight`! |
| **Augmentation** | **None** currently implemented in `wildfire_datasets.py` or `train_floga_pilot.py` | Keep **OFF** in Stages 1 & 2 for clean isolation; test `D4` flips/rotations in Stage 3 only. |
| **Scheduler / Early Stop** | Fixed `lr=1e-4`, no early stopping, `5` epochs only | Still improving at Ep 5 (`PR-AUC 0.0018 → 0.0725`, `val_loss 0.4936 → 0.2807`). Needs `50` epochs + scheduler + early stopping. |
| **Checkpoint Selection** | Fixed `thr=0.50` val Dice (picked Ep 4 `PR-AUC=0.0577` over Ep 5 `0.0725`!) | **Switch to threshold-free pooled `val` continuous `PR-AUC`** (log macro event `PR-AUC` alongside!). |
| **Measured Speed** | **`18.4–19.8 s/epoch`** (`~19 s/epoch`) on Apple Silicon `mps` (`B=4`) | **`50` epochs ≈ `~16 min`/run** (often shorter with early stopping). |

---

## 2. Exact `FLOGA` Train / Val Event Balance Analysis *(Test Split NOT Accessed!)*

| Split | Sensor | Events | Patches (`pos`/`neg`) | Valid Px | Burned Px | Share of Split Burned Px | Avg Burned Px / Pos Patch |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **`train`** | **`Sentinel-2_20m`** (`2019/662850_102`) | **`1`** | `48` (`12` / `36`) | `2,317,799` | **`65,265`** | **`84.70%`** | **`5,439`** |
| **`train`** | `Sentinel-2_60m` (`8` events) | **`8`** | `160` (`40` / `120`) | `7,009,149` | `11,791` | `15.30%` | `295` *(range `144–1,471`)* |
| **`val`** | **`Sentinel-2_20m`** (`2020/794018_404`) | **`1`** | `15` valid (`1` / `14`) | `256,202` | **`1,484`** | **`60.92%`** | `1,484` |
| **`val`** | `Sentinel-2_60m` (`3` burn-present) | **`3`** | `123` valid (`5` / `118`) | `4,233,930` | `952` | `39.08%` | `190` |
| **`val`** | `Sentinel-2_60m` (`2020/743489_37`, cloud) | **`1`** | `59` valid (`0` / `59`) | `2,100,983` | **`0`** | `0.00%` | — *(FP rate only!)* |

> [!IMPORTANT]
> **Critical Root-Cause Diagnosis for the Three `60 m` Zero-TP Validation Events:**
> Patch frequency in `train` is already **`76.9%` `60 m` / `23.1%` `20 m`**. The `60 m` under-detection is driven by **pixel-level gradient dominance** (`2019/662850_102` [`20 m`] holds **`84.70%`** of all burned training pixels — `18×` more burned pixels per positive patch than the `60 m` average!), compounded by:
> 1. **Zero-positive batch Dice skipping** (`13–21/52` batches per epoch skipped Soft Dice in the pilot).
> 2. **Short training (`5` epochs)** + high `pos_weight=10.956` shifting thresholds to `0.90+`.
> 3. **Pooled `val` metric skew:** `2020/794018_404` (`20 m`) alone holds `60.92%` of all `val` burned pixels — so macro-average event `PR-AUC` across the `4` burn-present events MUST be logged alongside pooled `PR-AUC`!

---

## 3. Controlled One-Variable-at-a-Time Experiment Matrix

**Frozen across ALL runs (unless explicitly named as the single changed variable):**
- Split: exact Phase 5B zero-overlap `9 train / 5 val` (**`test` LOCKED, NEVER loaded or evaluated!**).
- Architecture: `MultiTaskUNet(floga_1task_burn, in=18, base_filters=32, dropout=0.2, norm="batch", upsample="conv_transpose")`.
- Optimizer: `AdamW(lr=1e-4, weight_decay=1e-4)`, `batch_size=4`, gradient norm logging (abort on `NaN`/`Inf`).
- Loss: `MaskedMultiTaskLoss` (`dice_weight=0.5`, skip Dice on zero-pos batches).
- Duration: **`max_epochs = 50`** (midpoint of `40–60`, `~16 min`/run on MPS; extend to `60` only if `val PR-AUC` is still rising past epoch `45`).
- LR Scheduler: **`ReduceLROnPlateau(mode="max", factor=0.5, patience=6, min_lr=1e-6)`** monitoring **`val` pooled continuous `PR-AUC`**. *(Preferred over `CosineAnnealingLR` because plateau decay responds directly to the noisier `197`-patch validation curve and cleanly interacts with early stopping.)*
- Early Stopping: **`patience = 15` epochs** on `val` pooled continuous `PR-AUC` (min delta `1e-4`, warm-up ignore first `10` epochs so initial calibration swings don't trigger premature stop).
- Checkpoint Selection: **Highest `val` pooled continuous `PR-AUC`** (always save `best_pr_auc.pth` **and** `last_model.pth`; optionally also log `best_macro_pr_auc.pth` for diagnostic comparison).
- Post-run Validation Threshold Sweep: **`0.10` to `0.98`** (`0.10..0.90` step `0.05` + `0.92, 0.94, 0.95, 0.96, 0.98` — fixes the Phase 6B.2 upper-edge clipping!).
- Seed: **`42`** for Stages 1 & 2 (plus seeds **`123, 2024`** in Stage 3 confirmation).

### Stage 1 — Controlled `pos_weight` Ablation *(1 variable changed: `burn_pos_weight`)*

| Run ID | `burn_pos_weight` | Sampling | Augmentation | Seed | Changed Variable | Est. Time (MPS) |
| :--- | :---: | :--- | :---: | :-: | :--- | :---: |
| **`E1_pw1.0`** | **`1.0`** | Standard shuffle (`208` patches/ep) | None | `42` | `pos_weight` (baseline unweighted BCE) | `~10–16 min` |
| **`E2_pw3.0`** | **`3.0`** | Standard shuffle | None | `42` | `pos_weight` | `~10–16 min` |
| **`E3_pw5.0`** | **`5.0`** | Standard shuffle | None | `42` | `pos_weight` | `~10–16 min` |
| **`E4_pw10.956`** | **`10.956330`** | Standard shuffle *(extended pilot)* | None | `42` | `pos_weight` (`sqrt(120.04)`) | `~10–16 min` |

*Selection rule to advance:* Choose winner `pw*` by highest **`val` pooled continuous `PR-AUC`** (using macro 4-event `PR-AUC` and `60 m` pooled `PR-AUC` as tie-breakers / sanity checks).

### Stage 2 — Controlled Sampling Ablation *(using locked `pw*`; 1 variable changed: sampler)*

| Run ID | `burn_pos_weight` | Sampling Strategy (`208` samples/epoch fixed!) | Augmentation | Seed | Purpose |
| :--- | :---: | :--- | :---: | :-: | :--- |
| *(ref: Stage 1 winner)* | `pw*` | Standard uniform shuffle | None | `42` | Control baseline |
| **`S1_strat_pos1`** | `pw*` | **Stratified batching (`≥1` pos patch + `3` neg patches per `B=4` batch)** (`52` batches/ep, `0` Dice-skipped batches!) | None | `42` | Eliminates the `25–40%` zero-positive batches that skipped Soft Dice |
| **`S2_event_bal_pos1`** | `pw*` | **Stratified `1` pos + `3` neg/batch WITH event-balanced pos draw** (each of the `9` train events sampled proportionally at `1/9` instead of `12/52` for `2019/662850_102`, reducing `20 m` burn-px dominance while lifting `60 m` events!) | None | `42` | Directly targets the `3` zero-TP `60 m` validation events |

*Note on `pos_weight` invariance during Stage 2:* Keep `pw*` **fixed** when comparing `S1` and `S2` against the Stage 1 control so **only the sampler changes**! (If `S2` strongly alters effective pixel imbalance, log the realized per-epoch `pos_frac` and note it transparently — do **not** silently change `pw*` in the same run.)

### Stage 3 — Optional Augmentation & Multi-Seed Confirmation *(approval-gated)*

| Run ID | Config | Changed Variable | Purpose |
| :--- | :--- | :--- | :--- |
| **`A1_d4_aug`** | Best `(pw*, sampler*)` + random `D4` dihedral flips/90° rotations (jointly on `image` & `burn` & `valid_mask`) | Augmentation (`None → D4`) | Test invariance/overfitting reduction on `208` patches |
| **`R_seed123`, `R_seed2024`** | Best single config from Stages 1–3 | Random seed (`123`, `2024`) | Measure **mean ± std** across `3` seeds (`42, 123, 2024`) before touching `test` or comparing against Siamese U-Net / WST-MTUNet! |

---

## 4. Reproducibility & MPS Nondeterminism Documentation

- Fix `random.seed(s)`, `np.random.seed(s)`, `torch.manual_seed(s)`, `DataLoader` `generator=torch.Generator().manual_seed(s)`, `num_workers=0`.
- Enable `torch.use_deterministic_algorithms(True, warn_only=True)`.
- **Explicit MPS caveat (observed in Phase 6B.1):** PyTorch `2.16.0` emits a non-fatal warning that `index_put_with_accumulate_mps` has no strictly deterministic MPS kernel. Thus, single-seed MPS reruns can show tiny FP32 reduction jitter (order `~1e-4`–`1e-3`). Document exact warnings in each run's `training_config.json` and quantify run-to-run variance via Stage 3's **3-seed confirmation** (`42, 123, 2024`).

---

## 5. Evaluation & Reporting Protocol (Pooled + Per-Event)

For **every** run (`best_pr_auc.pth` & `last_model.pth`), on valid validation pixels ONLY (`label == 2` and padding always excluded):
1. **Continuous (threshold-free):**
   - Pooled `val` **`PR-AUC`** *(primary checkpoint-selection metric)*
   - **Per-event `PR-AUC`** for `2017/499999_8` (`60 m`), `2020/786775_345` (`60 m`), `2020/794018_404` (`20 m`), `2021/869091_219` (`60 m`) — *`null` for `2020/743489_37`*
   - **Macro 4-event `PR-AUC`** (mean of the 4 burn-present events) & **`60 m`-only pooled `PR-AUC`**
2. **Threshold-calibrated (`val`-only sweep `0.10–0.98`):**
   - **Pooled** `Dice (= F1)`, `IoU`, `Precision`, `Recall`, `TP/FP/TN/FN`, `FP rate` at both `thr=0.50` and `thr*` (best pooled val Dice)
   - **Per-event** `Dice`, `IoU`, `Precision`, `Recall`, `TP/FP/TN/FN` at `thr*`
   - **Mandatory cloud-event check:** `FP` pixel count & `FP rate` on `2020/743489_37` (`0` GT burned px)
   - *Never report pixel accuracy as a primary metric!*

---

## 6. Key Risks & Mitigations

| Risk | Severity | Mitigation |
| :--- | :---: | :--- |
| **Overfitting on `208` train patches** (`9` events) over `50` epochs | High | Early stopping (`patience=15`), `weight_decay=1e-4`, bottleneck `Dropout2d(0.2)`, `val PR-AUC` checkpointing, Stage 3 `D4` augmentation. |
| **Pooled `val PR-AUC` overfitting to `2020/794018_404` (`60.9%` of val burn px)** | High | Always inspect **macro 4-event `PR-AUC`** and **`60 m`-only `PR-AUC`** before promoting a winner; disclose single-event share. |
| **Small `60 m` train fires over-memorized in `S2_event_bal_pos1`** (`2021/869475_233` has only `2` pos patches / `288` px!) | Medium | Cap effective repetition via sampling probabilities & track train-vs-val gap per event; compare strictly against `S1` and Stage 1 baseline. |
| **Extreme `pos_weight` destabilizing probability calibration** | Medium | Compare `1.0 / 3.0 / 5.0 / 10.956` directly + extend threshold sweep to `0.98` + always select by threshold-free `PR-AUC`. |
| **Threshold hitting `0.98` boundary again** | Low | Report probability quantiles (`gt_pos` median/p75, `gt_neg` p99/p99.9); lower `pos_weight` solves this naturally. |
| **Accidental test-split leakage** | Critical | `train_floga_extended.py` will **hard-block** loading `split == "test"` (flag absent/asserted `False`) until final frozen comparison stage. |

---

## 7. Expected Outputs (Upon Approval & Execution)

Under `results/phase6b3_runs/<run_id>/`:
- `training_config.json`, `training_history.csv`, `validation_metrics.json`, `threshold_calibration.csv`, `loss_curves.png`, `best_pr_auc.pth`, `last_model.pth`
- Aggregate comparison report: `results/phase6b3_runs/phase6b3_comparison_report.md` + `comparison_summary.csv` + `pr_auc_comparison.png`.

**Estimated total runtime (Apple Silicon MPS):**
- **Stage 1 (`4` runs):** `~40–64 min` (recommend running Stage 1 first, reviewing results, then approving Stage 2–3!).
- **Stage 2 (`2` runs):** `~20–32 min`.
- **Stage 3 (`1` aug + `2` seeds):** `~30–48 min`.

---

## 8. Approval Questions Before Running Stage 1

1. Confirm **`max_epochs = 50`**, **`ReduceLROnPlateau(factor=0.5, patience=6)`**, and **early stopping (`patience=15`)** on `val` pooled continuous `PR-AUC`?
2. Confirm running **Stage 1 (`E1_pw1.0`, `E2_pw3.0`, `E3_pw5.0`, `E4_pw10.956`) first**, then pausing to review before launching Stage 2 (`S1`/`S2`) and Stage 3 (`D4` + `3` seeds)?
3. Should checkpoint selection keep **pooled `val PR-AUC`** as primary while also saving `best_macro_pr_auc.pth` as a diagnostic artifact?
