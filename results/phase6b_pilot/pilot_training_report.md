# Phase 6B.1 — FLOGA Multi-Task U-Net Baseline Pilot Training Report

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Experiment Mode:** **5-Epoch Controlled Pilot** (`floga_1task_burn`, single-task binary burned-area segmentation baseline — **NOT** multi-task on `FLOGA`, **NOT** full training).  
**Test Split Touched?** **NO** (`test_split_evaluated: false`).  
**Prior Phase Files Modified?** **NO** (Phase 1–6A.2 files and datasets remain untouched; standalone training script saved as [train_floga_pilot.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/train_floga_pilot.py)).

---

## 1. Saved Pilot Artifacts (`results/phase6b_pilot/`)
- [training_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/training_config.json) — Hyperparameters, pre-training checks, event lists, pixel counts, runtime metadata.
- [training_history.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/training_history.csv) — Epoch-by-epoch losses, BCE/Dice components, grad norms, positive pixel counts, pooled val metrics.
- [validation_metrics.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/validation_metrics.json) — Pooled & per-event metrics + confusion matrices for all 5 epochs.
- [loss_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/loss_curves.png) — Loss component & validation metric plots.
- [best_model.pth](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/best_model.pth) (`93.33 MB`, **Epoch 4**, verified loadable).
- [last_model.pth](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6b_pilot/last_model.pth) (`93.33 MB`, **Epoch 5**, verified loadable).

---

## 2. Pre-Training Verification & Run Metadata

All mandatory pre-training checks **PASSED** before epoch 1:
- **Input contract:** `18` channels (`0..8` = pre-fire, `9..17` = post-fire), exact band order `['B02','B03','B04','B05','B06','B07','B8A','B11','B12']`, `256 × 256`, `floga_s2_l2a_9band` (`train_only`).
- **Target & mask integrity:** Binary `burn ∈ {0, 1}`, `label == 2` and padding excluded, **every** `train` (`208`) and `val` (`197`) patch verified finite with invalid/padded pixels `== 0.0` after z-scoring.
- **Splits (zero event overlap):** `train = 9 events` (`208` patches, `52` batches/epoch, `77,056` pos / `9,326,948` valid px, `89,923` `label==2` ignored) · `val = 5 events` (`197` valid patches, `50` batches/epoch, `345` empty-valid dropped, `2,436` pos / `6,591,115` valid px) · **`test` NOT loaded**.
- **Model & optimization:** `MultiTaskUNet` (`floga_1task_burn`, **`7,767,361`** total/trainable params), `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `batch_size=4`, `MaskedMultiTaskLoss` (`pos_weight=10.956330`, `dice_weight=0.5`, skip Dice on zero-pos batches).
- **Environment & runtime:** PyTorch **`2.16.0`**, device **`mps`** (Apple Silicon), `seed=42`, duration **`95.13 s`** (`~18.4–19.8 s/epoch`).
  - *Determinism caveat:* `torch.use_deterministic_algorithms(True, warn_only=True)` emitted a non-fatal MPS warning for `index_put_with_accumulate_mps` (no deterministic MPS kernel in PyTorch `2.16.0`).

---

## 3. Epoch-by-Epoch Training & Validation Summary (`thr = 0.5`)

| Ep | Train Total Loss | Train BCE (w) | Train Dice Loss *(pos batches)* | Dice Skipped *(of 52)* | Val Total Loss | Val BCE (w) | Val Dice Loss *(5 pos b)* | Mean / Max Grad Norm | Val Dice | Val IoU | Val Prec | Val Rec | Val PR-AUC | Pred Pos Px *(tr / va)* |
| :-: | ---: | ---: | ---: | :-: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1` | `0.6904` | `0.5643` | `0.9711` | `18/52` | `0.4936` | `0.4694` | `0.9871` | `1.41 / 5.13` | `0.0061` | `0.0031` | `0.0031` | `0.3637` | `0.0018` | `1,765,942 / 288,258` |
| `2` | `0.5803` | `0.3633` | `0.9513` | `13/52` | `0.3774` | `0.3465` | `0.9816` | `0.95 / 6.69` | `0.0341` | `0.0173` | `0.0176` | `0.5144` | `0.0396` | `354,294 / 71,052` |
| `3` | `0.5205` | `0.3154` | `0.9389` | `17/52` | `0.3157` | `0.2816` | `0.9745` | `0.71 / 2.04` | `0.0727` | `0.0377` | `0.0389` | `0.5550` | `0.0611` | `243,717 / 34,737` |
| **`4` ★** | **`0.4769`** | `0.2979` | **`0.9234`** | `21/52` | `0.3358` | `0.3031` | `0.9788` | `0.80 / 4.13` | **`0.0770`** | **`0.0400`** | **`0.0414`** | `0.5447` | `0.0577` | `277,843 / 32,051` |
| `5` | `0.5098` | **`0.2625`** | `0.9309` | `13/52` | **`0.2807`** | **`0.2454`** | **`0.9719`** | **`0.58 / 1.77`** | `0.0738` | `0.0383` | `0.0393` | **`0.6030`** | **`0.0725`** | `207,042 / 37,399` |

*(★ Best checkpoint selected by highest pooled validation Dice: **Epoch 4**. Notice `train_loss_total` appears slightly higher in Epoch 5 than Epoch 4 **only because fewer batches skipped Soft Dice** [`13/52` vs `21/52`], whereas `train_bce_weighted` decreased monotonically every single epoch! Validation prevalence baseline for PR-AUC is `2,436 / 6,591,115 = 0.000370` — Epoch 5 PR-AUC `0.0725` is **196× above random**.)*

---

## 4. Best-Epoch (Epoch 4) Pooled & Per-Event Validation Breakdown

- **Pooled Confusion Matrix (`6,591,115` valid px; ignored pixels excluded):** `TP = 1,327` · `FP = 30,724` · `TN = 6,557,955` · `FN = 1,109` (`fp_rate = 0.004663`).

| Validation Event | Res. | Valid Px | GT Pos Px | Pred Pos Px | TP | FP | FN | Precision | Recall | Dice | IoU | PR-AUC | FP Rate |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2017/499999_8` | `60 m` | `746,448` | `132` | `2,620` | `0` | `2,620` | `132` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0004` | `0.00351` |
| `2020/743489_37` *(100% cloud on fire)* | `60 m` | `2,100,983` | **`0`** | `7,885` | `0` | `7,885` | `0` | *null* | *null* | *null* | *null* | *null* | `0.00375` |
| `2020/786775_345` | `60 m` | `814,305` | `377` | `2,579` | `77` | `2,502` | `300` | `0.0299` | `0.2042` | `0.0521` | `0.0267` | `0.0191` | `0.00307` |
| **`2020/794018_404`** | **`20 m`** | `256,202` | **`1,484`** | `13,154` | **`1,250`** | `11,904` | `234` | **`0.0950`** | **`0.8423`** | **`0.1708`** | **`0.0934`** | **`0.1007`** | `0.04673` |
| `2021/869091_219` | `60 m` | `2,673,177` | `443` | `5,813` | `0` | `5,813` | `443` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0001` | `0.00217` |

*(At Epoch 5, `2020/794018_404` reached `Recall = 0.9286`, `PR-AUC = 0.1154`, and `2020/786775_345` rose to `Recall = 0.2414`, `PR-AUC = 0.0298`. The strong `20 m` vs `60 m` gap reflects training pixel imbalance: `2019/662850_102` [`20 m`] holds `84.7%` of all `FLOGA` train burned pixels!)*

---

## 5. Required 7-Point Final Assessment

1. **Did training complete successfully?**  
   **YES.** All 5 epochs completed cleanly on Apple Silicon `mps` in **`95.13 s`** with zero errors, zero `NaN`/`Inf` losses or gradients, and verified `best_model.pth` / `last_model.pth` checkpoints.
2. **Training and validation loss per epoch?**  
   See table in §3 (`train_bce_weighted`: `0.5643 → 0.3633 → 0.3154 → 0.2979 → 0.2625`; `val_loss_total`: `0.4936 → 0.3774 → 0.3157 → 0.3358 → 0.2807`).
3. **Best validation Dice and IoU?**  
   **Epoch 4:** Pooled **`Dice = 0.076957`**, **`IoU = 0.040018`** (`20 m` event `2020/794018_404`: `Dice = 0.170788`, `IoU = 0.093367`).
4. **Precision, recall, and PR-AUC?**  
   - At **Epoch 4 (best Dice):** `Precision = 0.041403`, `Recall = 0.544745`, `PR-AUC = 0.057663`.  
   - At **Epoch 5 (last epoch, highest PR-AUC):** `Precision = 0.039279`, `Recall = 0.603038`, **`PR-AUC = 0.072524`**.
5. **Meaningful positive burned-pixel predictions (no background collapse)?**  
   **YES.** The model did **not** collapse to background (`32,051` val pred pos px at Ep 4, `1,327` TP vs `2,436` GT pos; `37,399` pred pos px at Ep 5, `1,469` TP). FP count dropped **`~9×`** from Epoch 1 (`288,258` → `32,051`) while TP *rose* (`886` → `1,327`).
6. **Overfitting or numerical instability observed?**  
   - **Numerical instability:** **NONE** (`grad_norm` smoothly settled from `1.41/5.13` to `0.58/1.77`, zero `NaN`/`Inf`).  
   - **Overfitting:** **NONE** in 5 epochs — both `train` and `val` BCE dropped together, and `val` PR-AUC / recall were still improving at Epoch 5 (clearly under-trained, not overfit).
   - **Observed bottleneck (important for Phase 6B.2!):** Low precision (`~4%`) is driven by (a) only 5 epochs, (b) high `pos_weight=10.956` biasing probabilities upward at fixed `thr=0.5`, (c) `25–40%` zero-positive batches (`13–21/52` skipping Dice), and (d) `20 m` dominance (`84.7%` of train burn px from one `20 m` event) causing poor early detection on `60 m` fires (`2017/499999_8`, `2021/869091_219`).
7. **Does the pilot justify proceeding to full training?**  
   **YES — with recommended minor tuning before full run:** The pipeline, MPS speed (`~19 s/epoch` → `50` epochs ≈ `~16 min`), loss stability, and learning signal are all verified. Before launching full training (wait for explicit approval!), consider:
   - Training **`40–60` epochs** with `lr` scheduler (e.g., `CosineAnnealingLR` or `ReduceLROnPlateau`) and **best-checkpoint selection by `val` PR-AUC or Dice** (note Ep 5 had higher PR-AUC than Ep 4!).
   - **Threshold tuning strictly on `val`** (never `test`) — `pos_weight=10.956` shifts optimal `τ` well above `0.5`!
   - **Ablating `pos_weight ∈ {1.0, 5.0, 10.96}`** and **stratified batch sampling** (≥1 positive patch per train batch) plus light geometric augmentation (`D4` flips/rotations) to reduce `60 m` missed fires and FP count.
   - Do **not** generalize performance claims from this 5-epoch pilot; the test split remains strictly untouched.

*Pilot stopped cleanly after Epoch 5. Waiting for approval before launching full training.*
