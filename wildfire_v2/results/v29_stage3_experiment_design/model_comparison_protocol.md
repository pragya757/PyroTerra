# Model Comparison Protocol (PyroTerra V2.9 Stage 3)

## 1. Fair-Comparison Controls

All three models (`MTUNet`, `SiameseUNet`, `WSTMTUNet`) share:
- **Exact cohort:** `293 train / 63 val / 66 locked test` (`422` paired+terrain samples, `require_terrain=True`).
- **Exact normalization:** `cabuar_train_norm_stats.json` (spectral) + `cabuar_terrain_norm_stats.json` (terrain, `scale_aspect_trig=False`, `HYBAS_ID` excluded).
- **Exact valid-pixel masking:** `pre_valid & post_valid & mask_valid` applied identically in loss, threshold tuning, and test metrics.
- **Exact seeds (`42, 123, 2024`), optimizer, LR, weight decay, loss, batch size, max epochs, scheduler, and early stopping.**
- **Zero unjustified hyperparameter deviations.** (All architecture capacity differences — `7.85M` vs `8.90M` vs `15.37M` params — are explicitly reported alongside accuracy metrics so parameter count is never hidden!)

## 2. Evaluation Metrics & Statistical Rigor

- **Primary metrics (valid pixels only, locked test cohort `66` samples):**
  - `Precision`, `Recall`, `F1`, `Dice`, `IoU` (at val-calibrated `τ*`)
  - Continuous **`PR-AUC`** (Average Precision, threshold-free)
- **Diagnostic artifacts:**
  - Pooled (`micro`) AND per-event (`macro`, `20` test fires) tables
  - `TP / FP / TN / FN` confusion matrices (raw + row-normalized)
  - Precision–Recall curves overlaying all 3 models (mean + seed envelope)
  - **Mean ± Std across `3` seeds**
  - **Event-level bootstrap 95% confidence intervals** (`B = 2,000` event resamples)
  - **Paired Wilcoxon signed-rank test** comparing `WSTMTUNet` vs `SiameseUNet` and `WSTMTUNet` vs `MTUNet` across the `20` test events
- **Prohibited metrics for binary segmentation:** `MAE`, `RMSE`, and pixel accuracy as a primary metric.

## 3. Interpretive Caveat (Fixed-Grid Background Reuse)

From Stage 1 verification, `16/20` CaBuAr test events share static background terrain cells with other seasons' fires in the official `chabud` split (`0` direct `train`↔`test` burned-pixel leakage). Any observed `WST-MTUNet` advantage on CaBuAr must be followed by **Track A3 zero-shot `CaBuAr → FLOGA` evaluation** (`0` geographic overlap) to establish true unseen-terrain generalization.
