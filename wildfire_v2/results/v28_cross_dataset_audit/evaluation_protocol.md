# PyroTerra Unified Evaluation Protocol (V2.8)

## 1. Task-Specific Metrics

### A. Binary Burned-Area Segmentation (Tracks A, B1-DEL, B2-burn, C)
Computed strictly on **valid, unmasked pixels only** (never counting nodata, clouds, shadows, sea, `FLOGA label==2`, or `burn2scar` water/unused as background!):
- **Primary metrics:**
  - **Continuous PR-AUC (Average Precision)** — threshold-free, robust to severe class imbalance (`FLOGA`).
  - **Dice / F1 score** and **Burned-Class IoU (Jaccard)** — evaluated at a **validation-calibrated threshold** (`τ*` chosen on `val` only, locked before touching `test`!).
- **Secondary / diagnostic metrics:**
  - **Precision** and **Recall** (burned class)
  - **Confusion matrix** (`TP, FP, TN, FN` valid pixels)
  - *Explicitly prohibited:* Pixel Accuracy as a primary metric.

### B. Multi-Class Categorical Targets (`Wildfires-CEMS GRA` 5-class; `burn2scar` scar-age 4-class)
- **Macro F1**, **Per-class Precision/Recall/IoU**, **Weighted/Quadratic Cohen's κ** (for ordinal `GRA 0–4` ONLY — **not** for binary or nominal classes!), and row-normalized confusion matrix.

### C. Continuous Outputs (Future Track D Only — Not Yet Validated)
- Use `MAE` / `RMSE` / `R²` **only** when independent continuous ground truth exists (e.g., LiDAR canopy height, biomass, field CBI plots).

## 2. Aggregation, Tiers & Resolution Rules

1. **Two-tier validation reporting (from V2.1):**
   - **All-event tier:** Includes every event (never drops hard or cloud-heavy events!).
   - **Spectrally observable tier:** Subset meeting pre-declared pre/post spectral separability criteria (e.g., positive `dNBR` Cohen's `d`) — diagnostic only, reported *alongside* All-event metrics.
2. **Both pooled (micro) AND event-level (macro) aggregation:**
   - Never report pooled pixel metrics alone (large fires like `2020/794018_404` or `CA_2017_AB_2418` mask complete failure on smaller events!).
   - Report **mean ± std** and **median [IQR]** across events **and** across independent seeds (`42, 123, 2024`).
3. **Evaluation resolution:** Native stored dataset grid (`FLOGA 20 m/60 m`, `CaBuAr 20 m`, `CEMS ~10 m`, `burn2scar 10 m`). Never upsample coarse predictions and compare against finer ground truth as if native.

## 3. Uncertainty Quantification & Statistical Comparisons

- **Event-level bootstrap 95% confidence intervals** (`B = 1,000`–`5,000` resamples over *events*, not pixels, to account for spatial autocorrelation!).
- **Paired event-level significance tests:** Wilcoxon signed-rank test (or paired permutation test) comparing `WST-MTUNet` vs `SiameseUNet` vs `MTUNet` on identical events (`CaBuAr` `20` test events gives meaningful power; `FLOGA` `2` test events is **underpowered** — report exact per-event deltas with zero p-value overclaims!).
- **Checkpoint selection:** Locked validation-only 3-epoch rolling composite score (`0.5 × pooled PR-AUC + 0.5 × macro observable PR-AUC`) — **never** peek at test during training or threshold tuning.
