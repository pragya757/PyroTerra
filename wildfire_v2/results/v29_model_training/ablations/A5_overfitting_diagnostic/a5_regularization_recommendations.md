# PyroTerra — Controlled A5 Improvement & Regularization Proposals

> **Status:** Design proposals **ONLY**. No architecture files, hyperparameters, or training scripts have been modified or executed.
> **Core Rule:** Keep original A5 (`wst_mtunet_harmonized_v1`, `15,365,537` params) **strictly immutable**. Any candidate below must be implemented in a separate ablation module (e.g., `A5b_wst_simplified`) and tested **one conceptual change at a time** on the exact same `293 train / 63 val` `cabuar_harmonized_v1` cohort (`seeds: 42, 123, 2024`, locked test untouched).

---

## Priority 1 — Structural Fixes (Addressing Root Causes in Recommendation `C`)

### Proposal 1: Bounded Residual FiLM (`tanh`-clamped `γ` + `β` scaling)
1. **Observed problem:** Unbounded `γ = 1 + gamma_raw` reached `[-25.64, +44.77]` at `L4` (`S123 best`, `[-30.02, +52.91]` at `last`) and inflated `||f_film||` to `2.21× ||f_temp||` (`S42`), distorting feature magnitudes before `TriContextFusion`'s `GroupNorm`.
2. **Why it helps:** Replacing `γ = 1 + gamma_raw` with `γ = 1 + α * tanh(gamma_raw)` (e.g., `α = 0.5`, so `γ ∈ [0.5, 1.5]`) and/or bounding `β` preserves smooth gradients near identity, forbids destructive sign-flipping (`γ < 0`), and guarantees terrain can *modulate* rather than overpower spectral change features.
3. **Potential disadvantages:** Could cap legitimate extreme terrain amplification on high-elevation steep burns (e.g., `c90b185b`, `elev_z=+2.74`).
4. **Fair controlled test:** Keep A5 identical except `TerrainFiLMBlock` clamping (`α=0.5`); compare `gap_at_best`, `gap_final`, `L3–L4 γ` range, `pAP`, `mObs`, and `τ*` stability across seeds `42, 123, 2024`.

### Proposal 2: Decouple Watershed Pooling from FiLM (`watershed_pool(f_temp)` + Residual Gate)
1. **Observed problem:** `WSTMTUNet.forward()` pools `f_film` instead of `f_temp`, feeding unbounded terrain distortion into polygon-wide averages (`f_ws`). Zeroing `f_ws` at inference *raised* pooled PR-AUC on `S123` (`+0.0124`) and `S2024` (`+0.0132`).
2. **Why it helps:** Pooling clean spectral change `f_temp` prevents double-counting static terrain inside `TriContextFusion`. Replacing unconstrained 3-branch concatenation with a **zero-initialized residual gate** (`f_fused = f_temp + g_film * Δ_film + g_ws * Δ_ws`, or gated bottleneck/low-res stages `L2–L4` only) lets the model fall back smoothly to the strong Siamese backbone where watershed context hurts.
3. **Potential disadvantages:** Removes potential interaction between pixel-wise terrain orientation and basin-level aggregation; pooling only at `L2–L4` omits fine-scale polygon edges.
4. **Fair controlled test:** Ablate (a) `f_ws = watershed_pool(f_temp)` with same `TriContextFusion` vs. (b) residual gated fusion at `L2–L4` only; track `zero_ws` probe deltas and per-size-bin PR-AUC (`small <1k` vs `large >=50k`).

### Proposal 3: Compact Terrain Encoder (`base_filters_terrain = 8` or `16` instead of `32`)
1. **Observed problem:** A5's 5-channel static terrain encoder contains **`4,714,784` params (`30.7%` of the entire network)** — equal to the 9-channel pre+post temporal encoder! Non-spectral conditioning accounts for **`42.1%`** (`6.46M`) of A5.
2. **Why it helps:** Five smooth topographic bands do not require the same representational capacity as multi-temporal Sentinel-2 reflectance. Reducing terrain encoder width to `base_filters=16` cuts ~`3.5M` redundant parameters (`~15.37M → ~11.8M`), directly reducing the capacity-driven portion of overfitting identified by A6 (`+0.063` excess gap).
3. **Potential disadvantages:** Very narrow terrain encoders could under-resolve complex local ridge/aspect micro-topography.
4. **Fair controlled test:** Test `terrain_base_filters = 16` (with `1×1` channel adapters to match temporal scales) keeping everything else fixed; compare against A1 (`8.90M`), A3 (`14.32M`), A5 (`15.37M`), and A6 (`14.52M`).

---

## Priority 2 — Targeted Regularization & Optimization Adjustments

### Proposal 4: Stronger `AdamW` Weight Decay + Separate Conditioning Decay (`1e-3` to `5e-3` on Terrain/FiLM/TriFusion)
1. **Observed problem:** Global `weight_decay=1e-4` provides minimal shrinkage on `6.46M` conditioning parameters; `S123` `L4` FiLM weights drift steadily from `best` (`std=1.454`) to `last` (`std=1.737`).
2. **Why it helps:** Higher weight decay specifically penalizes large `gamma_raw`/`beta` projections and memorization of static background topography without overly shrinking spectral encoder filters.
3. **Potential disadvantages:** Excessive weight decay across the whole model can underfit subtle low-contrast burn scars (`small <1k` fires).
4. **Fair controlled test:** Keep A5 architecture fixed; compare `wd_cond=1e-3` (with backbone `wd=1e-4`) vs. original uniform `wd=1e-4`, logging `gap_at_best`, `gap_final`, `L3–L4 γ` std, and small-fire PR-AUC.

### Proposal 5: Spatial Dropout Inside Conditioning & Fusion (`Dropout2d(0.2–0.3)` + Modality/Watershed Dropout)
1. **Observed problem:** `Dropout2d(0.2)` currently fires *only* at the very end of the bottleneck (`L4`). Stages `L0–L3`, `film_blocks`, `tri_fusions`, and the decoder have `0.0` dropout, enabling co-adaptation of `f_film` and `f_ws` to specific training fire footprints.
2. **Why it helps:** Applying light `Dropout2d(0.15)` in `TriContextFusion` plus stochastic branch dropout (e.g., randomly dropping `f_ws` or `f_film` on `p=0.2` of training batches) forces the temporal backbone to stay independently accurate — directly reducing the `+0.04` excess watershed gap and stabilizing `S2024` calibration.
3. **Potential disadvantages:** Slower early convergence; branch dropout must be tuned conservatively so small-fire benefits aren't washed out.
4. **Fair controlled test:** Add `p_drop_ws=0.2` (train-only, disabled at val/eval) on top of original A5; compare `zero_ws` probe robustness, `ECE`, `Brier`, and `τ*` spread across seeds.

### Proposal 6: Checkpoint Selection & Calibration Stabilization (Early-Peak Awareness + Fixed `τ=0.50` / Temperature Scaling)
1. **Observed problem:** On A5 `S123` and `S2024`, `rComp` selected checkpoints **`21` and `11` epochs after peak pooled PR-AUC** (`best_ep=30` vs `peak_pAP=9`, `best_ep=22` vs `peak_pAP=11`), right when calibration degraded (`S2024 ECE=0.0227`, `bias=+0.0099`, collapsing plateau to `[0.60..0.85]` and jumping `τ*` to `0.80`).
2. **Why it helps:** Reporting both `τ=0.50` (threshold-free baseline) and validation-only Platt/temperature-scaled `τ*` prevents a single noisy peak on a narrow curve from shifting operating thresholds by `0.40`. Adding `val_loss` plateau monitoring or comparing `best_pooled` vs. `best_composite` checkpoints diagnoses metric-selection lag.
3. **Potential disadvantages:** Favoring `val_loss` or `pooled PR-AUC` can overweight the `3` largest fires (`73.7%` of validation burned pixels) at the expense of the `14` small fires.
4. **Fair controlled test:** Evaluate saved checkpoints side-by-side at `τ=0.50`, temperature-scaled `τ*`, and unscaled `τ*` on validation only — **zero retraining needed**.

### Proposal 7: Lighter Decoder Width (Optional Follow-Up)
1. **Observed problem:** The decoder (`3.14M` params) has zero dropout and receives concatenated high-magnitude `L0–L4` fused tensors.
2. **Why it helps:** Reducing decoder width modestly or adding `Dropout2d(0.1)` inside decoder stages `dec4–dec3` reduces overfitting capacity at the reconstruction side without losing encoder feature richness.
3. **Potential disadvantages:** Risk of blurring crisp fine-scale burn perimeters (`small <1k` fires).
4. **Fair controlled test:** Test only *after* Proposals 1–3 so architectural simplification effects remain cleanly isolated.

---

## Recommended Experimental Sequence (Do NOT Launch Without Approval)

1. **First (Single Clean Candidate `A5-lite`):** Combine only the three smallest, root-cause structural fixes from Priority 1 — **bounded FiLM (`α=0.5`) + `watershed_pool(f_temp)` with residual gating + compact terrain encoder (`bf=16`)** — keeping the **exact** frozen optimization protocol (`AdamW(lr=1e-4, wd=1e-4)`, D4, `batch=2`, `3` seeds).
2. **Compare strictly on validation** (`293 train / 63 val`, paired 34-event bootstrap + Holm) against immutable **A1, A3, A5, and A6**.
3. **Only if `A5-lite` meaningfully closes the gap (`final_gap ≤ +0.23`, `τ*` spread `≤ 0.15`) without losing A5's small-fire PR-AUC (`≥ 0.56`)**, advance it alongside A1, A3, A5, and A6 to the one-time locked-test evaluation.
