# Phase 6A.2 — Multi-Task U-Net Scientific Corrections Report

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Scope:** Implementation & verification of all Phase 6A.1 scientific corrections. **NO model training, NO downloads, NO changes to original Phase 1–5B datasets or preprocessing source files.**  
**Architecture Preserved:** `MultiTaskUNet` backbone, skip connections, bottleneck, task heads, and parameter counts are **100% unchanged** (`burn2scar_2task = 10,813,701` params; `floga_1task_burn = 7,767,361` params).

## Modified & Created Files
- **Created:** [wildfire_datasets.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py) — PyTorch Datasets, target mappers, input-contract validators, normalization-then-zeroing, and train-only weight calculators.
- **Updated:** [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py) — Hardened `MaskedMultiTaskLoss` & config-consistency checks inside `build_from_config()` (architecture untouched).
- **Updated:** [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json) — Added `sentinel2_band_ids`, explicit `dataset_specs`, `floga` 18-ch `pre`/`post` order, `norm_stats_key`, `water_policy: "ignored_code_6"`, and exact train-only weights.
- **Created:** [verify_phase6a2.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/verify_phase6a2.py) — Non-training verification suite (real DataLoader + synthetic edge cases on CPU & MPS).
- **Created:** [phase6a2_verification.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a2_verification.json) — Machine-readable verification results (`17 / 17` checks passed).

---

## Correction-by-Correction Status Table

| # | Correction Item | Status | Exact File & Line References | Verification Evidence |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **Scar-age target mapping** (`0→0, 2→1, 3→2, 7→3`; ignore `1, 4, 5, 6, 255`) | **PASS** | [wildfire_datasets.py#L48-L60](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L48-L60), [L184-L225](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L184-L225); [multi_task_unet.py#L9-L13](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L9-L13), [L363-L370](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L363-L370) | Exact synthetic mapping verified; unknown code `99` raises `ValueError`; raw code `7` passed directly into `scar_age_loss` raises `ValueError`; **full scan of all `597` `burn2scar` tiles confirmed `0` leaked water (`6`), cloud (`4`), shadow (`5`), unused (`1`), or nodata (`255`) pixels** (incl. the `5,162` `mask==6 & age>0` pixels!). |
| **2** | **Scar-age loss numerical stability** (boolean index before CE; NaN-safe empty fallback) | **PASS** | [multi_task_unet.py#L284-L287](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L284-L287), [L336-L380](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L336-L380) | Boolean indexing `logits.permute(0, 2, 3, 1)[m]` executed **before** `F.cross_entropy(l_v, t_v, weight=cw)`. With `NaN` injected at invalid pixels of `scar_age_logits`, forward losses remained finite (`loss_scar_age=1.783268`) and **`age_grad_at_nan = [0.0, 0.0, 0.0, 0.0]`** (Phase 6A.1 `NaN` grad leak **fixed**!). |
| **3** | **Burn loss calibration** (Weighted BCE + Soft Dice; skip Dice on zero-pos; train-only `pos_weight`) | **PASS** | [multi_task_unet.py#L307-L334](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L307-L334); [wildfire_datasets.py#L386-L468](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L386-L468); [multi_task_unet_config.json#L37-L69](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json#L37-L69) | Zero-positive burn batches match exact BCE-only at `logits=0.0` (`0.69314718`), `-10.0` (`4.578e-05`), and `-20.0` (`0.0`) — spurious `~0.5` Dice penalty **eliminated**. Weights strictly refuse `val`/`test` splits (`ValueError`). |
| **4** | **Scar-age loss calibration** (train-only class weights excluding ignored codes) | **PASS** | [multi_task_unet.py#L276-L282](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L276-L282), [L372-L380](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L372-L380); [wildfire_datasets.py#L386-L428](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L386-L428) | Exact balanced inverse-frequency weights $N/(4 n_c)$ computed from the `359` `burn2scar/train` patches only (`22,849,964` valid px; water `6` & codes `1,4,5,255` excluded). Registered as buffer and moved to `logits.device`/`dtype` automatically. |
| **5** | **Input-channel & normalization enforcement** (`9`-ch `burn2scar`, `18`-ch `FLOGA` `pre[0..8]` + `post[9..17]`) | **PASS** | [wildfire_datasets.py#L37-L44](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L37-L44), [L66-L181](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L66-L181), [L250-L383](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L250-L383); [multi_task_unet_config.json#L18-L71](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json#L18-L71); [multi_task_unet.py#L411-L436](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L411-L436) | `stack_floga_pre_post()` enforces exact `pre` in `[0..8]` and `post` in `[9..17]` (`B02..B12`). `load_and_validate_norm_stats()` enforces `computed_from_split == "train_only"` and exact band order. All **5 negative tests** (wrong norm key, swapped post bands, wrong channel count) properly raised `ValueError`. |
| **6** | **Valid pixels, padding & empty-valid fallback** | **PASS** | [wildfire_datasets.py#L134-L159](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L134-L159), [L299-L300](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L299-L300), [L372-L373](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/wildfire_datasets.py#L372-L373); [multi_task_unet.py#L284-L287](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L284-L287), [L289-L305](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L289-L305), [L402-L405](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L402-L405) | Real `burn2scar` (`effis_179398__2022-02-09T10-59-18`) and ceil-padded `FLOGA` val (`2017_499999_8_60m_y0_x0`) patches verified **`max|x[~valid_mask]| = 0.0` after z-scoring**. Empty-valid batches with `finite`, `NaN`, and `Inf` logits all returned exact `loss=0.0` and finite `0.0` gradients. Direct 3D/4D `valid_mask` calls and empty task dicts guarded cleanly. |

---

## Exact Train-Only Counts, Sampling Strategy & Weights

> Computed strictly from `train` splits via `compute_burn2scar_train_weights()` and `compute_floga_train_weights()` (**zero `val`/`test` pixels used**). Raw `val`/`test` refusal tested and verified (`PASS`).

### A. `burn2scar` (`train` split = `359` official native tiles; water `6` & codes `1,4,5,255` IGNORED)
- **Ignored raw pixel counts (excluded from weights, losses, and metrics):**
  - `1` (unused): **`0`** · `4` (cloud): **`82,503`** · `5` (shadow): **`25,784`** · `6` (water): **`416,755`** · `255` (nodata): **`152,260`**
- **Valid pixels total (`effective_valid = True`):** **`22,849,964`**
- **Binary `burn` task:**
  - `neg (class 0)`: **`16,617,453`** (`72.7242%`) · `pos (codes 2,3,7)`: **`6,232,511`** (`27.2758%`)
  - **`burn_pos_weight_raw = neg / pos = 2.666253`** · **`burn_pos_weight_sqrt = 1.632867`**
- **4-class `scar_age` task ($w_c = N / (4 n_c)$):**

| Mapped Class | Raw Code | Valid Train Px | Share | Inverse-Freq Weight |
| :---: | :---: | ---: | ---: | ---: |
| `0` (`non_burn`) | `0` | `16,617,453` | `72.7242%` | **`0.343765`** |
| `1` (`fresh_burn_0_90d`) | `2` | `2,061,430` | `9.0216%` | **`2.771130`** |
| `2` (`old_burn_91_365d`) | `3` | `2,148,894` | `9.4044%` | **`2.658340`** |
| `3` (`older_burn_gt_365d`) | `7` | `2,022,187` | `8.8498%` | **`2.824907`** |

### B. `FLOGA` (`train` split = `208` patches from `9` events; `label == 2` IGNORED)
- **Effective training DataLoader sampling strategy:** `positive_patch_aware_stride128_plus_fire_centered_with_3to1_land_negatives` (`52` positive patches / `156` negative land patches).
  - *Note on `val`/`test` (never used for weights):* `FlogaS2Dataset(..., drop_empty_valid=True)` retains **`197` val** (`345` empty-valid dropped) and **`426` test** (`119` empty-valid dropped) deterministic non-rebalanced grid patches.
- **Effective `train` pixel counts:**
  - `label == 2` (other fires ignored): **`89,923`**
  - Valid pixels total: **`9,326,948`** (`neg = 9,249,892`, `pos = 77,056`, `pos_frac = 0.8262%`)
  - **`burn_pos_weight_raw = neg / pos = 120.041165`** (matches the effective `208`-patch stream — **NOT** the un-oversampled full-raster ratio `1,526.85`!)
  - **`burn_pos_weight_sqrt = 10.956330`** *(recommended damped starting point for BCE+Dice tuning on `val` PR-AUC/Dice!)*

---

## Verification Suite Summary ([phase6a2_verification.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a2_verification.json))

- **Environment:** PyTorch **`2.16.0`**, Apple Silicon **`mps_available: true`**, `trained: false`.
- **All `17 / 17` automated checks: `PASS`!**
- **Real-batch forward + backward checks (NO `optimizer.step()`, NO training):**

| Run | Device | Params | Input Shape | Losses | All Grads Finite? |
| :--- | :---: | ---: | :---: | :--- | :---: |
| `burn2scar_2task_real_batch` | CPU | **`10,813,701`** | `[2, 9, 256, 256]` | `burn=0.823175, age=1.548453, total=1.597402` | **PASS** |
| `burn2scar_2task_real_batch` | **MPS** | **`10,813,701`** | `[2, 9, 256, 256]` | `burn=0.825215, age=1.455313, total=1.552871` | **PASS** |
| `floga_1task_real_batch` | CPU | **`7,767,361`** | `[2, 18, 256, 256]` | `burn=0.729508, total=0.729508` | **PASS** |
| `floga_1task_real_batch` | **MPS** | **`7,767,361`** | `[2, 18, 256, 256]` | `burn=0.691477, total=0.691477` | **PASS** |

- **Unsupported-task guards preserved:** `burn_severity`, `vegetation_impact`, and `vegetation_recovery` still raise `ValueError`.

---

## Mandatory Final Confirmations

1. **Are all critical failures fixed?**  
   **YES.** All 4 `FAIL` items identified in Phase 6A.1 are fixed and verified: (a) explicit `burn2scar` target mapping (`0,2,3,7 → 0,1,2,3`; codes `1,4,5,6,255` ignored), (b) boolean-indexed `scar_age_loss` eliminating the `NaN` gradient leak through `log_softmax`, (c) train-only positive/class weights wired and validated (refusing `val`/`test`), and (d) Soft Dice skipped cleanly on zero-positive burn batches.

2. **Did all verification tests pass?**  
   **YES.** **`17 / 17` checks passed** on both CPU and Apple Silicon MPS (`all_checks_passed: true`), including full 597-tile `burn2scar` exclusion verification, 5 negative input-contract guards, real-batch forward/backward passes, zero-positive BCE-only exact equality, empty-valid `NaN`/`Inf` safety, and `NaN`-at-invalid-pixel zero-gradient checks.

3. **Do any scientific decisions remain unresolved?**  
   **Minor tuning/ablation decisions remain (non-blocking for Phase 6B start):**
   - **`FLOGA` `burn_pos_weight` hyperparameter:** Exact patch-stream ratio (`120.04`) vs. damped `sqrt` (`10.96`) vs. lower values (`1.0–30.0`) should be ablated strictly on `val` PR-AUC / Dice (do **not** use `1,526.85` on oversampled patches).
   - **`burn2scar` `scar_age` formulation ablation (future):** Current 4-class weighted head (`[0.3438, 2.7711, 2.6583, 2.8249]`) is ready now; a 3-class burn-only age ablation can be compared later so non-burn is handled solely by the `burn` head.
   - **`FLOGA` normalization variant (future):** Pooled `pre+post` train-only stats (`norm_stats.json`) are locked across all 3 benchmark models for fairness; separate `pre`/`post` stats remain an optional later ablation.
   - **Pre-existing non-blocking data caveats (must disclose in paper):** `2019/662850_102` holds `84.7%` of `FLOGA` train burned px; `2020/743489_37` has `0` valid burned px in `val` (report FP rate only); `FLOGA` `test` has only `2` events in `1` geographic footprint (`2021/887929_754` = `97.8%` of valid test burned px — report **per-event metrics** alongside pooled!).
   - **Minor doc cleanup:** Older prose notes in `phase6a_project_data_audit.md` (`L62`, `L69`) and `architecture_report.md` (`L42`, `L76`) reflect pre-correction Phase 6A snapshots; this report and `multi_task_unet_config.json` are the authoritative Phase 6A.2 specification.

4. **Is the project ready for Phase 6B training?**  
   **YES.** The MTU-Net architecture, DataLoaders, explicit target mappers, train-only normalization/weights, and numerically hardened `MaskedMultiTaskLoss` are verified and ready for **Phase 6B training** (using stratified/positive-aware batch sampling on `FLOGA` train, `≥3` seeds, `val`-only threshold/checkpoint selection, and keeping `burn2scar` separate from the common `FLOGA` 3-model benchmark).
