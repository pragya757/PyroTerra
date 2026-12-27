# PyroTerra V2.9 — Stage 3: Experimental Design Review & Configuration Freeze Report

**Status:** **`COMPLETE_PASS` (Internally consistent, scientifically defensible; awaiting explicit user approval for 2 minor sign-off items before training!)**  
**Frozen Config:** `frozen_experiment_config.json`  
**Executed Notebook:** `wildfire_v2/notebooks/21_v29_stage3_experiment_design.ipynb`

## 1. Frozen Common Benchmark Cohort (CaBuAr Track A2)

| Split | Total CaBuAr | Paired (`pre+post`) | **Frozen Common Paired+Terrain Cohort** | Unique Events | Note |
|---|---:|---:|---:|---:|---|
| `train` | `440` | `293` | **`293`** | `165` | Zero `val`/`test` overlap in UUIDs or burned pixels |
| `val` | `94` | `63` | **`63`** | `35` | Used strictly for checkpoint, LR, early stopping, & `τ*` |
| `test` *(locked)* | `68` | `68` | **`66`** | `20` | Excludes `ee31cbad..._1` & `_13` (missing terrain) |
| **TOTAL** | **`602`** | **`424`** | **`422`** | **`220`** | Exact intersection via `require_terrain=True` |

*Documentation rule:* `MTUNet` and `SiameseUNet` can technically process all `68` test samples; the **primary 3-model comparison** MUST use the identical **`66`-sample** common test cohort.

## 2. Frozen Model Configurations (Unmodified V2.4 Architectures)

| Model | Loader Mode | Input Contract | `base_filters` | Trainable Params | FP32 Weights | Est. AdamW Ckpt |
|---|---|---|---:|---:|---:|---:|
| **`MTUNet`** | `mtu_temporal` | `18` ch (`pre[0..8] + post[9..17]`) | `32` | `7,853,921` | `29.96 MiB` | `~90–94 MiB` |
| **`SiameseUNet`** | `siamese` | `x_pre [9]` + `x_post [9]` (shared enc, `concat_diff`) | `32` | `8,900,865` | `33.95 MiB` | `~102–107 MiB` |
| **`WSTMTUNet`** | `wst_mtunet` | `x_pre [9]` + `x_post [9]` + `x_terrain [5]` + `int64 HYBAS_ID` + mask | `32` | `15,365,537` | `58.61 MiB` | `~176–185 MiB` |

## 3. Frozen Training & Evaluation Parameters (Identical Across All 3 Models)

- **Seeds:** **`42, 123, 2024`** (`9` primary runs total).
- **Batch size:** **`2`** (`512×512` native CaBuAr patches; safest starting setting verified in Stage 2 at `3.31 GiB` peak MPS driver mem for `MTUNet`).
- **Max epochs:** **`50`** | **Optimizer:** `AdamW(lr=1e-4, weight_decay=1e-4)`.
- **Loss:** Masked `BCEWithLogitsLoss(pos_weight=1.0)` + Masked Soft Dice (`smooth=1.0`, safe skip when batch has `0` positives).
- **Scheduler:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)` on composite val score.
- **Early stopping:** `patience=15`, `min_delta=1e-4`, `warmup=10` on 3-epoch rolling composite val score.
- **Checkpoint selection:** Primary = **3-epoch rolling mean of `0.5 × pooled val PR-AUC + 0.5 × macro observable val PR-AUC`**; also save `best_pooled_prauc` and `last`.
- **Threshold calibration:** Grid `[0.10, 0.90]` step `0.05` on **val only** (maximize pooled Dice/F1); locked prior to one-time test evaluation.
- **MPS nondeterminism caveat:** PyTorch Apple Silicon MPS has minor floating-point reduction nondeterminism (observed in Stage 2: `ep1 |Δ| = 0.001442`, `ep3 val |Δ| = 0.039986`). All 3 seeds use identical `random`, `numpy`, `torch`, and `torch.mps` seeding, and all final comparisons aggregate **mean ± std across 3 seeds**.

## 4. Two Open Pre-Training Sign-Off Decisions (For User Review!)

1. **Vector-consistent D4 augmentation vs. no D4 augmentation:**  
   **CRITICAL GEOSPATIAL CATCH!** Rotating/flipping `aspect_sin` and `aspect_cos` spatially *without* rotating the aspect angle vector `(sin θ, cos θ)` corrupts north/south/east/west slope orientation! For example, a horizontal flip MUST negate `aspect_sin` while keeping `aspect_cos`, and a 90° rotation swaps/negates `(sin, cos)`!  
   - **Option A (Recommended):** Implement **exact vector-aware D4 augmentation** (transforming `aspect_sin`/`aspect_cos` mathematically alongside every flip/rotation) identically for all 3 models.  
   - **Option B (Simplest/Safest):** Disable D4 augmentation identically for all 3 models during the primary controlled benchmark.
2. **Patch resolution (`512×512` full vs. `256×256` random crops):**  
   - `512×512` preserves full multi-basin `HYBAS_ID` context for `WST-MTUNet` (~`11–18` hours total for all 9 runs on MPS).  
   - `256×256` cuts training time ~`4×` (~`3–5` hours total) with smaller basin context.  
   - Stage 3 defaults to **`512×512`, `batch_size=2`** (exact Stage 2 verified setting).

## 5. Output Scaffold Created (`wildfire_v2/results/v29_model_training/`)

Created empty subdirectories ready for approved training: `mtu_net/`, `siamese_unet/`, `wst_mtunet/`, `comparisons/`, `ablations/`.

---

## 6. Stage 4 Resolution Update (Finalized)

Both open items from Section 4 are now **resolved and frozen** in `frozen_experiment_config.json` (see `wildfire_v2/results/v29_stage4_augmentation_resolution/`):
1. **`augmentation: "vector_aware_D4"`** (`augmentation_verified: true`, `augmentation_applies_to: "train_only"`), verified across all `64` `(direction × D4)` analytic tilted-plane commutativity checks and `57/57` tests.
2. **`resolution: "512x512"`** (`random_crops: false`), native `20 m` CaBuAr patches preserving full multi-basin HydroBASINS L12 context across all three models.
