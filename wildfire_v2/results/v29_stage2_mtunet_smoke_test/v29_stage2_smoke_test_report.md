# PyroTerra V2.9 — Stage 2: `MTUNet` Training Pipeline Smoke Test Report

**Overall Status:** **`COMPLETE_PASS` (Ready for Stage 3 Review — NOT a Research Benchmark)**  
**Executed Notebook:** `wildfire_v2/notebooks/20_v29_stage2_mtunet_smoke_test.ipynb`  
**Config:** `smoke_test_config.json` | **Metrics:** `smoke_test_metrics.json` | **Checkpoint Proof:** `checkpoint_reload_verification.json`

## 1. Smoke-Test Setup

- **Cohort:** Verified **CaBuAr** common terrain-ready cohort (`293 train / 63 val`; **locked `test` `66` NEVER accessed!**).
- **Deterministic Subset (`seed=42`):** `8` distinct-event `train` patches + `4` distinct-event `val` patches (exact `sample_id`s recorded in `smoke_test_config.json`).
- **Model:** Unmodified V2.4 `MTUNet(dataset_mode="floga", base_filters=32, norm="group", bottleneck_dropout=0.2)` — **`7,853,921`** trainable parameters, **`18`-channel** input (`9` pre + `9` post) at native **`512×512`**.
- **Loss & Optimizer:** Masked `BCEWithLogitsLoss(pos_weight=1.0)` + Masked Soft Dice (`smooth=1.0`), `AdamW(lr=1e-4, weight_decay=1e-4)`, `batch_size=2`, `3` epochs.

## 2. Device Comparison (`CPU` vs. Apple Silicon `MPS`, No Silent Fallback)

| Metric | `CPU` | Apple Silicon `MPS` | Comparison |
|---|---:|---:|---|
| Runtime (`3` epochs) | `30.05 s` (`10.02 s/ep`) | **`6.01 s` (`2.00 s/ep`)** | **`5.0×` faster on MPS** |
| Peak Driver Memory | N/A | **`3,309.2 MiB`** | Comfortable headroom |
| Epoch 1 Train Loss | `1.2750` | `1.2736` | `|Δ| = 0.001442` |
| Epoch 3 Train Loss | `0.9303` | `0.9311` | Smooth convergence on both |
| Epoch 3 Val Loss | `0.9361` | `0.9760` | `|Δ| = 0.039986` *(expected MPS kernel nondeterminism)* |
| All Gradients Finite & Non-Zero | **`True` / `True`** | **`True` / `True`** | PASS |
| Parameter Update (`L2` Δ) | `0.037849` | `0.038029` | PASS |
| Checkpoint Size | `94,317,589 B` | `94,317,781 B` | Saved cleanly |
| **Reload Max `|Δ prob|`** | **`0.0`** | **`0.0`** | **Exact bit-level reproduction!** |

## 3. Smoke-Test Validation Metrics (`@ threshold = 0.50`, Valid Pixels Only)

> **Disclaimer:** These metrics are from a `3`-epoch, `8`-patch smoke test strictly for **pipeline verification** — do **not** cite them as benchmark performance.

| Device | Valid Pixels | TP | FP | TN | FN | Precision | Recall | F1 / Dice | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CPU` | `1,048,576` | `170,255` | `94,299` | `765,616` | `18,406` | `0.6436` | `0.9024` | `0.7513` | `0.6017` |
| `MPS` | `1,048,576` | `177,554` | `129,949` | `729,966` | `11,107` | `0.5774` | `0.9411` | `0.7157` | `0.5573` |

## 4. Pipeline Checklist (`13 / 13 PASS`)

1. DataLoader loaded paired samples (`293 tr / 63 va`, `test` untouched) — **PASS**
2. Shapes `(2, 18, 512, 512)`, `(2, 1, 512, 512)`, `(2, 512, 512)` & channel order verified — **PASS**
3. Zero `NaN`/`Inf` in input tensors — **PASS**
4. Binary labels strictly `{0.0, 1.0}` — **PASS**
5. Valid-pixel masking applied in loss & metrics — **PASS**
6. `MTUNet` forward pass finite in `[0, 1]` on `CPU` & `MPS` — **PASS**
7. Loss (`BCE`, `Dice`, `Total`) finite every step — **PASS**
8. Gradients finite & non-zero on every step — **PASS**
9. Optimizer updated weights (`Δ L2 ≈ 0.038`) — **PASS**
10. Validation forward pass completed — **PASS**
11. `Precision`, `Recall`, `F1`, `Dice`, `IoU` computed on valid pixels — **PASS**
12. Checkpoints saved cleanly (`~94.3 MB` each) — **PASS**
13. Reload reproduced identical predictions (`max_abs_diff = 0.0` on `CPU` & `MPS`) — **PASS**

## 5. Runtime Extrapolation for Full CaBuAr Training (`293` Train / `63` Val)

- At `~0.44 s/batch` (`MPS`, `batch_size=2`, `512×512`), `1` full epoch (`147` train + `32` val batches) ≈ **`~70–80 s/epoch`** (~`45–60 min` for `40` epochs per run). Consider `batch_size=4` check or `256×256` random crops (V2.1 style) if faster multi-seed turnaround is desired!
- Protected baselines: **`12/12`** exact SHA-256 matches; **`52/52`** unit tests passing (`5.087 s`).
- Remaining blockers: **None.** Ready for user review before Stage 3 / full training.
