# PyroTerra V2.9 — A5-Lite (`WSTMTUNetV2`) Training & Validation Comparison Report

> **Strict Isolation:** Locked `66`-sample / `20`-event test set was **NOT** accessed, loaded, inspected, or evaluated (`test_set_accessed: false`). All A1–A6 experiments, checkpoints, configs, reports, and manifests remain unchanged. Zero GitHub pushes performed.

---

## 1. Run Summary & Hardware Execution
- **Model:** `WSTMTUNetV2` (`wildfire_v2/models/ablations/wst_mtunet_v2_lite.py`) — **`10,783,254`** trainable parameters (`-4,582,283` / **`-29.8%`** vs. original A5 `15,365,537`).
- **Device:** Apple Silicon `mps` (`PyTorch 2.16.0`).
- **Protocol:** Exact frozen A1–A6 `cabuar_harmonized_v1` setup (`293 train / 63 val`, `AdamW(lr=1e-4, wd=1e-4)`, `batch=2`, `max_epochs=50`, `ReduceLROnPlateau(mode='max', factor=0.5, patience=6, min_lr=1e-6)`, early stopping `patience=15, min_delta=1e-4, warmup=10`, train-only `vector_aware_D4`, `masked_bce_soft_dice(pos_weight=1.0, smooth=1.0)`, `3`-epoch rolling composite checkpointing, val-only threshold grid `[0.10, 0.90]` step `0.05`).
- **Total wall time:** **`358.88 min`** (`357.58 min` training across 3 sequential seeds, **`-51.48 min`** faster than A5's `409.06 min`).
- **Errors / Warnings / Instability:** **Zero** failed runs, **zero** NaNs/Infs, **zero** exploding losses. Peak grad norms stayed finite (`320.64`, `53.38`, `127.43`). All 3 checkpoints passed bit-exact `state_dict` and deterministic CPU reload parity (`sd_diff=0.0`, `cpu_diff=0.0`).

---

## 2. Per-Seed A5-Lite Results (Validation Only)

| Seed | Epochs | Best Ep (`min_vl` / `peak_pAP`) | Duration (min) | Peak MPS (MiB) | Train Loss (`best→final`) | Val Loss (`best→final`) | Gap `val−train` (`best→final`) | P / R / Dice / IoU `@τ*` | `pAP` | `mObs` | `rComp` | `τ*` | Dice `@0.50` | `0.01` Plateau (`count`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`42`** | `37` | `22` (`29` / `13`) | `126.21` | `9,584.1` | `0.3742→0.2766` | `0.4281→0.4920` | **`+0.0539→+0.2154`** | `0.8444` / `0.8593` / `0.8518` / `0.7418` | `0.8138` | `0.7502` | `0.7786` | `0.30` | `0.8492` | `[0.10..0.65]` (`12`) |
| **`123`** | `28` | `13` (`24` / `5`) | `81.07` | `9,584.1` | `0.5052→0.2945` | `0.5194→0.4704` | **`+0.0143→+0.1758`** | `0.8313` / `0.8834` / `0.8566` / `0.7491` | `0.8268` | `0.7252` | `0.7697` | `0.70` | `0.8552` | `[0.25..0.85]` (`13`) |
| **`2024`** | `50` | `41` (`29` / `11`) | `150.30` | `9,592.1` | `0.2161→0.2058` | `0.4363→0.4510` | **`+0.2202→+0.2452`** | `0.8459` / `0.8525` / `0.8492` / `0.7379` | `0.7991` | `0.7610` | `0.7786` | `0.75` | `0.8466` | `[0.20..0.85]` (`14`) |

- **Min `val_loss` reached:** `0.3936` (`S42`, ep 29), `0.4515` (`S123`, ep 24), `0.4328` (`S2024`, ep 29).
- **Peak `pooled PR-AUC` reached:** `0.8201` (`S42`, ep 13), `0.8375` (`S123`, ep 5), `0.8592` (`S2024`, ep 11).
- **LR reductions:** `2` per seed across all 3 seeds (`1.00e-4 → 2.50e-5`).
- **Bounded FiLM `L4` (final epoch):** `γ = 0.936±0.227` (`S42`), `0.982±0.146` (`S123`), `0.943±0.185` (`S2024`); `β = +0.075±0.242`, `+0.052±0.184`, `+0.065±0.178` — **zero gain explosion** (vs. original A5 `L4 γ` hitting `[-30.02, +52.91]`).
- **Learned watershed gates `σ(g_ws)` (final epoch, `[L0..L4]`):**
  - `S42`: `[0.1031, 0.1029, 0.1014, 0.1002, 0.0993]`
  - `S123`: `[0.1005, 0.1035, 0.0990, 0.0990, 0.0996]`
  - `S2024`: `[0.1025, 0.1041, 0.1036, 0.1004, 0.0996]`
  - *Notable scientific observation:* Across all 3 seeds and all 5 scales, `ws_gate` remained tightly anchored near its initialization (`~0.100`), indicating the optimizer kept watershed context as a modest residual nudge rather than expanding its influence.

---

## 3. Complete Validation Comparison: A1–A6 vs. A5-Lite (`Mean ± Std`, 3 Seeds)

| Experiment | Params | Train (min) | `rComp` | Pooled PR-AUC | Macro Obs PR-AUC | Precision `@τ*` | Recall `@τ*` | Dice `@τ*` | IoU `@τ*` | `gap_best` | `gap_final` | `τ*` (42/123/2024) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A1** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.7300 ± 0.0220` | `0.8456 ± 0.0139` | `0.8661 ± 0.0228` | `0.8555 ± 0.0081` | `0.7476 ± 0.0123` | `+0.0709` | `+0.1802` | `0.75, 0.60, 0.60` |
| **A2** | `9,256,993` | `236.49` | `0.7659 ± 0.0068` | `0.8010 ± 0.0152` | `0.7258 ± 0.0164` | `0.8250 ± 0.0066` | `0.8661 ± 0.0070` | `0.8450 ± 0.0029` | `0.7316 ± 0.0044` | `+0.0829` | `+0.1991` | `0.25, 0.80, 0.80` |
| **A3** | `14,316,001` | `342.56` | `0.7785 ± 0.0081` | `0.8244 ± 0.0116` | `0.7316 ± 0.0171` | `0.8394 ± 0.0096` | `0.8567 ± 0.0204` | `0.8478 ± 0.0087` | `0.7359 ± 0.0131` | `+0.1007` | `+0.2442` | `0.10, 0.20, 0.40` |
| **A4** | `9,601,217` | `264.28` | `0.7580 ± 0.0156` | `0.8145 ± 0.0400` | `0.7016 ± 0.0013` | `0.8231 ± 0.0157` | `0.8471 ± 0.0046` | `0.8349 ± 0.0096` | `0.7167 ± 0.0141` | `+0.0650` | `+0.2283` | `0.80, 0.75, 0.70` |
| **A5** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.7428 ± 0.0167` | `0.8218 ± 0.0323` | `0.8396 ± 0.0043` | `0.8304 ± 0.0173` | `0.7103 ± 0.0255` | `+0.1631` | `+0.2839` | `0.45, 0.40, 0.80` |
| **A6** | `14,518,513` | `378.56` | `0.7696 ± 0.0028` | `0.8006 ± 0.0095` | `0.7357 ± 0.0080` | `0.8423 ± 0.0053` | `0.8627 ± 0.0054` | `0.8524 ± 0.0019` | `0.7427 ± 0.0029` | `+0.1043` | `+0.2431` | `0.70, 0.75, 0.75` |
| **A5-Lite** | **`10,783,254`** | **`357.58`** | **`0.7756 ± 0.0051`** | **`0.8133 ± 0.0138`** | **`0.7454 ± 0.0184`** | **`0.8406 ± 0.0080`** | **`0.8650 ± 0.0162`** | **`0.8525 ± 0.0037`** | **`0.7429 ± 0.0057`** | **`+0.0961`** | **`+0.2121`** | `0.30, 0.70, 0.75` |

---

## 4. Direct Comparison: A5-Lite vs. Original A5

| Metric | Original A5 (`15.37M`) | **A5-Lite (`10.78M`)** | Delta (`A5-Lite − A5`) | Takeaway |
|---|---:|---:|---:|---|
| **Parameters** | `15,365,537` | `10,783,254` | **`-4,582,283` (`-29.8%`)** | Much leaner conditioning stack (`42.1% → 17.5%`) |
| **Overfitting gap (`best`)** | `+0.1631` | **`+0.0961`** | **`-0.0670` (`-41.1%`)** | Major generalization improvement |
| **Overfitting gap (`final`)** | `+0.2839` | **`+0.2121`** | **`-0.0718` (`-25.3%`)** | Smaller gap than A3, A4, A5, and A6 |
| **Val Recall `@τ*`** | `0.8396 ± 0.0043` | **`0.8650 ± 0.0162`** | **`+0.0254`** | **Recall clearly recovered** (matches A1 `0.8661`) |
| **Val Precision `@τ*`** | `0.8218 ± 0.0323` | **`0.8406 ± 0.0080`** | **`+0.0188`** (`4.0×` lower std) | Higher & far more consistent across seeds |
| **Val Dice `@τ*`** | `0.8304 ± 0.0173` | **`0.8525 ± 0.0037`** | **`+0.0221`** (`4.7×` lower std) | Matches A6 (`0.8524`) & approaches A1 (`0.8555`) |
| **Val IoU `@τ*`** | `0.7103 ± 0.0255` | **`0.7429 ± 0.0057`** | **`+0.0326`** (`4.5×` lower std) | Beats A2, A3, A4, A5, and ties A6 |
| **Val Pooled PR-AUC** | `0.7954 ± 0.0176` | **`0.8133 ± 0.0138`** | **`+0.0179`** | Beats A2, A5, A6; close to A1 (`0.8116`) |
| **Val Macro Obs PR-AUC** | `0.7428 ± 0.0167` | **`0.7454 ± 0.0184`** | **`+0.0026`** | **Highest of all 7 models (`A1–A6 + A5-Lite`)** |
| **Val `rComp`** | `0.7766 ± 0.0084` | `0.7756 ± 0.0051` | `-0.0010` (`1.6×` lower std) | Parity with tighter variance |
| **Threshold stability (`τ*`)** | `0.45, 0.40, 0.80` (min plateau `6`) | `0.30, 0.70, 0.75` (min plateau `12`) | Flat plateaus restored | All 3 seeds at fixed `τ=0.50`: **`0.8492, 0.8552, 0.8466`** (`mean 0.8503 ± 0.0044`, within `≤ 0.0026` of `τ*`!) |

*(Scientific caution: These are validation-only mean ± std comparisons across 3 seeds. Locked-test ranking and paired event-level significance tests have not yet been run for A5-Lite.)*

---

## 5. Verification, Regression Tests & Integrity
- **A5-Lite manifest:** [reference_manifest_A5_lite.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/reference_manifest_A5_lite.json) — **`43/43` files verified** (`1,296,142,975` B, `sha256=7d1219002558dd46cf572163835537e57ecd379856d90d5333cc54eac23bddee`).
- **All A1–A6 + V2.1–V2.7 manifests (post-flight):** ALL unchanged (`A1: 55/55 + GeoTIFF Merkle`, `A2: 42/42`, `A3: 42/42`, `A4: 41/41`, `A5: 57/57 + GeoTIFF Merkle`, `A6: 42/42`, `Protected V2.1–V2.7: 12/12`).
- **Post-training regression tests:** **`56/56` PASSED** (`12/12` A5-Lite, `36/36` across `v24`, `A2`, `A3`, `A4`, `A6`, `vector_d4`, and `8/8` `test_cabuar_harmonized_v1`).
- **Figures generated:** [a5_lite_three_seed_training_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_lite_wst_mtunet_v2/figures/training/a5_lite_three_seed_training_curves.png) and [a5_lite_val_threshold_curves.png](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/ablations/A5_lite_wst_mtunet_v2/figures/validation/a5_lite_val_threshold_curves.png).

**STOPPED as requested.** No locked-test evaluation or GitHub push has been performed.
