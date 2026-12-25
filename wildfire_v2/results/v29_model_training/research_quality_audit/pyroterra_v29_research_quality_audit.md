# PyroTerra V2.9 — Independent Research Quality Audit

**Audit Date:** 2026-12-25  
**Scope:** READ-ONLY scientific, statistical, architectural, and experimental-fairness audit of the three completed primary benchmarks on `cabuar_harmonized_v1` (`MTU-Net`, `Siamese U-Net`, `WST-MTUNet`).  
**Constraint Verification:** Zero existing source files, notebooks, datasets, configs, checkpoints, predictions, metrics, or reports were modified. Zero models were retrained or re-evaluated on test data.

---

## Primary Files Audited

1. [mtu_net_harmonized_v1_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/mtu_net_harmonized_v1/mtu_net_harmonized_v1_report.md) *(note: located at run root, **not** under `reports/` — see Minor Issue M-01)*
2. [siamese_unet_harmonized_v1_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/siamese_unet_harmonized_v1/reports/siamese_unet_harmonized_v1_report.md)
3. [wst_mtunet_harmonized_v1_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/wst_mtunet_harmonized_v1/reports/wst_mtunet_harmonized_v1_report.md)
4. [three_model_comparison_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v29_model_training/comparisons/three_model_harmonized_v1/three_model_comparison_report.md)
5. Experiment configs: `mtu_net_harmonized_v1/configurations/mtu_net_experiment_config.json`, `siamese_unet_harmonized_v1/configs/siamese_unet_experiment_config.json`, `wst_mtunet_harmonized_v1/configs/wst_mtunet_experiment_config.json`
6. Frozen protocol & norm stats: `results/v29_stage3_experiment_design/frozen_experiment_config.json`, `configs/cabuar_harmonized_v1_norm_stats.json`, `configs/cabuar_terrain_norm_stats.json`
7. Model source: `models/mtu_net/model.py`, `models/siamese_unet/model.py`, `models/wst_mtunet/model.py`
8. Validation/test JSONs, training CSV histories, `per_event_metrics.csv`, `three_model_per_event_comparison.csv`, all 9 `*_best.pt` checkpoints, and `cabuar_harmonized_v1` HydroBASINS rasters.

---

## 1. Executive Verdict

The PyroTerra V2.9 three-model benchmark is **technically rigorous, experimentally fair, and free of Critical leakage or pipeline bugs**. All three models trained and evaluated on identical hashes, identical splits, identical train-only normalization, identical optimization/early-stopping rules, and strict validation-only checkpoint & threshold selection.

However, from a senior-reviewer / IEEE publication perspective, **the current evidence is NOT yet sufficient to claim that terrain conditioning or watershed context *causes* WST-MTUNet's gains, nor that WST-MTUNet outperforms Siamese U-Net in threshold-free ranking (`PR-AUC`).** Three Major issues must be resolved through controlled ablations and expanded statistical reporting before conference submission:

1. **No ablation or capacity-matched control** (`15.37M` vs `8.90M` vs `7.85M` params) — cannot isolate Siamese vs. capacity vs. terrain FiLM vs. watershed pooling.
2. **Paired threshold-free `PR-AUC` gain of WST-MTUNet over Siamese U-Net is NOT statistically significant** (`Δmean = +0.0172`, `paired 95% CI = [-0.0175, +0.0577]`, Wilcoxon `p = 0.2307`), even though paired `Dice` (`p = 0.0132`) and `IoU` (`p = 0.0081`) gains *are* nominally significant (`14/3/3` and `13/4/3` W/L/T).
3. **Strong overfitting, seed variance, and single-event pixel dominance** — WST-MTUNet exhibits a `2.1×` larger train–val loss gap than MTU-Net, Seed 123 collapsed on 6 key events, `WST S2024` drifted to `τ* = 0.80` (`Δ = +0.0147` over `0.50`), and **one test event (`ee31cbad...`) accounts for `52.89%` of all burned pixels** (top 4 events = `97.99%`).

**Audit Issue Counts:** **`0` Critical · `5` Major · `5` Minor · `4` Observations**

---

## 2. Experimental Fairness Verification

| Criterion | MTU-Net | Siamese U-Net | WST-MTUNet | Status |
|---|---|---|---|---|
| Dataset version | `cabuar_harmonized_v1` | `cabuar_harmonized_v1` | `cabuar_harmonized_v1` | **PASS** |
| Split manifest SHA-256 | `87cfce7dd9775101...` | `87cfce7dd9775101...` | `87cfce7dd9775101...` | **PASS (bit-identical)** |
| Spectral norm SHA-256 | `e9bb8ea723c4635c...` | `e9bb8ea723c4635c...` | `e9bb8ea723c4635c...` | **PASS (bit-identical)** |
| Terrain norm SHA-256 | N/A | N/A | `ddef65123ac39ae6...` (`train_only`) | **PASS** |
| Cohort (samples / events) | `293 (165) / 63 (35) / 66 (20)` | `293 (165) / 63 (35) / 66 (20)` | `293 (165) / 63 (35) / 66 (20)` | **PASS** |
| Locked test valid / burned px | `16,854,150 / 4,205,885` | `16,854,150 / 4,205,885` | `16,854,150 / 4,205,885` | **PASS (prev `0.249546`)** |
| Resolution & valid masks | `512×512`, `pre & post & mask` | `512×512`, `pre & post & mask` | `512×512`, `pre & post & mask` | **PASS** |
| Observable val events | `34 / 35` (all 3 seeds) | `34 / 35` (all 3 seeds) | `34 / 35` (all 3 seeds) | **PASS** |
| Augmentation | Vector-aware D4 (`train` only) | Vector-aware D4 (`train` only) | Vector-aware D4 (`train` only) | **PASS** |
| Optimizer / LR / WD / BS | `AdamW 1e-4 / 1e-4 / bs=2` | `AdamW 1e-4 / 1e-4 / bs=2` | `AdamW 1e-4 / 1e-4 / bs=2` | **PASS** |
| Loss | `Masked BCE + Soft Dice` | `Masked BCE + Soft Dice` | `Masked BCE + Soft Dice` | **PASS** |
| Scheduler / Early stop | `Plateau(0.5,6,1e-6)` / `p=15, w=10` | `Plateau(0.5,6,1e-6)` / `p=15, w=10` | `Plateau(0.5,6,1e-6)` / `p=15, w=10` | **PASS** |
| Checkpoint selection | 3-ep rolling `0.5·pAP + 0.5·mObs` | 3-ep rolling `0.5·pAP + 0.5·mObs` | 3-ep rolling `0.5·pAP + 0.5·mObs` | **PASS** |
| Threshold calibration | Val-only `[0.10..0.90]` step `0.05` | Val-only `[0.10..0.90]` step `0.05` | Val-only `[0.10..0.90]` step `0.05` | **PASS** |
| Checkpoint ↔ JSON parity | All 3 seeds exact match | All 3 seeds exact match | All 3 seeds exact match | **PASS** |

**Locked-test isolation verdict:** Verified in all three runners (`v29_mtu_net_harmonized_runner.py`, `v29_siamese_unet_harmonized_runner.py`, `v29_wst_mtunet_harmonized_runner.py`). The `test` split is never instantiated during training or validation calibration; all 9 `*_best.pt` checkpoints embed `best_epoch` and `selected_threshold` matching `validation_metrics.json` exactly, and `test_metrics_per_seed.json` matches them verbatim.

*(Note: `WST-MTUNet` receives extra input modalities — 5-ch terrain + HydroBASINS L12 IDs — by design, so input-modality asymmetry is intentional for the proposed model, **not** an accidental fairness breach. However, it still requires ablation to prove the extra modalities add value beyond extra parameters.)*

---

## 3. Individual Model Assessment

### Training Dynamics, Overfitting Gap & Checkpoint Selection

| Model | Seed | Eps | Best Ep (`rComp`) | Best `pAP` Ep (`pAP`) | LR Drops | `tr` Loss (best→last, min) | `va` Loss (best→last) | Gap `va−tr` (best→last) | `τ*` | Val Dice `@τ*` vs `@0.50` |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| **MTU-Net** | 42 | 34 | 19 (`0.7330`) | 14 (`0.8259`) | 3 | `0.4081→0.3140` (`0.2958`) | `0.5056→0.5038` | `+0.0975→+0.1898` | `0.45` | `0.8571` vs `0.8570` (`+0.0000`) |
| **MTU-Net** | 123 | 40 | 25 (`0.7606`) | 14 (`0.8341`) | 3 | `0.3581→0.2994` (`0.2863`) | `0.4330→0.4371` | `+0.0750→+0.1377` | `0.50` | `0.8611` vs `0.8611` (`+0.0000`) |
| **MTU-Net** | 2024 | 36 | 21 (`0.7623`) | 8 (`0.8266`) | 3 | `0.4262→0.3491` (`0.3420`) | `0.4491→0.4302` | `+0.0229→+0.0811` | `0.60` | `0.8678` vs `0.8673` (`+0.0005`) |
| **Siamese** | 42 | 38 | 23 (`0.7716`) | 16 (`0.8346`) | 2 | `0.3640→0.3001` (`0.2873`) | `0.4452→0.4571` | `+0.0812→+0.1570` | `0.75` | `0.8551` vs `0.8520` (`+0.0031`) |
| **Siamese** | 123 | 30 | 15 (`0.7756`) | 15 (`0.8447`) | 2 | `0.4712→0.2908` (`0.2908`) | `0.4754→0.4629` | `+0.0042→+0.1721` | `0.60` | `0.8638` vs `0.8635` (`+0.0002`) |
| **Siamese** | 2024 | 42 | 27 (`0.7732`) | 11 (`0.8487`) | 2 | `0.3368→0.2474` (`0.2303`) | `0.4640→0.4589` | `+0.1273→+0.2115` | `0.60` | `0.8476` vs `0.8475` (`+0.0001`) |
| **WST** | 42 | 35 | 20 (`0.7860`) | 19 (`0.8334`) | 3 | `0.3694→0.2827` (`0.2648`) | `0.4805→0.5634` | `+0.1111→+0.2807` | `0.45` | `0.8497` vs `0.8496` (`+0.0001`) |
| **WST** | 123 | 45 | 30 (`0.7738`) | 9 (`0.8256`) | 3 | `0.2856→0.2123` (`0.2123`) | `0.4787→0.4819` | `+0.1931→+0.2696` | `0.40` | `0.8255` vs `0.8255` (`+0.0000`) |
| **WST** | 2024 | 37 | 22 (`0.7700`) | 11 (`0.8432`) | 3 | `0.3370→0.2381` (`0.2381`) | `0.5220→0.5395` | `+0.1850→+0.3014` | **`0.80`** | **`0.8161` vs `0.8014` (`+0.0147`)** |

### Key Per-Model Diagnostics
- **MTU-Net (`7.85M` params):** Lowest final overfitting gap (mean `+0.1362`), tightest test variance on `Dice` (`±0.0404` pooled, `±0.0334` macro) and macro `PR-AUC` (`±0.0070`), flat validation threshold plateaus (`15–16` grid points within `0.01` of max), **but lowest accuracy across every metric** and weakest `N0400` test event `PR-AUC` (`0.4225`).
- **Siamese U-Net (`8.90M` params):** Strongest **validation** pooled `PR-AUC` (`0.8116 ± 0.0287`) and lowest **macro** seed variance (`PR-AUC ±0.0132`, `Dice ±0.0205`). Notice Seed 2024 had low pooled recall (`0.3344` vs `0.5464`/`0.4850`), causing high pooled `Dice` variance (`±0.0988`). Moderate overfitting gap (mean `+0.1802`). Flat validation threshold plateaus (`12–16` points within `0.01`).
- **WST-MTUNet (`15.37M` params):** Highest mean test scores across pooled & macro metrics, **but**:
  - **Highest overfitting gap** (mean final `va−tr = +0.2839`, **`2.1×` MTU-Net**, **`1.6×` Siamese**), with `min train loss` falling to `0.2123` on only `293` training patches.
  - **Seed 123 instability:** Trained longest (`45` ep), selected late (`best_ep=30`, vs `pAP` peak at `ep 9`), lowest `train_loss` of all 9 runs (`0.2123`), and collapsed on multiple test events relative to Seeds 42 & 2024 (see Section 5).
  - **Validation threshold calibration (`WST S2024`):** While 8 of 9 runs have flat plateaus (`Δ ≤ 0.0031` vs `τ=0.50`), `WST S2024` has a narrow plateau (`[0.60..0.85]`, only `6` points) and rises monotonically from `0.7898@0.30` → `0.8014@0.50` → **`0.8161@0.80` (`+0.0147`)**, indicating genuine probability over-confidence/shift toward positive predictions.

---

## 4. Three-Model Comparison Verification

### Cross-Check of Reported Summary Metrics (Verified Exact Match Against JSONs)

| Model | Params | Train (min) | Val `rComp` | Val `pAP` | Pooled Dice | Pooled IoU | Pooled PR-AUC | Macro Dice (20 ev) | Macro PR-AUC (20 ev) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MTU-Net** | `7,853,921` | `167.36` | `0.7520 ± 0.0164` | `0.8007 ± 0.0151` | `0.5826 ± 0.0404` | `0.4118 ± 0.0395` | `0.6734 ± 0.0621` | `0.3552 ± 0.0334` | `0.4513 ± 0.0070` |
| **Siamese U-Net** | `8,900,865` | `259.04` | `0.7735 ± 0.0020` | `0.8116 ± 0.0287` | `0.6087 ± 0.0988` | `0.4422 ± 0.0995` | `0.7624 ± 0.0511` | `0.4214 ± 0.0205` | `0.5359 ± 0.0132` |
| **WST-MTUNet** | `15,365,537` | `409.06` | `0.7766 ± 0.0084` | `0.7954 ± 0.0176` | `0.6709 ± 0.1063` | `0.5110 ± 0.1157` | `0.8047 ± 0.0956` | `0.4531 ± 0.0672` | `0.5531 ± 0.0398` |

### Ensemble vs. Single-Seed PR-AUC Discrepancy (`three_model_pr_curves_overlay.png`)
The comparison overlay figure plots the PR curve of **3-seed averaged probability maps** (an ensemble), whereas the summary table reports the **mean of 3 single-seed PR-AUCs**:

| Model | Mean Single-Seed `PR-AUC` (`float16` NPZ) | 3-Seed Probability-Ensemble `PR-AUC` | Ensemble Gain `Δ` |
|---|---:|---:|---:|
| **MTU-Net** | `0.6735` (`f32 JSON: 0.6734`) | `0.7235` | `+0.0501` |
| **Siamese U-Net** | `0.7625` (`f32 JSON: 0.7624`) | `0.8378` | `+0.0753` |
| **WST-MTUNet** | `0.8047` (`f32 JSON: 0.8047`) | `0.8765` | `+0.0718` |

Both preserve the exact ranking (`WST > Siamese > MTU-Net`), and `float16` rounding error is negligible (`≤ 0.0001`), **but** this ensemble-vs-mean distinction must be explicitly labeled in any paper figure/table (**Minor Issue M-02**).

### Test Burned-Pixel Concentration & Leave-Largest-Event-Out Sensitivity
Across `16,854,150` valid test pixels (`4,205,885` burned pixels):
- **`ee31cbad-6974-4bbc-be80-1fddfe4abdf0`** (`13` patches): **`2,224,630` burned px (`52.89%`!)**
- Top 4 events combined (`ee31cbad`, `cbfc4f91`, `66a920e0`, `7f958422`): **`97.99%`** of all burned pixels.
- `14 / 20` events have `< 10,000` burned pixels; `3 / 20` have `< 1,000` burned pixels (smallest: `3ca85cdd...`, **`31` pixels**!).

**Leave-largest-event-out (`19` events excluding `ee31cbad`):**
- **MTU-Net:** pooled Dice drops `0.5826 → 0.3622 ± 0.0484` | macro Dice `0.3349 ± 0.0332` | macro `PR-AUC` `0.4267 ± 0.0074`
- **Siamese:** pooled Dice drops `0.6087 → 0.4698 ± 0.0932` | macro Dice `0.4059 ± 0.0161` | macro `PR-AUC` `0.5154 ± 0.0125`
- **WST-MTUNet:** pooled Dice drops `0.6709 → 0.5242 ± 0.1696` | macro Dice `0.4360 ± 0.0672` | macro `PR-AUC` `0.5332 ± 0.0391`

Pooled metrics are overwhelmingly dominated by `ee31cbad`; event-macro metrics and leave-largest-out sensitivity are essential alongside pooled metrics.

---

## 5. WST-MTUNet Architecture Assessment

### Implementation Fidelity
Verified directly in [model.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/models/wst_mtunet/model.py):
- **Shared-weight Siamese encoder:** Single `self.temporal_encoder` called on `x_pre` and `x_post` (`9` ch each) → `TemporalFusionBlock("concat_diff")` (`[F_pre, F_post, F_post − F_pre]`). **Verified.**
- **Separate 5-channel terrain encoder:** `self.terrain_encoder` (`elevation, slope, aspect_sin, aspect_cos, relative_elevation`). `aspect_sin`/`aspect_cos` kept raw in `[-1, 1]`. **Verified.**
- **FiLM terrain conditioning:** Zero-initialized `1×1` conv yielding exact identity `γ = 1.0, β = 0.0` at init across all 5 levels. **Verified.**
- **Watershed context module:** Rejects floating-point IDs, exact nearest-neighbor integer index gather (no bilinear interpolation), masked per-basin mean pooling & broadcast, zero fallback for empty basins. **Verified.**
- **Binary output:** `UNetDecoder` + `1×1` conv → `[B, 1, 512, 512]` logits/sigmoid; no unauthorized extra task heads. **Verified.**

### Deep Diagnostics on WST-MTUNet Mechanisms
1. **FiLM behavior:** Actively moved away from identity during training across all 3 seeds, with strongest modulation at the bottleneck (`L4`):
   - `S42 @ ep 20`: `mean_all g=0.9886, b=+0.0054` | `L4 g=1.0398, b=+0.1106`
   - `S123 @ ep 30`: `mean_all g=1.0077, b=−0.0680` | `L4 g=1.0660, b=−0.1839`
   - `S2024 @ ep 22`: `mean_all g=1.0108, b=−0.0558` | `L4 g=0.9947, b=−0.0935`
   - *Limitation:* Only channel-averaged `mean(γ)` and `mean(β)` were logged; per-channel variance (`std(γ)`, `std(β)`) is not recorded, so channel-level cancellations are invisible (**Observation O-01**).
2. **First-step gradient (`96/126 → 126/126`):** Expected mathematical consequence of exact identity initialization (`film_proj.weight = 0, bias = 0`). On step 0, `∂L/∂f_terrain = 0`, so the 30 parameter tensors inside `terrain_encoder` receive zero gradient; once `film_proj` steps off zero, all `126/126` tensors receive finite nonzero gradients on step 1+. **Healthy, not a bug** (**Observation O-02**).
3. **HydroBASINS L12 basin diversity (real raster audit):**
   - `train (n=293)`: `min=1, med=4.0, mean=4.43, max=9` basins/patch (`0` empty, `1` single-basin = `0.3%`, `98.7%` valid land).
   - `val (n=63)`: `min=2, med=4.0, mean=4.29, max=9` basins/patch (`0` empty, `0` single-basin, `99.9%` valid).
   - `test (n=66)`: `min=2, med=4.0, mean=4.21, max=9` basins/patch (`0` empty, `0` single-basin, `100.0%` valid).
   - **Good news:** `WatershedContextModule` does **not** degenerate to global average pooling!
   - **Caveat:** Pooling occurs strictly **within** each `512×512` patch, so edge-intersecting basins represent truncated sub-basins rather than true full catchments (**Observation O-03**).
4. **MPS `index_add_` numerical nondeterminism:** Confirmed `state_dict_max_abs_diff = 0.0` and deterministic CPU forward `max_abs_diff = 0.0` for all 3 seeds; MPS forward diff is `1.132e-06` (`S42`), `2.295e-06` (`S123`), `1.341e-06` (`S2024`) from atomic GPU float32 summation order. Negligible for metrics and transparently documented (**Observation O-04**).
5. **Why WST Seed 123 lagged Seeds 42 & 2024:** Seed 123 hit `min train_loss = 0.2123`, selected its checkpoint late (`ep 30` vs `pAP` peak at `ep 9`), and suffered large event-level drops relative to the `S42/S2024` mean:
   - `04800581` (`14k` px): `S42=0.9672`, `S2024=0.9647` vs **`S123=0.3524` (`Δ = −0.6136`)**
   - `4a56d03d` (`4k` px): `S42=0.5430`, `S2024=0.6742` vs **`S123=0.2841` (`Δ = −0.3245`)**
   - `66a920e0` (`676k` px): `S42=0.9537`, `S2024=0.9591` vs **`S123=0.7072` (`Δ = −0.2491`)**
   - `cbfc4f91` (`905k` px): `S42=0.8496`, `S2024=0.8487` vs **`S123=0.7177` (`Δ = −0.1314`)**
   - `7f958422` (`317k` px): `S42=0.6575`, `S2024=0.5716` vs **`S123=0.5172` (`Δ = −0.0973`)**
   - Consistent with **over-parameterized memorization + late checkpoint selection under a noisy rolling composite**, though a controlled check of `S123` `best_pooled (ep 9)` vs `best_composite (ep 30)` is needed to confirm causally (do NOT tune on test!).
6. **Per-event gains vs. losses (WST vs. Siamese, 3-seed mean):**
   - WST's largest `PR-AUC` gains include **two tiny events**: `4be10850` (`145` px: `+0.3082` AP!) and `29413474` (`518` px: `+0.1325` AP!), plus `cbfc4f91` (`905k` px: `+0.0447` AP).
   - WST's largest `PR-AUC` losses are `04800581` (`14k` px: **`−0.1504` AP**, driven by `S123`!) and `4a56d03d` (`4k` px: **`−0.1027` AP**).
   - On the `N0400`-affected event (`7f958422`, `317k` px), **Siamese slightly outperformed WST** (`AP 0.5880 ± 0.1569` vs `0.5821 ± 0.0707`; `Dice 0.1514` vs `0.0970`).

**Strict causal caution:** Controlled ablation evidence does **not** yet exist to attribute WST-MTUNet's gains specifically to terrain FiLM or watershed pooling rather than its **`1.73×` larger parameter count** (`15.37M` vs `8.90M`) or lucky initialization on `S42`/`S2024`.

---

## 6. Statistical Reliability

The existing reports show **unpaired** event-level bootstrap 95% CIs (all overlapping heavily across the three models). Because all three models are evaluated on the **exact same 20 test events**, **paired event-level tests** are statistically appropriate. Computed read-only from `three_model_per_event_comparison.csv` (3-seed mean per event, 20 events, `10,000` paired bootstrap draws, two-sided Wilcoxon signed-rank via `200,000` sign-flip permutations):

| Comparison | Metric | `Δmean` | `Δmedian` | Paired Boot 95% CI | Wilcoxon `W` | Two-Sided `p` | Holm-Adj `p` (×3) | W / L / T |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **WST − Siamese** | Dice | `+0.0317` | `+0.0179` | `[+0.0080, +0.0557]` | `25.0` | **`0.0132`** | `0.0396` | `14 / 3 / 3` |
| **WST − Siamese** | IoU | `+0.0369` | `+0.0288` | `[+0.0127, +0.0623]` | `22.0` | **`0.0081`** | `0.0243` | `13 / 4 / 3` |
| **WST − Siamese** | **PR-AUC** | **`+0.0172`** | **`+0.0076`** | **`[-0.0175, +0.0577]`** | `72.0` | **`0.2307`** | `0.2307` | `12 / 8 / 0` |
| **WST − Siamese** | Precision | `+0.0247` | `+0.0004` | `[-0.0097, +0.0689]` | `61.0` | `0.4863` | — | `10 / 7 / 3` |
| **WST − Siamese** | Recall | `+0.0313` | `+0.0300` | `[+0.0028, +0.0610]` | `38.0` | `0.0716` | — | `12 / 5 / 3` |
| **WST − MTU-Net** | Dice | `+0.0979` | `+0.0360` | `[+0.0137, +0.1998]` | `18.0` | **`0.0037`** | `0.0111` | `14 / 3 / 3` |
| **WST − MTU-Net** | IoU | `+0.0842` | `+0.0226` | `[+0.0082, +0.1746]` | `23.0` | **`0.0094`** | `0.0243` | `14 / 3 / 3` |
| **WST − MTU-Net** | PR-AUC | `+0.1018` | `+0.0424` | `[+0.0262, +0.1900]` | `34.0` | **`0.0061`** | `0.0183` | `15 / 4 / 1` |
| **Siamese − MTU-Net** | Dice | `+0.0662` | `+0.0195` | `[-0.0308, +0.1804]` | `40.0` | `0.1591` | `0.1591` | `11 / 5 / 4` |
| **Siamese − MTU-Net** | PR-AUC | `+0.0846` | `+0.0218` | `[+0.0101, +0.1791]` | `50.0` | **`0.0388`** | `0.0776` | `15 / 5 / 0` |

### Statistical Interpretation
- **Against MTU-Net:** WST-MTUNet's improvement is statistically supported across **Dice, IoU, and PR-AUC** (all Holm-adjusted `p ≤ 0.0243`, `14–15` wins out of 20).
- **Against Siamese U-Net:** The evidence is **mixed**:
  - Threshold-dependent **`Dice` (`p=0.0132`) and `IoU` (`p=0.0081`)** favor WST-MTUNet consistently (`13–14` wins vs `3–4` losses).
  - Threshold-free **`PR-AUC` (`p=0.2307`, median `Δ=+0.0076`) is NOT statistically significant** (`12` wins vs `8` losses). That means we cannot yet reject the null that WST and Siamese rank burned vs. unburned pixels equally well across the 20 test events!
- **Three seeds are minimal** for a high-variance architecture (`WST pooled PR-AUC std = 0.0956`). With only `3` seeds and `20` test events, statistical power against moderate effect sizes (`~0.02–0.04`) is low, and per-event seed variance is hidden when averaging across seeds prior to testing. Ideally, **5 seeds** are recommended for the final paper.

---

## 7. Dataset and Generalization Limitations

Verified that all completed reports properly acknowledge the California-only scope and missing cloud/shadow QA masks, **and** identified additional limitations that must appear explicitly in any paper:

1. **Geographic scope:** CaBuAr covers California wildfires only (`20` held-out test events). **Zero evidence** exists for generalization to Indian forests (e.g., Similipal) or other biomes.
2. **Static post-fire DEM across multi-year fires:** Fire acquisitions span `2018–2022` (pre: `2018:1, 2019:237, 2020:161, 2021:23`; post: `2019:2, 2020:236, 2021:161, 2022:23`), while terrain uses static `COPERNICUS/DEM/GLO30_2024_1` (30 m native resampled to 20 m). Although gross elevation/slope change little from wildfire, using a 2024 release for 2019–2021 fires should be disclosed.
3. **Missing cloud/shadow/SCL QA bands:** Upstream CaBuAr HDF5 files provide no cloud/shadow masks; hazy or shadowed pixels enter training and evaluation unmasked.
4. **Burned-area ≠ burn severity or ecological recovery:** All three models output binary burned-area segmentation only. Spectral indices (`NDVI`, `NBR`, `dNBR`) are biophysical indicators, not independent ground-truth severity labels. Post-fire vegetation recovery has not been validated in this benchmark.
5. **Fixed-grid background tile reuse** (flagged in V2.9 Stage 1) and **`N0400` residual difficulty** (`7f958422` still achieves only `0.097–0.151` Dice across all three models even after harmonization).
6. **Extreme test-event size skew:** `1` event = `52.89%` of burned pixels; `14/20` events have `< 10k` burned pixels (`3/20 < 1k`).

---

## 8. Research Novelty Assessment

WST-MTUNet combines well-known building blocks (Siamese U-Net, FiLM conditioning, masked regional pooling over HydroBASINS L12 polygons). **Combining existing components does NOT by itself establish publishable novelty.** To become a defensible IEEE conference/journal contribution, the paper must demonstrate:
1. **Domain-grounded inductive bias:** Why exact categorical integer watershed pooling (never normalized, never interpolated) + vector-aware D4 aspect rotation genuinely outperforms generic multi-modal concatenation or extra U-Net channels.
2. **Controlled ablation proof** isolating *every* added component (especially against a **capacity-matched Siamese U-Net** and **FiLM without watershed**).
3. **Literature positioning** against recent multi-temporal burned-area baselines (e.g., Siamese ChangeFormer/BIT, Swin/SegFormer, Prithvi/Clay geospatial foundation models, and terrain-conditioned wildfire segmentation papers).
4. **Honest naming:** Clarify why the model is named `WST-MTUNet` despite having a **single binary burned-area head** on CaBuAr (the multi-task scar-age head only applies to `burn2scar`, not here — reviewers *will* question "MT" if unexplained!).

---

## 9. Critical Issues Requiring Attention

### Critical (0)
*None found.* No leakage, split contamination, normalization mismatch, or locked-test tuning was detected.

### Major (5)
- **MAJ-01 — No controlled ablation or capacity-matched baseline:** `WST-MTUNet` (`15.37M`) has `1.73×` Siamese (`8.90M`) and `1.96×` MTU-Net (`7.85M`) parameters. Cannot attribute gains to terrain FiLM or watershed context.
- **MAJ-02 — Threshold-free `PR-AUC` gain vs. Siamese U-Net is NOT statistically significant:** `Δmean = +0.0172`, `paired 95% CI = [-0.0175, +0.0577]`, Wilcoxon `p = 0.2307` (`12/8/0`). Cannot claim WST-MTUNet definitively beats Siamese U-Net in ranking quality.
- **MAJ-03 — Substantial overfitting & Seed 123 instability in WST-MTUNet:** Final `va−tr` gap `+0.2696` to `+0.3014` (`2.1×` MTU-Net); `S123` dropped `−0.097` to `−0.614` AP across 6 events vs `S42/S2024`; `best_pooled` occurred at `ep 9–11` while rolling composite selected `ep 22–30`.
- **MAJ-04 — Extreme test burned-pixel skew:** `ee31cbad` alone holds `52.89%` of test burned pixels (top 4 = `97.99%`); `14/20` events have `< 10,000` positive px. Pooled metrics must always be paired with event-macro and leave-largest-out analyses.
- **MAJ-05 — Missing paired statistical tests & naming ambiguity:** Existing reports present only unpaired CIs (all overlapping); furthermore, `"MT"` (`Multi-Task`) in `WST-MTUNet` is misleading on CaBuAr where only binary burned-area supervision exists.

### Minor (5)
- **MIN-01 — Directory layout inconsistency:** `mtu_net_harmonized_v1_report.md` lives at `mtu_net_harmonized_v1/` root rather than `reports/` (unlike Siamese & WST).
- **MIN-02 — Ensemble vs. mean single-seed PR-AUC in comparison figure:** `three_model_pr_curves_overlay.png` plots 3-seed averaged probability ensemble APs (`0.7235 / 0.8378 / 0.8765`), whereas tables report mean single-seed APs (`0.6734 / 0.7624 / 0.8047`).
- **MIN-03 — Missing `"test_prevalence"` key in MTU-Net JSON:** `mtu_net_harmonized_v1/metrics/test_metrics_per_seed.json` omits `"test_prevalence"` (present in Siamese & WST; actual prevalence verified identical at `0.249546`).
- **MIN-04 — `dataset_mode="floga"` label in `mtu_net_experiment_config.json`:** Code convention for 18-ch binary mode, potentially confusing to readers on a CaBuAr experiment.
- **MIN-05 — `float16` probability storage inside `.npz` archives:** Causes negligible `≤ 0.0001` rounding drift vs. `float32` JSON metrics; should be explicitly documented.

### Observations (4)
- **OBS-01:** FiLM logging tracks only `mean(γ)`/`mean(β)` across channels (`L4` shifts clearly: `b = −0.184` to `+0.111`); add per-channel `std(γ)`/`std(β)` in future ablations.
- **OBS-02:** `96/126 → 126/126` nonzero gradients between step 0 and step 1 is mathematically expected from identity-initialized FiLM (`weight=0, bias=0`).
- **OBS-03:** HydroBASINS L12 yields `median 4.0` basins/patch (`0` empty in val/test, `0` single-basin in val/test), confirming the pooling module is active — though patch-edge basins are truncated sub-basins.
- **OBS-04:** `index_add_` atomic float32 reduction on MPS causes `1.1–2.3e-6` reload diff; `state_dict` and deterministic CPU forward are bit-exact `0.0`.

---

## 10. Recommended Ablation Experiments (Priority Order)

Run under the **exact same locked `cabuar_harmonized_v1` protocol**, ideally with **5 seeds** (or 3 seeds initially for screening):

1. **A1 — Capacity-Matched Siamese U-Net (~15M params):** Increase Siamese `base_filters` (or add a lightweight conv stage) to match WST-MTUNet's `15.37M` params *without* terrain/watershed. Directly rules out pure parameter-count advantage (**MAJ-01**).
2. **A2 — Siamese + Terrain FiLM (NO Watershed):** Isolate the contribution of the 5-channel terrain encoder & FiLM conditioning (`TriContextFusion` without `F_ws_ctx`).
3. **A3 — Siamese + Watershed Context (NO Terrain FiLM):** Isolate the contribution of HydroBASINS L12 pooling & broadcasting.
4. **A4 — Naive Early-Fusion Concatenation (`9+9+5 = 23`-ch Siamese/MTU):** Test whether FiLM conditioning outperforms simply stacking terrain channels onto imagery.
5. **A5 — Regularization / Calibration Check (WST-MTUNet):** Stronger regularization (`weight_decay` / `Dropout2d` / label smoothing or temperature scaling on val) to shrink the `+0.28` overfitting gap and stabilize `S123` and `S2024` (`τ*=0.80`).
6. **A6 — Vector-Aware vs. Naive D4 Aspect Augmentation (small targeted run):** Quantify the exact value of Stage 4 vector-consistent aspect rotation on WST-MTUNet.

---

## 11. Recommended Next Research Steps

1. Run **A1–A4** first (these four ablations answer every core IEEE reviewer question about WST-MTUNet).
2. Add **paired Wilcoxon signed-rank + paired bootstrap CI + leave-largest-event-out** tables to all future comparison reports.
3. Expand from **3 to 5 seeds** for the final headline comparison (Siamese vs. A1 vs. WST-MTUNet) to shrink `±0.096` uncertainty.
4. Log per-channel FiLM `std(γ)/std(β)` and check temperature scaling on validation only.
5. Conduct an explicit **literature benchmark comparison** against at least 1–2 modern external architectures (e.g., SegFormer / Swin-UNet / BIT or ChangeFormer) on the identical CaBuAr split.
6. Perform **out-of-domain inference evaluation** (clearly separated from CaBuAr test claims — e.g., Similipal Odisha qualitative/reference assessment without claiming supervised generalization unless independent Indian labels exist).
7. Clean up minor provenance items (consistent `reports/` folder, `"test_prevalence"` key, explicit ensemble-vs-mean caption).

---

## 12. Publication Readiness Assessment — Final Verdict

| Question | Conservative Senior-Researcher Verdict |
|---|---|
| **Are the three-model results technically trustworthy?** | **YES.** Zero Critical issues; bit-identical splits/norms, clean locked-test isolation, exact checkpoint-JSON parity, and transparent reload verification. |
| **Is WST-MTUNet genuinely the best-performing model on this benchmark?** | **YES on point estimates and nominally on paired Dice/IoU** (`+0.032` Dice `p=0.0132`, `+0.037` IoU `p=0.0081` vs Siamese; `+0.098` Dice `p=0.0037`, `+0.102` AP `p=0.0061` vs MTU-Net) — **with the caveat** that paired `PR-AUC` vs Siamese is **not significant** (`p=0.2307`), seed variance is high, and causal attribution to terrain/watershed is **unproven**. |
| **Are the improvements statistically convincing?** | **NO for WST vs. Siamese on `PR-AUC`**; **moderately convincing** for WST vs. MTU-Net (`p ≤ 0.01`) and for WST vs. Siamese on thresholded `Dice`/`IoU` (`p ≤ 0.013`, Holm `≤ 0.040`). More seeds (5) and ablations are needed for strong claims. |
| **Is the current work ready for an IEEE conference submission?** | **NO — Not yet.** An IEEE IGARSS / JSTARS / TGRS reviewer will immediately request (1) component ablations & capacity-matched control, (2) explanation/mitigation of WST Seed 123 & overfitting gap, (3) non-significant `PR-AUC` nuance, and (4) at least one external SOTA baseline comparison. |
| **What must be completed before submission?** | Complete ablations **A1–A4** (+ preferably **A5**), run **5 seeds** on final models, add **1–2 external baselines**, report **paired tests + leave-largest-out + ensemble vs. mean clearly**, clarify `"MT"` naming, and state all California/DEM/cloud/severity limitations prominently. |
