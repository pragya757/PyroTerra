# PyroTerra V2.9 — A5-Lite (`WSTMTUNetV2`) Preflight & Implementation Report

> **Status:** Implementation, unit tests, regression tests, MPS smoke benchmark, and reference hash checks are **COMPLETE**. **NO model training has been launched.**
> **Strict Preservation:** Original A5 (`wst_mtunet_harmonized_v1`), A1–A6 experiments, V2.4 baselines, `blocks.py`, split manifests, and normalization configs were **NOT** modified. The locked `66`-sample test set was **NOT** accessed (`test_set_accessed: false`). Nothing was pushed to GitHub.

---

## 1. Standalone Files Created
- Model: [wst_mtunet_v2_lite.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/models/ablations/wst_mtunet_v2_lite.py)
- Unit tests: [test_v29_ablation_a5_lite.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/tests/test_v29_ablation_a5_lite.py)
- Training runner: [v29_ablation_a5_lite_runner.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/training/v29_ablation_a5_lite_runner.py) (outputs strictly under `wildfire_v2/results/v29_model_training/ablations/A5_lite_wst_mtunet_v2/`)

---

## 2. Exact Architecture Changes vs. Original A5 (`WSTMTUNet`)

| Component | Original A5 (`WSTMTUNet`) | **A5-Lite (`WSTMTUNetV2`)** | Diagnostic Problem Addressed |
|---|---|---|---|
| **Temporal encoder** | Shared `UNetEncoder(9, bf=32)` (`[32, 64, 128, 256, 512]`, `Dropout2d(0.2)`) | **Unchanged** | Preserves primary Siamese backbone |
| **Temporal fusion** | `TemporalFusionBlock("concat_diff")` × 5 | **Unchanged** | Exact comparability to A1–A6 |
| **Terrain encoder** | `UNetEncoder(5, bf=32)` (`[32, 64, 128, 256, 512]`, `4,714,784` params) | **Compact `UNetEncoder(5, bf=16)`** (`[16, 32, 64, 128, 256]`, **`1,180,048` params**, **`-75.0%`**) | Reduces `42.1%` non-spectral capacity share |
| **FiLM conditioning** | Unbounded `γ = 1 + Δγ`, `β = b` (`700,352` params); `γ` hit `[-30.0, +52.9]` | **Bounded `BoundedTerrainFiLMBlock(α=0.5)`** (`351,168` params): `γ = 1 + 0.5·tanh(Δγ) ∈ [0.5, 1.5]`, `β = 0.5·tanh(b) ∈ [-0.5, 0.5]`, zero-init exact identity (`γ=1, β=0`) | Prevents gain explosion & destructive sign flips |
| **Watershed pooling input** | Pools **FiLM-distorted `f_film`** | Pools **clean temporal `f_temp`** (reuses `WatershedContextModule` verbatim; `int64` categorical IDs, float rejected, exact integer gather) | Eliminates FiLM→watershed feedback loop |
| **Watershed fusion** | `TriContextFusion([f_temp, f_film, f_ws])` (`1,049,536` params, `33%` uniform weights) | **Residual gated `ResidualGatedWatershedFusion`** (`351,173` params): `f_fused = f_film + σ(g_ws) · ws_proj(f_ws)` with `g_ws = -2.2` (`σ(-2.2) ≈ 0.0998`); `ws_proj(0) = 0` bit-exact via `bias=False` Conv1×1 → GroupNorm(8) → ReLU | Keeps temporal/FiLM primary; bounds watershed in `(0, 1)`; zero-step gradient flow |
| **Decoder & head** | `UNetDecoder(bf=32)` + `Conv2d(32, 1, 1)` (binary burn only) | **Unchanged** (no severity or recovery heads) | Fair comparison with A1–A6 |

### FiLM Mathematical Formulation & Bounds
```
delta_gamma, raw_beta = Conv1x1(C_ter -> 2 * C_temp, bias=True)(f_terrain)   # weight=0, bias=0 at init
gamma = 1.0 + 0.5 * tanh(delta_gamma)                                       # strictly in [0.5, 1.5]
beta  = 0.5 * tanh(raw_beta)                                                # strictly in [-0.5, 0.5]
f_film = gamma * f_temp + beta                                              # f_film == f_temp bit-exact at init
```

### Watershed Pooling & Residual Gate Formulation
```
f_ws = WatershedContextModule(f_temp, watershed_ids_int64, watershed_valid_mask_uint8)
g_ws = sigmoid(ws_gate_logit)                                               # init: logit=-2.2 -> g_ws≈0.09975
f_fused = f_film + g_ws * ReLU(GroupNorm(Conv1x1(C -> C, bias=False)(f_ws)))
```
- When a patch has zero valid watershed pixels (`f_ws = 0`), `Conv(bias=False) -> GroupNorm -> ReLU` outputs exact `0`, so `f_fused = f_film` seamlessly with zero NaNs.
- Because `g_ws ≈ 0.10` (not `0.0`), gradients flow immediately on **step 0** through both `ws_gate_logit` and `ws_proj` (verified by `test_02`).

---

## 3. Parameter Count Comparison (A1–A6 vs. A5-Lite)

| Model | Total / Trainable Params | Δ vs. A1 (`8.90M`) | Δ vs. A5 (`15.37M`) | Non-Spectral Share |
|---|---:|---:|---:|---:|
| **A1: Siamese U-Net** | `8,900,865` | `0` | `-6,464,672` | `0.0%` |
| **A2: Siamese + Terrain Concat** | `9,256,993` | `+356,128` | `-6,108,544` | `3.8%` |
| **A4: Siamese + Watershed Only** | `9,601,217` | `+700,352` | `-5,764,320` | `7.3%` |
| **A5-Lite (`WSTMTUNetV2`)** | **`10,783,254`** | **`+1,882,389` (`+21.1%`)** | **`-4,582,283` (`-29.8%`)** | **`17.5%`** |
| **A3: Siamese + Terrain FiLM** | `14,316,001` | `+5,415,136` | `-1,049,536` | `37.8%` |
| **A6: Capacity-Matched Siamese** | `14,518,513` | `+5,617,648` | `-847,024` | `0.0%` |
| **A5: Full WST-MTUNet** | `15,365,537` | `+6,464,672` | `0` | `42.1%` |

**Submodule breakdown (A5 vs. A5-Lite):**
- `temporal_encoder`: `4,715,936` → `4,715,936` (`unchanged`)
- `terrain_encoder`: `4,714,784` → **`1,180,048`** (`-3,534,736`, **`-75.0%`**)
- `temp_fusions`: `1,049,536` → `1,049,536` (`unchanged`)
- `film_blocks`: `700,352` → **`351,168`** (`-349,184`, **`-49.9%`**)
- `watershed_pool`: `0` → `0` (`parameter-free`)
- `tri_fusions` / `ws_fusions`: `1,049,536` → **`351,173`** (`-698,363`, **`-66.5%`**; includes 5 scalar gate logits)
- `decoder` + `burn_head`: `3,135,393` → `3,135,393` (`unchanged`)

---

## 4. Test & Verification Results (`56/56` PASSED)

| Suite | Result | Details |
|---|---|---|
| **`test_v29_ablation_a5_lite.py` (CPU + MPS)** | **`12/12` OK** (`2.799s`) | Shapes/odd dims, CPU+MPS fwd/bwd finite grads (gate & `ws_proj` active step 0; all params active step 1), FiLM strict clamp `[0.5, 1.5]` / `[-0.5, 0.5]`, exact identity init, `watershed_pool` receives `f_temp` (not `f_film`), float/double ID rejection, empty/invalid mask zero fallback, gate init `0.09975` & basin sensitivity, mismatch guards, param reduction, CaBuAr `val` adapter (`63` samples) + D4 guard, checkpoint reload parity `0.0` + no `"test"` ref + independence from A1–A6 |
| **`test_v24_siamese_unet.py`** | **`4/4` OK** | Unchanged baseline verified |
| **`test_v29_ablation_a2.py`** | **`5/5` OK** | Unchanged A2 verified |
| **`test_v29_ablation_a3.py`** | **`5/5` OK** | Unchanged A3 verified |
| **`test_v29_ablation_a4.py`** | **`8/8` OK** | Unchanged A4 verified |
| **`test_v29_ablation_a6.py`** | **`9/9` OK** | Unchanged A6 verified |
| **`test_v29_stage4_vector_d4.py`** | **`5/5` OK** | Vector-aware D4 & protected hashes verified |
| **`test_cabuar_harmonized_v1.py`** | **`8/8` OK** (`1.379s`) | Run from repo parent dir; all harmonized v1 checks passed |

### Reference Integrity Checks (ALL Unchanged)
- `A1_siamese_unet_baseline`: **`55/55` files + GeoTIFF Merkle verified unchanged**
- `A2_siamese_terrain_concat`: **`42/42` files verified unchanged**
- `A3_siamese_terrain_film`: **`42/42` files verified unchanged**
- `A4_siamese_watershed_context`: **`41/41` files verified unchanged**
- `A5_wst_mtunet_complete`: **`57/57` files + GeoTIFF Merkle verified unchanged**
- `A6_siamese_capacity_matched`: **`42/42` files verified unchanged**
- `Protected_V21_V27`: **`12/12` unchanged**

---

## 5. MPS Smoke Test, Memory & Training Duration Estimates

Real `512 × 512`, `batch_size = 2` `cabuar_harmonized_v1` (`293 train / 63 val`, vector-aware D4, `AdamW(lr=1e-4, wd=1e-4)`, `masked_bce_soft_dice`, 2 warmup + 10 timed train / 5 timed val steps):
- **Train step:** **`0.861 s/step`** (range `0.850–0.882 s`)
- **Val step:** **`0.307 s/step`** (range `0.304–0.309 s`)
- **Sanity values:** finite losses `[1.4419, 1.3796, 1.3574, 1.3668, 1.2758]`, finite grad norms `[4.7736, 3.1006, 2.5210, 2.5669, 3.9961]`
- **MPS memory:** **`230.8 MiB`** current allocated, **`5,422.9 MiB` (~`5.30 GiB`)** peak driver allocated *(expected sustained training peak ~`6.5–8.0 GiB`, below A5's `9.54 GiB`)*
- **Epoch time estimate:** `138.4 s` (`2.31 min/epoch`) burst across `147 train + 32 val` steps (+ `2.0 s` metrics overhead)
- **Estimated 3-seed training duration (`42 → 123 → 2024`):**
  - Burst (`35 ep/seed = 105 ep` to `50 ep/seed = 150 ep`): **`242–346 min` (`4.0–5.8 hr`)**
  - Sustained MacBook Air M4 thermal (`~1.25×` factor, matching A5/A6 actuals): **`~303–432 min` (`~5.0–7.2 hr`)**

---

## 6. Frozen Experimental Fairness Checklist
- Cohort: `cabuar_harmonized_v1` (`293 train / 63 val`; `66` locked test **untouched**).
- Normalization: train-only spectral & terrain JSONs; `HYBAS_ID` never normalized.
- Augmentation: train-only Stage 4 vector-aware D4 (`aspect_sin/cos` rotated; `watershed_ids` lossless).
- Optimization: `AdamW(lr=1e-4, wd=1e-4)`, `batch=2`, `max_epochs=50`, `ReduceLROnPlateau(factor=0.5, patience=6, min_lr=1e-6)`, early stopping `patience=15, min_delta=1e-4, warmup=10`, 3-epoch rolling composite checkpointing, val-only threshold calibration `[0.10, 0.90]` step `0.05`.
- Seeds: `42 → 123 → 2024` sequentially on MPS.
- Logging: per-epoch `loss_gap_val_minus_train`, FiLM `γ/β` mean & std (`L0..L4` mean and `L4`), learned `ws_gate_l0..l4`, grad norms, LR history, and peak MPS memory.

---

## 7. Remaining Technical & Scientific Risks
1. **Compound change attribution:** A5-Lite bundles four diagnostic-driven fixes (`bounded FiLM`, `watershed_pool(f_temp)`, `residual gate`, `terrain bf=16`) into one candidate; if it outperforms A5, we will know the package works, not which individual sub-fix drove the largest gain.
2. **Capacity gap vs. A3/A5/A6:** At `10.78M`, A5-Lite sits between A1 (`8.90M`) and A6 (`14.52M`). Compare carefully against **A1, A3, A5, and A6** (never claim capacity-free causality from one run).
3. **MPS `index_add_` atomic reduction:** Like A4 and A5, MPS forward reload parity can show `~1e-6` float32 variance; CPU deterministic reload parity is verified bit-exact (`0.0`).
4. **High-elevation steep terrain saturation:** Bounding `γ ∈ [0.5, 1.5]` could slightly cap extreme modulation needed on rare outlier events (e.g., `c90b185b`, `elev_z=+2.74`).
5. **Validation sample concentration:** Remember `abf18d65` alone holds `51.5%` of validation burned pixels (`top 3 = 73.7%`); evaluate both pooled **and** macro-observable event metrics + paired 34-event bootstrap CIs after training.

---

**STOPPED as requested.** Awaiting your explicit approval before launching A5-Lite three-seed training (`42 → 123 → 2024`).
