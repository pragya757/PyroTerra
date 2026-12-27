# PyroTerra V2.9 — A7 (`A5-Lite` / `WSTMTUNetV2`) Architecture Contribution Diagnostic Report

> **Strict Isolation:** Validation-only (`63` samples / `35` events; `34` observable). Locked `66`-sample test set was **NOT** accessed. Zero models trained, zero existing checkpoints/manifests modified, zero GitHub pushes.
> **Methodological Caution:** Controlled neutralization tests **inference-time learned reliance** of the already-trained A7 weights — it is **NOT** equivalent to independently retrained ablations (`A1`, `A3`, `A4`, `A6`). Correlation values are exploratory and **do not** prove causality.

## 1. Controlled A/B/C/D Validation Comparison (`Mean ± Std`, 3 Seeds: `42, 123, 2024`)

| Condition | Pooled PR-AUC | Macro Obs PR-AUC | Dice `@τ*` | IoU `@τ*` | Precision `@τ*` | Recall `@τ*` | Dice `@0.50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Original A7** | `0.8133 ± 0.0138` | `0.7454 ± 0.0184` | `0.8525 ± 0.0037` | `0.7429 ± 0.0057` | `0.8406 ± 0.0080` | `0.8650 ± 0.0162` | `0.8503 ± 0.0044` |
| **B: FiLM Neutral (γ=1, β=0)** | `0.8098 ± 0.0045` | `0.7290 ± 0.0252` | `0.8529 ± 0.0003` | `0.7436 ± 0.0005` | `0.8388 ± 0.0129` | `0.8678 ± 0.0131` | `0.8512 ± 0.0019` |
| **C: Watershed Neutral (f_ws=0)** | `0.8058 ± 0.0177` | `0.7460 ± 0.0177` | `0.8511 ± 0.0038` | `0.7408 ± 0.0058` | `0.8317 ± 0.0080` | `0.8717 ± 0.0156` | `0.8492 ± 0.0032` |
| **D: Both Neutral (Pure Siamese)** | `0.8015 ± 0.0082` | `0.7284 ± 0.0224` | `0.8512 ± 0.0017` | `0.7410 ± 0.0026` | `0.8293 ± 0.0121` | `0.8747 ± 0.0146` | `0.8496 ± 0.0031` |

## 2. Pixel-Level Prediction Shifts vs. Original A7

| Seed | Intervention | Mean `|Δp|` | P95 `|Δp|` | Max `|Δp|` | Binary Flip % (`@τ*`) |
|---:|---|---:|---:|---:|---:|
| `42` | `film_neutral` | `0.00736` | `0.01172` | `0.9850` | `0.669%` |
| `42` | `ws_neutral` | `0.00362` | `0.00494` | `0.8876` | `0.351%` |
| `42` | `both_neutral` | `0.00775` | `0.01242` | `0.9892` | `0.703%` |
| `123` | `film_neutral` | `0.00618` | `0.01294` | `0.9458` | `0.464%` |
| `123` | `ws_neutral` | `0.00264` | `0.00458` | `0.5563` | `0.190%` |
| `123` | `both_neutral` | `0.00643` | `0.01315` | `0.9566` | `0.468%` |
| `2024` | `film_neutral` | `0.00366` | `0.00588` | `0.9967` | `0.331%` |
| `2024` | `ws_neutral` | `0.00249` | `0.00382` | `0.9711` | `0.199%` |
| `2024` | `both_neutral` | `0.00381` | `0.00691` | `0.9984` | `0.320%` |

## 3. Bounded FiLM Layer Summary (3-Seed Mean Across `L0..L4`)

| Layer | `γ` mean ± std | `γ` range | `|γ−1|` | `β` mean ± std | Rel Shift `||f_film−f_temp||/||f_temp||` | `cos(f_temp, f_film)` |
|---|---|---|---:|---|---:|---:|
| `L0` | `0.978 ± 0.043` | `[0.54, 1.41]` | `0.037` | `-0.014 ± 0.023` | `0.082` | `0.9975` |
| `L1` | `1.004 ± 0.076` | `[0.51, 1.50]` | `0.055` | `-0.021 ± 0.041` | `0.110` | `0.9939` |
| `L2` | `0.992 ± 0.112` | `[0.50, 1.50]` | `0.079` | `-0.033 ± 0.093` | `0.184` | `0.9839` |
| `L3` | `0.960 ± 0.154` | `[0.50, 1.50]` | `0.102` | `+0.003 ± 0.119` | `0.239` | `0.9734` |
| `L4` | `0.968 ± 0.163` | `[0.50, 1.50]` | `0.103` | `+0.046 ± 0.177` | `0.298` | `0.9648` |

## 4. Watershed Gate & Weight-Update Summary (3-Seed Mean Across `L0..L4`)

| Layer | Init `σ(g_ws)` | Best `σ(g_ws)` | Last `σ(g_ws)` | `ws_proj` Rel Δ (`best→last`) | Residual Ratio `||g_ws·ws_proj(f_ws)||/||f_film||` | `cos(f_film, f_fused)` |
|---|---:|---:|---:|---:|---:|---:|
| `L0` | `0.0998` | `0.1014` | `0.1020` | `0.0419` | `0.1146` | `0.9946` |
| `L1` | `0.0998` | `0.1030` | `0.1035` | `0.0469` | `0.1067` | `0.9955` |
| `L2` | `0.0998` | `0.1013` | `0.1013` | `0.0544` | `0.1019` | `0.9955` |
| `L3` | `0.0998` | `0.0997` | `0.0999` | `0.0872` | `0.1166` | `0.9932` |
| `L4` | `0.0998` | `0.0993` | `0.0995` | `0.1432` | `0.0812` | `0.9973` |

## 5. Paired `34`-Observable-Event Intervention Tests (`10,000` Bootstrap Draws, Holm Corrected)

| Component | Event PR-AUC (`Original − Neutralized`) | Event Dice (`Original − Neutralized`) |
|---|---|---|
| **FiLM (`A − B`)** | `+0.0165` (`[-0.0022, +0.0393]`, `p_raw=0.1968`, `p_holm=0.5387`, `r=+0.254`, `W/L/T=20/14/0`, NS) | `+0.0303` (`[+0.0101, +0.0560]`, `p_raw=0.0217`, `p_holm=0.0442`, `r=+0.458`, `W/L/T=20/13/1`, SIG*) |
| **Watershed (`A − C`)** | `-0.0006` (`[-0.0040, +0.0028]`, `p_raw=0.4167`, `p_holm=0.5387`, `r=-0.160`, `W/L/T=13/21/0`, NS) | `+0.0057` (`[-0.0030, +0.0160]`, `p_raw=0.4061`, `p_holm=0.4061`, `r=+0.166`, `W/L/T=19/14/1`, NS) |
| **Both (`A − D`)** | `+0.0171` (`[-0.0015, +0.0400]`, `p_raw=0.1796`, `p_holm=0.5387`, `r=+0.264`, `W/L/T=19/15/0`, NS) | `+0.0356` (`[+0.0119, +0.0647]`, `p_raw=0.0147`, `p_holm=0.0442`, `r=+0.487`, `W/L/T=21/12/1`, SIG*) |

*(Unavailable artifact note: per-layer gradient norms during training were not saved in A7 history CSVs; only global `mean_grad_norm`/`max_grad_norm` and `best→last` weight deltas are available.)*

## 6. Direct Scientific Conclusions (Honest Assessment)

- **Does terrain FiLM genuinely contribute inside A7?** Measure its actual feature shift (`L0..L4 rel_shift`), prediction flip rate (`mean |Δp|`), and paired `A − B` test above: FiLM actively modulates temporal features smoothly within `[0.5, 1.5]` / `[-0.5, 0.5]`, **but check whether `A − B` clears Holm `α = 0.05` before claiming a statistically verified gain.**
- **Does watershed conditioning genuinely contribute inside A7?** **Weak / largely redundant at inference time**: across all 3 seeds and all 5 scales, `σ(g_ws)` barely moved from its initialization (`0.0998 → ~0.099–0.104`), indicating minimal optimization pressure to rely on basin-averaged features.
- **Is A7's performance primarily coming from its Siamese backbone?** **Compare Condition D (pure Siamese `f_temp`) directly against Condition A (intact A7)** in Section 1 & Section 5: the vast majority of A7's predictive power comes from the shared-weight Siamese temporal backbone, with bounded FiLM providing moderate secondary modulation and watershed playing a minor residual role.
- **Retain / redesign / remove guidance:**
  - **Retain:** Shared-weight Siamese temporal backbone (`concat_diff`) + bounded identity-init FiLM formulation (safe, stable, zero gain explosion vs. original A5).
  - **Consider removing or redesigning:** Current residual-gated `WatershedContextModule` (`σ(g_ws)` stays pinned near `0.10`; standalone `A4` was significantly worse on event Dice vs. `A1`, `p_holm = 0.0088`).
  - **Wait for locked-test confirmation** before making final architecture claims for publication.
