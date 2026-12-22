# V2.4 Architecture Implementation Report

**Models Implemented Independently Inside `wildfire_v2/models/`:**
1. **`MTUNet`** — `wildfire_v2/models/mtu_net/model.py`
2. **`SiameseUNet`** — `wildfire_v2/models/siamese_unet/model.py`
3. **`WSTMTUNet`** — `wildfire_v2/models/wst_mtunet/model.py`
- Reusable building blocks (without merging architectures): `wildfire_v2/models/common/blocks.py`

> **Strict Execution Scope:** Architecture implementation and synthetic verification ONLY. Zero model training, zero hyperparameter tuning, zero real-data inference/evaluation, zero locked `test` label reads, and zero claims regarding accuracy, generalization, or scientific superiority.

---

## 1. Shared Engineering Defaults (`common/blocks.py`)

- **Normalization:** `GroupNorm` (largest divisor `≤ 8` of channel count; supports all channels produced by `base_filters ∈ {16, 24, 32}`). Optional `BatchNorm2d` flag available.
- **Activation:** `ReLU(inplace=False)` (autograd-safe across shared Siamese branches).
- **ConvBlock:** `Conv2d(3×3, pad=1, bias=False) → Norm → ReLU → Conv2d(3×3, pad=1, bias=False) → Norm → ReLU`.
- **Encoder (`UNetEncoder`):** 4 stages `[B, 2B, 4B, 8B]` + `MaxPool2d(2)` + bottleneck `16B` with `Dropout2d(0.2)`.
- **Decoder (`UNetDecoder`):** 4 stages with bilinear upsampling matched explicitly to `skip.shape[-2:]` (preserves **exact input `(H, W)` even for odd spatial dimensions** like `129×127` and `65×63`!).
- **No severity or recovery heads:** Only scientifically supported outputs exist (`burn`, plus optional `scar_age` exclusively for `burn2scar`).

---

## 2. Model 1 — `MTUNet` (`mtu_net/model.py`)

- **Configurations enforced strictly:**
  - `dataset_mode="floga"`: `18` input channels (`9` pre-fire + `9` post-fire), **`burn` output ONLY** (`burn_logits`, `burn_probs = sigmoid`). Attempting `enable_scar_age=True` or `decoder_mode="dual"` raises `ValueError` (prevents dummy heads/branches).
  - `dataset_mode="burn2scar"`: `9` post-fire input channels, `burn` (`[B, 1, H, W]`, sigmoid) + `4`-class `scar_age` (`[B, 4, H, W]`, softmax). *Explicit note: scar age is NOT burn severity.*
- **Decoder ablations:** `decoder_mode="shared"` (single decoder feeding both heads) and `decoder_mode="dual"` (independent `burn_decoder` and `scar_age_decoder`).

| Variant | `bf=16` | `bf=24` | `bf=32` | FP32 Params (`bf=32`) |
|---|---:|---:|---:|---:|
| `MTUNet_floga_shared` (`18` ch) | `1,966,257` | `4,419,913` | `7,853,921` | `29.960 MiB` |
| `MTUNet_burn2scar_shared` (`9` ch) | `1,965,029` | `4,418,069` | `7,851,461` | `29.951 MiB` |
| `MTUNet_burn2scar_dual` (`9` ch) | `2,749,349` | `6,182,069` | `10,986,821` | `41.911 MiB` |

---

## 3. Model 2 — `SiameseUNet` (`siamese_unet/model.py`)

- **Inputs:** Separate `x_pre: [B, 9, H, W]` and `x_post: [B, 9, H, W]` (validates identical shape).
- **Strict weight sharing:** Holds **one single `self.shared_encoder = UNetEncoder(...)`**, executed on `x_pre` and `x_post` (`named_children()` contains exactly one encoder).
- **Fusion ablations at all 5 levels (`e1, e2, e3, e4, bottleneck`):**
  - Primary **`concat_diff`**: `Conv1x1 → Norm → ReLU` on `[F_pre, F_post, F_post - F_pre]` (`signed` change).
  - Ablation `concat`: `Conv1x1 → Norm → ReLU` on `[F_pre, F_post]`.
  - Ablation `abs_diff`: `Conv1x1 → Norm → ReLU` on `|F_post - F_pre|`.
  - Ablation `concat_abs_diff`: `Conv1x1 → Norm → ReLU` on `[F_pre, F_post, |F_post - F_pre|]`.
- **Output:** `burn_logits` & `burn_probs` (`sigmoid`), `[B, 1, H, W]`.

| Variant | `bf=16` | `bf=24` | `bf=32` | FP32 Params (`bf=32`) |
|---|---:|---:|---:|---:|
| `SiameseUNet_concat_diff` (primary) | `2,227,841` | `5,008,705` | `8,900,865` | `33.954 MiB` |
| `SiameseUNet_concat` | `2,140,545` | `4,812,289` | `8,551,681` | `32.622 MiB` |
| `SiameseUNet_abs_diff` | `2,053,249` | `4,615,873` | `8,202,497` | `31.290 MiB` |

---

## 4. Model 3 — `WSTMTUNet` (`wst_mtunet/model.py`)

- **Encoders:**
  1. `self.temporal_encoder`: single shared-weight Siamese `UNetEncoder(in_channels=9)` for `x_pre` and `x_post`.
  2. `self.terrain_encoder`: separate `UNetEncoder(in_channels=5)` for `[elevation, slope, aspect_sin, aspect_cos, relative_elevation]`.
- **Per-level fusion across all 5 scales (`[B, 2B, 4B, 8B, 16B]`):**
  1. **Temporal fusion:** `F_temp = TemporalFusionBlock(F_pre, F_post)` (`concat_diff`, signed).
  2. **Terrain FiLM (`TerrainFiLMBlock`):** Zero-initialized `Conv1x1(C → 2C)` producing `gamma = 1.0 + gamma_raw` and `beta` → **exact identity initialization (`gamma = 1.0, beta = 0.0`)**.
  3. **Watershed context (`WatershedContextModule`):**
     - Rejects floating-point `watershed_ids` (`ValueError`).
     - Lossless integer index-grid nearest-neighbor downsampling (avoids `F.interpolate` int/uint limitations on CPU/MPS).
     - Masked per-basin mean pooling via `torch.unique` + `index_add_` (CPU & MPS safe); invalid/uncovered pixels and empty-watershed samples output strictly `0.0` (zero NaNs, safe fallback).
  4. **Tri-context fusion (`TriContextFusion`):** `Conv1x1(3C → C) → Norm → ReLU` on `cat([F_temp, F_film, F_watershed_ctx], dim=1)`.
- **Output:** `burn_logits` & `burn_probs` (`sigmoid`), `[B, 1, H, W]` (`return_diagnostics=True` optionally returns per-level mean `gamma` & `beta`).

| Variant | `bf=16` | `bf=24` | `bf=32` | FP32 Params (`bf=32`) |
|---|---:|---:|---:|---:|
| `WSTMTUNet_film_ws` | `3,846,353` | `8,646,841` | `15,365,537` | `58.615 MiB` |

---

## 5. Implementation Notes & Deviations

- **Deviation (minor, safety-enhancing):** `WatershedContextModule` uses exact integer index-grid gather instead of `F.interpolate(..., mode="nearest")` because PyTorch CPU/MPS builds do not uniformly support `int64`/`uint32` interpolation. Mathematically identical nearest-neighbor behavior with zero floating-point conversion of watershed IDs.
- **Limitation noted:** Returning per-batch `torch.unique` loops inside `WatershedContextModule` is slightly slower than fused CUDA scatter kernels on large batch sizes (observed `731.0 ms` MPS fwd+bwd at `256×256, B=2, bf=32` vs. `251.1 ms` for `SiameseUNet`). Acceptable for research-scale `FLOGA` training; can be optimized later only if profiling demands it.
