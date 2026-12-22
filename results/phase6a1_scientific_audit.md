# Phase 6A.1 — Scientific & Implementation Audit of Multi-Task U-Net (MTU-Net)

**Date:** 2026-12-21  
**Project Root:** `/Users/pragya/Downloads/Papers major/wildfire_project/`  
**Audit Mode:** **Strictly read-only.** No model training, no dataset preprocessing, no downloads, and **zero modifications** to existing code, configs, reports, or data.  
**Files Audited:**
- [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py) (`321` lines)
- [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json) (`44` lines)
- [verify_multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/verify_multi_task_unet.py) (`129` lines)
- [architecture_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/architecture_report.md) (`110` lines)
- [phase6a_project_data_audit.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_project_data_audit.md) (`69` lines)
- [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py) (`617` lines)
- [phase5b_verify_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_verify_patches.py) (`229` lines)
- [norm_stats.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/phase5_patches/norm_stats.json) (`76` lines)
- [phase5b_split_verification.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_split_verification.md) (`64` lines)
- **Live `.npz` scans executed:** ALL **`597`** `burn2scar` patches (`39,124,992` px) + ALL **`1,295`** `FLOGA` patches (`84,869,120` px) + **full-raster `FLOGA` train scan** (`9` events) + **in-memory `MaskedMultiTaskLoss` edge-case test suite** (`12` scenarios).

---

## Executive Summary Scorecard

| # | Audit Area | Sub-Check | Verdict | Severity |
| :-: | :--- | :--- | :---: | :---: |
| **1.1** | Input Compatibility | `burn2scar` 9-channel ordering (data vs. Phase 5B vs. config) | **PASS** *(minor config metadata gap)* | Low |
| **1.2** | Input Compatibility | `FLOGA` 18-channel ordering & explicit `pre` before `post` contract | **NEEDS CORRECTION** | Medium |
| **1.3** | Input Compatibility | Train-only dataset-specific normalisation (`norm_stats.json`) | **NEEDS CORRECTION** | Medium |
| **1.4** | Input Compatibility | No spectral indices, labels, or masks leaked as input channels | **PASS** | — |
| **1.5** | Input Compatibility | Input-masking claim vs. `MultiTaskUNet.forward(x)` signature | **NEEDS CORRECTION** | Low |
| **2.1** | Scar-Age Labels | Remapping `0, 2, 3, 7 → 0, 1, 2, 3` implemented in code | **FAIL** *(missing — crashes on raw `mask`)* | **High** |
| **2.2** | Scar-Age Labels | Actual `.npz` check of raw `mask` codes (`0, 2, 3, 7`) vs. `age` thresholds | **PASS** | — |
| **2.3** | Scar-Age Labels | Handling of `1, 4, 5, 6, 255` (code `1` absent; `6` water has `5,162` `age>0` px!) | **NEEDS CORRECTION** | Medium |
| **2.4** | Scar-Age Labels | Invalid pixels ignored in loss (NaN gradient leak in `F.cross_entropy`!) | **FAIL** | **High** |
| **2.5** | Scar-Age Labels | Non-burn class dominance (`73.21%` class `0`, unweighted CE) | **NEEDS CORRECTION** | **High** |
| **3.1** | Loss Functions | Weighted BCE + Soft Dice mathematical structure | **PASS** *(formula)* / **NEEDS CORRECTION** *(defaults)* | Medium |
| **3.2** | Loss Functions | Masked Cross-Entropy `ignore_index=-100` & class weights | **FAIL** *(unweighted + NaN grad leak)* | **High** |
| **3.3** | Loss Functions | `burn_pos_weight` & `scar_age` class weights computed from train only | **FAIL** *(hardcoded default `1.0` / `None`)* | **High** |
| **3.4** | Loss Functions | Empty-valid patches (`all False`) + NaN logits fallback | **NEEDS CORRECTION** | Medium |
| **3.5** | Loss Functions | Zero-positive batches (`target == 0` everywhere) in Soft Dice | **FAIL** *(spurious penalty ≈ `0.5` at `p=4.5e-5`!)* | **High** |
| **3.6** | Loss Functions | NaN / division-by-zero safety & direct method shape contracts | **NEEDS CORRECTION** | Medium |
| **3.7** | Loss Functions | Combined multi-task loss calculation (`L_total`) & empty-key guard | **PASS** *(with minor empty-dict guard fix)* | Low |
| **4.1** | Fair Experimental Design | Common `FLOGA` benchmark, splits, target rules & `burn2scar` separation | **DESIGN PROPOSED** *(no code defects; ready after fixes)* | — |

> [!IMPORTANT]
> **Audit Bottom Line:** **Do NOT launch training yet.** While the **MTU-Net backbone, skip connections, unsupported-task guards, Phase 5B `.npz` files, band orders, and zero-overlap splits are sound**, **4 concrete `FAIL` items** (missing `burn`/`scar_age` target-mapping code, `NaN` gradient leak in `F.cross_entropy` on ignored pixels, uncalibrated/unweighted loss defaults, and Soft Dice collapse on zero-positive batches) plus the **un-enforced `FLOGA` 18-ch `pre`→`post` contract** should be fixed in Phase 6B before training.

---

## 1. Input Compatibility Audit

### 1.1 Exact 9-Channel `burn2scar` Ordering — **PASS** *(minor config metadata gap)*
- **Verified in code:** [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L41-L42) defines:
  - `CANON_S2_9 = ["Blue", "Green", "Red", "RE1", "RE2", "RE3", "NIR_Narrow", "SWIR1", "SWIR2"]`
  - `B2S_NAMES  = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]`
  - Loaded strictly by header description via `read_named_bands(si, B2S_NAMES)` at [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L71-L78) and [L161](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L161).
- **Verified in ALL `597` actual `.npz` files:** Every file has `shape = (9, 256, 256)`, `dtype = float32`, `band_names = ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')`, `canonical_names = ('Blue', 'Green', 'Red', 'RE1', 'RE2', 'RE3', 'NIR_Narrow', 'SWIR1', 'SWIR2')`, and `0` `NaN`/`Inf` pixels anywhere (both valid and invalid).
- **Minor gap:** [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json#L5) stores only semantic labels (`canonical_input_bands`), not the exact Sentinel-2 band IDs (`B02..B12`) or `norm_stats.json` key.
- **Proposed correction:** Add explicit `"sentinel2_band_ids": ["B02","B03","B04","B05","B06","B07","B8A","B11","B12"]` and `"dataset_channel_specs"` to `multi_task_unet_config.json`.

### 1.2 Exact 18-Channel `FLOGA` Ordering & Pre-Before-Post — **NEEDS CORRECTION**
- **Verified in data (`1,295` `.npz` files):** Every `FLOGA` patch stores `pre` `(9, 256, 256) float32` and `post` `(9, 256, 256) float32` as **separate arrays**, both with exact verified `band_names = ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')` ([phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L43), [L247-L248](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L247-L248), [L370](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L370)), and `0` `NaN`/`Inf` pixels anywhere.
- **Defect in model/config:**
  - [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L308-L310) computes `in_ch = config["in_channels"] * 2  # pre + post stacked` — **only a comment enforces order!**
  - [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json#L4-L17) has **zero** explicit declaration that channels `[0:9]` are `pre` and `[9:18]` are `post` (nor does it assert `pre`/`post` band order during loading).
  - [architecture_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/architecture_report.md#L42) says *"`[B, 9, 256, 256]` (or `18` for `FLOGA`)"* without explicitly listing channel indices `0–8 = pre` and `9–17 = post`.
- **Proposed correction:**
  1. Document in `multi_task_unet_config.json`: `"floga_18ch_order": ["pre:B02..B12 (0..8)", "post:B02..B12 (9..17)"]`.
  2. Add a single shared `stack_floga_pre_post(pre, post, pre_bands, post_bands)` helper in the upcoming dataset module that asserts `list(pre_bands) == list(post_bands) == EXPECTED_S2_9` and returns `np.concatenate([pre, post], axis=0)` (with shape assertion `(18, 256, 256)`).

### 1.3 Dataset-Specific Train-Only Normalisation — **NEEDS CORRECTION**
- **What PASSES (provenance verified!):**
  - [norm_stats.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/datasets/phase5_patches/norm_stats.json#L1-L76) records `computed_from_split: "train_only"` for **both** keys, with exact band order `['B02','B03','B04','B05','B06','B07','B8A','B11','B12']`.
  - Programmatically cross-checked exact pixel counts:
    - `burn2scar_s2_l1c_9band`: `23,265,609` valid px == **exact sum** of `burn2scar/train` valid pixels (`16,617,453 + 2,061,430 + 2,148,894 + 415,645 + 2,022,187`).
    - `floga_s2_l2a_9band`: `48,014,134` valid px == **`2 × 24,007,067`** valid pixels from full `FLOGA` `train` rasters (`pre` + `post` pooled at [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L266-L268)).
  - **Neither `val`, `test`, nor `Similipal` contributed to `norm_stats.json`.**
- **What NEEDS CORRECTION:**
  1. **No binding in code/config:** Neither `multi_task_unet.py` nor `multi_task_unet_config.json` references `norm_stats.json` keys (`burn2scar_s2_l1c_9band` vs. `floga_s2_l2a_9band`), risking accidental cross-application across the huge L1C TOA vs. L2A BOA shift (e.g., `B02`: `0.1053` vs `0.1670`, `B8A`: `0.2633` vs `0.4075`).
  2. **Pooled `pre`+`post` & full-raster vs. sampled-patch shift in `FLOGA`:** Recomputing separate `pre` and `post` stats on the **`208` `FLOGA` train patches** (`9,326,948` valid px) vs. the full-raster pooled stats (`norm_stats.json`):
     - `B02`: `norm_stats` `0.1670 ± 0.0513` vs. patches `pre 0.1622 ± 0.0576`, `post 0.1595 ± 0.0476`
     - `B04`: `norm_stats` `0.2102 ± 0.0723` vs. patches `pre 0.2037 ± 0.0735`, `post 0.1975 ± 0.0649`
     - `B12`: `norm_stats` `0.2826 ± 0.0780` vs. patches `pre 0.2760 ± 0.0756`, `post 0.2710 ± 0.0702`
     - *(Acceptable for initial experiments because full-raster train stats are still train-only and unbiased across the 9 training landscapes; however, keep the exact same `norm_stats.json` key locked across all 3 benchmark models for fairness, and optionally ablate separate `pre`/`post` stats later.)*
- **Proposed correction:** Map each dataset mode in `multi_task_unet_config.json` to its required `norm_stats_key` and validate exact `bands` equality in the DataLoader before subtracting mean / dividing by std.

### 1.4 No Indices, Labels, or Masks Included as Input Channels — **PASS**
- **Verified in code:**
  - `burn2scar`: `image` comes solely from `read_named_bands(si, B2S_NAMES)` ([phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L161), [L189](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L189)). `indices`, `mask`, `age`, and `valid_mask` are separate keys (`L190–L193`).
  - `FLOGA`: `pre` and `post` come solely from `read_named_bands(sb/sa, FLOGA_NAMES)` ([L247-L248](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L247-L248), [L370](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L370)). `indices_pre`, `indices_post`, `dnbr`, `label`, and `valid_mask` are separate keys (`L371–L372`).
- **Verified in ALL `1,892` supervised `.npz` files:** Exact key sets match; zero leakage.

### 1.5 Input-Masking Documentation vs. Implementation — **NEEDS CORRECTION**
- **Discrepancy:** [architecture_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/architecture_report.md#L42) states Input is *"Masked by `valid_mask`"*, **but** `MultiTaskUNet.forward(self, x)` ([multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L227)) does **not** accept `valid_mask`. Only the **loss** is masked.
- **Practical impact:** In `FLOGA` `val`/`test` ceil-padded tiles ([phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L337-L338)), padded pixels hold `0.0` reflectance. After z-scoring `(0.0 - mean) / std`, padded pixels become **large negative values** (`≈ -3.3` to `-6.2`), which leak across convolution receptive fields into adjacent valid pixels!
- **Proposed correction:** In the DataLoader (before passing `x` into `model(x)`), explicitly zero out invalid pixels **after** z-score normalisation: `x[:, ~valid_mask] = 0.0` (so invalid/padded pixels sit at the training mean instead of `-5σ`!), and update `architecture_report.md:42` to clarify that input zeroing happens in the DataLoader while `valid_mask` loss-masking happens inside `MaskedMultiTaskLoss`.

---

## 2. Scar-Age Labels Audit (`burn2scar`)

### 2.1 Code Mapping `0, 2, 3, 7 → 0, 1, 2, 3` — **FAIL (Not Implemented)**
- **Inspection finding:** Searching [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L162-L205), [phase5b_verify_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_verify_patches.py#L85-L94), [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L273-L279), and [verify_multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/verify_multi_task_unet.py#L51-L54) confirms **zero label-remapping code exists anywhere in the project!**
  - Phase 5B saves raw `mask` (`{0, 2, 3, 4, 5, 6, 7, 255}`) and raw `age` (`uint16`), **not** a binary `burn` tensor or a remapped `0..3` `scar_age` tensor.
  - `verify_multi_task_unet.py:54` used synthetic `torch.randint(0, 4, ...)` — so the gap was invisible during Phase 6A verification.
- **Executed failure test:** Passing raw `mask` code `7` directly into `MaskedMultiTaskLoss.scar_age_loss()` crashes immediately:
  ```text
  IndexError: Target 7 is out of bounds.
  ```
- **Proposed correction:** Add an explicit, unit-tested `map_burn2scar_targets(mask, valid_mask, water_policy="ignore"|"background")` function in the DataLoader:
  - `burn` binary (`float32`, `[1, H, W]`): `1.0` where `mask ∈ {2, 3, 7}`, `0.0` where `mask == 0` (or `{0, 6}` if `water_policy == "background"`).
  - `scar_age` (`int64`, `[H, W]`): initialize to `-100` (ignore), then map `{0 → 0, 2 → 1, 3 → 2, 7 → 3}` (plus `6 → 0` only if `water_policy == "background"`), and enforce `scar_age[~valid_mask] = -100`.
  - Raise `ValueError` if any unexpected code (e.g., `1` or unknown value) appears.

### 2.2 Verification Against ALL `597` Actual `burn2scar` `.npz` Samples — **PASS**

Full programmatic scan across **`597` files (`39,124,992` total pixels; `0` empty-valid tiles; `0` zero-burn tiles)**:

| Raw `mask` Code | Meaning | Raw Total Px (`597` tiles) | Raw `%` | Train Valid Px | Val Valid Px | Test Valid Px | Observed `age` Range (d) | `age == 0` Px | `age > 0` Px | In `valid_mask`? | Threshold Mismatch? |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **`0`** | Clear (unburned) | `28,796,161` | `73.600%` | `16,617,453` | `6,190,359` | `5,988,223` | `[0, 0]` | `28,796,161` | `0` | Yes | `0` |
| **`1`** | *(Unused)* | **`0`** | **`0.000%`** | **`0`** | **`0`** | **`0`** | — | — | — | — | Never present |
| **`2`** | `fresh_burn` (`0–90 d`) | `3,100,646` | `7.925%` | `2,061,430` | `514,961` | `524,255` | **`[1, 89]`** | `0` | `3,100,646` | Yes | **`0`** |
| **`3`** | `old_burn` (`91–365 d`) | `3,265,989` | `8.348%` | `2,148,894` | `584,145` | `532,915` | **`[91, 365]`** | `0` | `3,265,989` | Yes | **`0`** |
| **`4`** | Cloud | `107,798` | `0.276%` | `0` | `0` | `0` | `[0, 2645]` | `68,736` | `39,062` | **No** (`0`) | Masked |
| **`5`** | Cloud shadow | `37,195` | `0.095%` | `0` | `0` | `0` | `[0, 2606]` | `19,648` | `17,547` | **No** (`0`) | Masked |
| **`6`** | Water | `719,146` | `1.838%` | **`415,645`** | **`160,159`** | **`142,073`** | **`[0, 2745]`** | `713,984` | **`5,162`** | **YES (`717,877`)** | **See §2.3!** |
| **`7`** | `older_burn` (`>365 d`) | `2,821,231` | `7.211%` | `2,022,187` | `339,398` | `459,646` | **`[366, 2878]`** | `0` | `2,821,231` | Yes | **`0`** |
| **`255`** | Nodata | `276,826` | `0.708%` | `0` | `0` | `0` | `[0, 0]` | `276,826` | `0` | **No** (`0`) | Masked |

- *Minor doc note:* [phase6a_project_data_audit.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_project_data_audit.md#L62) cites slightly different raw percentages (`0=73.23%`, `255=1.20%`) because those included the `3` excluded empty tiles; above are exact counts across the `597` retained `.npz` files. Also line `69` of that audit still contains stale wording (*"torch was initially missing and is being installed"*).

### 2.3 Handling of Codes `1, 4, 5, 6, 255` — **NEEDS CORRECTION**
- **Codes `4` (cloud), `5` (shadow), `255` (nodata):** Correctly excluded at [phase5b_build_patches.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/preprocessing/phase5b_build_patches.py#L169); verified **`0` pixels** leak into `valid_mask`.
- **Code `1`:** Confirmed **absent (`0` px)** across all `597` tiles.
- **Code `6` (water) — NEW AUDIT FINDING:**
  - `valid_mask` keeps **`717,877` water pixels** (`415,645` train / `160,159` val / `142,073` test; `1.89%` of valid pixels).
  - **`5,162` water pixels (`0.72%` of code `6`) carry `age > 0` (up to `2,745` d)**, showing minor shoreline/wetland overlap between EFFIS burn polygons and the water mask.
  - Meanwhile, [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L10) and [multi_task_unet_config.json](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet_config.json#L29) label class `0` as `non_burn_or_water`, **implicitly merging water (including `5,162` ambiguous `age > 0` pixels) into non-burn**.
- **Proposed correction:** Explicitly choose and document **one** water policy (default recommendation: **Option B — mask `mask == 6` out of `valid_mask` for `scar_age` and run a sensitivity check for `burn`**, or if keeping water as hard negative in `burn` to prevent water-vs-char false positives, explicitly mask out the `5,162` ambiguous `mask==6 & age>0` pixels!). Also explicitly assert `mask != 1` in the target mapper.

### 2.4 Invalid Pixels Ignored in Loss — **FAIL (`NaN` Gradient Leak)**
- `burn_loss` ([multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L261-L265)) boolean-indexes `logits[m]` and `target[m]` **before** computing BCE/Dice — verified in our test that `NaN` in invalid pixels of `logits` or `target` gives **finite loss AND exact `0.0` gradient**.
- **`scar_age_loss`** ([multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L273-L279)) uses `F.cross_entropy(logits, masked_t, ignore_index=-100)` **on the full 4D tensor**.
- **Executed proof (Test 3 — `NaN` at one invalid pixel `vm[0,0,0] = False`):**
  ```text
  losses finite? {'loss_burn': True, 'loss_scar_age': True, 'loss_total': True}
  burn grad finite? True   | burn grad at nan px: 0.0
  age  grad finite? False  | age  grad at nan px: [nan, nan, nan, nan]  <-- BUG!
  ```
  `log_softmax` backward leaks `NaN` into the optimizer step even when `ignore_index=-100` excludes the pixel from the forward loss!
- **Proposed correction:** Boolean-index valid pixels **before** `F.cross_entropy`:
  ```python
  m = valid_mask.bool()
  if not torch.any(m):
      return (torch.nan_to_num(logits, 0.0) * 0.0).sum()
  # [B, C, H, W] -> [B, H, W, C] -> [N_valid, C]
  l_v = logits.permute(0, 2, 3, 1)[m]
  t_v = target[m].long()
  return F.cross_entropy(l_v, t_v, weight=class_weights)
  ```
  This eliminates `NaN` gradient leakage completely AND guarantees identical masking semantics with `burn_loss`.

### 2.5 Non-Burn Class Dominance in `scar_age` Loss — **NEEDS CORRECTION**
- In [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L279), `F.cross_entropy` is **completely unweighted** (`weight=None`).
- Exact **`burn2scar` `train`-only** valid class distribution:
  - **Option A (`water 6 → class 0`, `N = 23,265,609`):**
    - Class `0` (clear+water): `17,033,098` (**`73.21%`**) — **`8.2×` larger** than burn-age classes!
    - Class `1` (fresh `0–90 d`): `2,061,430` (**`8.86%`**)
    - Class `2` (old `91–365 d`): `2,148,894` (**`9.24%`**)
    - Class `3` (older `>365 d`): `2,022,187` (**`8.69%`**)
    - Balanced inverse-frequency weights $N / (4 n_c)$: **`[0.3415, 2.8215, 2.7067, 2.8763]`**
  - **Option B (`water 6 → ignore -100`, `N = 22,849,964`):**
    - Class shares: **`[72.72%, 9.02%, 9.40%, 8.85%]`**
    - Balanced inverse-frequency weights $N / (4 n_c)$: **`[0.3438, 2.7711, 2.6583, 2.8249]`**
  - **Option C *(Scientifically cleanest alternative — recommend for Phase 6B)*:**
    - Restrict `scar_age_loss` strictly to **valid burned pixels (`mask ∈ {2, 3, 7}`)** as a **3-class conditional head** (`N = 6,232,511`), letting the `burn` head own burn-vs-non-burn:
    - Shares: `fresh` **`33.08%`**, `old` **`34.48%`**, `older` **`32.45%`** — **nearly uniform!** Balanced weights $N / (3 n_c)$: **`[1.0078, 0.9668, 1.0274]`**.
- **Proposed correction:** Either pass train-only class weights into `MaskedMultiTaskLoss` (Options A/B, keeping 4 classes) **or** adopt Option C (mask `scar_age_loss` to burned pixels only, eliminating non-burn dominance structurally and removing redundant gradient competition with `burn_loss`).

---

## 3. Loss Functions Audit (`MaskedMultiTaskLoss`)

Inspected [multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L238-L303) line-by-line and executed `12` edge-case unit tests in memory (`torch 2.16.0`, CPU).

### 3.1 Weighted BCE + Soft Dice (`burn_loss`, `L259–L271`) — **PASS (structure) / NEEDS CORRECTION (defaults)**
- `BCEWithLogitsLoss(l_v, t_v, pos_weight=pw)` (`L267`) is numerically stable (operates on raw logits; Test 8 at `logits=+50, t=0` gave finite loss `25.5` and finite grad).
- Combined as `(1 - dice_weight) * bce + dice_weight * (1 - dice)` (`L271`, default `dice_weight=0.5`).
- Minor bug: Direct call `burn_loss(bl, bt, vm_3d)` raises `IndexError` because shape normalization (`vm4`) only runs inside `forward()` (`L289`).

### 3.2 Masked Cross-Entropy (`scar_age_loss`, `L273–L279`) — **FAIL**
- Correctly sets `ignore_idx = -100` (`L275`), **BUT**:
  1. Missing `weight=` class-weight buffer (`L279`) → dominated by class `0` (`73.21%`).
  2. Leaks `NaN` gradients on ignored pixels (proven in Test 3 — see §2.4).
  3. Direct call with 4D `valid_mask` `[B, 1, H, W]` raises `RuntimeError` (Test 11).

### 3.3 Train-Only Positive & Class Weights — **FAIL**
- `burn_pos_weight` defaults to **`1.0`** ([multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L248)) and `scar_age_loss` has **`weight=None`** (`L279`). Neither is computed from training data!
- **Verified exact `train`-only ratios** (computed from Phase 5B files — **ZERO `val`/`test` usage**):

| Dataset / Scope | Valid Neg Px (`0`) | Valid Pos Px (`1`) | Pos `%` | Exact `neg / pos` | $\sqrt{\text{neg/pos}}$ (damped) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`burn2scar` train** (`water 6 → neg`) | `17,033,098` | `6,232,511` | `26.79%` | **`2.7329`** | `1.6531` | Mild imbalance |
| **`burn2scar` train** (`water 6 → ignore`) | `16,617,453` | `6,232,511` | `27.28%` | **`2.6663`** | `1.6329` | Excludes `415,645` train water px |
| **`FLOGA` train — full rasters** (`9` events) | `23,991,354` | `15,713` | `0.0655%` | **`1,526.85`** | `39.075` | Raw landscape imbalance (**do NOT use raw on oversampled patches!**) |
| **`FLOGA` train — `208` patches** (`52` pos / `156` neg) | `9,249,892` | `77,056` | `0.8262%` | **`120.04`** | `10.956` | **Actual batch-stream ratio** (`4.90×` stride-128 burn duplication!) |

- *Important scientific caution:* Applying `pos_weight = 1526.85` to the *already oversampled* `208` `FLOGA` train patches would double-compensate imbalance by ~`12.7×`! Even `120.04` paired with Soft Dice can suppress precision; recommend ablating `pos_weight ∈ {1.0, 5.0, 10.96, 30.0}` (with `1.0` for pure-Dice ablations or `10.96–30.0` as primary candidates) tuned strictly on `val` PR-AUC / Dice.

### 3.4 Empty-Valid Patches (`all False`) — **NEEDS CORRECTION**
- With finite synthetic logits (Test 1): returns `{'loss_burn': 0.0, 'loss_scar_age': 0.0, 'loss_total': 0.0}` with finite zero gradients. **OK.**
- **BUG with `NaN` in logits (Test 9):** `logits.sum() * 0.0` ([multi_task_unet.py](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L263), [L278](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/models/multi_task_unet.py#L278)) evaluates to **`NaN`** (`NaN * 0.0 = NaN`), breaking loss logging/early stopping even though grad stays zero!
- **Proposed correction:** Replace `logits.sum() * 0.0` with `(torch.nan_to_num(logits, 0.0) * 0.0).sum()`.

### 3.5 Zero-Positive Batches (`target == 0` Everywhere) — **FAIL**
- **Executed proof (Test 2, `eps = 1e-6`, `dice_weight = 0.5`, `valid_mask = all True`, `target = all 0`):**

| Model Prediction | `BCE` Term | `1 − SoftDice` Term | Combined `loss_burn` | Diagnosis |
| :--- | ---: | ---: | ---: | :--- |
| `logits = 0` (`p = 0.5`) | `0.6931` | `1.0000` | **`0.8466`** | Normal |
| **`logits = −10` (`p = 4.5 × 10⁻⁵`, near-perfect!)** | `0.00005` | **`0.99983`** | **`0.4999`** | **99.99% spurious penalty!** |
| `logits = −20` (`p = 2.1 × 10⁻⁹`, near-exact!) | `0.00000` | `0.20875` | **`0.1044`** | Still penalized! |

- **Why this is severe on `FLOGA`:**
  - `FLOGA` `train` has `156 / 208 = 75.0%` zero-positive patches! Drawing i.i.d. batches gives an **all-negative batch probability of `56.3%` (`B=2`), `31.6%` (`B=4`), `10.0%` (`B=8`)**.
  - On `FLOGA` `val`, `536 / 542` (`98.9%`) patches are zero-positive; on `test`, `542 / 545` (`99.45%`) are zero-positive — validation loss curves would be dominated by this artifact!
- **Proposed correction:** Explicitly skip Soft Dice when `t_v.sum() == 0` (return pure `bce` on zero-positive batches — or use `smooth = 1.0` AND skip Dice when `t_v.sum() == 0`), **and** use stratified batch sampling (ensuring ≥1 positive patch per `train` batch when feasible, never changing `val`/`test`).

### 3.6 NaN / Division-by-Zero & Shape Contract Summary — **NEEDS CORRECTION**
- Soft Dice denominator `p_v.sum() + t_v.sum() + self.eps` (`L270`) cannot divide by zero since `p_v ≥ 0, t_v ≥ 0, eps = 1e-6`.
- `burn_loss` masks target `NaN` cleanly (`Test 6: finite loss & grad`).
- `float64` promotion works (`Test 7`).
- Direct calls to `burn_loss` (3D `vm`) and `scar_age_loss` (4D `vm`) fail (`Tests 10–11`) — move shape normalization into those methods too.

### 3.7 Combined Task Loss (`forward`, `L281–L303`) — **PASS** *(minor guard)*
- Correctly computes `total = lambda_burn * loss_burn + lambda_scar_age * loss_scar_age` over **present matching keys only** (`L292–L300`), verified against `shape_verification.json` (`burn2scar`: `1.0 * 0.717095 + 0.5 * 1.436812 = 1.435501`, exact!).
- Minor gap: Passing empty dicts (`Test 5`) returns `tensor(0., requires_grad=False)`. Raise `ValueError("No matching output/target tasks found.")` if `not losses`.
- Minor gap: `total = torch.tensor(0.0, device=valid_mask.device)` (`L287`) assumes `valid_mask` is on the same device as `outputs` — assert/move `valid_mask.to(ref_device)`.
- Also update [architecture_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase6a_architecture/architecture_report.md#L76) once class weights are added to $\mathcal{L}_{\text{age}}$.

---

## 4. Fair Experimental Design: Common `FLOGA` Burned-Area Benchmark

To compare **`Multi-Task U-Net (MTU-Net)`**, **`Siamese U-Net`**, and **`WST-MTUNet`** fairly and reproducibly, lock **all three models** to the identical benchmark specification below:

### 4.1 Dataset, Splits & Strict Separation
- **Common Benchmark Dataset:** **`FLOGA` Sentinel-2 L2A (`floga_s2`)** — the *only* dataset in this project with paired pre-/post-fire imagery and independent burned-area polygons across all 3 architectures.
  - **Note on MTU-Net in this benchmark:** Because `FLOGA` has **no** `scar_age` labels, MTU-Net runs in **`floga_1task_burn` mode (`active_tasks=["burn"]`, `18`-ch stacked `pre[0:9] + post[9:18]`)** — **report it honestly as a single-task U-Net baseline** on `FLOGA`, NOT as multi-task!
- **Locked Zero-Overlap Splits** (exact Phase 5B assignments, `max bbox IoU = 0.000000` across all pairs — see [phase5b_split_verification.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5b_split_verification.md#L21-L51)):
  - **`train` (`9` events, `208` patches):** `52` pos / `156` neg, `9,326,948` valid px (`77,056` pos; **`84.7%` from `2019/662850_102`**).
  - **`val` (`5` events, `542` patches total / `197` with `valid_px > 0`):** `6` pos patches, `6,591,115` valid px (`2,436` pos). **`2020/743489_37` has `0` valid burned px** (`100%` post-fire cloud over `label==1`).
  - **`test` (`2` events, `545` patches total / `426` with `valid_px > 0`):** `3` pos patches, `13,545,471` valid px (`6,450` pos).
- **Separate Experiment — `burn2scar` (NOT part of the common 3-model benchmark!):**
  - Keep `burn2scar` (`train=359 / val=120 / test=118`, post-fire L1C `9`-ch, `burn + scar_age`) as a **dedicated multi-task ablation** exclusively demonstrating MTU-Net's true multi-task capability (binary burn vs. temporal scar-age learning, comparing Option B 4-class weighted vs. Option C 3-class burn-only age head).
  - Do **NOT** mix `burn2scar` L1C scores into `FLOGA` L2A model-comparison tables.
- **Similipal (`inference_only`):** Strictly held out for qualitative cross-sensor inference (zero Indian pixel-level GT).

### 4.2 Identical Input, Target & Evaluation Contract (All 3 Models)
| Component | Locked Specification (Identical Across All 3 Models) |
| :--- | :--- |
| **Spectral bands** | Canonical 9-band S2 L2A: `['B02','B03','B04','B05','B06','B07','B8A','B11','B12']` (`pre` & `post`, `float32`, scaled `×0.0001`). **No** precomputed `NDVI`/`NBR`/`dNBR` unless tested as a separate ablation for *all* models. |
| **Normalisation** | Exact `norm_stats.json["floga_s2_l2a_9band"]` (`train`-only), applied identically; then **zero invalid pixels** (`x[:, ~valid_mask] = 0.0`). |
| **Primary target** | Binary `burn = (label == 1).float()` (`[1, 256, 256]`). |
| **Valid-pixel mask** | Exact `valid_mask` stored in `.npz` (`~nodata & ~SCL_bad & land_both_dates & (label != 2)`). `label == 2` ("other fires same year") and `ceil`-padding are **always excluded** from both loss and metrics. |
| **Empty-valid patches** | Filter `valid_px > 0` during `val`/`test` forward evaluation (`197` val / `426` test patches); report full-grid patch counts alongside. |
| **Loss & threshold** | Same corrected masked `Weighted BCE + Soft Dice` (skipping Dice when `t_v.sum() == 0`), same seeds (`≥ 3` seeds recommended, e.g., `42, 123, 2024`), same augmentation & LR budget. Tune threshold `τ` (default `0.5`) **only on `val`**, never on `test`. |
| **Primary metrics** | **PR-AUC** (threshold-free!), **Burned-class Dice/F1**, **IoU (Jaccard)**, **Precision**, **Recall**, plus **FP pixels / FP rate** on `2020/743489_37`. **Never** use pixel accuracy as a primary metric! |
| **Model selection** | Best checkpoint selected by **`val` pooled PR-AUC or Dice** (excluding `2020/743489_37` from Dice denominator, tracking FP rate on it). **Report exact parameter counts & MACs** so architectural capacity differences are transparent. |

### 4.3 Critical Limitations of the Two-Event `FLOGA` Test Set (Must Disclose in Paper!)
1. **Single geographic footprint (`Group B`):** Both test events (`2021/887929_754` and `2019/637342_48`) share one region in Greece (required to preserve `max bbox IoU = 0.000000`), so test metrics measure generalization to **one geographic regime**, not Mediterranean-wide or Indian forests.
2. **Severe pixel & resolution skew:**
   - `2021/887929_754` (`20 m`): **`6,311 / 6,450` = `97.8%` of valid test burned pixels** (in just `2` positive patches out of `377` valid-pixel patches).
   - `2019/637342_48` (`60 m`): **`139 / 6,450` = `2.2%` of valid test burned pixels** (in just **`1` positive patch** out of `49` valid-pixel patches).
   - Pooled test metrics are therefore **~98% determined by a single `20 m` fire**!
3. **High variance across only `3` positive test patches:** Flipping a single small patch changes recall/IoU dramatically; **mandate reporting**:
   - **Per-event metrics** separately for `2021/887929_754` (`20 m`) and `2019/637342_48` (`60 m`) alongside pooled test metrics.
   - **Mean ± std across ≥3 random seeds**, and optionally **bootstrap CIs** or **5-fold event-grouped cross-validation** across the `14` non-test events (preserving zero footprint overlap) if stronger statistical power is needed before publication.
4. **Validation cloud-occlusion caveat:** `2020/743489_37` has `0` valid burned pixels (`100%` post-fire cloud on `label==1`); Dice/IoU/PR-AUC are undefined on that event, so report its **false-positive pixel count** separately across its `59` clear-land patches.

---

## 5. Prioritized Action Checklist Before Training (Phase 6B)

1. **`[HIGH]`** Implement `map_burn2scar_targets()` (`0,2,3,7 → 0,1,2,3`, reject unexpected codes like `1`, apply explicit water policy `6 → ignore` or `6 → 0` while excluding the `5,162` `mask==6 & age>0` pixels).
2. **`[HIGH]`** Fix `scar_age_loss()` to boolean-index valid pixels **before** `F.cross_entropy` (fixes `NaN` gradient leak) and add train-only class weights (or switch to Option C 3-class burn-only `scar_age` head).
3. **`[HIGH]`** Fix `burn_loss()` Soft Dice on zero-positive batches (skip Dice term when `t_v.sum() == 0`) and make `burn_pos_weight` configurable from train-only ratios (`burn2scar`: `2.67–2.73`; `FLOGA` patches: ablate `1.0–30.0`, full `120.04`).
4. **`[MEDIUM]`** Replace `logits.sum() * 0.0` with `(torch.nan_to_num(logits, 0.0) * 0.0).sum()`; normalize `valid_mask` dims inside `burn_loss`/`scar_age_loss`; guard empty task dicts and device mismatches in `forward()`.
5. **`[MEDIUM]`** Add explicit `sentinel2_band_ids`, `floga_18ch_order` (`pre[0:9], post[9:18]`), and `norm_stats_key` to `multi_task_unet_config.json`; zero invalid pixels after z-scoring in the DataLoader (`x[:, ~valid_mask] = 0.0`).
6. **`[LOW]`** Update stale phrasing & raw percentages in `phase6a_project_data_audit.md` (`L62`, `L69`) and input-masking / $\mathcal{L}_{\text{age}}$ formula wording in `architecture_report.md` (`L42`, `L76`).

*Audit completed strictly read-only. Zero existing files, models, configs, or datasets were modified.*
