# Phase 5A: Dataset Preparation, Patching & Split Plan

**Date:** 2026-12-20
**Status:** **PLANNING ONLY — No full patch generation executed yet.** Awaiting user approval before running Phase 5B.

---

## 1. Patch-Generation Pipeline Design (Task 7)

| Dataset | Native Image Size | Patch Size | Stride / Overlap | Padding / Handling | Expected Output / Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`burn2scar`** (`597` valid tiles) | `256 × 256` | **`256 × 256`** | `256` (**0% overlap**) | None needed (native tile size) | **597** exact patches (`359 train / 120 val / 118 test`); **drop 3 empty tiles** |
| **`FLOGA`** (`16` events) — *Eval/Val Grid* | `544×2065` to `4991×6462` | **`256 × 256`** | `256` (**0% overlap**, `ceil` padded) | Pad border with nodata + `valid_mask=0` *(fixes `2020/742837_34` border drop!)* | **~2,253** total `ceil` patches (excl. `sea_only` / `cloud>50%` / `label==2`-only) |
| **`FLOGA`** — *Train Positive Oversampling* | Same | **`256 × 256`** | **`128` (50% overlap)** or **fire-centered random crop** (train only!) | Only on `train` split! Apply flips/90° rotations | Turns rare `label==1` scars into rich training batches (**never overlap on val/test!**) |
| **Similipal S2 L2A** (2021 & 2023) | `4500 × 4275` (`20 m`) | **`256 × 256`** | **`192` (25% overlap)** with Hann-window blending | Inference-only sliding window (avoids tile-seam artifacts!) | `~550` patches/event (`~1,100` total) for seamless map reconstruction |
| **Similipal Landsat 8/9** (2021 & 2023) | `3000 × 2850` (`30 m`) | **`256 × 256`** | **`192` (25% overlap)** with Hann-window blending | Inference-only; mask `L8_2021_PRE` east fill (`45.2%`) | `~240` patches/event (`~480` total) |
| **Similipal MODIS** (2021 & 2023) | `180 × 171` (`500 m`) | **Full scene** (pad to `256×256` or `192×192`) | N/A | Too small to tile; evaluate whole scene natively | **2** full-scene evaluations (2021 & 2023) |

**Preprocessing order per patch (Phase 5B):**
1. Select bands **strictly by band name** using [phase5a_band_mapping.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/phase5a_band_mapping.csv).
2. Scale reflectance to `float32` (`× 0.0001`), clip anomalous outliers (`[0.0, 1.5]` — do not silently discard bright clouds before masking!).
3. Build explicit `valid_mask` (exclude cloud, shadow, nodata, sea, and `FLOGA label == 2`).
4. Compute/attach per-sensor `NDVI`, `NBR` (and `dNBR` for bitemporal `FLOGA` & Similipal).
5. Normalize per sensor/level using **train-split statistics ONLY** (never leak val/test or Similipal stats!).
6. Write lossless `.npz` / memory-mapped `.npy` + master `patches_manifest.csv` tracking `event_id`, `split`, `sensor`, `processing_level`, `valid_frac`, `burn_frac`, `bbox`.

---

## 2. Class Imbalance Strategy & Evaluation Metrics (Task 8)

| Dataset | Background / Unburned | Target Burned | Other / Ignore Pixels | Empty / Zero-Burn Patches |
| :--- | ---: | ---: | ---: | :--- |
| **`burn2scar`** (`597` valid tiles) | `0` clear: **73.23%** | `2` fresh: **7.89%** · `3` old: **8.31%** · `7` older: **7.18%** | `6` water: 1.83%, `4/5` cloud/shadow: 0.37%, `255` nodata: 1.20% | **3 completely empty tiles** (exclude!); **0 purely unburned tiles** (all 597 contain `2/3/7`) |
| **`FLOGA`** (`16` events, `133.7M` S2 px) | `0` non-burnt: **99.765%** (incl. sea!) | `1` target burn: **`0.0236%`** (`31,523` px!) | `2` other same-year fires: `0.211%` (`282,574` px — ignore!) | **`1,843 / 1,933` (95.3%)** `floor` patches have **0 target burn pixels**; `328` all-sea! |

### Documented `FLOGA` Class-Imbalance & Evaluation Protocol (Mandatory for Phase 5B & Modeling)
1. **Positive-patch-aware sampling (`train` split ONLY — never alter `val`/`test` distribution!):**
   - Drop all-sea patches (`sea_mask != 0` everywhere), `>50%` cloud-over-land patches (`SCL ∈ {3, 8, 9, 10}`), and patches containing **only** `label == 2` with zero valid `0`/`1` context.
   - Sample **positive patches** (`label == 1` present) using **fire-centered random crops** and/or **50%-overlapping `stride=128` tiling** + geometric augmentations (flips / 90° rotations) so rare scars appear consistently across mini-batches.
   - Pair with **1:1 to 1:3 land-negative patches** (`label == 0` over land, including hard negatives: bare soil, urban, coastal margins, and agricultural fields) to control false positives.
   - Keep **`val` and `test`** as deterministic non-overlapping `ceil`-padded `256×256` grids (all land pixels evaluated, zero data dropped!).
2. **Suitable segmentation loss functions (all computed strictly over `valid_mask == True`, ignoring `label == 2`, cloud, shadow, sea, and nodata):**
   - **Primary recommended loss:** **Weighted BCE + Soft Dice Loss** (`L = 0.5 · BCE(pos_weight) + 0.5 · (1 − Dice)`) — handles extreme rarity while maintaining smooth calibration.
   - **Alternative / ablation:** **Focal–Tversky Loss** (`α = 0.3, β = 0.7, γ = 0.75`) when prioritizing recall on small fires without collapsing precision.
3. **Mandatory evaluation metrics (report BOTH pooled AND per-event!):**
   - **Burned-class Precision**, **Recall**, **IoU (Jaccard)**, **Dice / F1 score**.
   - **PR-AUC (Average Precision)** across predicted burn probabilities (threshold-independent, ideal under `0.02%` prevalence).
   - **NEVER use overall pixel accuracy as a primary metric** — a trivial all-unburned classifier achieves **`99.976%` pixel accuracy** on `FLOGA` while detecting **0%** of burned area!

---

## 3. Event- & Geography-Independent Train / Val / Test Splits (Task 9)

### 3.1 `burn2scar` — Verified Official `0.5°` Spatial-Block Splits (`597` Valid Tiles, **ZERO Leakage!**)

| Split | Valid Tiles | Distinct Fires | `0.5°` Spatial Blocks | Country Breakdown (`IT / ES / FR / EL`) | Empty Tiles Dropped |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** | **359** | **180** | **83** | `45 / 45 / 45 / 45` | 1 (`effis_19794/2020-11-21...`) |
| **`val`** | **120** | **60** | **34** | `15 / 15 / 15 / 15` | 0 |
| **`test`** | **118** | **60** | **28** | `15 / 15 / 15 / 15` | 2 (`effis_207480`, `effis_289770`) |
| **Overlap check** | — | **`0`** across all pairs | **`0`** across all pairs | Exact balanced | — |

### 3.2 `FLOGA` — Verified Strictly Zero-Overlap Footprint-Grouped Split (`16` Events, `31,523` Burnt px)

*Exhaustive all-vs-all pairwise bounding-box check caught both `5` exact `IoU = 1.00` footprint pairs **and** a minor `IoU = 0.0756` edge touch between `2017/499999_8` and `2020/786775_345` — resolved by placing `2017/499999_8` in `val`. Verified result:*
- **`train vs val`: `max IoU = 0.000000` (`0` overlapping pairs)**
- **`train vs test`: `max IoU = 0.000000` (`0` overlapping pairs)**
- **`val vs test`: `max IoU = 0.000000` (`0` overlapping pairs)**

| Split | Events & Footprint Groups | Exact Event IDs | Collection Mix | Target Burnt Px (`label==1`) | Max BBox IoU vs. Other Splits |
| :--- | :--- | :--- | :--- | ---: | :---: |
| **`train`** | **9 events** (Group A `[23.27, 37.81]` + 6 singletons) | `2019/662850_102` (20 m), `2021/869475_233`, `2021/882005_641`, `2017/519057_417`, `2017/501230_16`*, `2020/786481_337`, `2020/742837_34`, `2020/744130_40`, `2021/881961_635` | 1×20 m + 8×60 m | **15,789** (50.1%) | **`0.000000`** |
| **`val`** | **5 events** (Group C `[21.00, 38.75]` + 3 singletons) | `2017/499999_8`*, `2020/743489_37`, `2021/869091_219`, `2020/786775_345`, `2020/794018_404` (20 m) | 1×20 m + 4×60 m | **2,902** (9.2%) | **`0.000000`** |
| **`test`** | **2 events** (Group B `[23.36, 40.51]`) | `2021/887929_754` (**20 m**, `12,604` px), `2019/637342_48` (60 m, `228` px) | 1×20 m + 1×60 m | **12,832** (40.7%) | **`0.000000`** |

*\***`2017/499999_8` (`val`) and `2017/501230_16` (`train`)** are S2-valid; their `MODIS_500_label.tiff` (`H=1582`) must be clipped to S2 geographic bounds before MODIS pairing!*

> [!WARNING]
> **Statistical Representativeness Limitation (`FLOGA` 2-Event Test Split):**
> Holding out Group B (`2021/887929_754` + `2019/637342_48`) is necessary to achieve **`IoU = 0.000000`** zero-leakage testing with a large `20 m` burn scar, **but 2 events from 1 geographic footprint provide limited statistical representativeness** (high variance across biomes, terrain, and fire regimes). Therefore:
> - **Always report per-event metrics** separately for `2021/887929_754` (20 m) and `2019/637342_48` (60 m) alongside pooled test scores.
> - Do **not** generalize `FLOGA` 2-event test numbers to all of Greece/Europe; consider adding **2–3 extra geographically disjoint `sen2_20_mod_500` events** in a future expansion if tighter confidence intervals are needed.

### 3.3 Similipal, Odisha (Task 10 — **STRICTLY EXCLUDED from Supervised Training!**)
- **`similipal_2021` & `similipal_2023`** remain **100% held out** for:
  1. Target-region zero-shot inference & domain-shift diagnostics (using models trained on `burn2scar` [L1C] / `FLOGA` [L2A]).
  2. Cross-sensor comparative analysis (S2 `20 m` vs. Landsat 8/9 `30 m` vs. MODIS `500 m`).
  3. Coarse agreement checks against `MCD64A1` (2021 & 2023) and `GlobFire 2021` (137 valid polygons).
  4. Terrain-stratified & **HydroBASINS Level 12** sub-watershed post-fire impact reporting.

---

## 4. Recommended Sensor-Harmonised Experiment Tracks (Once Approved)

1. **Track A — Mono-temporal S2 Burn-Scar Age Segmentation (`burn2scar` L1C, `9` or `13` bands):** U-Net / SegFormer / DeepLabV3+; strong baseline with `597` balanced tiles (`180/60/60` fires).
2. **Track B — Bitemporal S2 Change Detection (`FLOGA` L2A, `10` common bands):** Siamese U-Net / BAM-CD style with fire-centered sampling + Focal/Tversky loss (strongly consider expanding `FLOGA` 20 m events in a future sprint if test variance is high!).
3. **Track C — Cross-Sensor Similipal Evaluation (2021 & 2023, `6` common optical bands + `NDVI/NBR/dNBR`):** Compare S2 `20 m`, Landsat 8/9 `30 m`, and MODIS `500 m` side-by-side over common valid masks, aggregated by slope class and `HydroBASINS L12` sub-watershed.
