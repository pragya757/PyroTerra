# PyroTerra V2.9 — Stage 1: CaBuAr Dataset & Event-Level Split Verification Report

**Overall Status:** **`COMPLETE_PASS` (`17 / 17` checks passed; ready for Stage 2 pilot with documented background-tile caveat)**  
**Executed Notebook:** `wildfire_v2/notebooks/19_v29_stage1_cabuar_verification.ipynb`  
**Verification JSON:** `wildfire_v2/results/v29_stage1_cabuar_verification/v29_stage1_verification.json`  
**Runtime:** `18.06 s` (strictly read-only; zero training, zero file modifications)

## 1. Reconciled Dataset & Event-Level Split Counts

Direct verification of `wildfire_v2/data/processed/cabuar/metadata/cabuar_split_manifest.csv` (exact SHA-256 match with `results/v25_cabuar/cabuar_split_manifest.csv`, `0` duplicate `sample_id`s, `0` shared `event_id` UUIDs across splits):

| Split | Total Patches | Unique Events | Paired Patches (`pre+post`) | Unique Paired Events | **Paired + Terrain Patches** | Post-Only Patches | Terrain Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | `440` | **`246`** | **`293`** | `165` | **`293`** | `147` (`81` ev) | `0` |
| **`val`** | `94` | **`52`** | **`63`** | `35` | **`63`** | `31` (`17` ev) | `0` |
| **`test`** *(locked)* | `68` | **`20`** | **`68`** | `20` | **`66`** | `0` (`0` ev) | **`2`** |
| **TOTAL** | **`602`** | **`318`** | **`424`** | **`220`** | **`422`** | **`178` (`98` ev)** | **`2`** |

### Exact Reconciliation of the `424` vs. `422` Difference
Both terrain-unavailable paired patches belong to the **locked `test` split** (unverified coastal sub-patches with `coord_verified=False`, honestly excluded from terrain export in V2.5A):
- `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_1` (`test`, `has_pre=True`, `has_post=True`, `terrain_available=False`)
- `ee31cbad-6974-4bbc-be80-1fddfe4abdf0_13` (`test`, `has_pre=True`, `has_post=True`, `terrain_available=False`)

## 2. Model-Specific Sample Eligibility (`model_specific_sample_eligibility.csv`)

| Model | `train` | `val` | `test` | Note / Fair Comparison Rule |
|---|---:|---:|---:|---|
| `MTUNet` (`mtu_temporal`, 18-ch) | `293` (`165` ev) | `63` (`35` ev) | `68` (`20` ev) | Excludes `178` post-only patches (`147` tr, `31` val) |
| `SiameseUNet` (`9+9`-ch) | `293` (`165` ev) | `63` (`35` ev) | `68` (`20` ev) | Excludes `178` post-only patches (`147` tr, `31` val) |
| `WSTMTUNet` (`9+9+5+int64 HYBAS`) | `293` (`165` ev) | `63` (`35` ev) | **`66`** (`20` ev) | Additionally excludes `ee31cbad..._1` & `_13` (missing terrain) |
| **Common 3-Model Fair Benchmark** | **`293`** | **`63`** | **`66`** | **Pass `require_terrain=True` to `MTUNet` & `SiameseUNet` so all 3 evaluate on the exact same `422` samples (`66` test)!** |

## 3. Data Integrity & Forward-Pass Smoke Verification

- **Raw archives:** `512x512.hdf5` (`5.88 GB`, `534` keys), `chabud_test.h5` (`0.67 GB`, `68` keys), `metadata.parquet` (`8.11 MB`, `65,340` rows) — all readable.
- **Canonical 9-band mapping:** Indices `(1, 2, 3, 4, 5, 6, 8, 10, 11)` → `('B02','B03','B04','B05','B06','B07','B8A','B11','B12')`.
- **Full NPZ scan (`424 / 424` paired):** `bad_shape = 0`, `bad_mask = 0` (`{0,1}` only), `nan_valid = 0`.
- **Full terrain scan (`422 / 422` paired+terrain):** `bad_ter = 0`, `bad_ws = 0`, `ws_non_int64 = 0`, all `aspect_sin`/`aspect_cos` inside `[-1, 1]`, exact CRS & transform match.
- **`DataLoader` + forward smoke checks (`batch_size=2`, `256×256`):** **PASS** on **`CPU` AND Apple Silicon `MPS`** for all 3 unmodified V2.4 architectures (`MTUNet`, `SiameseUNet`, `WSTMTUNet`). All outputs finite in `[0, 1]`.
- **Protected baselines:** **`12 / 12`** exact SHA-256 hash matches.

## 4. Critical Scientific Leakage Audit Finding (Fixed-Grid Tile Reuse)

- **Event UUID overlap across splits:** **`0`** (`246 train / 52 val / 20 test`).
- **Duplicate imagery (`post_b8a_md5`) across splits:** **`0`** across all `162` cross-split bbox-overlapping pairs (`103` train–val, `43` test–train, `16` test–val).
- **Fixed `512×512` grid-cell reuse:** `25` cross-split pairs have `bbox_iou = 1.0` because CaBuAr tiles California on a fixed S2 grid across different fires/years (`13` pairs `>1 yr` apart).
  - **Pixel-level burned-mask overlap on all `27` pairs with `bbox_iou ≥ 0.50`:** **`25 / 27` have `0` overlapping burned pixels!**
  - Only `2` tiny reburns `1–2 yrs` apart overlap (`mask_iou < 0.02`):
    - `1df95e85..._3` (`train`, post-only `2019-10-07`) ↔ `43f2e60a..._0` (`test`, paired `2021-08-07`): `715` px (`mask_iou = 0.0150`) — **`train` patch is post-only, so excluded from Track A2!**
    - `4be10850..._0` (`test`, paired `2020-07-07`) ↔ `a5edb910..._0` (`val`, paired `2021-09-25`): `145` px (`mask_iou = 0.0168`, `val`↔`test`, not `train`↔`test`).
- **Stage 2 interpretation caveat:** There is **`0` direct `train`↔`test` burned-pixel leakage in Track A2**, **however**, `16/20` `test` events share at least one static terrain grid cell with a `train`/`val` fire from another season/year. Document this explicitly when interpreting `WST-MTUNet` terrain gains on the official `chabud` test split (and rely on Track A3 zero-shot `CaBuAr → FLOGA` transfer to test true unseen-terrain generalization!).
