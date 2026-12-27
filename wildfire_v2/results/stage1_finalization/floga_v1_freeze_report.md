# PyroTerra — FLOGA-Harmonized V1 Freeze Report (Stage 1)

- **Freeze ID:** `PyroTerra_FLOGA_Harmonized_V1_Stage1_Freeze`
- **Status:** **`FROZEN_VERIFIED`** (`0` hash mismatches, `0` modified baseline artifacts)
- **Freeze Manifest:** `wildfire_v2/results/stage1_finalization/floga_v1_freeze_manifest.json`
- **Dataset Version:** `FLOGA-Harmonized-V1` (lazy read-only adapter; original `FLOGA V2` GeoTIFFs untouched)
- **Original Processing Path (kept separate):** `wildfire_v2/preprocessing/floga_io.py` (`rho = DN / 10000.0`)
- **Harmonized Processing Path:** `wildfire_v2/preprocessing/floga_harmonized_v1.py` (`rho = (DN - 1000.0) / 10000.0`, `float32`, no `[0, 1]` clipping)

---

## 1. Frozen Component Counts & Verification Status

| Component | Expected | Verified | Status |
|---|---:|---:|---|
| Non-test FLOGA V2 events (`train` + `val`) | `44` | `44` | **PASS** |
| Non-zero burned events (`6 × 20 m` + `37 × 60 m`) | `43` | `43` | **PASS** |
| Zero-valid-burned event excluded from macro (`2020/743489_37`) | `1` | `1` | **PASS** |
| Locked FLOGA test events excluded (`2019/637342_48`, `2021/887929_754`) | `2` | `2` (`0` accessed) | **PASS** |
| Evaluated architectures × seeds | `6 × 3 = 18` | `18 / 18` | **PASS** |
| Frozen checkpoints SHA-256 unchanged (pre/post/Stage 1) | `18` | `18 / 18` | **PASS** |
| Non-test FLOGA source GeoTIFFs SHA-256 unchanged | `88` | `88 / 88` | **PASS** |
| Adapter unit & real-scene parity checks (`test_floga_harmonized_v1.py`) | `12` | `12 / 12` | **PASS** |
| Phase 1 tracked artifacts (protocol, norms, manifests, NB27–NB30) | `42` | `42 / 42` | **PASS** |

---

## 2. Key Frozen Artifact Paths & SHA-256 Digests

Full per-file SHA-256 table for all evaluation CSVs, JSONs, reports, scripts, NPZ, and 7 figures is stored in `floga_v1_freeze_manifest.json`. Selected core anchors:

| Category | Path | SHA-256 (full recorded in manifest) |
|---|---|---|
| Harmonized adapter | `wildfire_v2/preprocessing/floga_harmonized_v1.py` | `6946a308a34a1783...` |
| Original adapter (untouched) | `wildfire_v2/preprocessing/floga_io.py` | `e9fe5ed8967efb02...` |
| Adapter validation tests | `wildfire_v2/tests/test_floga_harmonized_v1.py` | Recorded in manifest |
| Lazy dataset manifest | `wildfire_v2/data/processed/floga_harmonized_v1/dataset_manifest.json` | Recorded in manifest |
| Scene provenance manifest | `wildfire_v2/data/processed/floga_harmonized_v1/scene_provenance_manifest.csv` | Recorded in manifest |
| Frozen CaBuAr spectral norm | `wildfire_v2/configs/cabuar_harmonized_v1_norm_stats.json` | `e9bb8ea723c4635c...` |
| Frozen CaBuAr terrain norm | `wildfire_v2/configs/cabuar_terrain_norm_stats.json` | `ddef65123ac39ae6...` |
| Checkpoint freeze manifest | `wildfire_v2/results/final_protocol/checkpoint_freeze_manifest.json` | `15b0f56969c2ec70...` |
| Evaluation protocol | `wildfire_v2/results/final_protocol/final_evaluation_protocol.json` | `89dd217b0b56a5c3...` |
| Harmonization manifest | `wildfire_v2/results/floga_harmonized_v1_evaluation/harmonization_manifest.json` | Recorded in manifest |
| Zero-shot evaluation report | `wildfire_v2/results/floga_harmonized_v1_evaluation/zero_shot_evaluation_report.md` | Recorded in manifest |
| Pre/post checkpoint audit | `wildfire_v2/results/floga_harmonized_v1_evaluation/checkpoint_sha256_pre_post.json` | Recorded in manifest |

---

## 3. Frozen Checkpoints (`18 / 18` Verified)

| Model | Role | Seed | `τ*` (locked) | Best Ep | SHA-256 (prefix) | Status |
|---|---|---:|---:|---:|---|---|
| `MTU-Net` | secondary | `42 / 123 / 2024` | `0.45 / 0.50 / 0.60` | `19 / 25 / 21` | `1f80adb6... / 934c7467... / 461b2ee4...` | **PASS** |
| `A1: Siamese` | primary | `42 / 123 / 2024` | `0.75 / 0.60 / 0.60` | `23 / 15 / 27` | `9357b786... / b6e03bf8... / 58b6245d...` | **PASS** |
| `A3: Terrain FiLM` | primary | `42 / 123 / 2024` | `0.10 / 0.20 / 0.40` | `20 / 25 / 31` | `74d93983... / f19cac3b... / 46fb8da7...` | **PASS** |
| `A5: WST-MTUNet` | primary | `42 / 123 / 2024` | `0.45 / 0.40 / 0.80` | `20 / 30 / 22` | `7bbcaffd... / 095236d7... / 68f654de...` | **PASS** |
| `A6: Cap-Matched` | primary | `42 / 123 / 2024` | `0.70 / 0.75 / 0.75` | `19 / 32 / 20` | `1a09d92a... / 354f112c... / 25ac239e...` | **PASS** |
| `A7: A5-Lite` | secondary | `42 / 123 / 2024` | `0.30 / 0.70 / 0.75` | `22 / 13 / 41` | `5fd1871a... / 17de5bd1... / dddebdee...` | **PASS** |

---

## 4. Frozen Evaluation Protocol

- **Mode:** Zero-shot inference only (no retraining, no fine-tuning, no FLOGA normalization fitting, no FLOGA threshold tuning).
- **Bands:** `CANONICAL_S2_9` (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`), loaded strictly by header name.
- **Invalid pixels:** `DN == 0`, `DN == 65535`, non-finite, `SCL ∈ (0,1,3,8,9,10)`, sea mask `!= 0`, `label == 2`.
- **Negative reflectance:** Preserved as `float32` (no `[0, 1]` clipping).
- **Normalization:** Exact frozen CaBuAr train-only spectral & terrain z-score statistics verbatim; invalid/padded pixels zeroed after z-scoring.
- **Tiling:** Non-overlapping `512 × 512` windows, zero-padded at edges.
- **Aggregation:** Both event-macro (over `43` non-zero events; `6 × 20 m`, `37 × 60 m`) and pooled pixel-level metrics reported; secondary fixed `τ = 0.50` reported alongside locked `τ*`.

---

## 5. Known Limitations & Minor Discrepancies

1. **1-pixel mask delta (`2021/877515_493`):** `1 / 6,241,268` (`0.000016%`) valid pixels had a single-band `DN = 0`; masked as `NaN` in `FLOGA-Harmonized-V1`. Zero burned pixels affected (`pos_px_diffs = []`).
2. **3 shared-scene-tile event pairs (`6` `train` `60 m` events):** `2018/545865_38` & `2018/545868_43`, `2020/782088_247` & `2020/782102_251`, and `2021/893637_821` & `2021/893697_825` share identical pre/post GeoTIFF SHA-256 digests with distinct polygon burn labels (`0` cross-split leakage). Sensitivity audit confirms conclusions hold identically on `n = 40` unique scene pairs.
3. **Missing local `.SAFE` XML:** `0` ESA `MTD_MSIL2A.xml` files bundled locally; offset evidence derives from `2,347/2,347` `N0500` DBF records + 5-scene GEE pixel-to-pixel verification.
4. **NB29 missing raw `TP/FP/TN/FN`:** Original pooled pixel comparisons are available strictly for `A3` & `A6` (`NB30`), not `MTU-Net`, `A1`, `A5`, or `A7` (`NB29`).
5. **Small `20 m` sample (`n = 6`):** Limits statistical power for `20 m`-only tests.
6. **No modifications made:** All existing code, datasets, checkpoints, NB27–NB30, and prior reports remain untouched.
