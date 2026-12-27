# CaBuAr Event-Level Split Report (V2.5A)

**Strategy:** `event_grouped_honoring_chabud_test` (`seed = 42`)  
**Manifests Saved:** `cabuar_event_manifest.csv`, `cabuar_split_manifest.csv`  
**Distribution Map:** `cabuar_event_split_map.png`

## 1. Audit of Upstream Official Folds (`0–4` & `chabud`)

- **`multi_fold_events_in_original`:** **`0`** (no single `uuid` spans multiple folds!)
- **`chabud_overlap_with_folds_0_4`:** **`0`** (`20` hold-out `chabud` events are completely disjoint from folds `0–4`!)
- **`cross_fold_overlap_pairs_original`:** **`[]`** (zero event leakage in original folds).

## 2. Final Reproducible Event-Grouped Splits (`318` Unique `uuid`s)

| Split | Unique Events (`uuid`) | Total Patches | Paired (`pre+post`) Patches | Post-Fire-Only Patches | Terrain-Ready Patches |
|---|---:|---:|---:|---:|---:|
| **`train`** | **`246`** | `440` | **`293`** | `147` | `438` *(2 unverified imagery-only)* |
| **`val`** | **`52`** | `94` | **`63`** | `31` | `94` |
| **`test` (`chabud`)** | **`20`** | `68` | **`68`** | `0` | `68` |
| **Total** | **`318`** | **`602`** | **`424`** | **`178`** | **`600`** |

- **Cross-split `event_id` overlap:** **`0`** (asserted in pipeline, Notebook 14, and `test_v25_cabuar.py`).
- **Duplicate check:** `1` exact `post_b8a_md5` duplicate flagged and deduplicated during train-only normalization.
- **Note:** `val` and `test` events were never used to compute normalization statistics or select features.
