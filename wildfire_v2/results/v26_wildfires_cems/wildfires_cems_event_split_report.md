# Wildfires-CEMS Event & Split Audit Report (PyroTerra V2.6A)

**Manifests:** `wildfires_cems_event_manifest.csv`, `wildfires_cems_split_manifest.csv`  
**Policy:** Official upstream `train` / `val` / `test` splits are **preserved untouched** as required by V2.6A preservation rules; critical upstream leakage and temporal shift defects are documented explicitly below.

## 1. Official Split Breakdown

| Split | Total Scenes | Usable Scenes | Unique `EMSR_id` Events | Unique `AOI_id`s | Scenes with `GRA` | `OK_NO_BURNED_PX` | Excluded (`del_nonbinary`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | `281` | `279` | `129` | `176` | `178` (`63.3%`) | `2` | `2` |
| `val` | `53` | `53` | `15` | `22` | `35` (`66.0%`) | `5` | `0` |
| `test` | `99` | `99` | `27` | `48` | **`99` (`100.0%`)** | `11` | `0` |
| **Total** | **`433`** | **`431`** | **`171`** | **`246`** | **`312` (`72.1%`)** | **`18`** | **`2`** |

## 2. Temporal Distribution Shift Across Official Splits

| Year | `train` | `val` | `test` | Total |
|---:|---:|---:|---:|---:|
| `2017` | `11` | `2` | **`83` (`83.8%`)** | `96` |
| `2018` | `18` | `0` | `6` | `24` |
| `2019` | `35` | `3` | `10` | `48` |
| `2020` | `19` | `2` | `0` | `21` |
| `2021` | `59` | **`39` (`73.6%`)** | `0` | `98` |
| `2022` | `79` | `7` | `0` | `86` |
| `2023` | `60` | `0` | `0` | `60` |

**Finding:** The official split is **strongly temporally skewed**: `test` contains zero scenes from 2020–2023 (`83.8%` from 2017), while `val` is dominated by 2021 (`73.6%`).

## 3. Event-ID Isolation vs. True Geographic Leakage Audit

- **`EMSR_id` string overlap across splits:** **`0`** (all `171` activation IDs appear in a single split only).
- **CRITICAL — Cross-split geographic AOI overlaps (`20` pairs found!):**
  1. **EXACT DUPLICATE FIRE (`IoU = 1.00000`):** `EMSR226_AOI01_01` (**`test`**) and `EMSR247_AOI01_01` (**`train`**) share the **exact same bbox** `(43.406974, 41.799246, 43.501433, 41.851800)`, **exact same acquisition timestamp** (`2017/10/07_08:05:51`), and **exact same burned pixel count** (`85,491`).
  2. **Major repeat/overlapping fire (`IoU = 0.53769`):** `EMSR592_AOI01` (**`train`**, `2022-08-01`, Landes/Gironde) overlaps `EMSR619_AOI01` (**`val`**, `2022-09-20`).
  3. **18 smaller cross-split bbox overlaps** (`bbox_iou ∈ [0.00010, 0.21980]`, full list in `wildfires_cems_audit_summary.json`).

## 4. Recommendations for Future Modeling (Do NOT Alter Official Split Silently)

- **For paper benchmarking against Arnaudo et al. (2023):** Report metrics on the unmodified official split **with** a caveat noting the `EMSR226`/`EMSR247` duplicate and temporal shift.
- **For rigorous internal PyroTerra evaluation:** Create a separate **leak-free deduplicated / geographically grouped split** (excluding `EMSR247` from `train` OR grouping `EMSR226+EMSR247` and `EMSR592+EMSR619` together) in a future experiment phase.
