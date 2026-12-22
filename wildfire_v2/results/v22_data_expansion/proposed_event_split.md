# V2.2 — Proposed Leak-Free Expanded Event Split

**Date:** 2026-12-22  
**Status:** PROPOSAL ONLY — **existing Phase 5B/V2.1 splits remain completely unchanged pending approval**.  
**Locked `test` Split Policy:** **100% PRESERVED & UNTOUCHED** (`2019/637342_48`, `2021/887929_754`, Group B footprint `lon 23.361–24.711, lat 40.505–41.527`).

---

## 1. Split Comparison: Existing (16 Events) vs. Proposed Expanded (50 Events)

| Split | Existing Events | Proposed New Events (Tier B) | **Total Proposed** | Years Covered | `sen2_20` / `sen2_60` | Geographic Regions |
|---|---:|---:|---:|---|---|---|
| **`train`** | `9` (`1×20m, 8×60m`) | **`+28`** (`4×20m, 24×60m`) | **`37`** (`5×20m, 32×60m`) | **`2017–2021` (all 5!)** | `5` / `32` | Existing `train` + **Crete, Thrace/Evros, Rhodes/Kos, Ionian** |
| **`val`** | `5` (`1×20m, 4×60m`) | **`+6`** (`0×20m, 6×60m`) | **`11`** (`1×20m, 10×60m`) | **`2017–2021` (all 5!)** | `1` / `10` | Existing `val` + **Cyclades, East Aegean (Samos/Chios)** |
| **`test` *(LOCKED)*** | `2` (`1×20m, 1×60m`) | **`0`** | **`2`** *(unchanged)* | `2019, 2021` | `1` / `1` | Existing Group B only |
| **TOTAL** | **`16`** | **`+34`** | **`50`** | **`2017–2021`** | **`7` / `43`** | **Disjoint footprints across Greece** |

*(Note: After downloading, **actual raster bounding boxes** must be re-checked for zero pairwise IoU — polygon buffers verified `0.000000` here!)*

---

## 2. Verified Zero-Overlap Safety Check (Pre-Download Polygon + `~50 km` Buffer)

| Pairwise Check | Max IoU (Verified) | Status |
|---|---:|---|
| Selected `34` new events vs. **locked `test`** (`~50 km` buffer) | **`0.000000`** | **PASS** |
| Selected `34` new events vs. **existing `val`** (`~50 km` buffer) | **`0.000000`** | **PASS** |
| Selected `34` new events vs. **existing `train`** (`~50 km` buffer) | **`0.000000`** | **PASS** |
| Selected `28` `new_train` vs. `6` `new_val` (`±0.35°` box) | **`0.000000`** | **PASS** |
| Duplicate `(Year, ID)` fire keys with existing `16` events | **`0`** | **PASS** |

---

## 3. Recommended New `val` Events (`6` Events — Held-Out Island Regions)

| Fire Key (`Year/ID`) | Region | S2 Tile(s) | Gap (d) | Est. Bbox Area (ha) | Score | Tier B Collection |
|---|---|---|---:|---:|---:|---|
| `2017/516267` | `Cyclades` | `T35SLB` | `8` | `192.4` | `94.0` | `sen2_60_mod_500` |
| `2017/517401` | `Cyclades` | `T35SLA` | `8` | `128.6` | `94.0` | `sen2_60_mod_500` |
| `2018/553243` | `Cyclades` | `T35SLB` | `7` | `200.8` | `100.0` | `sen2_60_mod_500` |
| `2019/678689` | `East_Aegean_Samos_Chios` | `T35SMB` | `10` | `159.4` | `94.0` | `sen2_60_mod_500` |
| `2020/777493` | `East_Aegean_Samos_Chios` | `T35SMB` | `10` | `61.9` | `86.0` | `sen2_60_mod_500` |
| `2021/871351` | `East_Aegean_Samos_Chios` | `T35SMB` | `15` | `1,670.2` | `86.0` | `sen2_60_mod_500` |

## 4. Recommended New `train` Events (`28` Events — All 5 Years, 4 Regions)

- **Tier B `sen2_20_mod_500` upgrades (`4` events — 4 years × 4 distinct regions!):** `2017/517631` (`Ionian_Islands`), `2018/571879` (`Crete`), `2020/786861` (`Thrace_Evros`), `2021/877515` (`Dodecanese_Rhodes_Kos`).
- **`sen2_60_mod_500` (`24` events):**
  - `2017`: `2017/506481`, `2017/508437`, `2017/506434`, `2017/516868`
  - `2018`: `2018/545865`, `2018/545868`, `2018/567878`, `2018/569630`
  - `2019`: `2019/676886`, `2019/662350`
  - `2020`: `2020/770550`, `2020/777338`, `2020/766939`, `2020/782088`, `2020/782102`, `2020/786097`
  - `2021`: `2021/868916`, `2021/870788`, `2021/873612`, `2021/880695`, `2021/893637`, `2021/893697`, `2021/876677`, `2021/876936`

*(Full 328-row ranked table with exact coordinates, dates, offsets, IoU columns, and reserve pool saved in [candidate_event_ranking.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/candidate_event_ranking.csv).)*

### Test-Set Representativeness Note
Keeping the existing `test` split untouched preserves historical comparability with Phase 6B.1–6B.4, **but** remember `test` still contains **only `2` events from `1` footprint** (Group B). Always report per-event metrics separately — and note whether you want to formally expand `test` (e.g., adding 2–3 held-out events from `reserve_pool` in a fresh footprint like `Kythira_South_Pelop`!) **before** any V2 model ever touches `test`. *(Not changed here without explicit approval!)*
