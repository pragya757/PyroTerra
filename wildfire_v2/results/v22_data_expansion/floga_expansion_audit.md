# V2.2 — FLOGA Dataset Expansion Audit

**Date:** 2026-12-22  
**Status:** **AUDIT & PLANNING ONLY** — zero downloads performed, zero archives extracted, zero splits modified, zero training launched.  
**Data Licence:** **CC BY 4.0** (`orion-ai-lab/FLOGA-GeoTIFFs`) · **Annotations Licence:** **MIT** (`Orion-AI-Lab/FLOGA-annotations`) — cite Sdraka et al., IEEE JSTARS 2024 (`10.1109/JSTARS.2024.3381737`).

---

## 1. Audit of the 16 Existing Local FLOGA Events

| Split | Event ID | Coll. | Shape `H×W` | Valid px | Valid `label==1` | `label==2` | Cloud/Shd % (after) | `dNBR` Cohen's `d` | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `train` | `2017/501230_16` | `sen2_60` | `1033×2065` | — | `131` *(uniq)* | `1,631` | low | `+1.966` | `MODIS_500_label` H=1582 mismatch |
| `train` | `2017/519057_417` | `sen2_60` | `1569×2076` | — | `1,471` *(uniq)* | `0` | mod | `+2.761` | Good 60 m fire |
| `train` | `2019/662850_102` | `sen2_20` | `4991×6335` | — | **`13,053` *(uniq)*** | `93,300` | mod | **`+3.851`** | **83.1% of all unique burned train px!** |
| `train` | `2020/742837_34` | `sen2_60` | `1626×2040` | — | `147` *(uniq)* | `2,467` | low | `+1.740` | Border fire (rescued by fire-centered crop) |
| `train` | `2020/744130_40` | `sen2_60` | `1577×2083` | — | `239` *(uniq)* | `334` | mod | `+1.343` | Static `6.65×` dup in legacy patches |
| `train` | `2020/786481_337` | `sen2_60` | `1650×2069` | — | `179` *(uniq)* | `11,208` | low | `+1.695` | Clean |
| `train` | `2021/869475_233` | `sen2_60` | `1664×2112` | — | `144` *(uniq)* | `83,231` | high | `+3.155` | Heavy `label==2` neighbor fire |
| `train` | `2021/881961_635` | `sen2_60` | `1674×2098` | — | `173` *(uniq)* | `2,366` | low | `+2.720` | Original starter sample |
| `train` | `2021/882005_641` | `sen2_60` | `1664×2112` | — | `176` *(uniq)* | `83,272` | mod | `+2.437` | Heavy `label==2` neighbor fire |
| `val` | `2017/499999_8` | `sen2_60` | `544×2065` | `746,448` (`66.5%`) | `132` (`100%`) | `1,131` | `0.24% / 0.00%` | **`-0.349`** | Low/neg `dNBR`; `MODIS_500_label` H=1582 |
| `val` | `2020/743489_37` | `sen2_60` | `1602×2061` | `2,100,983` (`63.6%`) | **`0` / `144` raw** | `96` | `18.72% / 4.50%` | `N/A` | **100% post-fire cloud over `label==1`** |
| `val` | `2020/786775_345` | `sen2_60` | `1595×2055` | `814,305` (`24.8%`) | `377` (`81.3%`) | `112` | `11.11% / 0.61%` | **`+1.953`** | Observable 60 m event |
| `val` | `2020/794018_404` | `sen2_20` | `4831×6214` | `256,202` (`0.85%`) | `1,484` (`87.2%`) | `0` | `0.15% / 0.12%` | **`+2.696`** | Observable 20 m event (`60.9%` of val pos px) |
| `val` | `2021/869091_219` | `sen2_60` | `1602×2061` | `2,673,177` (`81.0%`) | `443` (`96.3%`) | `392` | `7.62% / 1.75%` | **`-0.191`** | Low/neg `dNBR` |
| `test` *(LOCKED)* | `2019/637342_48` | `sen2_60` | `1631×2154` | `1,505,844` | `139` | `0` | — | *(locked)* | Group B (`lon 23.36–24.71, lat 40.51–41.53`) |
| `test` *(LOCKED)* | `2021/887929_754` | `sen2_20` | `4894×6462` | `12,039,627` | `6,311` | `3,034` | — | *(locked)* | Group B (same footprint as `2019/637342_48`) |

*(Key gaps in current 16 events: **0 events from `2018`**, **only 1 `sen2_20` `train` event**, **only 2 observable `val` events**, and **1 test footprint**.)*

---

## 2. Official Repository Inspection & Verified Selective Access

Checked live on **2026-12-22** (metadata & 512-byte header probes only — zero datasets downloaded):

| Check | Result |
|---|---|
| `orion-ai-lab/FLOGA-GeoTIFFs` HF API | **`HTTP 200`**, `gated: False`, `private: False`, `license: cc-by-4.0`, **`71` files total** |
| `sen2_20_mod_500/` | **`62` `.tar` shards** = **`1,098.15 GB`** (`1,098,146,703,360` bytes) |
| `sen2_60_mod_500/` | **`7` `.tar` shards** = **`127.93 GB`** (`127,934,699,520` bytes) |
| Total HF repository size | **`1,226.08 GB` (`1.23 TB` decimal)** — local free disk is **`80 GiB`** |
| **HTTP `Range` (`bytes=0-511`) on `sen2_20_mod_500/00000.tar`** | **`HTTP 206 Partial Content`**, `Accept-Ranges: bytes`, `Content-Range: bytes 0-511/16477460480`, `ustar\x00` valid |
| **HTTP `Range` (`bytes=0-511`) on `sen2_60_mod_500/00000.tar`** | **`HTTP 206 Partial Content`**, `Accept-Ranges: bytes`, `Content-Range: bytes 0-511/19137863680`, `ustar\x00` valid |
| `Orion-AI-Lab/FLOGA-annotations` (GitHub) | **`HTTP 200`**, **`MIT License`**, `71.6 MB` — **already stored locally!** |

**Important packaging discovery:** Individual event GeoTIFFs are **NOT** loose files on Hugging Face; they are packed inside uncompressed POSIX `.tar` shards (`~15–20 GB` each). Selective extraction via HTTP `Range` works reliably without downloading full shards.

---

## 3. Critical Deduplication Discovery (Same-Fire Crop Copies!)

Inspecting the Phase 1 scanned tar records (`floga_tar_scan_20m.json`, `floga_tar_scan_60m.json`) revealed that **FLOGA packs multiple shifted/re-cropped copies of the exact same `(Year, ID)` wildfire** under different suffixes (`_<crop_idx>`):
- `2017/499999_0` and `2017/499999_8` → **same fire (`499999`)**
- `2019/662850_102` and `2019/662850_106` → **same fire (`662850`)**
- `2020/794018_404` and `2020/794018_410` → **same fire (`794018`)**
- **`2021/887929_754` and `2021/887929_759`** → **same LOCKED TEST fire (`887929`)!**
- **`2019/637342_48`, `_53`, `_58`** → **same LOCKED TEST fire (`637342`)!**

**Rule enforced for V2.2:** Deduplicate and split **strictly by unique `(Year, ID)` fire key**, never by `Year/ID_suffix`! Out of the 12 Phase 1 pre-scored `"CAND"` entries, **11 were duplicate fire IDs**; only `2020/786656_341` was distinct (and it overlaps `val` slightly at `iou_val_buf50km = 0.0012`).

---

## 4. Complete Screening Pool (`FLOGA-annotations/polygons/v2/*.shp`)

| Year | Unique `(Year, ID)` Fire Events | Already Local | Unused Distinct Events | Disjoint From ALL 3 Splits (`~50 km` buf) |
|---:|---:|---:|---:|---:|
| `2017` | `66` | `3` | `63` | `10` |
| `2018` | `26` | **`0`** | **`26`** | **`6`** |
| `2019` | `61` | `2` | `59` | `3` |
| `2020` | `85` | `6` | `79` | `18` |
| `2021` | `106` | `5` | `101` | `18` |
| **TOTAL** | **`344`** | **`16` (`4.7%`)** | **`328`** | **`55` (brand-new regions!)** |

*(Note: The original FLOGA README mentions `326` events from V1; the updated V2 shapefiles on disk contain **`344`** unique `(Year, ID)` wildfire IDs. Cloud %, valid-pixel counts, and raster `label==1` pixel counts for un-scanned candidates are explicitly left as `unknown_until_tar_scan` — never fabricated.)*
