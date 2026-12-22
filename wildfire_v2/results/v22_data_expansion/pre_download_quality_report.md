# V2.2 Stage 1 — Pre-Download Quality Gate Report

**Date:** 2026-12-22  
**Approved Events Screened:** **`34`** (`28` `recommended_new_train`, `6` `recommended_new_val`, `0` new `test`)  
**HTTP `Range` Protocol:** Strictly enforced `HTTP 206 Partial Content` + `Content-Range` match across all `14,676+` header/mask requests (zero full tarballs downloaded!).  
**Tar Header Index Network Transfer:** `7.40 MB` (`14,461` requests across all 7 `sen2_60` shards + binary-searched `sen2_20` shards).  
**Mask Pre-Gate Cumulative Transfer:** `1,406.64 MB` (`1.41 GB`) + `~25 MB` for `SCL == 0` separation re-check.

---

## 1. Critical Scientific Catch During Pre-Download Gate: `SCL == 0` Swath Nodata vs. True Clouds

The initial automated mask pass flagged 15 coastal/island events as `cloud_after_land > 50%` because `SCL == 0` (**outside Sentinel-2 orbit swath / nodata**) was lumped into `SCL_EXCLUDE = (0, 1, 3, 8, 9, 10)`. Direct inspection of local `2020/794018_404` (`98.3%` `SCL == 0` over land!) and `2017/517631` (`62.7%` `SCL == 0`, **`0.2%` TRUE clouds**!) proved this conflation.

After **strictly separating `SCL == 0` swath nodata** from **true in-swath clouds/shadows (`SCL ∈ {3, 8, 9, 10}` over `sea == 0 & SCL ∉ {0, 1}`)**:
- **`15` crystal-clear events were rescued** (11 of them had `0.0%–0.6%` true in-swath cloud/shadow!).
- **Final Gate Result:** **`30 / 34 PASS`** (**`15.872 GB`** decimal core payload, safely below the approved `16.77 GB` cap!) · **`4 / 34 FAIL`** (all genuinely `valid_pos_px == 0`!).

---

## 2. The `4` Rejected Events (`valid_pos_px == 0` — NOT Silently Replaced!)

| Fire Key | Split | Collection | Archive Instance | `raw_pos_px` | `valid_pos_px` | Rejection Reason |
|---|---|---|---|---:|---:|---|
| `2017/508437` | `recommended_new_train` | `sen2_60_mod_500` | `2017/508437_114` | `207` | **`0`** | Pre/post cloud/swath occlusion over entire fire polygon (`valid_pos_px=0 < 25`) |
| `2019/676886` | `recommended_new_train` | `sen2_60_mod_500` | `2019/676886_216` | **`0`** | **`0`** | Empty target fire mask in archive instance (`raw_pos=0`) |
| `2020/770550` | `recommended_new_train` | `sen2_60_mod_500` | `2020/770550_121` | **`0`** | **`0`** | Empty target fire mask in archive instance (`raw_pos=0`) |
| `2020/777493` | `recommended_new_val` | `sen2_60_mod_500` | `2020/777493_202` | `109` | **`0`** | Pre/post cloud/swath occlusion over entire fire polygon (`valid_pos_px=0 < 25`) |

*No replacement events were downloaded or substituted without user approval.*

---

## 3. Summary of Limitation Before Full Image Download
In Stage 1, S2 GeoTIFF band descriptions (`B02..B07, B8A, B11, B12`) could not always be verified solely from partial mask reads (since TIFF IFDs can sit at EOF); **all 9 canonical band headers were verified directly on the full downloaded GeoTIFFs during Stage 4 (`30 / 30` passed!)**.
