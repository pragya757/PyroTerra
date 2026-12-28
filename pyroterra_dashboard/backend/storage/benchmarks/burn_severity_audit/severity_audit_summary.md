# PyroTerra Module 3 — Independent Scientific Verification Audit

**Date:** 2026-12-28  
**Scope:** `pyroterra_dashboard/` Module 3 (Burn Severity Assessment) — pure read-only verification of real runs against raw source GeoTIFFs/NPZs.

## Test Results Summary

| Check | Result | Detail |
|---|---|---|
| A/B/C/D. Full-raster formula parity (`dNBR`, `dNDVI`, `dNDMI`, `BAI_post`, `RdNBR`, `RBR`) | **`24/24` PASS** | Recomputed independently from raw source bands & QA bitmasks |
| D. Zero-denominator guards (`BAI`, `RdNBR`, `RBR`) | **PASS** | All 3 unstable denominator edge cases masked to `NaN` |
| F. Severity threshold boundaries (15 exact boundary values) | **`15/15` PASS** | Half-open `[lo, hi)` USGS breakpoints + `NaN -> 255` |
| E/G. Spatial alignment, CRS, pixel area & 11 required exports | **`4/4` PASS** | All rasters match CRS/transform/shape; PDF `%PDF-` header valid |
| G. Geographic (`EPSG:4326`) ellipsoidal pixel-area sanity | **PASS** | `0.001°` cell: equator=`1.231 ha`, 60°N=`0.622 ha` |
| L. Reproducibility from saved `analysis_config.json` | **PASS** | `|Δ mean dNBR| = 0.0`, `|Δ high_ha| = 0.0` |
| H. Multi-sensor comparison & cross-event guard | **PASS** | Same-event aligned onto coarsest 500 m grid (`n=2,696`); cross-event rejected HTTP 400 |
| K. Reference-label audit & non-fabrication | **PASS** | No CBI/GeoCBI ground truth found; zero accuracy/confidence scores fabricated |

## Real Run Findings (Similipal 2021 & CaBuAr Val)

- **Similipal 2021 S2 (`20 m`, SCL QA):** `107,597.7 ha` assessed (`97.21%` valid), `dNBR mean = 0.1360`, `high = 56.7 ha`.
- **Similipal 2021 L8 (`30 m`, QA_PIXEL):** `66,242.3 ha` assessed (`59.85%` valid — cloud/shadow masking removed ~40%), `dNBR mean = 0.2155`, `high = 8.1 ha`.
- **Similipal 2021 MODIS (`500 m`, state_1km QA):** `543,550.0 ha` assessed (`70.64%` valid), `dNBR mean = 0.1570`, `high = 0.0 ha`.
- **CaBuAr Val (`20 m`, B8A, NO QA):** `10,485.7 ha` assessed (`100%` valid — unmasked), `dNBR mean = 0.3228`, `high = 1,082.5 ha` (373-day gap phenology warning emitted).
- **Inter-sensor agreement (500 m common grid, `n=2,696`):** S2 vs L8 `r=0.8135` (`κ=0.2286`), L8 vs MODIS `r=0.7280` (`κ=0.4532`), S2 vs MODIS `r=0.7003` (`κ=0.2287`). Higher mean `dNBR` on L8 vs S2 is consistent with differences in cloud masking (40% masked vs 3%), acquisition dates (Mar 22 vs Mar 28), and sensor bandpasses — **NOT** ground-truth error metrics.
