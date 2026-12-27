# CaBuAr Spectral Band Mapping Report

**Source Ordering Verified From:** `torchgeo/datasets/cabuar.py` (`all_bands`) + empirical reflectance profile check + `dNBR` burn-polarity verification on actual HDF5 arrays.

## 12-Band CaBuAr → 9-Band Canonical PyroTerra Mapping

| CaBuAr 0-Based Idx | Band | Description | Native S2 Res | Decision | PyroTerra Canonical Idx |
|---:|---|---|---:|---|---:|
| `0` | `B01` | Coastal aerosol (`443 nm`) | `60 m` | **DROP** | — |
| `1` | `B02` | Blue (`490 nm`) | `10 m` | **KEEP** | `0` |
| `2` | `B03` | Green (`560 nm`) | `10 m` | **KEEP** | `1` |
| `3` | `B04` | Red (`665 nm`) | `10 m` | **KEEP** | `2` |
| `4` | `B05` | Vegetation Red Edge 1 (`705 nm`) | `20 m` | **KEEP** | `3` |
| `5` | `B06` | Vegetation Red Edge 2 (`740 nm`) | `20 m` | **KEEP** | `4` |
| `6` | `B07` | Vegetation Red Edge 3 (`783 nm`) | `20 m` | **KEEP** | `5` |
| `7` | `B08` | Broad NIR (`842 nm`) | `10 m` | **DROP** | — *(never substituted for `B8A`)* |
| `8` | `B8A` | Narrow NIR (`865 nm`) | `20 m` | **KEEP** | `6` |
| `9` | `B09` | Water vapour (`945 nm`) | `60 m` | **DROP** | — |
| `10` | `B11` | SWIR 1 (`1610 nm`) | `20 m` | **KEEP** | `7` |
| `11` | `B12` | SWIR 2 (`2190 nm`) | `20 m` | **KEEP** | `8` |

**Exact index vector:** `CABUAR_TO_CANONICAL_9_INDICES = (1, 2, 3, 4, 5, 6, 8, 10, 11)`.  
**Matches FLOGA & burn2scar canonical order identically:** `('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')`.

## Empirical Verification (`chabud_test.h5` & Full `424` Pairs)

- Pre-fire spectral reflectance curve rises smoothly across vegetation red-edge (`B05=0.1484 → B06=0.2016 → B07=0.2203 → B08=0.2315 → B8A=0.2388`) and peaks in SWIR1 (`B11=0.2486`) before dropping in SWIR2 (`B12=0.1838`).
- `dNBR` computed from canonical `(B8A, B12)` yields **`+0.3111`** on burned pixels vs. **`+0.0443`** on unburned pixels across all `424` paired patches.
- Raw `12`-band arrays remain preserved inside `wildfire_v2/data/raw/cabuar/`.
