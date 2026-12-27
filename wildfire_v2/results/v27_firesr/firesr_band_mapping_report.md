# FireSR Band Mapping Report (PyroTerra V2.7A)

## 1. Official & Directly Verified FireSR Band Sets

Note: GeoTIFF band `descriptions` headers are `(None, None, None)` on inspected files; band order is documented in `FireSR/README.md` and physically verified on `CA_2017_AB_204.tif`.

### Sentinel-2 (`S2/post`, `20.0 m`, `float32` unit reflectance `× 1.0`)

| 0-Based Index | 1-Based TIFF Band | S2 Band | Wavelength / Role | Present in `CANONICAL_S2_9`? |
|---:|---:|---|---|:---:|
| **`0`** | **`1`** | **`B12`** | SWIR 2 (~2190 nm; strong burn rise `+0.0717`) | **YES** (canonical idx `8`) |
| `1` | `2` | **`B08`** | Broad NIR (~842 nm, `10 m` native resampled to `20 m`) | **NO** *(canonical uses narrow **`B8A`**, ~865 nm!)* |
| **`2`** | **`3`** | **`B04`** | Red (~665 nm, `10 m` native resampled to `20 m`) | **YES** (canonical idx `2`) |

### MODIS (`MODIS`, `250.0 m`, `float32`)

| 0-Based Index | 1-Based TIFF Band | MODIS Band | Native GSD | Note |
|---:|---:|---|---:|---|
| `0` | `1` | `B7` | `500 m` (resampled to `250 m`) | SWIR; contains **`NaN`s in `536/1,079` events** |
| `1` | `2` | `B2` | `250 m` | NIR |
| `2` | `3` | `B1` | `250 m` | Red |

## 2. Gap Against PyroTerra Canonical 9-Band Contract (`CANONICAL_S2_9`)

- **PyroTerra `CANONICAL_S2_9`:** `('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')`.
- **Exact matches:** **`2 / 9`** (`B04`, `B12`).
- **Missing (`7 / 9`):** **`('B02', 'B03', 'B05', 'B06', 'B07', 'B8A', 'B11')`**.
- **Strict scientific rule enforced in `firesr_io.py`:** **NEVER substitute broad `B08` for narrow `B8A`**, and **NEVER zero-pad missing bands** to force FireSR into unmodified `9`-ch / `18`-ch V2.4 architectures.
