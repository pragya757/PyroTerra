# Wildfires-CEMS Band Mapping Report (PyroTerra V2.6A)

## 1. Per-Scene Evalscript Verification

All `433 / 433` `*_S2L2A.json` metadata sidecars contain the **exact identical** SentinelHub Process API evalscript requesting 12 `FLOAT32` bands:

```text
["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
```

Zero deviations (`evalscript_variants = 1` across `433` scenes). Note that GeoTIFF band `descriptions` headers are all `None`; authoritative ordering comes directly from each scene's paired SentinelHub evalscript JSON and is cross-verified against physical burn spectral curves.

## 2. Exact 12-to-9 Canonical Band Mapping

| 0-Based Index | 1-Based TIFF Band | S2 Band Name | Native S2 GSD | Retained in `CANONICAL_S2_9`? | Canonical Index | Physical Role / Reason |
|---:|---:|---|---:|:---:|---:|---|
| `0` | `1` | `B01` | `60 m` | No | — | Coastal aerosol (dropped to match FLOGA/CaBuAr/burn2scar) |
| **`1`** | **`2`** | **`B02`** | `10 m` | **Yes** | **`0`** | Blue |
| **`2`** | **`3`** | **`B03`** | `10 m` | **Yes** | **`1`** | Green |
| **`3`** | **`4`** | **`B04`** | `10 m` | **Yes** | **`2`** | Red |
| **`4`** | **`5`** | **`B05`** | `20 m` | **Yes** | **`3`** | Red Edge 1 |
| **`5`** | **`6`** | **`B06`** | `20 m` | **Yes** | **`4`** | Red Edge 2 |
| **`6`** | **`7`** | **`B07`** | `20 m` | **Yes** | **`5`** | Red Edge 3 |
| `7` | `8` | `B08` | `10 m` | No | — | Broad NIR (dropped; NEVER substituted for `B8A`!) |
| **`8`** | **`9`** | **`B8A`** | `20 m` | **Yes** | **`6`** | Narrow NIR (primary NBR NIR band) |
| `9` | `10` | `B09` | `60 m` | No | — | Water vapour (dropped) |
| **`10`** | **`11`** | **`B11`** | `20 m` | **Yes** | **`7`** | SWIR 1 |
| **`11`** | **`12`** | **`B12`** | `20 m` | **Yes** | **`8`** | SWIR 2 (primary NBR SWIR band) |

- **Exact index tuple:** `CEMS_TO_CANONICAL_9_INDICES = (1, 2, 3, 4, 5, 6, 8, 10, 11)` — **identical to CaBuAr V2.5A**.
- **Output canonical tuple:** `('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B11', 'B12')`.

## 3. Physical Reflectance Verification (`EMSR239_AOI01_01`, Trees `ESA_LC=0`)

| Band | Unburned Mean | Burned Mean | Difference (Burned − Unburned) | Expected Wildfire Physics |
|---|---:|---:|---:|---|
| `B02` | `0.0313` | `0.0369` | `+0.0056` | Slight visible brightening / ash |
| `B03` | `0.0553` | `0.0495` | `-0.0059` | Chlorophyll decline |
| `B04` | `0.0704` | `0.0646` | `-0.0058` | Darkening from char |
| `B05` | `0.1145` | `0.0878` | `-0.0267` | Red-edge drop |
| `B06` | `0.1781` | `0.1125` | `-0.0656` | Strong NIR plateau drop |
| `B07` | `0.1995` | `0.1261` | `-0.0734` | Strong NIR plateau drop |
| `B8A` | `0.2254` | `0.1457` | `-0.0797` | Peak narrow-NIR burn drop |
| `B11` | `0.2321` | `0.2031` | `-0.0290` | SWIR1 response |
| `B12` | `0.1453` | `0.1786` | `+0.0333` | Classic SWIR2 char/soil rise |
