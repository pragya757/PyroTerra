# External Validation Protocol (Zero-Shot CaBuAr → FLOGA V2)

- **External dataset:** FLOGA V2 (`orion-ai-lab/FLOGA-GeoTIFFs`), Greece/Aegean (`2017–2021`).
- **Events evaluated:** **`43`** non-zero-burned, non-FLOGA-test events (`6` × `20 m` native-res matched + `37` × `60 m` cross-resolution). Zero-burned events excluded: `['2020/743489_37']`.
- **Spatial tiling:** Non-overlapping `512 × 512` windows covering 100% of every event's valid pixels (right/bottom edge zero-padded with `valid_mask=False`; **no spatial resampling**).
- **Normalization:** CaBuAr's exact frozen train-only statistics (`cabuar_harmonized_v1_norm_stats.json` & `cabuar_terrain_norm_stats.json`; `aspect_sin/cos` raw `[-1,1]`; `HYBAS_ID` categorical `int64`). **Zero external statistics computed.**
- **Band ordering:** Loaded strictly by GeoTIFF header name (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`), eliminating `sen2_60` `B8A` index ambiguity.
- **Thresholds:** Locked CaBuAr validation `τ*` per checkpoint (no tuning on FLOGA), plus fixed `τ = 0.50` side-by-side.
- **Valid-pixel mask:** Excludes `label==2`, sea (`sea_pre/post != 0`), `SCL (0,1,3,8,9,10)`, nodata (`65535` or all-zero), and non-finite pixels.
