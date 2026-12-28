# Cross-Sensor Limitations — Sentinel-2 vs. Landsat 8/9 vs. MODIS

Raw `NDVI`, `NDMI`, `NBR`, `dNDVI`, `dNDMI`, and `dNBR` values are **NOT directly interchangeable** across sensors without explicit cross-calibration:

1. **Spatial resolution:**
   - Sentinel-2 L2A: `20 m` (SWIR/red-edge; `10 m` VIS/NIR exported at `20 m` in Similipal).
   - Landsat 8/9 C2 L2: `30 m`.
   - MODIS MOD09GA: `500 m` (625× coarser pixel area than 20 m; mixed sub-pixel vegetation/burn/shadow!). **Never upsample MODIS and interpret it as 20 m / 30 m detail.**
2. **Spectral response functions (bandpass differences):**
   - `B08` (broad NIR, 842 nm) vs `B8A` (narrow NIR, 865 nm) vs Landsat `SR_B5` (865 nm) vs MODIS `sur_refl_b02` (858 nm) produce systematic NDVI/NBR offsets even on identical land surfaces.
   - SWIR2: S2 `B12` (2190 nm) vs Landsat `SR_B7` (2200 nm) vs MODIS `b07` (2130 nm).
3. **Acquisition dates & compositing:**
   - Similipal S2 & Landsat are **single-date / 1–2-day mosaics**; MODIS MOD09GA exports are **10–16-day clear-sky median composites**.
4. **Cloud/shadow QA differences:**
   - S2 `SCL` (scene classification model), Landsat `QA_PIXEL` (CFMask bitmask), and MODIS `state_1km` (1 km QA downsampled to 500 m!) flag different subsets of thin cloud, haze, and topographic shadow — producing different valid coverage (`95.96%` S2 vs `59.75%` Landsat vs `43.65%` MODIS on Similipal).
5. **Reflectance scaling:**
   - GEE-exported Similipal S2/Landsat/MODIS are `uint16 × 10,000` (`offset 0`). Raw USGS Landsat C2 L2 GeoTIFFs use `0.0000275 × DN − 0.2`. Raw S2 PB `>= N0400` uses `(DN − 1000) / 10,000`.
