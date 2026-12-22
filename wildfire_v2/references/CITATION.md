# Citations, Licences & Clean-Room Attribution Log (`wildfire_v2`)

All code inside `wildfire_v2/` is **independently designed and written from scratch**. Zero source code was copied from external GitHub repositories.

## Audited Reference Repositories (Conceptual Study Only)
1. **Orion-AI-Lab/FLOGA** — Code: MIT; Data: CC BY 4.0. *Sdraka et al., "FLOGA: A Machine-Learning-Ready Dataset, a Benchmark, and a Novel Deep Learning Model for Burnt Area Mapping With Sentinel-2", IEEE JSTARS, 2024, doi:10.1109/JSTARS.2024.3381737.*
2. **links-ads/maclean-burned-area-segmentation** — Code: MIT (upstream `smp`/`pytorch-toolbelt` MIT, `mmseg` Apache-2.0). *Arnaudo et al., "Robust Burned Area Delineation through Multitask Learning", ECML PKDD MACLEAN Workshop, 2023.*
3. **witra/post-fire-recovery-monitoring** — Code: MIT. Conceptual reference for `rNDVI` and polygon-level restoration prioritization.
4. **JanHuizman/WildfireRecovery** — **NO licence (all rights reserved; zero code reuse).** Conceptual reference for annual-window post-fire recovery and control buffers.
5. **QuantuMobileSoftware/forest_change_detection** — **NO licence (all rights reserved; zero code reuse).** *Isaienkov et al., IEEE JSTARS 2021, doi:10.1109/JSTARS.2020.3034186*; embeds *Daudt et al., ICIP 2018*.

## Local Datasets Used by Reference (CC BY 4.0 / Open Terms)
- **burn2scar:** Copyright 2026 Parampuneet Kaur Thind (CC BY 4.0). Contains modified Copernicus Sentinel data 2020–2026 & EFFIS perimeters (CC BY 4.0, © EU 1995–2026). OmniCloudMask (MIT).
- **FLOGA V2 GeoTIFFs & Annotations:** CC BY 4.0 (Sdraka et al., 2024). Modified via named-band selection, SCL masking, and footprint-grouped splits.
- **Similipal GEE Exports:** Copernicus Sentinel-2 L2A & DEM GLO-30 (ESA/Copernicus), Landsat 8/9 C2 L2 (USGS/NASA), MODIS `MOD09GA`/`MCD64A1` (NASA LP DAAC), GlobFire (EU JRC), HydroBASINS L12 (Lehner & Grill 2013 / HydroSHEDS).

Full audit details live in [../../results/v2_repository_audit/](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/results/v2_repository_audit/).
