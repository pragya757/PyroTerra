# V2 Licence and Attribution Audit

**Date:** 2026-12-22  
**Scope:** Software licences, data licences, third-party code provenance, and attribution obligations for all five audited GitHub repositories plus existing local datasets in `wildfire_project/datasets/`.  
**Policy:** Our V2 codebase will be **independently designed and written from scratch**. No source code blocks or pretrained weights from external repositories are merged into `wildfire_v2/`.

---

## 1. Audited GitHub Repositories — Licence Status

| Repository | Code Licence (Verified File) | Data / External Licence | Commercial / Academic Use | Code Reuse Allowed? | Required Attribution if Referenced or Adapted |
|---|---|---|---|---|---|
| `witra/post-fire-recovery-monitoring` | **MIT** (`LICENSE`, verified) | External Hugging Face zip files — licence **not explicitly stated** in repo README; Planetary Computer S2 L2A follows Copernicus open terms | Code: permissive (academic + commercial) | Yes (with MIT notice) — *not planned; conceptual reference only* | Cite repository & copyright notice if code/formula snippets adapted; cite Copernicus Sentinel-2 data |
| `JanHuizman/WildfireRecovery` | **None (`license: null`) — All Rights Reserved by default** | Uses public GEE catalogs (`COPERNICUS/S2_SR_HARMONIZED`, `MODIS/061/MCD64A1`) | **Do NOT copy code** without explicit author permission | **NO** | Conceptual/methodological citation only (USGS dNBR thresholds, multi-year control-buffer concept) |
| `Orion-AI-Lab/FLOGA` | **MIT** (`LICENSE`, Copyright 2023 Orion Lab, verified) | **CC BY 4.0** (`DATA_LICENSE`, verified) | Code: permissive; Data: permissive with attribution | Yes (code: MIT; data: CC BY 4.0) — *V2 writes clean independent code; uses FLOGA data under CC BY 4.0* | Cite Sdraka et al., IEEE JSTARS 2024 (`10.1109/JSTARS.2024.3381737`), link CC BY 4.0, note modifications (band selection, splits, masking) |
| `QuantuMobileSoftware/forest_change_detection` | **None (`license: null`) — All Rights Reserved by default** | External Google Drive polygons — licence **unspecified** | **Do NOT copy code**; note `models/siamese.py` contains copied code from **Daudt et al. (ICIP 2018)** | **NO** | Cite Isaienkov et al., IEEE JSTARS 2021 (`10.1109/JSTARS.2020.3034186`) and **Daudt et al., ICIP 2018** for original FC-Siam concepts |
| `links-ads/maclean-burned-area-segmentation` | **MIT** (`LICENSE`, Copyright 2023 AI, Data & Space, verified) | `hf.co/datasets/links-ads/wildfires-cems` — *verify HF dataset card licence before any future download* (not downloaded) | Code: permissive (academic + commercial) | Yes (with MIT notice) — *note `soft_bce.py` & `dice.py` derive from `segmentation_models.pytorch` / `pytorch-toolbelt` (MIT) and `heads/base.py` derives from OpenMMLab `mmseg` (Apache-2.0)* | Cite Arnaudo et al., ECML PKDD MACLEAN Workshop 2023; note upstream MIT/Apache-2.0 headers if ever adapted (we write independently) |

> **Critical legal distinction:** A GitHub repository **without** a `LICENSE` file (`JanHuizman/WildfireRecovery` and `QuantuMobileSoftware/forest_change_detection`) defaults to **exclusive copyright (all rights reserved)**. Mathematical ideas and published research methods are not copyrighted, so reading them for scientific comparison is appropriate — **copying source code is prohibited without written permission.**

---

## 2. Existing Local Datasets — Verified Attribution Obligations

| Local Asset | Licence / Terms | Mandatory Notice / Citation Requirement |
|---|---|---|
| `datasets/burn2scar/` | **CC BY 4.0** (`LICENSE`, `NOTICE` verified on disk) | Copyright 2026 Parampuneet Kaur Thind; *"Contains modified Copernicus Sentinel data 2020–2026"*; *"Contains modified Copernicus Service information 2020–2026"*; EFFIS perimeters (CC BY 4.0, © EU 1995–2026); OmniCloudMask (MIT). Indicate changes (3 empty tiles excluded, 9-band subset, scar-age remapping). |
| `datasets/floga/` & `FLOGA-annotations/` | **CC BY 4.0** (`DATA_LICENSE` verified) | Cite Sdraka et al. (2024), IEEE JSTARS `10.1109/JSTARS.2024.3381737`; indicate modifications (event-grouped splits, 9-band S2 intersection, SCL masking, patch extraction). |
| `datasets/similipal_gee/` (S2, Landsat 8/9, MODIS, `MCD64A1`, `GlobFire`, Copernicus DEM, HydroBASINS) | Copernicus Sentinel / DEM open licence; USGS Landsat public domain; NASA MODIS open; HydroSHEDS/HydroBASINS (check WWF terms for publication attribution) | Standard sensor/agency acknowledgements: Copernicus Sentinel-2 L2A & DEM GLO-30 (ESA/Copernicus), Landsat 8/9 C2 L2 (USGS/NASA), MODIS `MOD09GA`/`MCD64A1` (NASA LP DAAC), GlobFire (EU JRC), HydroBASINS L12 (Lehner & Grill 2013 / HydroSHEDS). |

---

## 3. Clean-Room V2 Implementation Policy

1. **Zero copied code** from any of the five repositories inside `wildfire_v2/`.
2. **Every V2 module** (`mtu_net/`, `siamese_unet/`, `wst_mtunet/`, losses, samplers, evaluation) is independently designed, implemented, and unit-tested.
3. **If any future phase pulls pretrained weights** (e.g., ImageNet/SSL encoders or `BAM-CD` weights) or **new datasets** (`links-ads/wildfires-cems`), the licence and weight provenance must be verified and logged in `wildfire_v2/references/` *before* download.
4. Maintain `wildfire_v2/references/CITATION.md` recording exact DOIs and required Copernicus/USGS/NASA/WWF notices for thesis/paper submission.

---

## 4. Verification Note
- GitHub API `license` field and raw `LICENSE` / `DATA_LICENSE` files were fetched and read directly on 2026-12-22 for all five repositories.
- `wildfire_project/datasets/burn2scar/NOTICE` was read directly from local disk.
- No files in `wildfire_project/` were modified during this audit.
