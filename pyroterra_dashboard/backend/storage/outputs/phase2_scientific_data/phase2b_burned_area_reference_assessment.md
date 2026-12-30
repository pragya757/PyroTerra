# Phase 2B — Independent Burned-Area Reference Data Assessment

**Date:** 2026-12-29  
**Study Area:** Similipal Forest, Odisha, India (`2021` & `2023` fire seasons)  
**Core Principle:** No coarse (`250–500 m`) product, hotspot point layer, or MODIS-derived perimeter may be misrepresented as pixel-perfect `20 m` ground truth.

---

## 1. Candidate Reference Source Evaluation

| Source / Product | Native Spatial Res | Temporal Res / Coverage | Similipal 2021 / 2023? | Label Generation Method | Independent of S2 Model Inputs? | License & Access | Classification |
|---|---|---|---|---|---|---|---|
| **Copernicus EMS Rapid Mapping (EMSR)** | Vector (`1:10k–1:25k` equiv.) from VHR/S2 | On-demand per activation | **NO** — no official EMSR activation found for Similipal 2021 or 2023 | Expert photo-interpretation of VHR/Sentinel imagery | Yes (different provider/method) | Free/Open (`EU Copernicus` attribution) | **Unavailable for target events** |
| **ESA FireCCIS2 / FireCCISFD20** | **`20 m`** | `FireCCISFD20`: Sub-Saharan Africa **2019** only; `FireCCIS2` global prototype reported for recent years (check exact 2021/2023 India tile release!) | **SFD20: NO** (Africa 2019 only). **`FireCCIS2`: verify India 2021/2023 tile availability before relying** | Automated S2 reflectance change + VIIRS active fires | **Partially** (uses S2 inputs, independent algorithm) | ESA CCI open (`CC BY`) via CEDA/CDS | **Unconfirmed for Similipal 2021/2023** (monitor/check CDS) |
| **ESA FireCCIS311 (Sentinel-3 SYN)** | **`300 m`** | Global, **`2019–2024`** monthly | **YES (2021 & 2023)** | Sentinel-3 OLCI/SLSTR + VIIRS active fires | **YES** (different optical sensor than S2!) | ESA CCI open (`CC BY`), CEDA/CDS | **Coarse-resolution contextual reference** (`300 m` > `20 m`, NOT pixel truth) |
| **ESA FireCCI51 (MODIS)** | **`250 m`** (pixel) / `0.25°` (grid) | Global, `2001–2022/2023` (check exact end year on CEDA/CDS!) | **2021: YES**; **2023: verify extension** | MODIS `MOD09GQ` Red/NIR + active fires | **YES** (MODIS, not S2) | Open (`CC BY`), CEDA/CDS | **Coarse-resolution contextual reference** (`250 m`, NOT pixel truth) |
| **NASA MCD64A1 v6.1** *(already local)* | **`500 m`** | Global, monthly (`2000–present`) | **YES (local for Feb–Mar 2021 & 2023)** | MODIS Terra/Aqua `500 m` SR + `1 km` active fires | **YES** (sensor-independent of S2) | NASA Open Data (free, cite LP DAAC) | **Coarse-resolution contextual reference** (NOT pixel truth) |
| **NASA VNP64A1 v2 (VIIRS)** | **`500 m`** (from `750 m` VIIRS) | Global, monthly (`2012–present`) | **YES (2021 & 2023)** | VIIRS SR + `375 m` active fires | **YES** (VIIRS, not S2) | NASA Open Data (LP DAAC / GEE) | **Coarse-resolution contextual reference** (`500 m`, better small-fire sensitivity than MCD64A1) |
| **NASA FIRMS (VIIRS `VNP14IMG` `375 m` & MODIS `1 km`)** | Point centroids (`375 m` / `1 km` footprint) | Global, near-real-time + archive (`2012–present`) | **YES (2021 & 2023)** — *not yet downloaded locally* | Mid-IR thermal anomaly detection | **YES** (active fire thermal, not optical scar!) | NASA Open Data (free CSV/SHP via FIRMS) | **Point timing/ignition reference ONLY — NOT burned-area masks** |
| **GlobFire v2 (JRC/GWIS)** *(2021 local)* | Vector derived from **`500 m`** `MCD64A1` | Global, annual (`2001–2023`) | **2021: local (`137` polys)**; **2023: external** | Spatiotemporal clustering of `MCD64A1` | **YES** (vs S2), **NO** (vs MCD64A1 — same lineage!) | **`CC BY 4.0`** (GWIS/GEE) | **Independent event-level reference** (NOT pixel-perfect `20 m` truth) |
| **Global Fire Atlas** | **`500 m`** gridded / daily vectors | Global (`2002–2024/2025` on Zenodo/ORNL DAAC) | **YES (2021 & 2023)** | Post-processed `MCD64A1` v6.1 spread tracking | **YES** (vs S2), **NO** (vs MCD64A1/GlobFire!) | **`CC BY 4.0`** | **Independent event-level reference** (spread/ignition timing; NOT pixel truth) |
| **GABAM (Global Annual Burned Area Maps)** | **`30 m`** (Landsat) | Annual global (check post-2021 extension; extended up to `2021`) | **2021: likely YES**; **2023: check availability** | Automated Landsat GEE classification | **YES** (Landsat `30 m`, independent sensor!) | Open (GEE Community Catalog) | **Strongest external medium-res candidate for 2021** (must QA-check Similipal tile for understory false negatives) |
| **FSI / ISRO Bhuvan Forest Fire Data** | Active fire points (`375 m` / `1 km`) + state reports | Seasonal (`2004–present`) | **Points & ISFR reports YES; public 20 m scar rasters NO** | MODIS/VIIRS alerts + state forest reporting | YES (points/reports) | Free view/portal registration (`fsiforestfire.gov.in`, `bhuvan.nrsc.gov.in`) | **Contextual / official agency corroboration** (not downloadable `20 m` mask) |
| **Manual Stratified Reference Sample (Recommended!)** | **`20 m` S2 + `30 m` L8/9 + `375 m` VIIRS** (or VHR if licensed) | Custom for 2021 & 2023 Similipal | **YES (custom)** | Blind human interpretation of multi-date RGB/NIR/SWIR + VIIRS timing (independent of model preds!) | **Algorithmically independent** (same S2 physics unless cross-checked with L8/9/VHR!) | Self-created, document openly (`CC BY 4.0`) | **Primary defensible pixel/point-level validation candidate** (see Section 3) |

### Reference Source URLs
- ESA FireCCI (`FireCCIS311`, `FireCCI51`, `FireCCISFD20`, `FireCCIS2`): https://climate.esa.int/en/projects/fire/ and https://catalogue.ceda.ac.uk/
- NASA LP DAAC (`MCD64A1`, `VNP64A1`): https://lpdaac.usgs.gov/
- NASA FIRMS (`VNP14IMGTDL`, MODIS): https://firms.modaps.eosdis.nasa.gov/
- JRC GWIS GlobFire v2: https://gwis.jrc.ec.europa.eu/apps/country.profile/downloads
- Global Fire Atlas (Zenodo / ORNL DAAC): https://daac.ornl.gov/
- GABAM (GEE Community Catalog): https://gee-community-catalog.org/projects/gabam/
- Forest Survey of India: https://fsiforestfire.gov.in/ and https://fsi.nic.in/
- ISRO Bhuvan: https://bhuvan.nrsc.gov.in/

---

## 2. Safe Alignment Protocol (Without Artificially Increasing Resolution)

1. **Coarse rasters (`MCD64A1 500 m`, `VNP64A1 500 m`, `FireCCIS311 300 m`, `FireCCI51 250 m`):**
   - **Preferred:** Aggregate the `20 m` model prediction probability/mask **UP** to the coarse reference grid (`fraction burned per 250/300/500 m pixel` vs binary reference → area-weighted correlation, ROC/PR-AUC, bias).
   - **Never** treat nearest-neighbor downsampled `500 m → 20 m` rasters as `20 m` pixel ground truth — keep them strictly labeled *coarse contextual overlap*.
2. **Medium-res `GABAM 30 m` (if acquired for 2021):** Compare natively at `30 m` (reproject S2 binary pred via average/majority to `30 m` `EPSG:32645`), never claiming `20 m` edge precision from a `30 m` product.
3. **Vector perimeters (`GlobFire`, `Global Fire Atlas`):** Evaluate **event-level detection rate** (fraction of events ≥ `50 ha` intersecting predictions, total area bias) rather than pixel F1.
4. **Point hotspots (`FIRMS VIIRS 375 m`):** Evaluate **containment/recall at `375 m` buffered circles** (temporal match within fire window + spatial overlap) to verify active-fire alignment and detect commission/omission clusters — never convert hotspot points into solid burned-area polygons for pixel F1!

---

## 3. Recommended Blind Manual Reference Protocol (No Fabricated Labels)

Because **no public pixel-perfect `20 m` Similipal burn mask exists for 2021 or 2023**, the scientifically gold-standard open approach (following Olofsson et al. 2014 / Padilla et al. 2015 BA validation protocols) is **stratified random point/patch manual interpretation**:
1. **Sampling design:** Draw ~`400–600` stratified random points per season (or `10–15` disjoint `1×1 km` validation boxes stratified across high/mod/low `dNBR` and unburned forest + non-forest), **blinded** from model predictions (`A1`, `MTU-Net`, `A3`, `A5`, `A7`).
2. **Evidence shown to interpreter(s):** Pre-fire & post-fire S2 true-color (`B4/B3/B2`), SWIR/NIR false-color (`B12/B8A/B4`), Landsat `30 m` co-registered pair, `dNBR` value, and `VIIRS 375 m` active-fire dates (`±15 days`). **Model predictions MUST be hidden during labeling.**
3. **Label classes:** `1 = Clearly burned`, `0 = Clearly unburned`, `255 = Ambiguous / cloud / shadow / phenological leaf-drop uncertain` (excluded from hard metrics; fraction reported honestly!).
4. **Quality assurance:** Dual independent labeling on `20%` of samples to report **inter-annotator Cohen's κ**.
5. **Known limitation:** Optical interpretation can still miss low-intensity surface fires burning exclusively under dense evergreen/Sal canopy (*sub-canopy omission bias*) — explicitly disclose this!
