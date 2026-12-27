# Research Novelty & Literature Gap Assessment (PyroTerra V2.8)

## 1. Honest Assessment: What Is *Not* Novel By Itself

Simply concatenating DEM bands, calling a U-Net "multi-task", or adding a second dataset does **not** establish a defensible peer-reviewed research contribution. Reviewers will rightly ask: *does every component measurably beat a fair, matched baseline across independent events and regions?*

## 2. Most Defensible Research Contributions (Hypotheses Requiring Experimental Proof)

| Candidate Contribution | Why It Addresses a Real Gap | What **Must** Be Experimentally Proven | Literature Verification Needed |
|---|---|---|---|
| **1. Terrain-conditioned FiLM + lossless categorical HydroBASINS L12 pooling (`WST-MTUNet`)** | Most deep-learning burn-area models ignore topographic/hydrological fire-spread context (ridges, valley bottoms, watershed barriers) or naively concatenate unscaled/interpolated IDs. | `WST-MTUNet` beats **matched** `SiameseUNet` (same encoder, same `422` `CaBuAr` / `46` `FLOGA` events, `3` seeds) **AND** ablations isolate FiLM vs. watershed pooling vs. naive 5-ch concat! | Systematic review of recent (2022–2026) terrain-/hydrology-conditioned wildfire segmentation papers (IEEE TGRS/J-STARS, RSE, ISPRS). |
| **2. Cross-region zero-shot transfer (`CaBuAr` ↔ `FLOGA`, `0` overlap) + Indian target-region analysis (`Similipal`)** | Most papers evaluate within a single biome/archive; very few test strict cross-continental generalization across Mediterranean Europe vs. California vs. Indian deciduous forests. | Quantified zero-shot degradation across regions, whether terrain conditioning improves domain robustness vs. spectral-only change detection, and honest cross-sensor `Similipal` comparison (`S2` vs `Landsat` vs `MODIS`). | Survey domain-adaptation / cross-region burned-area benchmarks (`Sen2Fire`, `CaBuAr`, `FLOGA`, `CEMS`). |
| **3. Rigorous forensic dataset-integrity & leakage auditing** | We uncovered **four real upstream bugs** affecting published benchmarks: `CaBuAr` HDF5 suffix renumbering (`594/600` misaligned!), `Wildfires-CEMS` `EMSR226`=`EMSR247` train/test duplicate (`IoU=1.0`) + `2017` test skew, `FLOGA` cloud-only/unobservable events, and `FireSR` `536` `MODIS` `NaN` events + `161` cross-split overlaps! | Reproducible audit scripts + corrected georeferencing (`CaBuAr`) + leak-free split comparison showing exact delta vs. naive official splits. | Check if any errata or follow-up papers already document these upstream issues. |
| **4. Multi-impact synthesis (`DEL` + `GRA` damage grading + `burn2scar` scar-age)** | Separates binary burn perimeter, rapid-mapping damage grading, and temporal scar age instead of conflating them. | Only defensible **if** `Wildfires-CEMS GRA` achieves calibrated ordinal grading (`κ`, macro F1) and is explicitly labeled rapid-mapping satellite grading (not field CBI). | Verify CEMS `GRA` vs. CBI literature. |

## 3. Claims PyroTerra **Cannot** Defend Right Now

- ❌ "Validated burn-severity prediction against ground plots" (no field CBI/GeoCBI plots exist).
- ❌ "Validated post-fire vegetation recovery forecasting" (no recovery ground truth or multi-year time series exist).
- ❌ "Proven Indian forest generalization accuracy" (no high-res independent Indian pixel-level ground truth exists for `Similipal`).
- ❌ "Unified model across all 5 datasets" (`FireSR` lacks `7/9` bands, `Wildfires-CEMS`/`burn2scar` lack pre-fire, `burn2scar` is `L1C TOA`).

## 4. Recommended Primary Paper Framing

> *"Terrain- and Watershed-Conditioned Multi-Temporal Change Detection for Burned-Area Mapping: Controlled Ablations, Cross-Region Generalization, and Upstream Benchmark Integrity Auditing."*
