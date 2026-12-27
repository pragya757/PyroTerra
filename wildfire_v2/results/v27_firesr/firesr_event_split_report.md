# FireSR Event Split & Leakage Audit Report (PyroTerra V2.7A)

**Manifests:** `firesr_event_inventory.csv`, `firesr_event_split_manifest.csv`, `firesr_internal_overlap_pairs.csv`, `firesr_cross_dataset_overlap.csv`

## 1. Event Identifiers & Proposed Split

FireSR provides **no official split file** in the Zenodo release. Every event carries a deterministic NBAC identifier `CA_<year>_<province>_<id>`, yielding **`1,079` unique wildfire events** (`2017–2023`). Following the temporal validation strategy of Brune & Ban (KTH), we define a proposed temporal split:

| Proposed Split | Years | Events | Share |
|---|---|---:|---:|
| `train` | `2017–2021` (`2017: 164, 2018: 139, 2019: 62, 2020: 8, 2021: 222`) | **`595`** | `55.1%` |
| `val` | `2022` | **`111`** | `10.3%` |
| `test` | `2023` (historic Canadian wildfire season) | **`373`** | `34.6%` |
| **Total** | **`2017–2023`** | **`1,079`** | **`100.0%`** |

- **`event_id` overlap across splits:** **`0`**.
- **Province/territory diversity (`18` codes):** `BC: 193`, `NT: 180`, `SK: 164`, `YT: 121`, `MB: 117`, `ON: 87`, `QC: 86`, `AB: 83`, `PCWB: 17`, `PC: 13`, `PCNA: 6`, `NL: 4`, `NS: 2`, `PCKO: 2`, `PCGL: 1`, `PCJA: 1`, `PCPA: 1`, `PCWL: 1`.

## 2. Internal Spatial Overlap Audit (`IoU >= 0.10`)

- **Total overlapping event pairs:** **`338`** (full list in `firesr_internal_overlap_pairs.csv`).
- **Pairs crossing the proposed temporal split (`2017–2021 / 2022 / 2023`):** **`161`**.
  - Reflects real neighboring or repeat boreal wildfire footprints across years (recall `mask/pre` stores prior-year NBAC burns inside the same spatial box!).
  - **Limitation & guidance:** While a temporal split tests *future-year generalization*, future experiments needing strict *spatial independence* should cluster connected components of `IoU >= 0.1` pairs before splitting.

## 3. Cross-Dataset Geographic Overlap Audit

Checked all **`1,079`** FireSR bounding boxes against **every** event/patch/AOI in PyroTerra:

| Other PyroTerra Dataset | Overlapping Pairs (`bbox_iou > 0`) | Verdict |
|---|---:|---|
| **`FLOGA V2` (`46` events, Greece/Aegean)** | **`0`** | Completely disjoint |
| **`CaBuAr` (`600` georeferenced patches, California)** | **`0`** | Completely disjoint |
| **`Wildfires-CEMS` (`246` AOIs, mostly Europe)** | **`0`** | Completely disjoint |

**All previously locked PyroTerra test sets (`FLOGA`, `CaBuAr`, `Wildfires-CEMS`, `burn2scar`) remain untouched and `100%` geographically disjoint from FireSR.**
