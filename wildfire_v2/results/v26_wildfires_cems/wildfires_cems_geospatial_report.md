# Wildfires-CEMS Geospatial & Cross-Dataset Overlap Report (PyroTerra V2.6A)

## 1. Coordinate Reference System & Grid Geometry

- **Stored CRS:** **`EPSG:4326`** (WGS 84 geographic degrees) across **`433 / 433`** scenes.
- **Pixel spacing (metric equivalent at scene latitude):** Median **`10.000 m × 10.019 m`**.
- **Important metric projection note:** Because `EPSG:4326` axes are angular degrees rather than meters, **all terrain derivatives (Horn 1981 `3×3` slope, aspect sin/cos, and `990 m` masked TPI) MUST be computed in each AOI's local metric UTM CRS** (`choose_utm_crs`) before bilinear reprojection back to the scene's `EPSG:4326` grid.
- **Global geographic bounding box:** `lon ∈ [-100.5435, 153.4716]`, `lat ∈ [-51.3698, 67.8810]`.  
  This exceeds continental Europe because CEMS Rapid Mapping includes overseas/global wildfire activations.
- **Raster sizes:** `H ∈ [517, 2085]` (median `1,222`), `W ∈ [515, 2045]` (median `1,329`).

## 2. Intra-Dataset Alignment

- `DEL.tif`, `CM.tif`, and `GRA.tif` (where present) match `S2L2A.tif` CRS, dimensions, and affine transform across all `431` usable scenes.
- Zero `NaN`/`Inf` pixels; `74,090` all-zero nodata fill pixels masked cleanly.
- `ESA_LC.tif` contains remapped WorldCover 2020 labels (`0..8`, `255` nodata).

## 3. Cross-Dataset Geographic Overlap Against FLOGA V2 (`46` Events)

Checked all `246` Wildfires-CEMS AOI bounding boxes against all `46` FLOGA V2 event bounding boxes (`wildfires_cems_floga_overlap.csv`):

| Metric | Value |
|---|---|
| Total overlapping AOI–event pairs (`bbox_iou > 0`) | **`72`** |
| Unique CEMS `EMSR_id` activations involved | `26` |
| Unique FLOGA events involved | `27` |
| Maximum bounding-box IoU | **`0.049012`** (`EMSR528_AOI01` [val] vs. `2020/742837_34` [train]) |
| Overlap with FLOGA `train` split | `68` pairs |
| Overlap with FLOGA `val` split | `4` pairs |
| **Overlap with LOCKED FLOGA `test` split (`2019/637342_48`, `2021/887929_754`)** | **`0` pairs (ZERO LEAKAGE!)** |

**Implication:** Wildfires-CEMS never touches the locked FLOGA test set. However, if Wildfires-CEMS is ever combined with FLOGA for cross-dataset pretraining or evaluation, the `26` overlapping Greece/Mediterranean `EMSR` activations (`EMSR217`, `EMSR300`, `EMSR306`, `EMSR527`, `EMSR528`, `EMSR540`, `EMSR605`, etc.) should be audited at the pixel/event-date level so same-fire leakage is prevented across splits.
