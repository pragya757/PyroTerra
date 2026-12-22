# V2 Data & Benchmark Protocol (Scientific Guardrails)

**Version:** V2.1 (2026-12-22)

## 1. Fundamental Scientific Distinctions
- **Burned-area segmentation ≠ future fire prediction.**
- **Burn severity (e.g., field CBI) ≠ burned-area detection.** `dNBR`/`RdNBR` thresholds are *spectral impact indicators*, never automatically ground-truth severity labels.
- **Vegetation recovery ≠ scar age.** `burn2scar` classes (`fresh`, `old`, `older`) encode EFFIS fire-date age categories, not ecological succession.
- **DEM (`elevation`, `slope`, `aspect_sin/cos`) = terrain conditioning covariates**, never burned-area labels.
- **HydroBASINS watershed boundaries = spatial context / aggregation units**, never fire boundaries.
- **Resampled MODIS (500 m native) ≠ genuine high-resolution imagery.**
- **Sentinel-2 ≠ thermal LST.**
- **FSI / Bhuvan hotspots = point observations**, never segmentation masks.

## 2. Locked Benchmark Fairness Rules (For V2.4–V2.6)
1. **Zero spatial/event leakage:** `train`, `val`, and `test` footprints remain strictly disjoint (`max IoU = 0.000000`).
2. **Test split locked:** V2.1 code **refuses** to load `split == "test"` for sampling, normalization, validation reporting, or checkpoint selection.
3. **Identical inputs & masks:** Canonical 9-band Sentinel-2 intersection loaded **by band name** (`B02, B03, B04, B05, B06, B07, B8A, B11, B12`). `label == 2`, `SCL` cloud/shadow/cirrus/nodata, and `sea != 0` are excluded from **both** losses and evaluation metrics.
4. **Separate dataset tracks:** `FLOGA` (L2A BOA, bitemporal) is the common 3-model benchmark; `burn2scar` (L1C TOA, mono-temporal, `burn + scar_age`) is a separate multi-task track; `Similipal` (`EPSG:32645`, zero pixel-level GT) is strictly inference + cross-sensor + watershed impact analysis.

## 3. Two-Tier Validation Qualification Rule (V2.1)
Validation reporting **never removes any event from the `All-event` tier** and **never modifies `train` using validation labels**.

An event enters the **`Spectrally observable-event` diagnostic tier** only when:
1. It has **at least `min_valid_pos_px` valid burned pixels** (`>= 25` px, excluding cloud-occluded `2020/743489_37` which has `0` valid burned pixels), AND
2. It has **positive pre-registered optical burn separability** in raw Sentinel-2 L2A `dNBR` (`cohen_d_dnbr >= 0.50`, precomputed purely from input imagery + existing label metadata — **not** from model predictions!).

For the current local `FLOGA val` split (5 events):
- **All-event tier (`5` events; `4` with `valid_pos_px > 0`):** `2017/499999_8`, `2020/743489_37` (FP-only), `2020/786775_345`, `2020/794018_404`, `2021/869091_219`.
- **Spectrally observable tier (`2` events):** `2020/794018_404` (`20 m`, `dNBR d = +2.696`) and `2020/786775_345` (`60 m`, `dNBR d = +1.953`).
- **Flagged low-signal / occluded (`3` events, retained in `All-event`!):** `2017/499999_8` (`d = -0.349`), `2021/869091_219` (`d = -0.191`), `2020/743489_37` (`0` valid burned px due to 100% post-fire cloud occlusion).
