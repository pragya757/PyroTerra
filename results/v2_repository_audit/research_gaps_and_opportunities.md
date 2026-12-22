# V2 Research Gaps and Opportunities

**Date:** 2026-12-22  
**Evidence Basis:** Cross-analysis of the five audited GitHub repositories (source code verified 2026-12-22) and our empirical Phase 1–6B.4 findings on `burn2scar`, `FLOGA`, and `Similipal`.

---

## 1. Critical Research Gaps Identified Across Existing Repositories

| # | Gap Identified | Evidence Across Audited Repos | Relevance to Our Project |
|---|---|---|---|
| **G1** | **Zero terrain or watershed conditioning in deep-learning burn models** | None of `FLOGA`, `forest_change_detection`, or `maclean` ingest DEM elevation, slope, aspect (`sin/cos`), or watershed boundaries (`HydroBASINS`). | Fire spread, illumination shadows, moisture retention, and post-fire runoff impact are strongly controlled by topography and sub-watershed context — especially in hilly forested landscapes like **Similipal, Odisha**. |
| **G2** | **Fragmentation between segmentation (DL) and impact/recovery (indices)** | DL repos (`FLOGA`, `maclean`, `forest_change_detection`) output binary masks only; recovery repos (`witra`, `JanHuizman`) rely purely on heuristic `dNBR`/`NDVI` ratios with no DL uncertainty or polygon-error propagation. | Linking **independently validated segmentation perimeters** → **stratified spectral impact indicators** → **watershed-level recovery prioritization** creates a coherent, transparent pipeline without pretending indices are GT labels. |
| **G3** | **Loss of change direction in classical Siamese differencing** | `SiamUnet_diff` in `forest_change_detection` uses `torch.abs(x1 - x2)`. | `|x1 - x2|` treats green-up/agricultural harvest identically to burning (canopy loss + SWIR2 increase). Signed differencing (`f_post - f_pre`) and richer temporal fusion (`[f_pre, f_post, f_post - f_pre]`) address this directly. |
| **G4** | **Mono-temporal ambiguity on bare soil / coastal surfaces** | `maclean` (and our `burn2scar` dataset) use post-fire imagery only; even in bitemporal `FLOGA`, `90.0–97.9%` of FPs on `2020/743489_37` occurred on **`SCL==5` bare soil** with strong `dNBR` darkening (`+0.373–0.401`) and `37.1–45.7%` coastal enrichment. | Pre-fire baseline context + explicit bare-soil/coastal hard-negative sampling + land-cover-stratified error reporting are essential for robust deployment. |
| **G5** | **Unchecked spatial/event leakage & unstable evaluation under extreme class imbalance** | `forest_change_detection` README mixes `onlymasksplit/valid_df` vs `valid_df`; `FLOGA` `config.json` uses placeholder `[1..1]` stats for `sen2_60` and lacks PR-AUC/per-event tracking; our Phase 6B.4 showed pooled `PR-AUC` lets one `20 m` event (`60.9%` of valid val burn px) trigger an `Ep 3` checkpoint stop (`A3`). | Strict footprint-grouped splits, **on-the-fly random tiling**, **rolling/composite `(pooled + macro)` checkpointing**, and **dual All-event + Spectrally-observable reporting** are rarely combined in open repositories. |
| **G6** | **Optical-observability blindness in benchmark reporting** | `FLOGA` treats `label==1` uniformly even when post-fire imagery is 100% clouded (`2020/743489_37`) or exhibits negative `dNBR` separability (`2017/499999_8`, `d=-0.35`; `2021/869091_219`, `d=-0.19`). | Reporting optical-separability diagnostics (Cohen's `d` of `dNBR`, `SCL` occlusion %) alongside segmentation metrics prevents mistaking unobservable fires for model failures — *without silently dropping hard events*. |
| **G7** | **Severe geographic/biome transfer gap (Europe → India)** | All three DL repos focus solely on Europe (`Greece`, `CEMS`, `Ukraine`). None provide pixel-level Indian forest GT (`Similipal`, dry/moist deciduous Sal forest, steep terrain). | We **cannot** claim supervised Indian generalisation without independent Indian reference labels; Similipal must remain strictly **target-region inference + cross-sensor agreement (`S2` vs `L8/9` vs `MODIS`) + coarse `MCD64A1`/`GlobFire` validation**. |
| **G8** | **Conflation of distinct ecological/remote-sensing quantities** | `witra` & `JanHuizman` label fixed USGS `dNBR` thresholds directly as "burn severity"; `burn2scar` scar-age classes can be misread as severity/recovery. | Strict scientific separation: **burned-area detection** ≠ **burn severity (CBI)** ≠ **scar age (fire date)** ≠ **vegetation recovery (multi-year trajectory)**; **FSI hotspots** = points ≠ masks; **DEM/watersheds** = conditioning ≠ labels; **S2** ≠ thermal LST. |

---

## 2. Defensible Research Contributions (Subject to Literature Review & Experimental Validation)

> **Important qualification:** The items below are **candidate contributions** — they must be verified against peer-reviewed literature (e.g., recent 2024–2026 topography-conditioned wildfire segmentation papers) and empirically proven on locked, multi-seed ablations before claiming novelty in a thesis or paper.

1. **Controlled, leak-free, three-architecture bitemporal benchmark (`MTU-Net` vs. `Siamese U-Net` vs. `WST-MTUNet`)** using identical footprint-grouped events, identical named-band inputs, identical valid-pixel masks, identical on-the-fly random tiling, identical stabilised checkpoint selection, and multi-seed uncertainty reporting.
2. **Physics-aware Watershed & Terrain conditioning (`WST-MTUNet`)** using **FiLM / gated spatial-channel modulation** of elevation, metric slope, `aspect_sin/cos`, and watershed-context descriptors — ablated cleanly *against* the exact same backbone without conditioning (so any gain is attributable to terrain/watershed information, not extra capacity!).
3. **Diagnostic evaluation protocol for sparse optical wildfire datasets:** combining per-event `PR-AUC`, `Dice/IoU`, `precision/recall`, **optical-observability stratification** (`dNBR` Cohen's `d` tiers), **land-cover/coastal FP auditing**, and **unbiased empty/cloud-occluded event FP monitoring**.
4. **Decoupled downstream impact & recovery assessment framework for Similipal, Odisha:** cross-sensor agreement across native-resolution Sentinel-2 (`20 m`), Landsat 8/9 (`30 m`), and MODIS (`500 m`) — *never pretending resampled MODIS is high resolution* — aggregated over `HydroBASINS` Level 12 watersheds with land-cover-matched unburned control zones (inspired by `witra` and `JanHuizman`, with edge-case bugs fixed).

---

## 3. Open Limitations That Cannot Be Solved by Code Alone

- **No independent field CBI (Composite Burn Index) data** → cannot supervise true physical burn-severity classification.
- **No independent multi-year field recovery plots** → recovery analysis remains a **spectral-indicator monitoring product** (`rNDVI`/phenology-adjusted trajectories), not ground-truth ecological succession.
- **No pixel-level Similipal burned-area polygons** → Similipal evaluation stays bounded by cross-sensor consistency and coarse 500 m `MCD64A1`/`GlobFire` agreement.
- **Small `FLOGA` local subset (`9 train / 5 val / 2 test`)** → expanding `FLOGA` with additional complete, footprint-disjoint events from the HF archive (with user approval) is the single highest-leverage improvement prior to final model comparison.
