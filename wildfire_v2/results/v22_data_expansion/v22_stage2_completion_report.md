# V2.2 Stage 2 — Completion Report (Tier B Selective FLOGA Download)

**Date:** 2026-12-22  
**Status:** **COMPLETE — STOPPED awaiting approval for V2.3 / V2.4**  
**Strict Restrictions Honored:** Zero models trained · Zero final architectures implemented · Locked `test` split untouched · Zero unapproved replacement events downloaded · Budget cap respected (`15.87 GB / 16.77 GB`) · Legacy Phase 1–6B.4 & V2.1 assets untouched.

---

## 1. Exact Stage 2 Scorecard

| Item | Result |
|---|---|
| 1. Approved Tier B events | **`34`** (`28` `train` + `6` `val`, `0` `test`) |
| 2. Events passing Stage 1 pre-download quality gate | **`30`** (`15` initial + `15` rescued after separating `SCL==0` swath nodata from clouds!) |
| 3. Events actually downloaded & validated `[VAL OK]` | **`30`** (`25` `new_train` [`21×60m + 4×20m`] + `5` `new_val` [`5×60m`]) |
| 4. Events rejected (NOT silently replaced!) | **`4`** (`2017/508437`, `2019/676886`, `2020/770550`, `2020/777493` — all `valid_pos_px == 0`) |
| 5. Actual network transfer (all stages combined) | **`~17.3 GB`** (`7.40 MB` scan + `1.41 GB` mask gate + `6.90 GB` `task-1000` + `8.97 GB` `task-1010`; within `~17.57 GB` estimate!) |
| 6. Actual extracted disk usage | **`15.8715 GB`** (`15,871,541,091` bytes; `15 GiB` `du -sh` — **`0.90 GB` below `16.77 GB` cap!**) |
| 7. Remaining free disk space | **`66.43 GiB`** (`>> 10 GiB` safety floor) |
| 8. Integrity, SHA-256, named-band & alignment tests | **`30 / 30` events PASS · `330 / 330` files PASS · `MODIS_ok = 30/30` · `0` NaN/Inf** |
| 9. Final local FLOGA event counts | **`46` total** (`train`: **`34`** [`5×20m, 29×60m`], `val`: **`10`** [`1×20m, 9×60m`], `test`: **`2`** [`1×20m, 1×60m`]) |
| 10. Original locked `test` split unchanged? | **YES — 100% unchanged** (`2019/637342_48`, `2021/887929_754`) |
| 11. Legacy Phase 1–6B.4 & V2.1 assets untouched? | **YES — 100% untouched** (`datasets/floga/` remains `9.7G`) |

---

## 2. Remaining Issues & Decisions Requiring User Approval

1. **Optional replacement of the 4 rejected events (`3 train + 1 val`):** Only if desired — reserve events exist in `candidate_event_ranking.csv`. Our `34 train / 10 val` expanded set is already strongly balanced across all 5 years (`2017–2021`) and raises observable `val` events **`2 → 7`**.
2. **Tile-corner unburned background overlap mitigation (no deletions needed!):** `13` minor outer-tile-box corner overlaps (`IoU = 0.004–0.054`, **`0` overlapping burned `label==1` pixels!**) were caught by the post-download raster-bounds check. For V2.4/V2.5 training, we should exclude training **negative-crop anchors** falling inside any `val`/`test` raster bbox.
3. **Borderline cloud flag on `2018/571879_115` (`sen2_20`):** `cldA_true = 49.33%` (retains `1,489` valid burned px, `dNBR d = +1.0381`).
4. **New V2 `train_only` normalization stats:** Must be computed separately in V2.4 from the `34`-event training split (without overwriting legacy `norm_stats.json`).
5. **Next milestone approval:** Proceed to **V2.3** (`Copernicus DEM GLO-30` + `HydroBASINS L12` export/alignment for all `46` FLOGA event footprints — required before `WST-MTUNet`!) or **V2.4** (clean-room implementation of `MTU-Net` + `Siamese U-Net` first).

## 3. Deliverables Saved
- [pre_download_quality_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/pre_download_quality_report.md)
- [download_execution_log.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/download_execution_log.csv)
- [download_integrity_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/download_integrity_report.md)
- [expanded_event_manifest.csv](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/expanded_event_manifest.csv)
- [expanded_dataset_quality_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/expanded_dataset_quality_report.md)
- [v22_stage2_completion_report.md](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/results/v22_data_expansion/v22_stage2_completion_report.md)
- [08_v22_selective_floga_download.ipynb](file:///Users/pragya/Downloads/Papers%20major/wildfire_project/wildfire_v2/notebooks/08_v22_selective_floga_download.ipynb)
